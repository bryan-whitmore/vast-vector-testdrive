#!/usr/bin/env python3
"""Populate a cosine-indexed VAST vector table with synthetic rows.

Companion to create_vector_table.py, which owns the schema and the index. This
script only generates and inserts data; it reuses that module's connection,
schema, normalization, and idempotent-create helpers so the two cannot drift.

Column values
-------------
    id          sequential from 0, resumed from max(id) already in the table
    ts          TS_START + id * interval, microsecond precision
    model       --model       (default text-embedding-3-small)
    version     --version     (default v1)
    doc_bucket  --doc-bucket  (defaults to $VASTDB_BUCKET)
    doc_path    docs/c<NN>/<id:06d>.txt -- <NN> is the row's cluster
    vec         unit-norm vector drawn around one of --clusters centroids,
                with jitter of relative norm --sigma

Choosing --clusters
-------------------
--clusters is independent of --rows and depends only on --seed, so adding rows
raises density, not diversity. Rows-per-cluster decides whether the top-k has
any ranking signal: in high dimensions a large cluster is a mass of near-ties,
and at ~156k rows per cluster a 500x increase in rank moved cosine distance by
under 0.006. Fine for load generation, useless for recall measurement. Pick
clusters from the row count instead of leaving the default, and note that
lowering --sigma makes within-cluster ties worse rather than better.

Re-running with a different --seed on the same table works, but cluster labels
in doc_path are per-run indices, so the same label from two seeds means two
unrelated regions of space and --verify's cluster check stops being meaningful.
Raising --clusters in one run is the better tool; the centroid array is shared
across worker threads, so even tens of thousands of centroids cost a few hundred
megabytes once.

Why clustered vectors
---------------------
Uniform random vectors in 2048 dimensions are all very nearly orthogonal, so
every pairwise cosine distance lands within a hair of 1.0 and search results
look broken even when the index is perfect. Drawing each row around one of a few
random centroids gives the data real neighbourhood structure, so top-k results
are visibly related and recall is measurable.

The cluster id is encoded in doc_path precisely so that structure is checkable
without a second table: neighbours of a row should mostly share its c<NN>
prefix. --verify reports exactly that.

Vectors are L2-normalized. The index metric is native 'cosine' so this is not
required for correct ranking, but unit vectors keep distances directly
comparable to 1 - cos and make the ip fallback path behave identically.

Parallelism
-----------
--workers runs concurrent build-and-insert threads, and --endpoints pins them
round-robin to specific CNode VIPs. They address different bottlenecks and are
most useful together:

- A serial run alternates between building a batch (CPU, network idle) and
  inserting it (network, CPU idle), so it wastes roughly half of both. Workers
  overlap those phases. NumPy releases the GIL for the large array operations,
  so threads do get real overlap on vector generation.
- insert() has no server-side fan-out: it posts to whatever endpoint its session
  was opened with. Without --endpoints every worker hits the single CNode that
  the endpoint name resolves to, however many workers there are.

Match --workers to client cores and --endpoints to the CNodes you want to load,
and prefer a worker count that is a multiple of the endpoint count so the
round-robin comes out even.

Whether either helps depends on which side is saturated first. On a client too
slow to saturate one CNode, adding endpoints changes nothing; on a client fast
enough, a single endpoint becomes the ceiling. Measure before assuming.

Determinism is preserved regardless of worker count: each batch seeds its own
generator from (--seed, start_id), so thread scheduling cannot change the data.

Resume and sharding
-------------------
Re-running continues from max(id) + 1 rather than reinserting, so the script can
be run repeatedly to grow the table. That resume query reads the whole id
column, which is cheap at millions of rows and not at billions.

There is no locking, so two concurrent runs both read the same max(id) and
allocate overlapping ids. To load from several machines at once, give each one a
disjoint range with --start-id and skip the resume query altogether. Every shard
must share --seed, --clusters, and --ts-start, or the shards will not describe
one coherent dataset. Nothing enforces id uniqueness, so re-running a shard
appends duplicates rather than replacing them.
"""

import argparse
import datetime as dt
import sys
import queue
import threading
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

import create_vector_table as cvt
import vector_sql as vsql

DEFAULT_DIMS = 2048
DEFAULT_ROWS = 10_000
DEFAULT_BATCH_SIZE = 1_000
DEFAULT_CLUSTERS = 64
DEFAULT_SIGMA = 0.35
DEFAULT_TS_INTERVAL_US = 100_000
DEFAULT_WORKERS = 1
DEFAULT_PROGRESS = 5.0
DEFAULT_RETRIES = 3
DEFAULT_MODEL = "text-embedding-3-small"
DEFAULT_VERSION = "v1"


def make_centroids(n_clusters: int, dims: int, seed: int) -> np.ndarray:
    """Random unit centroids; the same seed always yields the same layout."""
    rng = np.random.default_rng(seed)
    return cvt.normalize(rng.standard_normal((n_clusters, dims)))


def build_batch(
    *,
    start_id: int,
    count: int,
    dims: int,
    centroids: np.ndarray,
    sigma: float,
    ts_start: dt.datetime,
    ts_interval_us: int,
    model: str,
    version: str,
    doc_bucket: str,
    rng: np.random.Generator,
    schema: pa.Schema,
) -> pa.Table:
    ids = np.arange(start_id, start_id + count, dtype=np.int64)
    clusters = rng.integers(0, len(centroids), size=count)

    # Centroid + gaussian jitter, then back onto the unit sphere. The 1/sqrt(dims)
    # factor makes sigma the jitter's *norm* relative to the unit centroid: a raw
    # per-component sigma would have norm sigma*sqrt(dims), which at 2048 dims is
    # ~45x the centroid and destroys the cluster structure entirely.
    jitter = rng.standard_normal((count, dims)) / np.sqrt(dims)
    vectors = cvt.normalize(centroids[clusters] + sigma * jitter)

    # Arrow wants one flat float32 buffer; avoid building nested Python lists.
    vec_array = pa.FixedSizeListArray.from_arrays(
        pa.array(vectors.reshape(-1), type=pa.float32()), dims
    ).cast(schema.field(cvt.VECTOR_COLUMN).type)

    timestamps = [
        ts_start + dt.timedelta(microseconds=int(i) * ts_interval_us) for i in ids
    ]

    return pa.table(schema=schema, data=[
        pa.array(ids, type=pa.int64()),
        pa.array(timestamps, type=pa.timestamp("us")),
        pa.array([model] * count),
        pa.array([version] * count),
        pa.array([doc_bucket] * count),
        pa.array([f"docs/c{int(c):02d}/{int(i):06d}.txt"
                  for c, i in zip(clusters, ids)]),
        vec_array,
    ])


def resume_start_id(table) -> int:
    """Next free id. Reads the whole id column -- fine at these row counts."""
    present = table.select(columns=["id"]).read_all()
    if present.num_rows == 0:
        return 0
    return int(pc.max(present.column("id")).as_py()) + 1


def table_dims(table) -> int:
    field = table.columns().field(cvt.VECTOR_COLUMN)
    return field.type.list_size


def verify(session, dims: int, top_k: int = 10, probe_scan: int = 256) -> None:
    """Search with a stored row's own vector; neighbours should share its cluster."""
    with session.transaction() as tx:
        table = tx.bucket(cvt.BUCKET_NAME).schema(cvt.SCHEMA_NAME).table(cvt.TABLE_NAME)
        table.reload_stats()
        # Probe with a row this script generated: only those carry the
        # docs/c<NN>/ prefix that makes the cluster check meaningful. A table
        # may also hold rows from elsewhere (smoke-test rows, real embeddings),
        # and probing one of those would report a meaningless ratio.
        #
        # The filtering is client-side because the RPC select path does not
        # implement LIKE pushdown -- it raises NotImplementedError on
        # StringSQLLike. LIKE does work in vector_search, which is translated to
        # SQL, so the two predicate paths do not accept the same expressions.
        sample = table.select(columns=["id", "doc_path", cvt.VECTOR_COLUMN],
                              limit_rows=probe_scan).read_all()
        probe_row = next((i for i, path in enumerate(sample.column("doc_path").to_pylist())
                          if path.startswith("docs/c")), None)
        if probe_row is None:
            print(f"verify: no rows matching docs/c<NN>/ in the first {probe_scan} "
                  "rows; skipping the cluster check")
            return
        probe_path = sample.column("doc_path")[probe_row].as_py()
        probe_cluster = probe_path.split("/")[1]
        query = sample.column(cvt.VECTOR_COLUMN)[probe_row].as_py()
        indexed = table.vector_index is not None
        # A similarity function scores an exact match 1.0; a distance scores 0.
        expected_self = 0.0

        if indexed:
            hits = table.vector_search(vec=query, columns=["id", "doc_path"],
                                       limit=top_k).read_all()
            dist_column = "vast_pysdk_vector_dist"

    if not indexed:
        # No index to search: fall back to a Query Engine scan, if this cluster
        # ranks one of the distance functions correctly.
        chosen = cvt.discover_distance_function(session, dims)
        if chosen is None:
            print("verify: no vector index and no usable distance function; "
                  "skipping the cluster check")
            return
        function, descending = chosen
        with session.transaction() as tx:
            hits = vsql.nearest(
                tx.adbc_conn.cursor,
                ref=vsql.qe_table_ref(cvt.BUCKET_NAME, cvt.SCHEMA_NAME,
                                      cvt.TABLE_NAME),
                column=cvt.VECTOR_COLUMN, vec=query, dims=dims,
                columns=["id", "doc_path"], limit=top_k,
                function=function, descending=descending)
        dist_column = "vector_dist"
        expected_self = 1.0 if descending else 0.0
        print(f"verify: brute-force scan via {function}")

    paths = hits.column("doc_path").to_pylist()
    dists = hits.column(dist_column).to_pylist()
    same = sum(1 for p in paths if p.split("/")[1] == probe_cluster)
    print(f"verify: probe {probe_path} (cluster {probe_cluster})")
    print(f"  top-{top_k} sharing the probe's cluster: {same}/{len(paths)}")
    print(f"  nearest distance {dists[0]:.6f}, farthest in top-{top_k} {dists[-1]:.6f}")
    if abs(dists[0] - expected_self) > 1e-5:
        print(f"  WARNING: the probe did not retrieve itself "
              f"(expected ~{expected_self:.0f}, got {dists[0]:.6f})")


def report_shortfall(errors: list, inserted: int, args) -> None:
    """Report an incomplete load and exit non-zero. Never returns."""
    for worker, batch_start, exc in errors[:5]:
        print(f"worker {worker} gave up on the batch at id {batch_start:,}: "
              f"{type(exc).__name__}: {exc}")

    remaining = args.rows - inserted
    print(f"\n{remaining:,} rows were not loaded.")
    print("Batches complete out of order, so the ids that did land may have "
          "gaps that a resume will not refill.")
    print("To add the missing rows, appended after the current highest id:")
    print(f"  {sys.argv[0]} --rows {remaining} --clusters {args.clusters} "
          f"--dims {args.dims} --seed {args.seed} "
          + (f"--ts-start {args.ts_start} " if args.ts_start else "")
          + "...")
    print("Note --rows is how many rows to add, not a target total; passing the "
          "original figure again would load that many more.")
    print("If the table must be gap-free, drop it and reload instead.")
    raise SystemExit(1 if errors else 130)


def insert_worker(
    *, worker: int, endpoint: str, jobs: queue.Queue, args, schema, centroids,
    ts_start, doc_bucket: str, progress: dict, lock: threading.Lock,
    errors: list, stop: threading.Event,
) -> None:
    """Build and insert batches until the queue is empty or stop is set.

    Building happens in the worker so that generation is parallel too; doing it
    in the main thread would serialize the CPU half of the work and leave the
    insert threads waiting on it.

    Each batch is retried with backoff before the worker gives up. A load large
    enough to be worth parallelizing runs long enough to meet a transient DNS
    or network failure, and losing the whole run to one blip near the end is
    worse than waiting a few seconds.
    """
    session = None
    while not stop.is_set():
        try:
            start_id, count = jobs.get_nowait()
        except queue.Empty:
            return

        # Seeded per batch, not per worker: the data is then a function of
        # (--seed, start_id) alone and cannot vary with thread scheduling.
        rng = np.random.default_rng([args.seed, start_id])
        try:
            batch = build_batch(
                start_id=start_id, count=count, dims=args.dims,
                centroids=centroids, sigma=args.sigma, ts_start=ts_start,
                ts_interval_us=args.ts_interval_us, model=args.model,
                version=args.version, doc_bucket=doc_bucket, rng=rng,
                schema=schema,
            )
        except Exception as exc:          # a build failure will not fix itself
            with lock:
                errors.append((worker, start_id, exc))
            stop.set()
            return

        last_exc = None
        for attempt in range(args.retries + 1):
            if stop.is_set():
                jobs.put((start_id, count))
                return
            try:
                if session is None:
                    session = cvt.connect(use_adbc=False, endpoint=endpoint)
                with session.transaction() as tx:
                    (tx.bucket(args.bucket).schema(args.schema)
                       .table(args.table).insert(batch))
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                # Rebuild the session: after a network failure the old one may
                # hold a dead connection.
                session = None
                if attempt < args.retries:
                    delay = min(30.0, 2.0 ** attempt)
                    with lock:
                        print(f"  worker {worker} batch at id {start_id:,}: "
                              f"{type(exc).__name__}, retry "
                              f"{attempt + 1}/{args.retries} in {delay:.0f}s")
                    if stop.wait(delay):
                        jobs.put((start_id, count))
                        return

        if last_exc is not None:
            # Put the batch back so the summary can count it as not loaded.
            jobs.put((start_id, count))
            with lock:
                errors.append((worker, start_id, last_exc))
            stop.set()
            return

        with lock:
                progress["rows"] += count
                progress["batches"] += 1
                done, total = progress["rows"], progress["total"]
                now = time.monotonic()
                elapsed = now - progress["began"]
                # Report on a wall-clock interval rather than a batch count, so
                # the cadence does not stretch as --rows grows.
                due = progress["interval"] > 0 and (
                    now - progress["last"] >= progress["interval"])
                if due or done == total:
                    progress["last"] = now
                    pct = done / total * 100
                    print(f"  inserted {done:,}/{total:,} rows ({pct:5.1f}%) "
                          f"{done / elapsed:,.0f} rows/s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS,
                        help=f"rows to insert this run (default {DEFAULT_ROWS})")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"rows per insert (default {DEFAULT_BATCH_SIZE})")
    parser.add_argument("--dims", type=int, default=DEFAULT_DIMS,
                        help=f"vector dimensions (default {DEFAULT_DIMS})")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help="concurrent build-and-insert threads; match to "
                             f"client cores (default {DEFAULT_WORKERS})")
    parser.add_argument("--endpoints", default=None,
                        help="comma-separated CNode endpoints to pin workers to "
                             "round-robin (default: $VASTDB_ENDPOINTS, else "
                             "$VASTDB_ENDPOINT)")
    parser.add_argument("--clusters", type=int, default=DEFAULT_CLUSTERS)
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA,
                        help="jitter norm relative to the unit centroid, scaled by "
                             f"1/sqrt(dims); higher = more diffuse (default {DEFAULT_SIGMA})")
    parser.add_argument("--start-id", type=int, default=None,
                        help="explicit first id, instead of resuming from "
                             "max(id)+1. Required to shard one load across "
                             "several client machines, and avoids scanning the "
                             "whole id column on very large tables")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ts-interval-us", type=int, default=DEFAULT_TS_INTERVAL_US)
    parser.add_argument("--ts-start", default=None,
                        help="ISO timestamp for id 0 (default: now - rows*interval)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--doc-bucket", default=None,
                        help="value for the doc_bucket column (default: --bucket)")
    parser.add_argument("--bucket", default=cvt.BUCKET_NAME)
    parser.add_argument("--schema", default=cvt.SCHEMA_NAME)
    parser.add_argument("--table", default=cvt.TABLE_NAME)
    parser.add_argument("--allow-unindexed", action="store_true",
                        help="with --create, accept a table with no vector "
                             "index, as 5.4.x clusters produce; --verify then "
                             "falls back to a brute-force scan")
    parser.add_argument("--create", action="store_true",
                        help="create the table if it does not exist")
    parser.add_argument("--retries", type=int, default=DEFAULT_RETRIES,
                        help="retries per batch on a failed insert, with "
                             f"backoff (default {DEFAULT_RETRIES})")
    parser.add_argument("--progress", type=float, default=DEFAULT_PROGRESS,
                        help="seconds between progress lines; 0 prints only the "
                             f"final summary (default {DEFAULT_PROGRESS})")
    parser.add_argument("--verify", action="store_true",
                        help="after loading, search with a stored vector")
    args = parser.parse_args()

    if args.rows <= 0 or args.batch_size <= 0:
        parser.error("--rows and --batch-size must be positive")
    if args.clusters <= 0:
        parser.error("--clusters must be positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    if args.retries < 0:
        parser.error("--retries must not be negative")
    if args.progress < 0:
        parser.error("--progress must not be negative")
    if args.start_id is not None and args.start_id < 0:
        parser.error("--start-id must not be negative")
    if args.start_id is not None and not args.ts_start:
        # ts is a function of id, so shards that pick their own ts_start from
        # their own wall clock produce an incoherent timeline.
        print("WARNING: --start-id without --ts-start. Each run anchors ts to "
              "its own clock, so sharded loads will not share one timeline. "
              "Pass the same --ts-start to every shard.")

    # A flag wins over the environment; _env only fires when neither is set.
    args.bucket = args.bucket or cvt._env("VASTDB_BUCKET")
    args.schema = args.schema or cvt._env("VASTDB_SCHEMA")
    args.table = args.table or cvt._env("VASTDB_TABLE")
    cvt.BUCKET_NAME, cvt.SCHEMA_NAME, cvt.TABLE_NAME = args.bucket, args.schema, args.table
    doc_bucket = args.doc_bucket or args.bucket
    schema = cvt.build_schema(args.dims)

    endpoints = cvt.endpoint_list(args.endpoints)
    session = cvt.connect(use_adbc=True, endpoint=endpoints[0])
    target = f"{args.bucket}/{args.schema}/{args.table}"
    print(f"endpoints={len(endpoints)} target={target}")

    if args.create:
        cvt.ensure_table(session, schema, args.allow_unindexed)

    # The table's real dimensions win over --dims; a mismatch is fatal because
    # the vector column is create-time schema and cannot be altered.
    # Capture a lookup failure rather than raising inside the transaction: an
    # exception crossing the context manager makes the SDK log a rollback
    # traceback, which buries the message this is trying to show.
    missing = None
    with session.transaction() as tx:
        try:
            table = tx.bucket(args.bucket).schema(args.schema).table(args.table)
        except Exception as exc:
            missing = exc
        else:
            actual_dims = table_dims(table)
            index = table.vector_index
            if args.start_id is None:
                start_id = resume_start_id(table)
            else:
                # Skip the resume query entirely: it reads the whole id column,
                # and a sharded run must not infer its base from other shards.
                start_id = args.start_id

    if missing is not None:
        raise SystemExit(
            f"cannot open {target}: {type(missing).__name__}\n"
            f"This script does not create the table unless asked. Either:\n"
            f"  create it first:  create_vector_table.py --dims {args.dims}\n"
            f"  or add --create:   generate_vector_data.py --create "
            f"--dims {args.dims} --rows {args.rows} ...\n"
            f"If you expected it to exist, check VASTDB_BUCKET, VASTDB_SCHEMA "
            f"and VASTDB_TABLE.")

    if actual_dims != args.dims:
        raise SystemExit(
            f"{target} has {actual_dims}-dim vectors but --dims is {args.dims}. "
            f"Re-run with --dims {actual_dims}, or point --table at a "
            f"{args.dims}-dim table (create_vector_table.py --dims {args.dims}).")
    if index is None:
        print(f"WARNING: {target} has no vector index; rows will load but "
              "vector_search will not work")
    else:
        print(f"index: column={index.column} metric={index.distance_metric} "
              f"sql_distance_function={index.sql_distance_function}")

    if args.ts_start:
        ts_start = dt.datetime.fromisoformat(args.ts_start)
    else:
        ts_start = (dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
                    - dt.timedelta(microseconds=args.rows * args.ts_interval_us))

    centroids = make_centroids(args.clusters, args.dims, args.seed)

    # Every batch is an independent job, so workers can take them in any order.
    jobs: queue.Queue = queue.Queue()
    offset = 0
    while offset < args.rows:
        count = min(args.batch_size, args.rows - offset)
        jobs.put((start_id + offset, count))
        offset += count
    total_batches = jobs.qsize()

    print(f"generating {args.rows} rows from id={start_id} in {total_batches} "
          f"batches of {args.batch_size}: dims={args.dims} "
          f"clusters={args.clusters} sigma={args.sigma}")
    print(f"{args.workers} worker(s) across {len(endpoints)} endpoint(s): "
          + ", ".join(endpoints))
    if args.workers % len(endpoints) and args.workers > len(endpoints):
        print(f"NOTE: {args.workers} workers over {len(endpoints)} endpoints does "
              "not divide evenly, so some CNodes take more load than others")

    began = time.monotonic()
    progress = {"rows": 0, "batches": 0, "total": args.rows,
                "began": began, "last": began, "interval": args.progress}
    lock = threading.Lock()
    errors: list = []

    stop = threading.Event()
    # Daemon threads so an unhandled exit cannot leave the process hanging on a
    # join; cooperative shutdown goes through the stop event.
    workers = [threading.Thread(target=insert_worker, kwargs=dict(
        worker=i, endpoint=endpoints[i % len(endpoints)], jobs=jobs, args=args,
        schema=schema, centroids=centroids, ts_start=ts_start,
        doc_bucket=doc_bucket, progress=progress, lock=lock, errors=errors,
        stop=stop), name=f"loader-{i}", daemon=True) for i in range(args.workers)]

    for worker in workers:
        worker.start()

    interrupted = False
    try:
        # Poll rather than a bare join(): a bare join blocks in C and swallows
        # the first Ctrl-C, which then leaves non-daemon threads running.
        while any(worker.is_alive() for worker in workers):
            for worker in workers:
                worker.join(timeout=0.2)
    except KeyboardInterrupt:
        interrupted = True
        print("\ninterrupted; letting in-flight batches finish...")
        stop.set()
        for worker in workers:
            worker.join(timeout=60)

    inserted = progress["rows"]
    elapsed = time.monotonic() - progress["began"]
    print(f"loaded {inserted:,} of {args.rows:,} rows in {elapsed:.1f}s "
          f"({inserted / elapsed:,.0f} rows/s)")

    if errors or interrupted:
        report_shortfall(errors, inserted, args)

    print(f"done: ids {start_id}-{start_id + inserted - 1}")
    print(f"ts range {ts_start + dt.timedelta(microseconds=start_id * args.ts_interval_us)} "
          f"to {ts_start + dt.timedelta(microseconds=(start_id + inserted - 1) * args.ts_interval_us)}")

    if args.verify:
        verify(session, args.dims)


if __name__ == "__main__":
    main()

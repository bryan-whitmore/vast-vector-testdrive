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

Resume
------
Re-running continues from max(id) + 1 rather than reinserting, so the script can
be run repeatedly to grow the table. This assumes it is the only writer; there
is no locking here. Two concurrent runs would allocate overlapping ids.
"""

import argparse
import datetime as dt
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

import create_vector_table as cvt

DEFAULT_DIMS = 2048
DEFAULT_ROWS = 10_000
DEFAULT_BATCH_SIZE = 1_000
DEFAULT_CLUSTERS = 64
DEFAULT_SIGMA = 0.35
DEFAULT_TS_INTERVAL_US = 100_000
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

        hits = table.vector_search(vec=query, columns=["id", "doc_path"],
                                   limit=top_k).read_all()

    paths = hits.column("doc_path").to_pylist()
    dists = hits.column("vast_pysdk_vector_dist").to_pylist()
    same = sum(1 for p in paths if p.split("/")[1] == probe_cluster)
    print(f"verify: probe {probe_path} (cluster {probe_cluster})")
    print(f"  top-{top_k} sharing the probe's cluster: {same}/{len(paths)}")
    print(f"  nearest distance {dists[0]:.6f}, farthest in top-{top_k} {dists[-1]:.6f}")
    if dists[0] > 1e-5:
        print("  WARNING: the probe did not retrieve itself at distance ~0")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS,
                        help=f"rows to insert this run (default {DEFAULT_ROWS})")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"rows per insert (default {DEFAULT_BATCH_SIZE})")
    parser.add_argument("--dims", type=int, default=DEFAULT_DIMS,
                        help=f"vector dimensions (default {DEFAULT_DIMS})")
    parser.add_argument("--clusters", type=int, default=DEFAULT_CLUSTERS)
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA,
                        help="jitter norm relative to the unit centroid, scaled by "
                             f"1/sqrt(dims); higher = more diffuse (default {DEFAULT_SIGMA})")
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
    parser.add_argument("--create", action="store_true",
                        help="create the table if it does not exist")
    parser.add_argument("--verify", action="store_true",
                        help="after loading, search with a stored vector")
    args = parser.parse_args()

    if args.rows <= 0 or args.batch_size <= 0:
        parser.error("--rows and --batch-size must be positive")
    if args.clusters <= 0:
        parser.error("--clusters must be positive")

    # A flag wins over the environment; _env only fires when neither is set.
    args.bucket = args.bucket or cvt._env("VASTDB_BUCKET")
    args.schema = args.schema or cvt._env("VASTDB_SCHEMA")
    args.table = args.table or cvt._env("VASTDB_TABLE")
    cvt.BUCKET_NAME, cvt.SCHEMA_NAME, cvt.TABLE_NAME = args.bucket, args.schema, args.table
    doc_bucket = args.doc_bucket or args.bucket
    schema = cvt.build_schema(args.dims)

    session = cvt.connect(use_adbc=True)
    target = f"{args.bucket}/{args.schema}/{args.table}"
    print(f"endpoint={cvt.VASTDB_ENDPOINT} target={target}")

    if args.create:
        cvt.ensure_table(session, schema)

    # The table's real dimensions win over --dims; a mismatch is fatal because
    # the vector column is create-time schema and cannot be altered.
    with session.transaction() as tx:
        table = tx.bucket(args.bucket).schema(args.schema).table(args.table)
        actual_dims = table_dims(table)
        index = table.vector_index
        start_id = resume_start_id(table)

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
    # Offsetting by start_id keeps resumed runs from repeating the same draws.
    rng = np.random.default_rng([args.seed, start_id])

    print(f"generating {args.rows} rows from id={start_id} in batches of "
          f"{args.batch_size}: dims={args.dims} clusters={args.clusters} "
          f"sigma={args.sigma}")

    inserted = 0
    began = time.monotonic()
    while inserted < args.rows:
        count = min(args.batch_size, args.rows - inserted)
        batch = build_batch(
            start_id=start_id + inserted, count=count, dims=args.dims,
            centroids=centroids, sigma=args.sigma, ts_start=ts_start,
            ts_interval_us=args.ts_interval_us, model=args.model,
            version=args.version, doc_bucket=doc_bucket, rng=rng, schema=schema,
        )
        with session.transaction() as tx:
            tx.bucket(args.bucket).schema(args.schema).table(args.table).insert(batch)
        inserted += count
        elapsed = time.monotonic() - began
        print(f"  inserted {inserted}/{args.rows} rows "
              f"({inserted / elapsed:,.0f} rows/s)")

    elapsed = time.monotonic() - began
    print(f"done: {inserted} rows in {elapsed:.1f}s "
          f"({inserted / elapsed:,.0f} rows/s), ids {start_id}-{start_id + inserted - 1}")
    print(f"ts range {ts_start + dt.timedelta(microseconds=start_id * args.ts_interval_us)} "
          f"to {ts_start + dt.timedelta(microseconds=(start_id + inserted - 1) * args.ts_interval_us)}")

    if args.verify:
        verify(session, args.dims)


if __name__ == "__main__":
    main()

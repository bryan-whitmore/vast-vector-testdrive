#!/usr/bin/env python3
"""Rolling-population nearest-neighbour load generator for the cosine vector table.

A background thread keeps a population of query vectors sampled from the table
itself, while M parallel query sessions continuously fetch the doc_bucket and
doc_path of the N nearest neighbours of vectors drawn from that population.
Every --roll-every queries, one population slot is replaced with a freshly
sampled vector, so the query set drifts across the vector space over a long run
instead of hammering a fixed set of points.

Defaults: 100 starting vectors, 1 rolled per 100 queries, 10 neighbours,
6 parallel sessions.

    python query_vector_rolling.py                # 30s at defaults
    python query_vector_rolling.py --duration 300 # 5 min soak
    python query_vector_rolling.py --sessions 12 --neighbors 50

Why each session holds one transaction
--------------------------------------
vastdb opens a begin_transaction RPC *and* builds a fresh ADBC connection on
every `with session.transaction()`. That setup is a significant fraction of a
single search's latency -- roughly a fifth on the cluster this was developed
against -- so opening a transaction per query would spend a meaningful share of
the run on connection setup rather than searching. Each worker therefore holds
one transaction open and reuses it. This is also required for safety: AdbcConnection.cursor is a
single shared Cursor per transaction, not a factory, so two threads must never
share one transaction.

The cost is snapshot isolation -- a worker's searches see the table as of when
its transaction opened, so a long run would never observe concurrently inserted
rows. --tx-refresh recycles each worker's transaction every K queries to bound
that staleness. The background sampler is unaffected; it opens a short
transaction per sample and always sees current data.

Reported timings separate database search latency (the vector_search call and
full result read) from the end-to-end loop. No embedding happens here -- query
vectors come from the table, so there is no inference latency to attribute.
"""

import argparse
import queue
import random
import statistics
import threading
import time

import ibis
import pyarrow.compute as pc

import create_vector_table as cvt
import vector_sql as vsql

DEFAULT_POPULATION = 100
DEFAULT_ROLL_EVERY = 100
DEFAULT_NEIGHBORS = 10
DEFAULT_SESSIONS = 6
DEFAULT_DURATION = 30.0
DEFAULT_TX_REFRESH = 500
DEFAULT_RESERVE = 64
RESULT_COLUMNS = ["doc_bucket", "doc_path"]


class VectorPool:
    """Thread-safe rolling population of query vectors sampled from the table."""

    def __init__(self) -> None:
        self._slots: list[tuple[int, list[float]]] = []
        self._next_slot = 0
        self._lock = threading.Lock()
        self.swaps = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._slots)

    def fill(self, items: list[tuple[int, list[float]]]) -> None:
        with self._lock:
            self._slots = list(items)

    def sample(self) -> tuple[int, list[float]]:
        with self._lock:
            return random.choice(self._slots)

    def roll(self, item: tuple[int, list[float]]) -> int:
        """Replace the next slot round-robin, so the whole population turns over."""
        with self._lock:
            if not self._slots:
                self._slots.append(item)
                self.swaps += 1
                return 0
            slot = self._next_slot % len(self._slots)
            self._slots[slot] = item
            self._next_slot = slot + 1
            self.swaps += 1
            return slot


class Stats:
    """Aggregated latencies and counts across all worker sessions."""

    def __init__(self, sessions: int) -> None:
        self.lock = threading.Lock()
        self.search_ms: list[float] = []
        self.loop_ms: list[float] = []
        self.per_session = [0] * sessions
        self.docs = 0
        self.errors = 0
        self.tx_opens = 0

    def record(self, worker: int, search_ms: float, loop_ms: float, docs: int) -> int:
        with self.lock:
            self.search_ms.append(search_ms)
            self.loop_ms.append(loop_ms)
            self.per_session[worker] += 1
            self.docs += docs
            return len(self.search_ms)

    def snapshot(self) -> tuple[int, list[float]]:
        with self.lock:
            return len(self.search_ms), list(self.search_ms)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(pct / 100.0 * (len(ordered) - 1))))
    return ordered[idx]


def fetch_vectors(table, ids: list[int]) -> list[tuple[int, list[float]]]:
    rows = table.select(columns=["id", cvt.VECTOR_COLUMN],
                        predicate=ibis._.id.isin(ids)).read_all()
    return list(zip(rows.column("id").to_pylist(),
                    rows.column(cvt.VECTOR_COLUMN).to_pylist()))


def sampler_thread(
    *, pool: VectorPool, requests: queue.Queue, stop: threading.Event,
    id_lo: int, id_hi: int, population: int, ready: threading.Event,
    oversample: float, state: dict, endpoint: str, reserve_size: int,
) -> None:
    """Fill the population, then service roll requests until stopped.

    Runs in the background on its own session so that sampling never blocks a
    query session. Ids are drawn uniformly from the table's id domain and looked
    up with an isin predicate; gaps in the domain just return fewer rows, so the
    draw is oversampled and trimmed.

    Rolls are served from a prefetched reserve rather than fetched on demand.
    An id predicate scans, so one fetch costs about the same whether it asks for
    one vector or a hundred -- on a large table that is seconds either way.
    Fetching per roll would cap the roll rate at one per scan and leave most
    requests unserved; batching into a reserve makes each roll immediate and
    amortizes the scan across the whole batch.
    """
    session = cvt.connect(use_adbc=False, endpoint=endpoint)

    def sample_n(count: int) -> list[tuple[int, list[float]]]:
        want = max(1, int(count * oversample))
        candidates = random.sample(range(id_lo, id_hi + 1),
                                   min(want, id_hi - id_lo + 1))
        with session.transaction() as tx:
            table = tx.bucket(cvt.BUCKET_NAME).schema(cvt.SCHEMA_NAME).table(cvt.TABLE_NAME)
            rows = fetch_vectors(table, candidates)
        # Rows come back in storage order, not in the order the ids were drawn,
        # so trimming the head of an oversampled fetch would systematically
        # favour low ids. Shuffle before trimming to keep the population a
        # uniform sample of the table.
        random.shuffle(rows)
        return rows[:count]

    try:
        began = time.monotonic()
        # Draw the population and the initial reserve together: the fetch cost
        # is dominated by the scan, so asking for the reserve as well is nearly
        # free and means rolls are served immediately from the first request
        # instead of waiting on a scan.
        initial = sample_n(population + reserve_size)
        while len(initial) < population and not stop.is_set():
            initial += sample_n(population - len(initial))
        pool.fill(initial[:population])
        state["fill_seconds"] = time.monotonic() - began
        ready.set()

        reserve: list[tuple[int, list[float]]] = initial[population:]
        while not stop.is_set():
            # Collect one request, then everything else already queued, so a
            # burst is served from a single fetch.
            try:
                requests.get(timeout=0.25)
                pending = 1
            except queue.Empty:
                pending = 0
            while True:
                try:
                    requests.get_nowait()
                    pending += 1
                except queue.Empty:
                    break

            try:
                # Refill while idle, but only once the reserve is half spent and
                # then all the way back to full. Topping up the deficit every
                # time would spend a whole scan to gain a single vector and keep
                # the sampler permanently busy; this spends one scan per half
                # reserve instead.
                low_water = max(1, reserve_size // 2)
                if not pending and len(reserve) < low_water:
                    reserve.extend(sample_n(reserve_size - len(reserve)))
                    continue

                while pending and not stop.is_set():
                    if not reserve:
                        reserve.extend(sample_n(max(pending, reserve_size)))
                        if not reserve:
                            break  # nothing came back; do not spin on it
                    pool.roll(reserve.pop())
                    pending -= 1
                    state["rolls_done"] = state.get("rolls_done", 0) + 1
            except Exception as exc:  # keep the load running; count and move on
                state.setdefault("sampler_errors", []).append(repr(exc))
    except Exception as exc:
        state["sampler_fatal"] = repr(exc)
        ready.set()


def id_domain(table, cursor, bucket: str, schema: str, name: str):
    """Lowest id, highest id and row count.

    One Query Engine aggregate answers this in a single pass. VAST 5.4.x
    rejects it with "The operator 'UNGROUPED_AGGREGATE' ... is currently not
    supported", so fall back to reading the id column over the tabular RPC
    path. That reads a whole column and costs seconds on a large table, which
    is why it is the fallback rather than the default.

    Args:
        table: The open table, for the RPC fallback.
        cursor: A Query Engine cursor on the same transaction.
        bucket: Database (bucket) name.
        schema: Schema name.
        name: Table name.

    Returns:
        (id_lo, id_hi, total). id_lo is None when the table is empty.
    """
    ref = vsql.qe_table_ref(bucket, schema, name)
    try:
        cursor.execute(f'SELECT min(id) AS lo, max(id) AS hi, count(*) AS n FROM {ref}')
        domain = cursor.fetch_arrow_table().to_pydict()
        return domain["lo"][0], domain["hi"][0], domain["n"][0]
    except Exception as exc:  # noqa: BLE001 - any failure falls back
        print(f"id range by aggregate unavailable ({vsql.summarize_server_error(exc)});"
              " reading the id column instead")

    ids = table.select(columns=["id"]).read_all().column("id")
    if len(ids) == 0:
        return None, None, 0
    return pc.min(ids).as_py(), pc.max(ids).as_py(), len(ids)


def worker_thread(
    *, worker: int, pool: VectorPool, stats: Stats, stop: threading.Event,
    neighbors: int, roll_every: int, requests: queue.Queue,
    tx_refresh: int, counter: dict, counter_lock: threading.Lock,
    index_info: dict, endpoint: str, scan=None, dims: int = 0,
) -> None:
    """One query session: draw a vector, fetch its N nearest neighbours, repeat.

    With `scan` set to (function, descending) the session brute-forces through
    Query Engine SQL instead of calling vector_search, for a cluster whose
    tables carry no index.
    """
    session = cvt.connect(use_adbc=True, endpoint=endpoint)
    served = 0
    ref = vsql.qe_table_ref(cvt.BUCKET_NAME, cvt.SCHEMA_NAME, cvt.TABLE_NAME)

    while not stop.is_set():
        with session.transaction() as tx:
            with stats.lock:
                stats.tx_opens += 1
            table = tx.bucket(cvt.BUCKET_NAME).schema(cvt.SCHEMA_NAME).table(cvt.TABLE_NAME)
            table.reload_stats()
            if scan is None:
                index_info.setdefault("mode", "vector_search")
                index_info.setdefault("metric", table.vector_index.distance_metric)
                index_info.setdefault("sql_fn",
                                      table.vector_index.sql_distance_function)
            else:
                index_info.setdefault("mode", "query_engine_scan")
                index_info.setdefault("metric", "none (no index)")
                index_info.setdefault("sql_fn", scan[0])

            # Reuse this transaction until tx_refresh queries have run through it.
            while not stop.is_set() and (tx_refresh <= 0 or served < tx_refresh):
                loop_began = time.perf_counter()
                _, vector = pool.sample()
                try:
                    search_began = time.perf_counter()
                    if scan is None:
                        hits = table.vector_search(vec=vector,
                                                   columns=RESULT_COLUMNS,
                                                   limit=neighbors).read_all()
                    else:
                        hits = vsql.nearest(
                            tx.adbc_conn.cursor, ref=ref,
                            column=cvt.VECTOR_COLUMN, vec=vector, dims=dims,
                            columns=RESULT_COLUMNS, limit=neighbors,
                            function=scan[0], descending=scan[1])
                    search_ms = (time.perf_counter() - search_began) * 1000
                except Exception:
                    with stats.lock:
                        stats.errors += 1
                    continue

                loop_ms = (time.perf_counter() - loop_began) * 1000
                stats.record(worker, search_ms, loop_ms, hits.num_rows)
                served += 1
                index_info["last"] = hits

                with counter_lock:
                    counter["queries"] += 1
                    if counter["queries"] % roll_every == 0:
                        requests.put(True)
        served = 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--population", type=int, default=DEFAULT_POPULATION,
                        help=f"starting query vectors (default {DEFAULT_POPULATION})")
    parser.add_argument("--roll-every", type=int, default=DEFAULT_ROLL_EVERY,
                        help="replace one population vector every this many "
                             f"queries (default {DEFAULT_ROLL_EVERY})")
    parser.add_argument("--neighbors", type=int, default=DEFAULT_NEIGHBORS,
                        help=f"neighbours per query (default {DEFAULT_NEIGHBORS})")
    parser.add_argument("--sessions", type=int, default=DEFAULT_SESSIONS,
                        help=f"parallel query sessions (default {DEFAULT_SESSIONS})")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION,
                        help=f"seconds to run (default {DEFAULT_DURATION})")
    parser.add_argument("--queries", type=int, default=0,
                        help="stop after this many queries (0 = until duration)")
    parser.add_argument("--tx-refresh", type=int, default=DEFAULT_TX_REFRESH,
                        help="recycle each session's transaction every this many "
                             f"queries, bounding snapshot staleness "
                             f"(0 = never, default {DEFAULT_TX_REFRESH})")
    parser.add_argument("--endpoints", default=None,
                        help="comma-separated CNode endpoints; sessions are "
                             "pinned to them round-robin (default: "
                             "$VASTDB_ENDPOINTS, else $VASTDB_ENDPOINT)")
    parser.add_argument("--reserve", type=int, default=DEFAULT_RESERVE,
                        help="query vectors prefetched for rolling, so a roll "
                             "does not wait on a scan "
                             f"(default {DEFAULT_RESERVE})")
    parser.add_argument("--oversample", type=float, default=1.5,
                        help="id draw multiplier to cover gaps (default 1.5)")
    parser.add_argument("--progress", type=float, default=5.0,
                        help="seconds between progress lines (default 5.0)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--bucket", default=cvt.BUCKET_NAME)
    parser.add_argument("--schema", default=cvt.SCHEMA_NAME)
    parser.add_argument("--table", default=cvt.TABLE_NAME)
    args = parser.parse_args()

    for name in ("population", "roll_every", "neighbors", "sessions"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.seed is not None:
        random.seed(args.seed)

    # A flag wins over the environment; _env only fires when neither is set.
    args.bucket = args.bucket or cvt._env("VASTDB_BUCKET")
    args.schema = args.schema or cvt._env("VASTDB_SCHEMA")
    args.table = args.table or cvt._env("VASTDB_TABLE")
    cvt.BUCKET_NAME, cvt.SCHEMA_NAME, cvt.TABLE_NAME = args.bucket, args.schema, args.table
    endpoints = cvt.endpoint_list(args.endpoints)
    target = f"{args.bucket}/{args.schema}/{args.table}"
    print(f"endpoints={len(endpoints)} target={target}")

    # Preflight: prove the index exists and learn the id domain before loading up.
    probe = cvt.connect(use_adbc=True, endpoint=endpoints[0])
    with probe.transaction() as tx:
        try:
            table = tx.bucket(args.bucket).schema(args.schema).table(args.table)
        except Exception as exc:
            raise SystemExit(
                f"cannot open {target}: {type(exc).__name__}. Check VASTDB_BUCKET, "
                "VASTDB_SCHEMA and VASTDB_TABLE, and that the table was created "
                "with create_vector_table.py.") from exc
        index = table.vector_index
        dims = table.columns().field(cvt.VECTOR_COLUMN).type.list_size
        cursor = tx.adbc_conn.cursor
        id_lo, id_hi, total = id_domain(table, cursor, args.bucket, args.schema,
                                        args.table)
    if id_lo is None:
        raise SystemExit(f"{target} is empty; load it with generate_vector_data.py")
    scan = None
    if index is None:
        # 5.4.x has no vector index. Search by scanning, if the cluster ranks
        # one of the distance functions correctly.
        print(f"{target} has no vector index; falling back to a scan")
        scan = cvt.discover_distance_function(probe, dims)
        if scan is None:
            raise SystemExit(
                f"{target} has no vector index and no usable Query Engine "
                "distance function, so there is no way to search it.")
        print("NOTE: every query reads every row. Latency grows with the row "
              "count, so these numbers do not compare with an indexed run.")
    else:
        print(f"index: column={index.column} metric={index.distance_metric} "
              f"sql_distance_function={index.sql_distance_function}")
    print(f"table: {total:,} rows, {dims} dims, ids {id_lo}-{id_hi}")

    pool = VectorPool()
    stats = Stats(args.sessions)
    requests: queue.Queue = queue.Queue()
    stop = threading.Event()
    ready = threading.Event()
    counter = {"queries": 0}
    counter_lock = threading.Lock()
    index_info: dict = {}
    state: dict = {}

    sampler = threading.Thread(target=sampler_thread, kwargs=dict(
        pool=pool, requests=requests, stop=stop, id_lo=id_lo, id_hi=id_hi,
        population=args.population, ready=ready, oversample=args.oversample,
        state=state, endpoint=endpoints[0], reserve_size=max(1, args.reserve)),
        name="sampler", daemon=True)
    sampler.start()

    print(f"sampling {args.population} starting vectors in the background...")
    ready.wait()
    if "sampler_fatal" in state:
        raise SystemExit(f"sampler failed: {state['sampler_fatal']}")
    print(f"population ready: {len(pool)} vectors in {state['fill_seconds']:.1f}s")

    workers = [threading.Thread(target=worker_thread, kwargs=dict(
        worker=i, pool=pool, stats=stats, stop=stop, neighbors=args.neighbors,
        roll_every=args.roll_every, requests=requests, tx_refresh=args.tx_refresh,
        counter=counter, counter_lock=counter_lock, index_info=index_info,
        scan=scan, dims=dims,
        endpoint=endpoints[i % len(endpoints)]),
        name=f"session-{i}", daemon=True) for i in range(args.sessions)]

    print(f"sessions pinned across {len(endpoints)} endpoint(s): "
          + ", ".join(endpoints))
    print(f"{args.sessions} query sessions x {args.neighbors} neighbours, "
          f"rolling 1 vector per {args.roll_every} queries, "
          f"stop at {args.duration}s" + (f" or {args.queries} queries"
                                         if args.queries else ""))
    began = time.monotonic()
    for worker in workers:
        worker.start()

    last_report, last_count = began, 0
    try:
        while True:
            elapsed = time.monotonic() - began
            done, samples = stats.snapshot()
            if elapsed >= args.duration or (args.queries and done >= args.queries):
                break
            now = time.monotonic()
            if now - last_report >= args.progress:
                window = samples[last_count:]
                print(f"  {elapsed:6.1f}s  {done:6,} queries  "
                      f"{done / elapsed:6.1f} q/s  "
                      f"p50 {percentile(window, 50):6.1f} ms  "
                      f"rolls {pool.swaps}")
                last_report, last_count = now, done
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\ninterrupted; draining sessions...")
    finally:
        stop.set()
        for worker in workers:
            worker.join(timeout=30)
        sampler.join(timeout=5)

    elapsed = time.monotonic() - began
    done, samples = stats.snapshot()
    print(f"\n--- {done:,} queries in {elapsed:.1f}s ---")
    if not samples:
        raise SystemExit("no queries completed")
    print(f"throughput      {done / elapsed:,.1f} queries/s   "
          f"{stats.docs / elapsed:,.0f} docs/s ({stats.docs:,} docs total)")
    print(f"search latency  p50 {percentile(samples, 50):.1f}  "
          f"p95 {percentile(samples, 95):.1f}  p99 {percentile(samples, 99):.1f}  "
          f"min {min(samples):.1f}  max {max(samples):.1f} ms")
    print(f"loop latency    mean {statistics.fmean(stats.loop_ms):.1f} ms "
          f"(search + pool draw)")
    print(f"mode            {index_info.get('mode')} "
          f"metric={index_info.get('metric')} "
          f"sql_distance_function={index_info.get('sql_fn')}")
    requested = done // args.roll_every
    print(f"population      {len(pool)} vectors, {pool.swaps} rolled of "
          f"{requested} requested (1 per {args.roll_every} queries)")
    if pool.swaps < requested:
        print(f"                {requested - pool.swaps} roll(s) not applied "
              f"before the run ended. A few is normal backlog at shutdown; "
              f"many means sampling cannot keep up, so raise --reserve or "
              f"--roll-every.")
    print(f"transactions    {stats.tx_opens} opened across {args.sessions} sessions")
    print(f"per session     {stats.per_session}")
    print(f"endpoints       {len(endpoints)} used, "
          f"{args.sessions // len(endpoints)}+ sessions each")
    if stats.errors:
        print(f"errors          {stats.errors}")
    for err in state.get("sampler_errors", [])[:3]:
        print(f"sampler error   {err}")

    last = index_info.get("last")
    if last is not None and last.num_rows:
        print(f"\nlast result ({last.num_rows} neighbours):")
        print(last.to_pandas().to_string(index=False))


if __name__ == "__main__":
    main()

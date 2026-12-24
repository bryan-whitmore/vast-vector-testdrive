# vast-vector-testdrive

Three small, composable Python scripts for standing up a cosine-distance vector
index on a VAST Database, filling it with synthetic embeddings, and driving a
sustained nearest-neighbour query load against it.

## Executive summary

VAST Database 5.5 supports vector indexes as **create-time schema**: the indexed
column, its dimensions, and the distance metric are fixed when the table is
created and cannot be altered afterwards. That makes the first table you create
a decision worth getting right, and it makes an easy way to create, load, and
exercise throwaway tables genuinely useful.

These scripts cover that loop:

1. **Create** a table whose vector column is indexed by cosine distance, with
   metadata columns for provenance (model, version, source bucket and path).
2. **Generate** synthetic embeddings with real neighbourhood structure, loaded
   in batches and resumable across runs.
3. **Query** it continuously through several parallel sessions, with a rolling
   population of query vectors sampled from the table itself, reporting
   throughput and latency distributions.

Design points worth knowing before you run anything:

- **Native cosine works, but verify it.** VAST 5.5 accepts a `cosine` index
  metric and maps it to the `array_cosine_distance` SQL function. Some SDK
  versions ship a stale list claiming only `l2sq` and `ip` are supported, so
  these scripts ask the cluster and report what it actually recorded rather than
  trusting either the SDK or this README. If a cluster refuses `cosine`, the
  create script falls back to `ip` over unit-normalized vectors — mathematically
  the same ranking — and says so loudly instead of silently pretending.
- **Synthetic vectors need structure.** Uniform random vectors in high
  dimensions are all nearly orthogonal, so every distance collapses to roughly
  the same value and search results look broken even when the index is perfect.
  The generator draws each row near one of several random centroids instead, and
  encodes the centroid in `doc_path` so neighbour quality is checkable without
  an extra column.
- **Query sessions reuse transactions.** Opening a transaction costs an RPC plus
  a fresh ADBC connection, a significant fraction of a single search's latency,
  so each query session holds one open. This also matters for correctness: a
  transaction exposes one shared cursor, so sessions must never be shared
  between threads.
- **Nothing site-specific is committed.** Endpoint, credentials, database, and
  schema all come from the environment.

Every performance characteristic described here is relative. Absolute numbers
depend entirely on your cluster, its load, and the shape of your data, so the
scripts measure and print their own.

## The scripts

| Script | What it does |
|---|---|
| `create_vector_table.py` | Creates the cosine-indexed table idempotently, verifies an existing table against the expected contract, and optionally smoke-tests it with a real insert and search. |
| `generate_vector_data.py` | Generates clustered, unit-normalized synthetic embeddings with provenance metadata and inserts them in batches. Needs an existing table unless given `--create`. Resumes from the highest id already present. |
| `query_vector_rolling.py` | Runs N-nearest-neighbour queries through M parallel sessions while a background thread rolls the population of query vectors, then reports throughput and latency percentiles. |
| `vector_sql.py` | Query Engine fallbacks for clusters with no vector index: distance-function discovery, brute-force scan SQL, and one-line summaries of the server's backtrace-wrapped errors. |

Table schema created by the first script:

| Column | Type | Purpose |
|---|---|---|
| `id` | `int64` | stable row identifier |
| `ts` | `timestamp[us]` | event time, microsecond precision |
| `model` | `string` | embedding model identifier |
| `version` | `string` | model or pipeline revision |
| `doc_bucket` | `string` | source bucket of the document |
| `doc_path` | `string` | source key/path within that bucket |
| `vec` | `fixed_size_list<float32>[N]` | the embedding, cosine-indexed |

## Requirements

Python 3.10+ and the VAST Database SDK with ADBC support:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install 'vastdb[adbc]' numpy pandas
```

The identity whose keys you use needs **database permissions**, not just S3
access to the bucket. A `403 Forbidden` on `begin_transaction` — the very first
RPC — means the identity policy is missing those rights; no script flag can work
around it.

## Configuration

All site-specific values come from the environment:

| Variable | Required | Meaning |
|---|---|---|
| `VASTDB_ENDPOINT` | yes | HTTP(S) URL of the VAST Query Engine endpoint |
| `VASTDB_ENDPOINTS` | no | comma-separated CNode VIPs, used as the default for `--endpoints` |
| `VASTDB_ACCESS_KEY` | yes | access key for an identity with database permissions |
| `VASTDB_SECRET_KEY` | yes | matching secret key |
| `VASTDB_BUCKET` | yes | database (view/bucket) containing the schema |
| `VASTDB_SCHEMA` | yes | schema to hold the table |
| `VASTDB_TABLE` | no | table name (default `embeddings_cosine`) |

A missing required variable exits immediately naming it. Command-line flags
override the environment where both apply.

Copy `.env.example` to `.env`, fill it in, and source it:

```bash
cp .env.example .env
$EDITOR .env
source .env
```

## Example run

### 1. Create the table

```bash
python create_vector_table.py --dims 2048 --smoke-test
```

```
endpoint=http://vast-endpoint.example.com target=your-database/vectors/embeddings_cosine dims=2048
created your-database/vectors/embeddings_cosine
  vector index: column=vec metric=cosine sql_distance_function=array_cosine_distance
index metric is 'cosine' (native cosine); normalization optional.
inserted 8 normalized rows
vector_search mode=vector_search metric=cosine sql_distance_function=array_cosine_distance
```

Re-running is safe: an existing table is verified against the expected schema
and index rather than recreated. A mismatch — different dimensions, a missing
index, a different metric — stops with a message telling you to migrate to a new
table, because none of those can be altered in place.

`--smoke-test` inserts a handful of rows and runs one indexed search, which is
the cheapest way to confirm the whole path works before loading anything real.
On a cluster with no vector index it runs a brute-force scan instead, with
`--allow-unindexed`.
Those rows are easy to identify (`model = 'smoke-model'`) and delete afterwards.

### 2. Generate data

```bash
python generate_vector_data.py --rows 10000 --batch-size 1000 --verify
```

```
index: column=vec metric=cosine sql_distance_function=array_cosine_distance
generating 10000 rows from id=0 in 10 batches of 1000: dims=2048 clusters=64 sigma=0.35
1 worker(s) across 1 endpoint(s): http://vast-endpoint.example.com
  inserted 10,000/10,000 rows (100.0%) ... rows/s
done: 10000 rows in ...s, ids 0-9999
verify: probe docs/c54/000000.txt (cluster c54)
  top-10 sharing the probe's cluster: 10/10
  nearest distance 0.000000, farthest in top-10 0.104712
```

`--verify` is the useful part: it searches with a vector already stored in the
table, so the nearest hit must come back at distance ~0, and the rest should
mostly share the probe's cluster prefix. If they do not, either the data has no
structure (check `--sigma`) or something is wrong with the index.

Run it again to add more rows — it resumes from the highest id present rather
than duplicating.

This step needs the table to exist already. It does not create one unless you
pass `--create`, so that a mistyped `--table` fails loudly instead of quietly
building a second table alongside the one you meant.

### 3. Query under load

```bash
python query_vector_rolling.py --duration 60
```

```
index: column=vec metric=cosine sql_distance_function=array_cosine_distance
table: 1,000,000 rows, 2048 dims, ids 0-999999
sampling 100 starting vectors in the background...
population ready: 100 vectors in ...s
6 query sessions x 10 neighbours, rolling 1 vector per 100 queries, stop at 60.0s

--- N queries in 60.0s ---
throughput      ... queries/s   ... docs/s
search latency  p50 ...  p95 ...  p99 ...  min ...  max ... ms
mode            vector_search metric=cosine sql_distance_function=array_cosine_distance
population      100 vectors, N rolled (100 queries each)
per session     [...]

last result (10 neighbours):
doc_bucket            doc_path  vast_pysdk_vector_dist
  your-database docs/c08/441338.txt                0.000000
  your-database docs/c08/308804.txt                0.099410
```

Throughput scales close to linearly with `--sessions` up to a point, after which
added concurrency shows up as latency rather than queries per second. Find that
knee on your own cluster rather than assuming a number: on 5.5.3, 1M rows x 2048
dims, no knee was visible at all up to twelve sessions, which returned 78.1
queries per second against 6.6 at one session with p50 flat at 152 ms. Sustained
runs also develop a longer tail than short ones, so read p99 from a run long
enough to mean something.

`Ctrl-C` stops cleanly and still prints the full report. The generator behaves
the same way: one interrupt lets in-flight batches finish, then reports what
landed and how to add the rest.

## Clusters without a vector index

VAST 5.4.x has no vector index, and it does not refuse one. `create_table` with
a `VectorIndexSpec` returns success for every metric, an invalid one included,
and the table arrives with no index. Nothing fails, so only reading
`table.vector_index` back detects it. The scripts do exactly that, and
`create_vector_table.py` stops rather than hand you a table you believe is
indexed.

Pass `--allow-unindexed` to accept such a table and search it by brute-force
scan instead. Both the create script and the generator take it:

```bash
python create_vector_table.py --dims 1152 --allow-unindexed --smoke-test
python generate_vector_data.py --create --allow-unindexed --dims 1152 --rows 10000 --verify
```

The distance functions work on those clusters even though the index does not.
`generate_vector_data.py --verify` and `query_vector_rolling.py` both detect a
missing index and switch to a Query Engine scan on their own, reporting
`mode query_engine_scan` in place of `mode vector_search`.

Which function to call is discovered, not assumed. The scripts probe the
cluster with a vector already stored in the table and keep the first candidate
that ranks that row first, which tests the sort direction as well as the
function's presence: a similarity sorts `DESC` and a distance sorts `ASC`, and
getting that backwards returns the farthest rows while still looking like a
working search. A function whose ranking cannot be confirmed is not used.

Read the throughput from a scan run for what it is. Every query reads every
row, so latency tracks the row count. Measured at 1152 dims, top-10, on one
5.4.6 cluster:

| Rows scanned | p50 search |
|---|---|
| 10,000 | 128 ms |
| 50,000 | 288 ms |
| 100,000 | 504 ms |
| 250,000 | 1,135 ms |
| 500,000 | 2,289 ms |
| 1,000,000 | 3,286 ms |

Cost is linear to about 500,000 rows, at roughly 4.4 ms per thousand over a
fixed 72 ms, then flattens: the last 500,000 rows add only 2.0 ms per thousand.
Do not extrapolate the linear part past the knee. A straight-line estimate from
10,000 rows overstates the million-row figure by about half.

Concurrency is close to free on this path. Six sessions against a million rows
held p50 at 3.6 s while throughput rose from 0.3 to 1.6 queries per second, and
twelve sessions reached 3.2 with p50 unchanged. A single scan does not saturate
the cluster.

Scan numbers do not compare with indexed numbers. The same cluster count and
density on an indexed 5.5.3 table answers in about 150 ms.

## Scaling across client cores and CNodes

Two flags control how much of the client and the cluster a run actually uses.
They address different bottlenecks, and on a well-matched system you want both.

### `--workers` (generator only)

A serial load alternates between building a batch — NumPy, CPU-bound, network
idle — and inserting it — network-bound, CPU idle. That wastes roughly half of
each. `--workers N` runs concurrent build-and-insert threads so the two phases
overlap. NumPy releases the GIL during the large array operations, so threads
get real parallelism on vector generation rather than just on I/O.

Set it to roughly your core count (less on a VM). Past the point where inserts
outrun generation, more workers stop helping and then start hurting as CPU and
memory bandwidth saturate. See
[What to expect](#what-to-expect-in-relative-terms) for where that knee falls.

### `--endpoints` (both generator and query script)

`insert()` has **no server-side fan-out**: it posts to whatever endpoint its
session was opened with. A cluster's CNode VIPs usually sit behind one DNS name
that resolves to only one of them, so without `--endpoints` every worker and
every query session lands on a single CNode no matter how many you run.

`--endpoints` takes a comma-separated list and pins workers or sessions to them
round-robin:

```bash
export VASTDB_ENDPOINTS=http://10.0.0.1,http://10.0.0.2,http://10.0.0.3

# generator: 12 client threads spread over 3 CNodes, 4 per node
python generate_vector_data.py --create --rows 1000000 --workers 12 \
  --endpoints "$VASTDB_ENDPOINTS"

# query: 6 sessions spread over 3 CNodes, 2 per node
python query_vector_rolling.py --sessions 6 --endpoints "$VASTDB_ENDPOINTS"
```

Prefer a worker or session count that is a multiple of the endpoint count, so
the round-robin comes out even; the generator warns when it does not.

Both scripts print the endpoints they resolved on startup — check that line
rather than assuming. Passing `--endpoints "$VASTDB_ENDPOINTS"` from a shell
where that variable is unset is an error rather than a silent fall back to
`VASTDB_ENDPOINT`, since the alternative is every session landing on one node
while you believe they are spread across the cluster.

The read path is different, and worth understanding before you tune it.
`vector_search` takes no endpoint configuration at all — the Query Engine
returns its own result-fetch address set and the ADBC driver connects to those
VIPs itself. A single query session already spreads its result fetching across
multiple CNodes without being told to. So on the query script, `--endpoints`
controls where sessions *start* — control traffic, planning, transaction
setup — not where bulk results stream from.

A consequence worth knowing operationally: because those result-fetch
addresses come from the server rather than from DNS, the client must be able to
route to **all** of them. If one VIP is unreachable, queries can hang or fail on
result fetch while DNS, authentication, and transaction setup all look perfectly
healthy.

### Choosing `--clusters` for your row count

`--clusters` is **independent of `--rows`**. It does not scale automatically,
and the centroid layout depends only on `--seed`, so the same seed gives the
same vector space whether you generate a thousand rows or ten million. Adding
rows therefore increases *density*, never diversity.

That matters, because rows-per-cluster determines whether nearest-neighbour
results carry any ranking signal. In high dimensions, points scattered at radius
`sigma` around a centroid are all at nearly the same distance from any other
point in that shell, so a large cluster becomes a mass of near-ties. Measured on
a 10M-row table at the default 64 clusters — about 156,000 rows per cluster:

| k | cosine distance at rank k |
|---|---|
| 10 | 0.0989 |
| 100 | 0.1007 |
| 1,000 | 0.1028 |
| 5,000 | 0.1046 |

A 500x increase in rank moves the distance by less than 0.006. The "10 nearest
neighbours" are an arbitrary pick from thousands of distance-equivalent rows.
Raising the cluster count on the same row count restores real separation — at
roughly 2 rows per cluster the top-10 spanned 0 to 0.92 instead of a 0.006 band.

For load generation this does not matter: throughput and latency do not care
whether the top-k is well ordered. For **recall or ANN-versus-exact comparison
it matters a great deal** — recall@10 against near-ties measures tie-breaking,
not retrieval quality, and an index can return ten distance-equivalent rows and
still score as "wrong".

#### Suggested centroid counts

Targeting roughly 1,000 rows per cluster. That keeps each cluster large enough
to supply a full top-k neighbourhood many times over — so `--verify` stays
meaningful — while bounding the candidate mass any single query has to
discriminate within. Array sizes and build times are measured at 2048
dimensions; the array is built once and shared across worker threads.

| Rows | `--clusters` | Rows/cluster | Centroid array | One-time build |
|---|---|---|---|---|
| 1M | `1000` | 1,000 | 8 MB | instant |
| 10M | `10000` | 1,000 | 82 MB | under a second |
| 100M | `100000` | 1,000 | 820 MB | a few seconds |
| 1B | `1000000` | 1,000 | 8.2 GB | around a minute |

```bash
python generate_vector_data.py --create --rows 10000000 --clusters 10000 --workers 6
```

Adjust from there rather than treating it as fixed:

- **Halve the clusters** if you want bigger, denser neighbourhoods, or if the
  array size is awkward. Nothing breaks at 10,000 rows per cluster; the top-k
  just comes from a larger tied pool.
- **Raise them toward `--neighbors`** if you specifically want *graded*
  distances in the top-k. Once rows-per-cluster approaches k, the top-k starts
  straddling the cluster boundary and the distance distribution widens
  dramatically — at roughly 2 rows per cluster the top-10 spanned 0 to 0.92
  instead of a 0.006 band. That is cross-cluster separation rather than
  within-cluster ranking, but it is what produces a wide spread.
- **At 1B rows, check the client first.** An 8.2 GB shared array is fine on a
  large host and impossible on a small one. If it does not fit, either raise
  rows-per-cluster or derive centroids per batch instead of materializing them —
  deriving on demand from `(seed, cluster_id)` costs roughly double the build
  time, which this generator can absorb because generation already runs well
  ahead of the insert path.

Note what the cluster count does **not** fix. Within a single cluster the
spread between the nearest and the tenth-nearest neighbour measures about 2%
regardless of whether the cluster holds 30 rows or 100,000 — that tie-ness is
intrinsic to a Gaussian shell in high dimensions, not a function of density. The
cluster count controls how much of the table falls into any one shell, and
whether the top-k is drawn from inside a shell or across shells. It does not
make within-shell ranking well separated, so recall measured on this data will
always be somewhat tie-dominated.

Two things worth knowing:

- **Lowering `--sigma` does not fix this.** Tighter shells make within-cluster
  distances *more* tied, not less. Cluster count is the lever.
- **Large cluster counts are cheap and need only one run.** Workers are threads
  in one process, so the centroid array is shared rather than duplicated per
  worker: 32,000 centroids at 2048 dimensions is ~262 MB once, built in about a
  second, with no measurable effect on throughput.

Re-running with a **different `--seed`** on the same table also works — it
resumes at `max(id)+1` and generates against a fresh centroid layout — but it is
usually the wrong tool. Cluster labels in `doc_path` are per-run indices, so
`c28` from one seed and `c28` from another are entirely different regions of
space. That makes the labels ambiguous and `--verify`'s cluster check
meaningless on the mixed table. Prefer raising `--clusters` in a single run.

### Sharding a load across several client machines

One client saturates well before the VAST cluster does, so large loads are worth
splitting. The generator has no locking — concurrent runs would each resume from
the same `max(id)+1` and allocate overlapping ids — so each machine is given a
disjoint id range with `--start-id` instead. That also skips the resume query,
which reads the whole id column and is not viable at a billion rows.

#### Partitioning

Create the table once before starting — with `create_vector_table.py`, or by
letting the first shard run alone with `--create` — rather than passing
`--create` on every machine.

For `N` machines loading `R` rows total, machine `i` (counting from zero) runs:

```bash
python generate_vector_data.py \
  --start-id $(( i * R / N )) \
  --rows     $(( R / N )) \
  --seed 7 --ts-start 2026-01-01T00:00:00 \
  --clusters 1000000 --dims 2048 \
  --workers 6 --endpoints "$VASTDB_ENDPOINTS"
```

The following must be **identical on every shard**, or the shards will not
describe one dataset:

| Flag | Why |
|---|---|
| `--seed` | Centroid layout comes from the seed alone. Different seeds mean each shard's `c<N>` labels refer to unrelated regions of space. |
| `--clusters` | Same reason — the layout is a function of `(seed, clusters)`. |
| `--ts-start` | `ts` is derived from the id, so a shared anchor is what makes the timestamps one continuous timeline. Without it each shard anchors to its own wall clock and the timeline is incoherent; the generator warns when `--start-id` is passed without it. |
| `--ts-interval-us`, `--dims`, `--model`, `--version` | Consistency of the resulting dataset. |

Because `ts` is a pure function of the id, disjoint id ranges produce disjoint,
correctly ordered time ranges automatically. Two shards of 5,000 rows at the
default interval line up exactly:

```
shard 0  ids 0-4999      ts 2026-01-01 00:00:00   to 2026-01-01 00:08:19.900000
shard 1  ids 5000-9999   ts 2026-01-01 00:08:20   to 2026-01-01 00:16:39.900000
```

#### The data's time span

`--ts-interval-us` decides how much simulated time the dataset covers, and the
default is far too fine-grained for very large loads. At 100,000 microseconds
per row, a billion rows spans about **3.2 years**. Pick the interval from the
span you want:

| Desired span over 1B rows | `--ts-interval-us` |
|---|---|
| 1 day | `86` |
| 30 days | `2592` |
| 1 year | `31536` |
| 3.2 years (default) | `100000` |

If you are filtering by `ts` in query tests, this determines how selective a
given time window is, so it is worth choosing deliberately rather than
inheriting.

#### Wall-clock and capacity planning

Work from a measured single-client rate rather than an assumed one. Run one
shard of a few million rows first, take its reported rows/s, then:

```
seconds ≈ total_rows / (per_client_rate × clients)
```

On the development cluster a single client sustained roughly 20k rows/s at 2048
dimensions with six workers, which puts a billion rows near 14 hours on one
machine and under two hours across eight — **provided the VAST cluster absorbs
the aggregate**. It will not scale indefinitely: a single client already sat at
the write path's limit, not its own, so adding machines runs into an unmeasured
cluster ceiling. Ramp up, watch the per-shard rates, and
stop adding clients when the per-client rate starts dropping.

Two other numbers to size before starting:

- **Storage.** A billion 2048-dimension `float32` vectors is about **8.2 TB** of
  vector payload alone, before ids, timestamps, strings, and index overhead.
- **Client memory.** Each machine builds its own centroid array, since they are
  separate processes on separate hosts. At the suggested 1,000,000 clusters that
  is 8.2 GB *per machine*, not 8.2 GB shared.

#### Verifying and recovering

Check each shard's range independently rather than trusting a total:

```sql
SELECT count(*), min(id), max(id)
FROM "<bucket>/<schema>"."<table>"
WHERE id >= <shard_start> AND id < <shard_start> + <shard_rows>
```

Run that through the Query Engine — aggregates there are cheap, whereas counting
by reading the id column over RPC is not. Note that `count(distinct ...)` is not
currently supported.

`--rows` is **how many rows to add, not a target total**. Re-running a partial
load with the original figure loads that many rows again rather than topping up
to it. On failure or interrupt the generator prints the remaining count and a
ready-made command, so prefer that over reconstructing the numbers by hand.

Batches also complete out of order, so a partial multi-worker load leaves **gaps
in the id space that a resume will not refill** — it appends after the current
highest id. The rows are still valid and the scripts tolerate gaps, but if the
table must be contiguous, drop it and reload.

Nothing enforces id uniqueness, so **re-running a failed shard appends
duplicates instead of replacing them**. To recover, count what actually landed
in that shard's range and run only the remainder:

```bash
# shard 3 of 8 was meant to load ids 375000000-499999999 but stopped at 410000000
python generate_vector_data.py --start-id 410000000 --rows 89999999 ...
```

Keep the same `--seed` and `--ts-start` on the retry and the recovered rows stay
consistent with everything else, because each batch's data is a function of
`(seed, start_id)` alone.

### What to expect, in relative terms

Measured on one development cluster: a 16-core client, three CNode VIPs, 100k
rows at 2048 dimensions per data point. Treat the *shape* as transferable and
the magnitudes as not.

Generator, relative to a serial baseline:

| Configuration | Relative throughput |
|---|---|
| 1 worker, 1 endpoint | 1.0x |
| 6 workers, 1 endpoint | 3.6x |
| 12 workers, 1 endpoint | 3.1x |
| 6 workers, 3 endpoints | 3.3x |
| 12 workers, 3 endpoints | 2.9x |

Three things to take from that:

- **Concurrency is the big win.** Going from serial to a handful of workers is
  worth more than 3x, because it stops the CPU and the network taking turns.
- **There is a knee, and past it you go backwards.** Twelve workers were
  *slower* than six on this client. The limit is CPU and memory bandwidth, not
  the GIL: ~94% of batch-build time is NumPy array math, which releases the
  GIL, and batch building measured on its own scales to about 4.4x on six
  threads before declining at the same knee.
- **Endpoints did nothing measurable here**, and were marginally negative within
  noise. That is the expected result for a client that cannot saturate a single
  CNode: spreading work across nodes only helps once one node is the limit.

Build is not the constraint. Six threads generated roughly four times more rows
per second than the insert path accepted, so generation sits off the critical
path and the ceiling is the write path plus the cluster. **Multiprocessing does
not help at these rates** — it buys parallel generation you cannot use. Confirm
the same holds on a faster client before reaching for it.

So why have `--endpoints` at all? Because the knee moves. A faster client, more
cores, multiple loader processes, or a cluster with more CNodes all shift the
bottleneck from the client to the node, and at that point a single endpoint
becomes the ceiling and pinning is the only way past it. Set both flags
together, measure, and let your own numbers decide.

Query side, relative to a single session:

| Sessions | Relative throughput |
|---|---|
| 1 | 1.0x |
| 3 | 2.8x |
| 6 | 5.1x |
| 12 | 8.7x |

Close to linear early, flattening as added concurrency turns into latency
instead of queries per second. Per-session query counts stay even, so the
flattening is the cluster, not scheduling.

### A caution about measuring any of this

On a shared cluster the same configuration against the same table varied by
about 2x between runs. Measurements taken immediately after a large load were
the least reliable of all: a query run started right after a 1M-row insert was
roughly twice as slow as the same run against the same table minutes later, once
background work had settled. Let the cluster quiesce before drawing conclusions,
alternate the order of the configurations you are comparing, discard a warmup
round, and prefer medians over best-of.

## Parameters

### `create_vector_table.py`

| Flag | Default | Description |
|---|---|---|
| `--dims` | `2048` | Vector dimensions. Must match your embedding model exactly. Fixed at creation; changing it later means a new table. |
| `--smoke-test` | off | Insert a few deterministic normalized rows and run one unfiltered and one filtered search. Re-running skips the insert instead of duplicating. |
| `--bucket` | `$VASTDB_BUCKET` | Database (view/bucket) to create in. |
| `--schema` | `$VASTDB_SCHEMA` | Schema to create in; created if absent. |
| `--table` | `$VASTDB_TABLE` | Table name. |

Module constants worth knowing:

- `METRIC_PREFERENCE = ("cosine", "ip")` — metrics attempted in order. The first
  one the cluster accepts wins, each rejection is printed, and the metric the
  cluster actually recorded is read back and reported.
- `NORMALIZED_METRICS = {"ip", "l2sq"}` — metrics that only rank as cosine
  distance when vectors are unit-normalized. Landing on one of these triggers a
  warning that every writer must normalize.
- `VECTOR_COLUMN = "vec"` — the indexed column name.

### `generate_vector_data.py`

| Flag | Default | Description |
|---|---|---|
| `--rows` | `10000` | Rows to insert this run, appended after the highest existing id. |
| `--batch-size` | `1000` | Rows per insert call. Larger batches amortize round trips; very large ones raise memory use, at `dims` floats per row. |
| `--workers` | `1` | Concurrent build-and-insert threads. Match to client cores. See [Scaling](#scaling-across-client-cores-and-cnodes). |
| `--endpoints` | `$VASTDB_ENDPOINTS`, else `$VASTDB_ENDPOINT` | Comma-separated CNode endpoints; workers are pinned to them round-robin. Without this, every worker hits one CNode. |
| `--dims` | `2048` | Expected vector dimensions. Checked against the table and fatal on mismatch. |
| `--clusters` | `64` | Number of centroids. **Not** derived from `--rows`; pick it so rows-per-cluster suits the neighbourhood size you need. See [Choosing --clusters](#choosing---clusters-for-your-row-count). |
| `--sigma` | `0.35` | Jitter norm relative to the unit centroid, scaled by `1/sqrt(dims)` so it means the same thing at any dimensionality. Higher is more diffuse; push it high enough and cluster structure disappears. |
| `--start-id` | resume from `max(id)+1` | Explicit first id. Required to shard a load across machines, and skips the id-column scan that resume performs. See [Sharding](#sharding-a-load-across-several-client-machines). |
| `--seed` | `0` | Seeds the centroid layout, so the same seed gives the same vector space. |
| `--ts-interval-us` | `100000` | Microseconds between consecutive rows' `ts` values. |
| `--ts-start` | `now - rows*interval` | ISO timestamp for id 0. Set it explicitly for reproducible timestamps. |
| `--model` | `text-embedding-3-small` | Value for the `model` column. |
| `--version` | `v1` | Value for the `version` column. |
| `--doc-bucket` | `--bucket` | Value for the `doc_bucket` column, if your documents live somewhere other than the database bucket. |
| `--create` | off | Create the table if absent, using the same contract as `create_vector_table.py`. Without it, a missing table is an error. |
| `--retries` | `3` | Retries per batch on a failed insert, with exponential backoff, and the session rebuilt each time. A long load will meet a transient network or DNS failure; losing the whole run to one blip is worse than waiting. |
| `--progress` | `5.0` | Seconds between progress lines. Fixed wall-clock cadence, so it does not stretch as `--rows` grows; `0` prints only the final summary. |
| `--verify` | off | After loading, search with a stored vector and report how many neighbours share its cluster. |
| `--bucket` `--schema` `--table` | environment | Target namespace. |

Data is deterministic regardless of `--workers`: each batch seeds its own
generator from `(--seed, start_id)`, so thread scheduling cannot change what
gets written.

Two constraints to respect: the script assumes it is the **only writer** (there
is no locking, so concurrent runs would allocate overlapping ids), and resuming
reads the whole `id` column, which is cheap at thousands of rows but wants a
different strategy at hundreds of millions.

### `query_vector_rolling.py`

| Flag | Default | Description |
|---|---|---|
| `--population` | `100` | Query vectors sampled from the table at startup. Larger populations spread load across more of the vector space. |
| `--roll-every` | `100` | Replace one population vector every this many **queries** (not documents). Replacement is round-robin, so the population fully turns over. Rolls are served from the prefetched reserve, so a low value is fine as long as `--reserve` keeps up. |
| `--neighbors` | `10` | Neighbours fetched per query — the `N` in N-nearest. |
| `--sessions` | `6` | Parallel query sessions, each with its own connection and transaction — the `M` in M-parallel. |
| `--duration` | `30.0` | Seconds to run. |
| `--queries` | `0` | Stop after this many queries; `0` means run until `--duration`. |
| `--endpoints` | `$VASTDB_ENDPOINTS`, else `$VASTDB_ENDPOINT` | Comma-separated CNode endpoints; sessions are pinned to them round-robin. Controls where sessions *start*, not where results stream from — `vector_search` result fetch is spread by the driver regardless. |
| `--tx-refresh` | `500` | Recycle each session's transaction every this many queries. Bounds how stale a session's snapshot can get, since a transaction never sees rows inserted after it opened. `0` never recycles. |
| `--reserve` | `64` | Query vectors prefetched for rolling. Sampling by id predicate scans the table, so one fetch costs about the same for one vector as for a hundred — on a large table that is seconds either way. The reserve turns that cost into one scan per half reserve instead of one per roll. Raise it if the run reports rolls not applied. |
| `--oversample` | `1.5` | Multiplier on random id draws, to absorb gaps in the id space from deletes. |
| `--retries` | `3` | Retries per batch on a failed insert, with exponential backoff, and the session rebuilt each time. A long load will meet a transient network or DNS failure; losing the whole run to one blip is worse than waiting. |
| `--progress` | `5.0` | Seconds between progress lines. |
| `--seed` | none | Seeds sampling for a reproducible query sequence. |
| `--bucket` `--schema` `--table` | environment | Target namespace. |

The final report gives rolls applied against rolls requested. A shortfall of
one or two is normal backlog at shutdown; a large one means sampling cannot keep
up with `--roll-every`, and the fix is a bigger `--reserve` rather than a
smaller table.

The rolling population is a uniform sample of the table. Each roll draws one
uniformly random id, and because the generator assigns clusters per row
independently of id, the refilled vectors are spread evenly over the centroids
rather than converging on a few. Verified by drawing 1000 random ids from a 1M
row table: all 64 clusters appeared, counts matched the uniform expectation, and
a chi-square test came out comfortably within the plausible range. Oversampled
fetches are shuffled before trimming, since rows come back in storage order
rather than draw order and trimming the head of an ordered result would skew the
population toward low ids.

Reported metrics: **search latency** covers the `vector_search` call and the
full result read; **loop latency** adds the population draw. No embedding
happens here — query vectors come from the table — so there is no inference
time mixed into either figure. The `mode` line names the metric and SQL distance
function the cluster actually used, so an indexed search is never confused with
something else.

## Repository checks

Three checks gate every pull request: the unit tests, CodeQL for Python, and a
leak check.

`tools/leak_check.py` scans every tracked file for the shape of a leak:
private key blocks, access key ids, credentials assigned a literal value or
embedded in a URL, server backtrace frames, internal source paths, and
internal hostnames. Run it the way CI does:

```bash
python tools/leak_check.py
```

Its committed patterns are structural on purpose. They describe the shape of a
leak and never the name of a cluster, bucket or network, because a list of
real names would itself be a disclosure in a public repository. Site-specific
names belong in a private file that is never committed, one
`name<TAB>regex` per line:

```bash
python tools/leak_check.py --patterns ~/.config/leak-check-private.tsv
```

`LEAK_CHECK_PATTERNS` sets the same path from the environment. CI runs without
it, so site names are caught locally and before a push rather than in the pull
request. A pre-push hook is the place for it:

```bash
printf '#!/bin/sh\nexec python tools/leak_check.py --patterns ~/.config/leak-check-private.tsv\n' \
  > .git/hooks/pre-push && chmod +x .git/hooks/pre-push
```

The checker and its own tests are the only files it skips. Both must contain
the patterns to work, so scanning them would report nothing but themselves.

## Notes and caveats

- Vector index properties are create-time. Migration means a new table, a
  reload, and a reader cutover — plan for it rather than discovering it.
- The two predicate paths do not accept the same expressions. `vector_search`
  predicates are translated to SQL and must be real Ibis expressions built from
  `ibis.table(...)`; a bare `ibis._` deferred fails there although it works for
  `table.select()`. Conversely `select` pushdown does not implement `LIKE`,
  which `vector_search` does.
- `table.get_stats().num_rows` lags behind writes and deletes. Count with a
  `select` when the number has to be right.
- A query predicate narrows results but is not a security boundary. Row and
  column authorization belong in identity policy.
- Synthetic embeddings exercise the index, not your retrieval quality. Recall
  measured on clustered random data says nothing about recall on real
  embeddings.

## License

MIT

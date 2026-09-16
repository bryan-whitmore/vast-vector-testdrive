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
| `generate_vector_data.py` | Generates clustered, unit-normalized synthetic embeddings with provenance metadata and inserts them in batches. Resumes from the highest id already present. |
| `query_vector_rolling.py` | Runs N-nearest-neighbour queries through M parallel sessions while a background thread rolls the population of query vectors, then reports throughput and latency percentiles. |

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

Keep real keys out of your shell history and out of version control. `.env` is
gitignored; your platform's secret manager is better still.

The `export` keyword in `.env` is not decoration. Without it, `source .env`
creates shell variables that child processes never inherit, and the scripts
report the values as missing:

```bash
VASTDB_BUCKET is not set; see the Configuration section in this file's docstring
```

If you keep a `.env` without `export` lines, load it with `set -a; source .env;
set +a` instead. Either way, the endpoint each script prints on startup is the
one it is really using — check it against what you intended, since an exported
variable left over from another shell session will quietly win over an
unexported one.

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
Those rows are easy to identify (`model = 'smoke-model'`) and delete afterwards.

### 2. Generate data

```bash
python generate_vector_data.py --rows 10000 --batch-size 1000 --verify
```

```
index: column=vec metric=cosine sql_distance_function=array_cosine_distance
generating 10000 rows from id=0 in batches of 1000: dims=2048 clusters=64 sigma=0.35
  inserted 1000/10000 rows (...)
  ...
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
knee on your own cluster rather than assuming a number. Sustained runs also
develop a longer tail than short ones, so read p99 from a run long enough to
mean something.

`Ctrl-C` stops cleanly and still prints the full report.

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
| `--dims` | `2048` | Expected vector dimensions. Checked against the table and fatal on mismatch. |
| `--clusters` | `64` | Number of centroids. More clusters means smaller, tighter neighbourhoods. |
| `--sigma` | `0.35` | Jitter norm relative to the unit centroid, scaled by `1/sqrt(dims)` so it means the same thing at any dimensionality. Higher is more diffuse; push it high enough and cluster structure disappears. |
| `--seed` | `0` | Seeds the centroid layout, so the same seed gives the same vector space. |
| `--ts-interval-us` | `100000` | Microseconds between consecutive rows' `ts` values. |
| `--ts-start` | `now - rows*interval` | ISO timestamp for id 0. Set it explicitly for reproducible timestamps. |
| `--model` | `text-embedding-3-small` | Value for the `model` column. |
| `--version` | `v1` | Value for the `version` column. |
| `--doc-bucket` | `--bucket` | Value for the `doc_bucket` column, if your documents live somewhere other than the database bucket. |
| `--create` | off | Create the table first if absent, using the same contract as `create_vector_table.py`. |
| `--verify` | off | After loading, search with a stored vector and report how many neighbours share its cluster. |
| `--bucket` `--schema` `--table` | environment | Target namespace. |

Two constraints to respect: the script assumes it is the **only writer** (there
is no locking, so concurrent runs would allocate overlapping ids), and resuming
reads the whole `id` column, which is cheap at thousands of rows but wants a
different strategy at hundreds of millions.

### `query_vector_rolling.py`

| Flag | Default | Description |
|---|---|---|
| `--population` | `100` | Query vectors sampled from the table at startup. Larger populations spread load across more of the vector space. |
| `--roll-every` | `100` | Replace one population vector every this many **queries** (not documents). Replacement is round-robin, so the population fully turns over. |
| `--neighbors` | `10` | Neighbours fetched per query — the `N` in N-nearest. |
| `--sessions` | `6` | Parallel query sessions, each with its own connection and transaction — the `M` in M-parallel. |
| `--duration` | `30.0` | Seconds to run. |
| `--queries` | `0` | Stop after this many queries; `0` means run until `--duration`. |
| `--tx-refresh` | `500` | Recycle each session's transaction every this many queries. Bounds how stale a session's snapshot can get, since a transaction never sees rows inserted after it opened. `0` never recycles. |
| `--oversample` | `1.5` | Multiplier on random id draws, to absorb gaps in the id space from deletes. |
| `--progress` | `5.0` | Seconds between progress lines. |
| `--seed` | none | Seeds sampling for a reproducible query sequence. |
| `--bucket` `--schema` `--table` | environment | Target namespace. |

Reported metrics: **search latency** covers the `vector_search` call and the
full result read; **loop latency** adds the population draw. No embedding
happens here — query vectors come from the table — so there is no inference
time mixed into either figure. The `mode` line names the metric and SQL distance
function the cluster actually used, so an indexed search is never confused with
something else.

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

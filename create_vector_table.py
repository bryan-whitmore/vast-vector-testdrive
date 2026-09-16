#!/usr/bin/env python3
"""Create a cosine-distance vector-indexed table on a VAST endpoint.

Schema
------
    id          int64                       stable row identifier
    ts          timestamp[us]               event time, microsecond precision
    model       string                      embedding model identifier
    version     string                      embedding model / pipeline revision
    doc_bucket  string                      source S3 bucket of the document
    doc_path    string                      source key/path within that bucket
    vec         fixed_size_list<float32>[N] the embedding

Cosine distance on VASTDB 5.5
-----------------------------
The vector index metric is create-time schema and is validated by the cluster.
Verified against VAST 5.5 -- the server reports its supported metrics as
'l2sq', 'ip', 'cosine', and a native cosine index maps to the
array_cosine_distance SQL function:

    VectorIndexSpec("vec", "cosine")  ->  sql_distance_function=array_cosine_distance

Note that vastdb 2.0.14.1's bundled tests claim only 'l2sq' and 'ip' are
supported. That list is stale for this release; trust the cluster, not the SDK
test fixture.

METRIC_PREFERENCE tries native 'cosine' first and falls back to 'ip' only if a
cluster refuses it. On 'ip' with unit-normalized vectors the ranking is
identical to cosine distance, because for ||a|| = ||b|| = 1:

    cosine_distance(a, b) = 1 - (a . b)

so ordering by inner product and ordering by cosine distance agree exactly. That
fallback forces normalization on and says so loudly; it is never reported as
native cosine. The metric the cluster actually recorded -- and the SQL function
it mapped the index to -- is read back from table.vector_index and printed.

Configuration
-------------
Endpoint, credentials, and target namespace all come from the environment, so
nothing site-specific lives in this file:

    VASTDB_ENDPOINT     http(s) URL of the VAST Query Engine endpoint
    VASTDB_ENDPOINTS    optional comma-separated CNode VIPs, for spreading
                        sessions across nodes (see --endpoints on the other
                        scripts); VASTDB_ENDPOINT is used when unset
    VASTDB_ACCESS_KEY   access key for an identity with database permissions
    VASTDB_SECRET_KEY   matching secret key
    VASTDB_BUCKET       database (view/bucket) holding the schema
    VASTDB_SCHEMA       schema to create the table in
    VASTDB_TABLE        table name (optional, defaults to embeddings_cosine)

All except VASTDB_TABLE are required; the script exits naming any that are
missing rather than guessing. A 403 at begin_transaction means the identity
lacks database permissions, which is a policy problem on the cluster and not
something any flag here can work around.
"""

import argparse
import datetime as dt
import logging
import os
import sys
import warnings

import numpy as np
import pyarrow as pa
import vastdb
import ibis
from vastdb._internal import VectorIndexSpec

# The ADBC layer cannot disable autocommit; the warning is expected and noisy.
warnings.filterwarnings("ignore", message="Cannot disable autocommit")


class _DropConcurrencyHeuristicNotice(logging.Filter):
    """Drop one specific SDK warning, leaving every other diagnostic intact.

    vastdb.table logs "Using the number of endpoints as a heuristic for
    concurrency." at WARNING on each select that does not set an explicit
    concurrency. It is normal operation, not a problem, and it interleaves with
    progress output on anything that selects repeatedly. Matching the message
    keeps the rest of the SDK's logging -- including real warnings from the same
    logger -- untouched.
    """

    NOTICE = "heuristic for concurrency"

    def filter(self, record: logging.LogRecord) -> bool:
        return self.NOTICE not in record.getMessage()


# Attached to the emitting logger itself: a filter on a logger applies to
# records logged through it, not to records propagated up from children.
logging.getLogger("vastdb.table").addFilter(_DropConcurrencyHeuristicNotice())

def _env(name: str, default: str | None = None) -> str:
    """Read required configuration from the environment, or exit saying what is missing."""
    value = os.environ.get(name) or default
    if not value:
        sys.exit(f"{name} is not set; see the Configuration section in this file's docstring")
    return value


VASTDB_ENDPOINT = os.environ.get("VASTDB_ENDPOINT", "")
ACCESS_KEY = os.environ.get("VASTDB_ACCESS_KEY", "")
SECRET_KEY = os.environ.get("VASTDB_SECRET_KEY", "")
BUCKET_NAME = os.environ.get("VASTDB_BUCKET", "")
SCHEMA_NAME = os.environ.get("VASTDB_SCHEMA", "")
TABLE_NAME = os.environ.get("VASTDB_TABLE", "embeddings_cosine")
DIMENSIONS = 2048

# Tried in order; the first metric the cluster accepts wins.
METRIC_PREFERENCE = ("cosine", "ip")

# Metrics that need unit-normalized vectors to behave as cosine distance.
NORMALIZED_METRICS = {"ip", "l2sq"}

VECTOR_COLUMN = "vec"


def build_schema(dims: int) -> pa.Schema:
    """Arrow schema for the vector table. Vector items must be non-nullable."""
    if dims <= 0:
        raise ValueError(f"dimensions must be positive, got {dims}")
    return pa.schema([
        ("id", pa.int64()),
        ("ts", pa.timestamp("us")),
        ("model", pa.string()),
        ("version", pa.string()),
        ("doc_bucket", pa.string()),
        ("doc_path", pa.string()),
        (VECTOR_COLUMN, pa.list_(
            pa.field(name="item", type=pa.float32(), nullable=False), dims)),
    ])


def normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize rows so inner product equals cosine similarity."""
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors[np.newaxis, :]
    if not np.isfinite(vectors).all():
        raise ValueError("vectors contain NaN or inf")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("cannot normalize a zero vector; cosine is undefined")
    return (vectors / norms).astype(np.float32)


def predicate_table(dims: int) -> ibis.Table:
    """Unbound ibis table for building vector_search predicates.

    vector_search predicates must be real ibis expressions: the SDK calls
    predicate.to_sql() in vastdb._adbc._ibis_to_qe_predicates. A bare deferred
    `ibis._` expression has no .to_sql() and dies with
    "TypeError: object of type 'Deferred' has no len()". `ibis._` works for
    table.select() but not here -- build predicates off this table instead:

        t = predicate_table(dims)
        predicate = (t.model == "my-model") & (t.id > 2)
    """
    return ibis.table(ibis.Schema.from_pyarrow(build_schema(dims)), name=TABLE_NAME)


def endpoint_list(spec: str | None = None) -> list[str]:
    """Resolve an endpoint list from a flag, then VASTDB_ENDPOINTS, then VASTDB_ENDPOINT.

    A single DNS name may resolve to only one of a cluster's CNode VIPs, so
    naming them explicitly is the only way to guarantee sessions spread across
    all of them. Accepts a comma-separated list.
    """
    # An explicitly passed but empty value is almost always an unset shell
    # variable, as in --endpoints "$VASTDB_ENDPOINTS". Falling back silently
    # would leave every session on one endpoint while the caller believes they
    # are spread across the cluster, so fail instead.
    if spec is not None and not spec.strip():
        sys.exit("--endpoints was given but is empty -- did a shell variable "
                 "fail to expand? Set VASTDB_ENDPOINTS, or pass the endpoints "
                 "directly, or omit the flag to use VASTDB_ENDPOINT.")

    raw = spec or os.environ.get("VASTDB_ENDPOINTS") or _env("VASTDB_ENDPOINT")
    endpoints = [item.strip() for item in raw.split(",") if item.strip()]
    if not endpoints:
        sys.exit("no endpoints resolved; set VASTDB_ENDPOINT or VASTDB_ENDPOINTS")

    bad = [e for e in endpoints if not e.startswith(("http://", "https://"))]
    if bad:
        sys.exit(f"endpoints must start with http:// or https://: {bad}")
    return endpoints


def connect(*, use_adbc: bool, endpoint: str | None = None):
    """Open a session. ADBC is only needed for vector_search / Query Engine SQL.

    Pass `endpoint` to pin this session to a specific CNode; it defaults to
    VASTDB_ENDPOINT.
    """
    kwargs = {
        "endpoint": endpoint or _env("VASTDB_ENDPOINT"),
        "access": _env("VASTDB_ACCESS_KEY"),
        "secret": _env("VASTDB_SECRET_KEY"),
    }
    if use_adbc:
        from adbc_driver_vastdb import get_driver_path
        kwargs["adbc_driver_path"] = get_driver_path()
    return vastdb.connect(**kwargs)


def describe_index(table) -> str:
    index = table.vector_index
    if index is None:
        return "none"
    return (f"column={index.column} metric={index.distance_metric} "
            f"sql_distance_function={index.sql_distance_function}")


def verify_existing(table, expected_schema: pa.Schema) -> None:
    """Fail closed unless an existing table matches the contract exactly."""
    actual = table.columns()
    expected_fields = [(f.name, f.type) for f in expected_schema]
    actual_fields = [(f.name, f.type) for f in actual if not f.name.startswith("$")]
    if actual_fields != expected_fields:
        raise SystemExit(
            f"{table.path} exists with an incompatible schema.\n"
            f"  expected: {expected_fields}\n"
            f"  actual:   {actual_fields}\n"
            "Vector index and column layout are create-time schema -- migrate to a "
            "new versioned table instead of reusing this one.")

    index = table.vector_index
    if index is None:
        raise SystemExit(
            f"{table.path} exists but carries no vector index. A vector index "
            "cannot be added after creation; create a new versioned table.")
    if index.column != VECTOR_COLUMN:
        raise SystemExit(
            f"{table.path} indexes column {index.column!r}, expected {VECTOR_COLUMN!r}.")
    if index.distance_metric not in METRIC_PREFERENCE:
        raise SystemExit(
            f"{table.path} uses metric {index.distance_metric!r}, which is not one of "
            f"{METRIC_PREFERENCE}. Distances from it are not cosine.")


def is_invalid_metric_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "distance metric" in text or "supported metrics" in text


def find_existing(session, expected_schema: pa.Schema):
    """Return (path, metric) if a compatible table is already present, else None."""
    with session.transaction() as tx:
        namespace = tx.bucket(BUCKET_NAME).create_schema(
            SCHEMA_NAME, fail_if_exists=False)
        existing = namespace.table(TABLE_NAME, fail_if_missing=False)
        if existing is None:
            return None
        verify_existing(existing, expected_schema)
        print(f"table already present: {existing.path}")
        print(f"  vector index: {describe_index(existing)}")
        return existing.path, existing.vector_index.distance_metric


def ensure_table(session, expected_schema: pa.Schema):
    """Idempotently create the vector table. Returns (table_path, metric, created)."""
    found = find_existing(session, expected_schema)
    if found is not None:
        return found[0], found[1], False

    rejected = []
    for metric in METRIC_PREFERENCE:
        # One transaction per attempt: a metric the cluster refuses fails the DDL
        # RPC, and the surrounding transaction cannot be relied on afterwards.
        try:
            with session.transaction() as tx:
                namespace = tx.bucket(BUCKET_NAME).create_schema(
                    SCHEMA_NAME, fail_if_exists=False)
                table = namespace.create_table(
                    TABLE_NAME,
                    expected_schema,
                    fail_if_exists=False,
                    vector_index=VectorIndexSpec(VECTOR_COLUMN, metric),
                )
                # fail_if_exists=False can hand back another actor's table, so
                # verify even on the path where we appear to be the creator.
                verify_existing(table, expected_schema)
                path = table.path
                accepted = table.vector_index.distance_metric
                description = describe_index(table)
        except SystemExit:
            raise
        except Exception as exc:
            if not is_invalid_metric_error(exc):
                raise
            rejected.append(f"{metric}: {exc}")
            continue

        for note in rejected:
            print(f"cluster rejected metric {note}")
        print(f"created {path}")
        print(f"  vector index: {description}")
        return path, accepted, True

    raise SystemExit(
        "cluster accepted none of the requested metrics:\n  "
        + "\n  ".join(rejected))


def smoke_test(dims: int, metric: str, rows: int = 8) -> None:
    """Insert deterministic normalized rows, then run one indexed search."""
    schema = build_schema(dims)
    rng = np.random.default_rng(0)
    vectors = normalize(rng.standard_normal((rows, dims)))
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, microsecond=123456)

    batch = pa.table(schema=schema, data=[
        pa.array(range(rows), type=pa.int64()),
        pa.array([now + dt.timedelta(microseconds=i) for i in range(rows)],
                 type=pa.timestamp("us")),
        pa.array(["smoke-model"] * rows),
        pa.array(["v1"] * rows),
        pa.array([BUCKET_NAME] * rows),
        pa.array([f"smoke/doc-{i}.txt" for i in range(rows)]),
        pa.array(vectors.tolist(), type=schema.field(VECTOR_COLUMN).type),
    ])

    session = connect(use_adbc=True)
    with session.transaction() as tx:
        table = tx.bucket(BUCKET_NAME).schema(SCHEMA_NAME).table(TABLE_NAME)
        # Re-running must not append a second copy of the sample rows.
        present = table.select(columns=["id"], predicate=ibis._.id < rows).read_all()
        if present.num_rows:
            print(f"sample rows already present ({present.num_rows}); skipping insert")
        else:
            table.insert(batch)
            print(f"inserted {rows} normalized rows")

    query = vectors[0].tolist()
    with session.transaction() as tx:
        table = tx.bucket(BUCKET_NAME).schema(SCHEMA_NAME).table(TABLE_NAME)
        table.reload_stats()
        reader = table.vector_search(
            vec=query,
            columns=["id", "ts", "model", "version", "doc_bucket", "doc_path"],
            limit=3,
        )
        hits = reader.read_all()
    print(f"vector_search mode=vector_search metric={metric} "
          f"sql_distance_function={table.vector_index.sql_distance_function}")
    print(hits.to_pandas().to_string(index=False))

    t = predicate_table(dims)
    with session.transaction() as tx:
        table = tx.bucket(BUCKET_NAME).schema(SCHEMA_NAME).table(TABLE_NAME)
        table.reload_stats()
        filtered = table.vector_search(
            vec=query,
            columns=["id", "model", "doc_path"],
            limit=3,
            predicate=(t.model == "smoke-model") & (t.id > 2),
        ).read_all()
    print("filtered vector_search (model == 'smoke-model' and id > 2):")
    print(filtered.to_pandas().to_string(index=False))


def main() -> None:
    global BUCKET_NAME, SCHEMA_NAME, TABLE_NAME

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dims", type=int, default=DIMENSIONS,
                        help=f"vector dimensions (default {DIMENSIONS})")
    parser.add_argument("--bucket", default=BUCKET_NAME)
    parser.add_argument("--schema", default=SCHEMA_NAME)
    parser.add_argument("--table", default=TABLE_NAME)
    parser.add_argument("--smoke-test", action="store_true",
                        help="insert sample rows and run one indexed search")
    args = parser.parse_args()

    # argparse defaults already carry the env values, so a flag wins over the
    # environment and _env only fires when neither supplied anything.
    BUCKET_NAME = args.bucket or _env("VASTDB_BUCKET")
    SCHEMA_NAME = args.schema or _env("VASTDB_SCHEMA")
    TABLE_NAME = args.table or _env("VASTDB_TABLE")

    schema = build_schema(args.dims)
    print(f"endpoint={_env('VASTDB_ENDPOINT')} "
          f"target={BUCKET_NAME}/{SCHEMA_NAME}/{TABLE_NAME} dims={args.dims}")

    _, metric, _ = ensure_table(connect(use_adbc=False), schema)

    if metric in NORMALIZED_METRICS:
        print(f"NOTE: index metric is {metric!r}, not native cosine. Ranking matches "
              "cosine distance only for unit-normalized vectors -- every writer to "
              "this table must L2-normalize.")
    else:
        print(f"index metric is {metric!r} (native cosine); normalization optional.")

    if args.smoke_test:
        smoke_test(args.dims, metric)


if __name__ == "__main__":
    main()

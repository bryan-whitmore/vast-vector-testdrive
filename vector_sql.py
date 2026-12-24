"""Query Engine fallbacks for clusters without a vector index.

VAST 5.4.x has no vector index. `create_table(vector_index=...)` returns
success and the table is created with `vector_index is None`, for every metric
including an invalid one, so there is no error to catch at create time. The
distance SQL functions are present even there, which makes a brute-force
nearest-neighbour scan the only search path on those clusters.

Two problems stand in the way, and this module handles both:

1. Which function to call is cluster-dependent, and a name alone does not say
   whether it returns a distance (sort ascending) or a similarity (sort
   descending). `discover_distance_function` probes the cluster with a vector
   already stored in the table and keeps the first candidate that ranks that
   row first. A function whose ranking cannot be confirmed is not used.

2. A Query Engine error arrives as a ~1.4 KB string wrapping a C++ backtrace,
   with the useful sentence escaped several layers deep inside it.
   `summarize_server_error` pulls that sentence out.
"""

import re

# Ordered best first. `descending` says which way the column sorts for
# nearest-first: a similarity needs DESC, a distance needs ASC. Getting it
# backwards returns the farthest rows and still looks like a working search.
DISTANCE_CANDIDATES = (
    ("array_cosine_distance", False),
    ("array_distance", False),
    ("array_cosine_similarity", True),
    ("array_inner_product", True),
)

# The useful sentence sits in an escaped JSON blob the server embeds in its
# error. The number of backslashes before each quote varies with how many
# layers of escaping it passed through, hence the \\* rather than a fixed count.
_EXCEPTION_MESSAGE = re.compile(
    r'exception_message\\*"\s*:\s*\\*"(?P<msg>.*?)\\*"\s*,\s*\\*"stack_trace', re.S)
_EXCEPTION_TYPE = re.compile(r'exception_type\\*"\s*:\s*\\*"(?P<kind>[A-Za-z]+)')
# Falls back to the outer `message: "..."` when the JSON blob is absent.
_OUTER_MESSAGE = re.compile(r'message:\s*"(?P<msg>.*?)"\s*,\s*request_id', re.S)
# Server messages are prefixed with their request id, which the summary drops.
_REQUEST_PREFIX = re.compile(r'^\[req=0x[0-9a-f]+\]:\s*')
_MISSING_FUNCTION = re.compile(
    r'(?:Scalar )?Function with name (?P<name>[A-Za-z0-9_]+) does not exist', re.I)


def _unescape(text: str) -> str:
    """Collapse the repeated backslash escaping the server applies."""
    for _ in range(3):
        if "\\\\" not in text and '\\"' not in text:
            break
        text = text.replace('\\\\"', '"').replace('\\"', '"').replace("\\\\", "\\")
    return text.replace("\\n", " ").replace("\\t", " ").strip()


def summarize_server_error(exc: BaseException, limit: int = 240) -> str:
    """One readable line from a Query Engine error, backtrace stripped.

    Args:
        exc: The exception the ADBC driver raised.
        limit: Longest summary to return, in characters.

    Returns:
        The server's own sentence where it can be found, else the first line of
        the exception, always without the C++ backtrace.
    """
    text = str(exc)
    match = _EXCEPTION_MESSAGE.search(text)
    if match is None:
        match = _OUTER_MESSAGE.search(text)
    if match is None:
        # Nothing structured to pull out: keep the first line, drop any frames.
        summary = text.split("bt:")[0].splitlines()[0] if text else ""
    else:
        summary = _unescape(match.group("msg"))
        # A nested blob can still carry the trace along behind the message.
        summary = re.split(r'(?:\\*")?stack_trace|bt: ', summary)[0]

    summary = _REQUEST_PREFIX.sub("", summary.strip())
    summary = re.sub(r"\s+", " ", summary).strip().rstrip(",").strip()
    kind = _EXCEPTION_TYPE.search(text)
    if kind is not None and not summary.lower().startswith(kind.group("kind").lower()):
        summary = f"{kind.group('kind')} error: {summary}"
    if len(summary) > limit:
        summary = summary[:limit - 1].rstrip() + "…"
    return summary or f"{type(exc).__name__} (no message)"


def is_missing_function_error(exc: BaseException) -> bool:
    """True when the server rejected the call because the function is unknown."""
    return _MISSING_FUNCTION.search(str(exc)) is not None


def qe_table_ref(bucket: str, schema: str, table: str) -> str:
    """Quoted Query Engine reference: "bucket/schema"."table".

    The three-part "bucket"."schema"."table" form is a binder error on every
    version tested, and on 5.4.x it comes back as a backtrace rather than a
    clean message.
    """
    return f'"{bucket}/{schema}"."{table}"'


def vector_literal(vec, dims: int) -> str:
    """A float vector as a Query Engine array literal of the right width."""
    return "[" + ",".join(f"{v:.8g}" for v in vec) + f"]::FLOAT[{dims}]"


def nearest_sql(*, ref: str, column: str, vec, dims: int, columns, limit: int,
                function: str, descending: bool) -> str:
    """Top-`limit` nearest rows to `vec` by brute-force scan."""
    projection = ", ".join(f'"{name}"' for name in columns)
    direction = "DESC" if descending else "ASC"
    return (f'SELECT {projection}, {function}("{column}", '
            f'{vector_literal(vec, dims)}) AS vector_dist '
            f'FROM {ref} ORDER BY vector_dist {direction} LIMIT {limit}')


def nearest(cursor, *, ref: str, column: str, vec, dims: int, columns,
            limit: int, function: str, descending: bool):
    """Run one brute-force nearest-neighbour scan and return an Arrow table."""
    cursor.execute(nearest_sql(ref=ref, column=column, vec=vec, dims=dims,
                               columns=columns, limit=limit, function=function,
                               descending=descending))
    return cursor.fetch_arrow_table()


def choose_distance_function(run_probe, *, candidates=DISTANCE_CANDIDATES,
                             on_reject=None):
    """Pick the first candidate whose own probe row comes back first.

    Args:
        run_probe: Callable taking (function, descending) and returning the
            probe row's rank position, 0 for first. None means the function ran
            but did not rank the probe first; it may raise to signal rejection.
        candidates: (function, descending) pairs to try, best first.
        on_reject: Optional callable taking (function, reason) for reporting.

    Returns:
        The accepted (function, descending) pair, or None when every candidate
        was rejected.
    """
    for function, descending in candidates:
        try:
            rank = run_probe(function, descending)
        except Exception as exc:  # noqa: BLE001 - any failure disqualifies it
            if on_reject is not None:
                reason = (f"not present on this cluster"
                          if is_missing_function_error(exc)
                          else summarize_server_error(exc))
                on_reject(function, reason)
            continue
        if rank == 0:
            return function, descending
        if on_reject is not None:
            on_reject(function, f"ranked the probe row {rank} rather than first"
                                if rank is not None else "did not return the probe row")
    return None

#!/usr/bin/env python3
"""Fail the build when private infrastructure details reach a public repository.

GitHub's secret scanning catches credentials. It does not catch the rest of
what leaks out of a lab: internal hostnames, server backtrace frames, and
credentials assigned a literal value. None of those is a secret on its own,
and together they describe somebody's private infrastructure.

The committed patterns are deliberately structural: they describe the SHAPE of
a leak, never the name of any particular cluster, bucket or network. A list of
real names would itself be a disclosure, and this file is public.

Site-specific names (cluster aliases, bucket names, lab address ranges) belong
in a private pattern file that is never committed. Point the check at one with
--patterns or LEAK_CHECK_PATTERNS, holding one `name<TAB>regex` per line, and
blank lines or # comments elsewhere:

    python tools/leak_check.py --patterns ~/.config/leak-check-private.tsv

Run over the files git tracks:

    python tools/leak_check.py

Exits 0 when clean, 1 when anything matches, and names every hit.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

# (name, pattern, why). Structural only: the shape of a leak, never a name.
PATTERNS: tuple[tuple[str, str, str], ...] = (
    ("private key block", r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----",
     "private key"),
    ("AWS-style key id", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
     "access key id"),
    ("credential literal",
     r"\b[A-Za-z0-9_]*(?:ACCESS_KEY|SECRET_KEY|API_KEY|AUTH_TOKEN|PASSWORD)"
     r"\s*[=:]\s*[\"']?[A-Za-z0-9+/_-]{12,}",
     "credential assigned a literal value"),
    ("basic-auth URL", r"\b[a-z][a-z0-9+.-]*://[^\s/:@]+:[^\s/@]+@",
     "credentials embedded in a URL"),
    # A server backtrace pastes the vendor's own source tree into your file.
    ("backtrace frame", r"\bbt:\s*0x[0-9a-f]{8,}",
     "frame from a server backtrace"),
    ("internal source path",
     r"\bsrc/[a-z_]+/[a-z_/]*[a-z_]+\.(?:cpp|hpp|cc)\b",
     "path inside a server source tree"),
    # Any host under the vendor's domain other than its public sites.
    ("internal hostname",
     r"\b(?!www\.|docs\.|support\.|github\.)[A-Za-z0-9][A-Za-z0-9.-]*\.vastdata\.com\b",
     "internal hostname"),
)

# Both files must contain the patterns to do their job, so scanning them
# reports only themselves. A leak hidden in either is not caught.
SELF_EXEMPT = frozenset({"tools/leak_check.py", "tests/test_leak_check.py"})


def load_private_patterns(path: Path) -> tuple[tuple[str, str, str], ...]:
    """Read extra patterns from an uncommitted file.

    Args:
        path: A file of `name<TAB>regex` lines. Blank lines and lines starting
            with # are ignored.

    Returns:
        Patterns in the same shape as PATTERNS.

    Raises:
        ValueError: A line has no tab, or an empty name or pattern.
    """
    extra = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        # Strip the newline only: a stripped line loses the tab that separates
        # the two fields, which would make an empty field unreachable here.
        line = raw.rstrip("\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if "\t" not in line:
            raise ValueError(f"{path}:{lineno}: expected 'name<TAB>regex'")
        name, _, pattern = line.partition("\t")
        if not name.strip() or not pattern.strip():
            raise ValueError(f"{path}:{lineno}: empty name or pattern")
        extra.append((name.strip(), pattern.strip(), "site-specific detail"))
    return tuple(extra)


def compiled(extra=()) -> tuple[tuple[str, re.Pattern[str], str], ...]:
    """Compile every pattern, refusing an empty one.

    An empty pattern matches every line of every file, which turns the gate
    into a scan that reports on itself.
    """
    out = []
    for name, pattern, why in tuple(PATTERNS) + tuple(extra):
        if not pattern.strip():
            raise ValueError(f"pattern {name!r} is empty; it would match everything")
        out.append((name, re.compile(pattern), why))
    return tuple(out)


def scan_text(text: str, patterns=None) -> list[tuple[int, str, str, str]]:
    """Find infrastructure details in one file's text.

    Args:
        text: The file's contents.
        patterns: Compiled patterns, for tests. Defaults to the committed set.

    Returns:
        One (line number, pattern name, why, matched text) per hit, in file
        order. Line numbers count from 1.
    """
    patterns = compiled() if patterns is None else patterns
    findings = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for name, regex, why in patterns:
            for match in regex.finditer(line):
                findings.append((lineno, name, why, match.group(0)))
    return findings


def tracked_files(root: Path) -> list[str]:
    """Every file git tracks, as repository-relative paths."""
    out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"],
                         capture_output=True, text=True, check=True)
    return [p for p in out.stdout.split("\0") if p]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=".", help="repository root (default .)")
    parser.add_argument("--patterns", default=os.environ.get("LEAK_CHECK_PATTERNS"),
                        help="uncommitted file of extra 'name<TAB>regex' patterns")
    parser.add_argument("paths", nargs="*",
                        help="files to scan (default: everything git tracks)")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    extra = ()
    if args.patterns:
        extra = load_private_patterns(Path(args.patterns).expanduser())
        print(f"loaded {len(extra)} private pattern(s)")
    patterns = compiled(extra)
    paths = args.paths or tracked_files(root)

    total = 0
    scanned = 0
    for rel in paths:
        if rel in SELF_EXEMPT:
            continue
        path = root / rel
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue
        scanned += 1
        for lineno, name, why, hit in scan_text(text, patterns):
            total += 1
            print(f"{rel}:{lineno}: {name} ({why}): {hit}")

    if total:
        print(f"\n{total} finding(s) in {scanned} file(s). This repository is "
              f"public: replace these with placeholders such as 'example-db' "
              f"or 'db.example.com' before merging.", file=sys.stderr)
        return 1

    print(f"leak check: {scanned} file(s) scanned, nothing found")
    return 0


if __name__ == "__main__":
    sys.exit(main())

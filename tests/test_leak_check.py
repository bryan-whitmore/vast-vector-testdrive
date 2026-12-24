"""The gate that keeps infrastructure details out of a public repository.

Every example here is synthetic. The committed patterns are structural, so a
test needs only the shape of a leak, never a real host, bucket or network.
"""

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))

import leak_check  # noqa: E402


def hits(text):
    """Pattern names that fire on this text, in file order."""
    return [name for _, name, _, _ in leak_check.scan_text(text)]


class TestCompiled:
    def test_every_pattern_compiles(self):
        assert len(leak_check.compiled()) == len(leak_check.PATTERNS)

    def test_an_empty_pattern_is_refused(self, monkeypatch):
        monkeypatch.setattr(leak_check, "PATTERNS", (("blank", "   ", "why"),))
        with pytest.raises(ValueError, match="would match everything"):
            leak_check.compiled()

    def test_extra_patterns_are_added(self):
        extra = (("site name", r"\bplaceholder-cluster\b", "site-specific detail"),)
        assert len(leak_check.compiled(extra)) == len(leak_check.PATTERNS) + 1

    def test_an_empty_extra_pattern_is_refused(self):
        with pytest.raises(ValueError, match="would match everything"):
            leak_check.compiled((("blank", "", "why"),))


class TestFindsLeakShapes:
    @pytest.mark.parametrize("text,expected", [
        ("-----BEGIN OPENSSH PRIVATE KEY-----", "private key block"),
        ("-----BEGIN PRIVATE KEY-----", "private key block"),
        ("AKIAIOSFODNN7EXAMPLE", "AWS-style key id"),
        ('SOME_SECRET_KEY = "abcdefghijklmnop"', "credential literal"),
        ("API_KEY: 0123456789abcdef", "credential literal"),
        ("https://user:hunter2@db.example.com/path", "basic-auth URL"),
        ("bt: 0x00000000098751ff some_frame", "backtrace frame"),
        ("at src/engine/query/planner.cpp:371", "internal source path"),
        ("src/core/util/trace.hpp", "internal source path"),
        ("host build-node-7.vastdata.com", "internal hostname"),
    ])
    def test_pattern_fires(self, text, expected):
        assert expected in hits(text)

    def test_reports_the_line_number(self):
        text = "clean\nstill clean\nAKIAIOSFODNN7EXAMPLE\n"
        assert leak_check.scan_text(text)[0][0] == 3

    def test_reports_the_matched_text(self):
        found = leak_check.scan_text("key AKIAIOSFODNN7EXAMPLE here")
        assert found[0][3] == "AKIAIOSFODNN7EXAMPLE"

    def test_finds_every_hit_on_one_line(self):
        text = "AKIAIOSFODNN7EXAMPLE and bt: 0x0000000012345678"
        assert len(leak_check.scan_text(text)) == 2


class TestLeavesCleanTextAlone:
    @pytest.mark.parametrize("text", [
        "",
        "example-db/vectors/embeddings answered in 150 ms",
        "endpoint http://10.0.0.1 and http://10.0.0.2",
        "VASTDB_ACCESS_KEY is read from the environment",
        "export VASTDB_ACCESS_KEY=$KEY_FROM_VAULT",
        "see https://docs.vastdata.com/ for the reference",
        "a 5.4.6 cluster has no vector index",
        "install with pip install 'vastdb[adbc]'",
        "the frame size was 544 bytes",
    ])
    def test_no_finding(self, text):
        assert leak_check.scan_text(text) == []

    def test_the_documented_endpoint_example_passes(self):
        assert hits("export VASTDB_ENDPOINTS=http://10.0.0.1,http://10.0.0.2") == []

    def test_a_python_import_path_is_not_a_source_path(self):
        assert hits("from vastdb.table import Table") == []


class TestPrivatePatternFile:
    def test_reads_name_and_regex(self, tmp_path):
        path = tmp_path / "private.tsv"
        path.write_text("# a comment\n\ncluster\tplaceholder-cluster-\\d+\n")
        extra = leak_check.load_private_patterns(path)
        assert extra == (("cluster", r"placeholder-cluster-\d+", "site-specific detail"),)

    def test_a_line_without_a_tab_is_refused(self, tmp_path):
        path = tmp_path / "private.tsv"
        path.write_text("cluster placeholder\n")
        with pytest.raises(ValueError, match="expected 'name<TAB>regex'"):
            leak_check.load_private_patterns(path)

    def test_an_empty_field_is_refused(self, tmp_path):
        path = tmp_path / "private.tsv"
        path.write_text("cluster\t\n")
        with pytest.raises(ValueError, match="empty name or pattern"):
            leak_check.load_private_patterns(path)

    def test_private_patterns_find_what_the_committed_ones_miss(self, tmp_path):
        path = tmp_path / "private.tsv"
        path.write_text("site\tplaceholder-cluster\n")
        extra = leak_check.load_private_patterns(path)
        text = "the placeholder-cluster bucket"
        assert leak_check.scan_text(text) == []
        assert len(leak_check.scan_text(text, leak_check.compiled(extra))) == 1


class TestSelfExemption:
    def test_only_the_checker_and_its_tests_are_exempt(self):
        assert leak_check.SELF_EXEMPT == {"tools/leak_check.py",
                                          "tests/test_leak_check.py"}

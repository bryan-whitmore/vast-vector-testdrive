"""Query Engine error summarizing, SQL building and function discovery."""

import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import vector_sql as vsql  # noqa: E402

FIXTURES = json.loads(
    (pathlib.Path(__file__).parent / "fixtures" / "qe_errors.json").read_text())


def qe_error(name):
    """A real Query Engine error, captured from a 5.4.6 cluster."""
    return RuntimeError(FIXTURES[name])


class TestSummarizeServerError:
    def test_extracts_the_binder_message(self):
        summary = vsql.summarize_server_error(qe_error("binder_catalog"))
        assert summary == 'Binder error: Catalog "example-db" does not exist!'

    def test_extracts_the_missing_function_message(self):
        summary = vsql.summarize_server_error(qe_error("missing_function"))
        assert "array_no_such_fn does not exist" in summary

    def test_extracts_the_type_mismatch_message(self):
        summary = vsql.summarize_server_error(qe_error("type_mismatch"))
        assert "Arguments must be arrays of FLOAT or DOUBLE" in summary

    @pytest.mark.parametrize("name", sorted(FIXTURES))
    def test_drops_the_backtrace(self, name):
        summary = vsql.summarize_server_error(qe_error(name))
        assert "bt:" not in summary
        assert "frame size" not in summary
        assert "gcc-toolset" not in summary
        assert "\n" not in summary

    @pytest.mark.parametrize("name", sorted(FIXTURES))
    def test_shortens_a_1kb_error_to_one_line(self, name):
        assert len(FIXTURES[name]) > 1000
        assert len(vsql.summarize_server_error(qe_error(name))) <= 240

    def test_respects_the_limit(self):
        summary = vsql.summarize_server_error(qe_error("missing_function"), limit=40)
        assert len(summary) <= 40

    def test_drops_the_request_id_prefix(self):
        summary = vsql.summarize_server_error(RuntimeError(
            'ServerErrorResponse { error_code: Other("NotImplemented"), '
            'message: "[req=0x2302100308]: The operator \'UNGROUPED_AGGREGATE\' '
            'type=8 is currently not supported.", request_id: "2302100308" }'))
        assert summary == ("The operator 'UNGROUPED_AGGREGATE' type=8 is "
                           "currently not supported.")

    def test_falls_back_to_the_first_line(self):
        summary = vsql.summarize_server_error(
            RuntimeError("connection refused\nsecond line"))
        assert summary == "connection refused"

    def test_names_the_type_when_there_is_no_message(self):
        assert "ValueError" in vsql.summarize_server_error(ValueError(""))


class TestIsMissingFunctionError:
    def test_true_for_an_unknown_function(self):
        assert vsql.is_missing_function_error(qe_error("missing_function"))

    @pytest.mark.parametrize("name", ["binder_catalog", "type_mismatch"])
    def test_false_for_other_failures(self, name):
        assert not vsql.is_missing_function_error(qe_error(name))


class TestSqlBuilding:
    def test_table_ref_uses_the_slash_form(self):
        assert vsql.qe_table_ref("db", "vectors", "embeddings") == '"db/vectors"."embeddings"'

    def test_literal_carries_the_width(self):
        assert vsql.vector_literal([0.5, -0.25], 2) == "[0.5,-0.25]::FLOAT[2]"

    def test_distance_sorts_ascending(self):
        sql = vsql.nearest_sql(ref='"db/s"."t"', column="vec", vec=[1.0], dims=1,
                               columns=["id"], limit=5,
                               function="array_cosine_distance", descending=False)
        assert "ORDER BY vector_dist ASC" in sql
        assert "LIMIT 5" in sql
        assert '"id"' in sql

    def test_similarity_sorts_descending(self):
        sql = vsql.nearest_sql(ref='"db/s"."t"', column="vec", vec=[1.0], dims=1,
                               columns=["id"], limit=5,
                               function="array_cosine_similarity", descending=True)
        assert "ORDER BY vector_dist DESC" in sql


class TestChooseDistanceFunction:
    def test_takes_the_first_candidate_that_ranks_the_probe_first(self):
        tried = []

        def run_probe(function, descending):
            tried.append(function)
            return 0

        chosen = vsql.choose_distance_function(run_probe)
        assert chosen == vsql.DISTANCE_CANDIDATES[0]
        assert tried == [vsql.DISTANCE_CANDIDATES[0][0]]

    def test_skips_a_function_the_cluster_does_not_have(self):
        def run_probe(function, descending):
            if function == "array_cosine_distance":
                raise RuntimeError(FIXTURES["missing_function"])
            return 0

        assert vsql.choose_distance_function(run_probe)[0] == "array_distance"

    def test_skips_a_function_that_misranks_the_probe(self):
        def run_probe(function, descending):
            return 0 if function == "array_distance" else 2

        assert vsql.choose_distance_function(run_probe)[0] == "array_distance"

    def test_skips_a_function_that_loses_the_probe(self):
        def run_probe(function, descending):
            return None if function == "array_cosine_distance" else 0

        assert vsql.choose_distance_function(run_probe)[0] == "array_distance"

    def test_returns_none_when_every_candidate_fails(self):
        def run_probe(function, descending):
            raise RuntimeError(FIXTURES["missing_function"])

        assert vsql.choose_distance_function(run_probe) is None

    def test_reports_why_each_candidate_was_rejected(self):
        rejects = []

        def run_probe(function, descending):
            if function == "array_cosine_distance":
                raise RuntimeError(FIXTURES["missing_function"])
            return 0

        vsql.choose_distance_function(
            run_probe, on_reject=lambda fn, why: rejects.append((fn, why)))
        assert rejects == [("array_cosine_distance", "not present on this cluster")]

    def test_reports_a_misranking_without_calling_it_absent(self):
        rejects = []
        vsql.choose_distance_function(
            lambda fn, desc: 0 if fn == "array_distance" else 3,
            on_reject=lambda fn, why: rejects.append((fn, why)))
        assert rejects == [("array_cosine_distance", "ranked the probe row 3 rather than first")]

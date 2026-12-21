"""Exit codes and guidance for an incomplete load."""

import argparse
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import generate_vector_data as gen  # noqa: E402


def make_args(**overrides):
    defaults = dict(rows=1000, clusters=64, dims=2048, seed=7, ts_start=None)
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_failed_batches_exit_one():
    errors = [(3, 2000, RuntimeError("insert refused"))]
    with pytest.raises(SystemExit) as exit_info:
        gen.report_shortfall(errors, inserted=800, args=make_args())
    assert exit_info.value.code == 1


def test_interrupt_without_errors_exits_130():
    with pytest.raises(SystemExit) as exit_info:
        gen.report_shortfall([], inserted=800, args=make_args())
    assert exit_info.value.code == 130


def test_reports_the_rows_still_missing(capsys):
    with pytest.raises(SystemExit):
        gen.report_shortfall([], inserted=800, args=make_args(rows=1000))
    out = capsys.readouterr().out
    assert "200 rows were not loaded" in out
    assert "--rows 200" in out


def test_reports_only_the_first_five_failures(capsys):
    errors = [(i, i * 1000, RuntimeError(f"batch {i}")) for i in range(8)]
    with pytest.raises(SystemExit):
        gen.report_shortfall(errors, inserted=200, args=make_args())
    out = capsys.readouterr().out
    assert out.count("gave up on the batch") == 5

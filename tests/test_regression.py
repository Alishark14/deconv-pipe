"""Tests for the benchmark regression module."""

from __future__ import annotations

import json
from pathlib import Path

from deconv_pipe.regression import (
    DEFAULT_REGRESSION_THRESHOLD,
    compare,
    format_report,
    load_results,
)


def write_pytest_benchmark_json(path: Path, name_to_seconds: dict[str, float]) -> None:
    """Write a minimal pytest-benchmark JSON file."""
    payload = {
        "version": "5.0.0",
        "datetime": "2026-05-04T00:00:00.000000",
        "benchmarks": [
            {"name": name, "stats": {"mean": seconds}} for name, seconds in name_to_seconds.items()
        ],
    }
    path.write_text(json.dumps(payload))


def test_load_results_returns_empty_dict_for_missing_file(tmp_path: Path) -> None:
    assert load_results(tmp_path / "missing.json") == {}


def test_load_results_parses_pytest_benchmark_format(tmp_path: Path) -> None:
    path = tmp_path / "results.json"
    write_pytest_benchmark_json(path, {"bench_a": 0.01, "bench_b": 0.05})
    assert load_results(path) == {"bench_a": 0.01, "bench_b": 0.05}


def test_compare_no_regression_when_current_matches_baseline() -> None:
    baseline = {"bench_a": 0.01, "bench_b": 0.05}
    current = {"bench_a": 0.01, "bench_b": 0.05}
    report = compare(baseline, current)
    assert report.regressions == ()
    assert all(item.ratio == 1.0 for item in report.items)


def test_compare_no_regression_when_current_is_within_threshold() -> None:
    baseline = {"bench_a": 0.10}
    # +15% is within the 20% threshold.
    current = {"bench_a": 0.115}
    report = compare(baseline, current)
    assert report.regressions == ()


def test_compare_flags_regression_above_threshold() -> None:
    baseline = {"bench_a": 0.10}
    # +30% — well over the 20% threshold.
    current = {"bench_a": 0.13}
    report = compare(baseline, current)
    assert len(report.regressions) == 1
    assert report.regressions[0].name == "bench_a"
    assert report.regressions[0].ratio is not None
    assert report.regressions[0].ratio > 1.0 + DEFAULT_REGRESSION_THRESHOLD


def test_compare_does_not_flag_speedups() -> None:
    baseline = {"bench_a": 0.10}
    current = {"bench_a": 0.05}  # 50% faster
    report = compare(baseline, current)
    assert report.regressions == ()


def test_compare_handles_new_benchmarks_not_in_baseline() -> None:
    baseline = {"bench_a": 0.10}
    current = {"bench_a": 0.10, "bench_new": 0.20}
    report = compare(baseline, current)
    assert report.regressions == ()
    new_item = next(c for c in report.items if c.name == "bench_new")
    assert new_item.baseline_seconds is None
    assert new_item.ratio is None


def test_compare_respects_custom_threshold() -> None:
    baseline = {"bench_a": 0.10}
    current = {"bench_a": 0.105}  # +5%
    # With a 1% threshold this is a regression, even though +5% is small.
    report = compare(baseline, current, threshold=0.01)
    assert len(report.regressions) == 1


def test_format_report_contains_status_and_change() -> None:
    baseline = {"bench_a": 0.10, "bench_b": 0.05}
    current = {"bench_a": 0.13, "bench_b": 0.05, "bench_new": 0.02}
    text = format_report(compare(baseline, current))
    assert "SLOW" in text
    assert "OK" in text
    assert "NEW" in text
    assert "FAIL" in text
    assert "bench_a" in text

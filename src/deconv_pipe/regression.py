"""Pytest-benchmark regression analysis.

Loads pytest-benchmark JSON files, compares a current run against a baseline,
and reports per-benchmark slowdowns. The default threshold is +20% on mean
wall time — anything slower is flagged as a regression.

This module is the testable core. The CLI wrapper lives in
`scripts/compare_baseline.py`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_REGRESSION_THRESHOLD: float = 0.20


def load_results(path: Path) -> dict[str, float]:
    """Load mean wall times (seconds) by benchmark name from a pytest-benchmark JSON file.

    Returns an empty dict if the file is missing or has no benchmarks.
    """
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    return {b["name"]: float(b["stats"]["mean"]) for b in data.get("benchmarks", [])}


@dataclass(frozen=True)
class BenchmarkComparison:
    """Comparison of one benchmark between a baseline and a current run."""

    name: str
    baseline_seconds: float | None  # None for benchmarks not present in the baseline
    current_seconds: float
    ratio: float | None  # current / baseline; None if no baseline entry
    regressed: bool


@dataclass(frozen=True)
class CompareReport:
    """Result of comparing a current run against a baseline."""

    items: tuple[BenchmarkComparison, ...]
    threshold: float

    @property
    def regressions(self) -> tuple[BenchmarkComparison, ...]:
        return tuple(c for c in self.items if c.regressed)


def compare(
    baseline: dict[str, float],
    current: dict[str, float],
    threshold: float = DEFAULT_REGRESSION_THRESHOLD,
) -> CompareReport:
    """Compare current results to baseline. Items keep the order of `current`."""
    items: list[BenchmarkComparison] = []
    for name, current_time in current.items():
        baseline_time = baseline.get(name)
        if baseline_time is None:
            items.append(
                BenchmarkComparison(
                    name=name,
                    baseline_seconds=None,
                    current_seconds=current_time,
                    ratio=None,
                    regressed=False,
                )
            )
            continue
        ratio = current_time / baseline_time
        regressed = ratio > 1.0 + threshold
        items.append(
            BenchmarkComparison(
                name=name,
                baseline_seconds=baseline_time,
                current_seconds=current_time,
                ratio=ratio,
                regressed=regressed,
            )
        )
    return CompareReport(items=tuple(items), threshold=threshold)


def format_report(report: CompareReport) -> str:
    """Render a human-readable plain-text summary of the comparison."""
    lines: list[str] = []
    lines.append(f"{'STATUS':<6} {'BENCHMARK':<50} {'TIME':>12}  {'CHANGE':>10}")
    lines.append("-" * 84)
    for item in report.items:
        time_ms = item.current_seconds * 1000.0
        if item.baseline_seconds is None or item.ratio is None:
            lines.append(f"{'NEW':<6} {item.name:<50} {time_ms:>10.2f} ms  {'-':>10}")
            continue
        delta_pct = (item.ratio - 1.0) * 100.0
        status = "SLOW" if item.regressed else "OK"
        lines.append(f"{status:<6} {item.name:<50} {time_ms:>10.2f} ms  {delta_pct:>+9.1f}%")
    lines.append("-" * 84)
    if report.regressions:
        threshold_pct = report.threshold * 100.0
        lines.append(
            f"\n[FAIL] {len(report.regressions)} benchmark(s) regressed by more than "
            f"{threshold_pct:.0f}%."
        )
    else:
        lines.append("\n[OK] No regressions.")
    return "\n".join(lines)

"""Compare current pytest-benchmark results against the committed baseline.

Exits non-zero if any benchmark is more than REGRESSION_THRESHOLD slower than
its baseline (mean wall time). New benchmarks (not in baseline) are reported
but do not fail the build.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REGRESSION_THRESHOLD = 0.20  # 20% slower fails the build


def load_results(path: Path) -> dict[str, float]:
    """Load mean wall times by benchmark name from a pytest-benchmark JSON file."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    return {b["name"]: b["stats"]["mean"] for b in data.get("benchmarks", [])}


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: compare_baseline.py <baseline.json> <current.json>", file=sys.stderr)
        return 2

    baseline = load_results(Path(sys.argv[1]))
    current = load_results(Path(sys.argv[2]))

    if not baseline:
        print("No baseline yet — skipping regression check.")
        return 0

    if not current:
        print("No current benchmark results found.", file=sys.stderr)
        return 2

    regressions: list[str] = []
    print(f"{'STATUS':<6} {'BENCHMARK':<50} {'TIME':>12}  {'CHANGE':>10}")
    print("-" * 84)

    for name, current_time in current.items():
        if name not in baseline:
            print(f"{'NEW':<6} {name:<50} {current_time * 1000:>10.2f} ms  {'-':>10}")
            continue
        baseline_time = baseline[name]
        ratio = current_time / baseline_time
        delta_pct = (ratio - 1.0) * 100
        regressed = ratio > 1.0 + REGRESSION_THRESHOLD
        status = "SLOW" if regressed else "OK"
        print(f"{status:<6} {name:<50} {current_time * 1000:>10.2f} ms  {delta_pct:>+9.1f}%")
        if regressed:
            regressions.append(name)

    print("-" * 84)
    if regressions:
        threshold_pct = REGRESSION_THRESHOLD * 100
        print(
            f"\n[FAIL] {len(regressions)} benchmark(s) regressed by more than {threshold_pct:.0f}%."
        )
        return 1

    print("\n[OK] No regressions.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

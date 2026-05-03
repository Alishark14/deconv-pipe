"""CLI wrapper: compare current pytest-benchmark results against the baseline.

Exits non-zero if any benchmark regressed more than the threshold defined in
`deconv_pipe.regression.DEFAULT_REGRESSION_THRESHOLD`. New benchmarks (not in
the baseline) are reported but never fail the build.

The comparison logic lives in `deconv_pipe.regression` so it can be unit-tested.
"""

from __future__ import annotations

import sys
from pathlib import Path

from deconv_pipe.regression import compare, format_report, load_results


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

    report = compare(baseline, current)
    print(format_report(report))
    return 1 if report.regressions else 0


if __name__ == "__main__":
    sys.exit(main())

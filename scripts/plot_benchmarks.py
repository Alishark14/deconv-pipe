"""Plot pytest-benchmark results.

Two modes:

- Single input file: bar chart of mean runtime per benchmark (the current
  baseline). Useful for the README's "current performance" view.
- Multiple input files: line chart of mean runtime over runs, one line per
  benchmark name. Useful for the runtime-over-commits view.

Usage:
    python scripts/plot_benchmarks.py <output.png> <results.json> [<results.json> ...]
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt


@dataclass(frozen=True)
class Run:
    """One pytest-benchmark JSON file, parsed into the bits we plot."""

    label: str
    timestamp: str
    seconds_by_name: dict[str, float]


def _load_run(path: Path) -> Run:
    data = json.loads(path.read_text())
    return Run(
        label=path.stem,
        timestamp=str(data.get("datetime", "")),
        seconds_by_name={b["name"]: float(b["stats"]["mean"]) for b in data.get("benchmarks", [])},
    )


def _short(name: str) -> str:
    """Strip the test_ prefix to keep tick labels readable."""
    return name.removeprefix("test_")


def plot_single(input_path: Path, output_path: Path) -> None:
    """Bar chart: mean runtime (ms) per benchmark for one results file."""
    run = _load_run(input_path)
    if not run.seconds_by_name:
        raise ValueError(f"No benchmarks found in {input_path}")

    names = list(run.seconds_by_name.keys())
    means_ms = [run.seconds_by_name[n] * 1000.0 for n in names]
    labels = [_short(n) for n in names]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(labels, means_ms, color="#4C72B0")
    ax.set_ylabel("Mean wall time (ms)")
    ax.set_title("deconv-pipe benchmarks — current baseline (CPU)")
    ax.bar_label(bars, fmt="%.1f ms", padding=3, fontsize=9)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def plot_history(input_paths: list[Path], output_path: Path) -> None:
    """Line chart: mean runtime over multiple runs, one line per benchmark."""
    runs = sorted((_load_run(p) for p in input_paths), key=lambda r: r.timestamp)
    bench_names = sorted({n for r in runs for n in r.seconds_by_name})

    fig, ax = plt.subplots(figsize=(10, 5))
    for name in bench_names:
        xs = [r.label for r in runs if name in r.seconds_by_name]
        ys = [r.seconds_by_name[name] * 1000.0 for r in runs if name in r.seconds_by_name]
        ax.plot(xs, ys, marker="o", label=_short(name))
    ax.set_ylabel("Mean wall time (ms)")
    ax.set_title("deconv-pipe benchmarks — runtime over commits")
    ax.legend(loc="best", fontsize=9)
    ax.grid(visible=True, alpha=0.3)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "Usage: plot_benchmarks.py <output.png> <results.json> [<results.json> ...]",
            file=sys.stderr,
        )
        return 2

    output_path = Path(sys.argv[1])
    inputs = [Path(p) for p in sys.argv[2:]]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if len(inputs) == 1:
        plot_single(inputs[0], output_path)
    else:
        plot_history(inputs, output_path)

    print(f"Wrote {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

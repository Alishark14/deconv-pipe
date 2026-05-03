# deconv-pipe

A small typed pipeline framework for image processing, with a microscopy
deconvolution example built on top of it.

> **Status:** v0.3.0 — pipeline runs on synthetic and real microscopy data
> (`skimage.data.cells3d`); benchmarks for Richardson-Lucy at 128×128, 512×512,
> and 1024×1024 are tracked in CI against a committed baseline (build fails on
> +20% slowdown). See [docs/design.md](docs/design.md) for the full design and
> [CHANGELOG.md](CHANGELOG.md) for the version history.

## Performance (current baseline, CPU)

![Richardson-Lucy benchmark — current baseline](docs/perf_baseline.png)

The bar chart is regenerated from `benchmarks/baseline.json` by
`scripts/plot_benchmarks.py`. Every PR runs the same benchmarks in CI and is
blocked from merging if any size regresses by more than 20% in mean wall time.

## What it is

- A framework where every pipeline stage has the same shape: pydantic config
  and a typed `run` method.
- A pipeline runner that composes stages, benchmarks each one, and writes one
  HDF5 artifact per run with full metadata (config snapshot, git SHA,
  per-stage timings, library versions).
- **Performance regression tracking in CI**: every PR runs the benchmark
  suite, compares the result to a committed baseline, and the build fails if
  any kernel is more than 20% slower.
- Example use case: Richardson-Lucy deconvolution in JAX on
  `skimage.data.cells3d` (real mouse cell fluorescence stack).

## Quick start

```bash
git clone <this-repo>
cd deconv-pipe

# install (with uv)
uv pip install -e ".[dev]"
# or with pip
pip install -e ".[dev]"

pre-commit install
pytest

# Run the pipeline end-to-end:
deconv-pipe run configs/synthetic_small.yaml   # tiny synthetic eval
deconv-pipe run configs/cells3d_example.yaml   # real microscopy slice
```

## Performance regression workflow

1. **Benchmark suite** at `benchmarks/test_deconvolve_bench.py` measures the
   `deconvolve` stage at three image sizes. JAX is pinned to CPU for stable
   numbers across machines and CI.
2. **Baseline**: `benchmarks/baseline.json` is committed to the repo. It is
   the latest known-good mean wall time for each benchmark on `main`. Update
   it manually with `pytest benchmarks/ --benchmark-json=benchmarks/baseline.json`
   after an intentional optimization PR.
3. **CI gate**: `.github/workflows/ci.yml` runs the benchmark suite on every
   push and PR, then calls `python scripts/compare_baseline.py
   benchmarks/baseline.json benchmarks/current.json`. The script exits
   non-zero (and fails the build) if any benchmark is more than +20% slower
   than the baseline. New benchmarks (not in the baseline) are reported but
   never fail the build.
4. **Plot**: `scripts/plot_benchmarks.py` regenerates `docs/perf_baseline.png`
   from a single results file, or `docs/perf_history.png` from many results
   files (one per CI run).

The threshold is hard-coded in `src/deconv_pipe/regression.py`
(`DEFAULT_REGRESSION_THRESHOLD = 0.20`) so it is reviewable in code review,
not buried in a CLI flag.

## Project layout

```
.
├── docs/
│   ├── design.md                 # design document (read first)
│   └── perf_baseline.png         # current benchmark chart, embedded above
├── src/deconv_pipe/
│   ├── framework/                # reusable pipeline parts
│   ├── stages/                   # deconvolution-specific stages
│   ├── regression.py             # benchmark regression analysis (testable core)
│   ├── config.py                 # top-level pydantic config + YAML loader
│   └── cli.py                    # `deconv-pipe` command
├── tests/                        # unit tests
├── benchmarks/                   # pytest-benchmark suite + baseline
├── scripts/
│   ├── compare_baseline.py       # CLI: regression check (used by CI)
│   └── plot_benchmarks.py        # CLI: render bar / history charts
├── configs/                      # example YAML pipeline configs
└── .github/workflows/ci.yml      # lint, type-check, test, benchmark, regression
```

## Versioning

This project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

- `0.0.x` — scaffold and pre-feature work
- `0.1.0` — first end-to-end pipeline run on synthetic data
- `0.2.0` — real-data pipeline (`skimage.data.cells3d`)
- `0.3.0` — performance regression tracking in CI ← **current**
- `1.0.0` — polished, ready to demo

See [CHANGELOG.md](CHANGELOG.md) for the full history.

## License

[MIT](LICENSE).

# deconv-pipe

A small, typed pipeline framework for image processing — with a real
microscopy deconvolution example, a real public dataset, and a CI gate that
fails on performance regressions.

[![CI](https://github.com/Alishark14/deconv-pipe/actions/workflows/ci.yml/badge.svg)](https://github.com/Alishark14/deconv-pipe/actions/workflows/ci.yml)
[![version](https://img.shields.io/github/v/tag/Alishark14/deconv-pipe?label=version&color=purple)](https://github.com/Alishark14/deconv-pipe/releases)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![type-checked: mypy strict](https://img.shields.io/badge/type--checked-mypy%20strict-1f5582)
![lint: ruff](https://img.shields.io/badge/lint-ruff-261230)
[![license: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

> See [docs/design.md](docs/design.md) for the full design and
> [CHANGELOG.md](CHANGELOG.md) for the version history.

## What it does — at a glance

**Synthetic evaluation** (clean ground truth → forward model → reconstructed):

![Synthetic deconvolution demo: clean / observed / reconstructed](docs/demo_synthetic.png)

**Real data** (`skimage.data.cells3d`, mouse cell fluorescence stack):

![Cells3d real-data demo: observed / reconstructed](docs/demo_cells3d.png)

In both cases the reconstruction is the same algorithm: Richardson-Lucy in JAX,
30 iterations, run on CPU.

## Performance baseline (CPU)

![Richardson-Lucy benchmark — current baseline](docs/perf_baseline.png)

The bar chart is regenerated from `benchmarks/baseline.json` by
`scripts/plot_benchmarks.py`. Every PR runs the same benchmark in CI and is
blocked from merging if any size regresses by more than 20% in mean wall time.

## Quick start

```bash
git clone <this-repo>
cd deconv-pipe

uv pip install -e ".[dev]"     # or: pip install -e ".[dev]"
pre-commit install
pytest

# Run the pipeline end-to-end:
deconv-pipe run configs/synthetic_small.yaml   # tiny synthetic run
deconv-pipe run configs/cells3d_example.yaml   # real microscopy slice
```

## Adding a new stage (the framework, in 12 lines)

```python
from pydantic import BaseModel
from deconv_pipe.framework import Pipeline, StageInputs, StageOutputs


class MyConfig(BaseModel):
    sigma: float = 1.0


class MyStage:
    name = "my_stage"

    def __init__(self, config: MyConfig) -> None:
        self.config = config

    def run(self, inputs: StageInputs) -> StageOutputs:
        return {"output": some_fn(inputs["input"], self.config.sigma)}


# Compose into a pipeline. The runner benchmarks each stage and writes one
# HDF5 artifact per run with config snapshot, git SHA, timings, and versions.
pipeline = Pipeline(stages=[MyStage(MyConfig())], artifact_path=..., config=...)
pipeline.run({"input": ...})
```

## Design choices (the talkable bits)

| Choice | Why |
|---|---|
| Framework + use case split | Future pipelines (denoising, registration) reuse the runner without copying. Shows API thinking. |
| Pydantic at the boundary only | The runtime trusts its inputs. No validation noise in hot paths. |
| HDF5 with metadata embedded in the same file | One file per run. Easy to copy, ship, audit (config + git SHA + timings + versions). |
| JAX over CuPy or PyTorch | Closest to NumPy syntactically. `jit` and `vmap` are powerful. Transparent CPU/GPU. |
| `jax.lax.fori_loop` for the RL iteration | Keeps the loop inside `jit`. Avoids re-tracing per iteration. |
| Custom regression script (not only `pytest-benchmark` CLI) | Threshold lives in reviewable code (`regression.py`); core logic is a pure function so it is unit-tested. |
| `cells3d` from `skimage.data` | Real microscopy data, no external download in the test path, public domain. |
| One algorithm only (Richardson-Lucy) | Scope discipline. Better to ship one well than two half-done. |
| No DAG runner | A linear list of stages is enough today. Move to a DAG only when a real branch in the pipeline appears. |
| `Stage` Protocol intentionally omits `config` | Mypy treats Protocol attributes as invariant; declaring `config: BaseModel` would force every concrete stage to widen its config type. The convention is documented instead. |

## Performance regression workflow

1. **Benchmark suite** at `benchmarks/test_deconvolve_bench.py` measures the
   `deconvolve` stage at three image sizes (128 × 128, 512 × 512,
   1024 × 1024). JAX is pinned to CPU in `benchmarks/conftest.py` for stable
   numbers across machines and CI.
2. **Baseline** is committed at `benchmarks/baseline.json`. Refresh it
   intentionally with `pytest benchmarks/ --benchmark-json=benchmarks/baseline.json`
   after an optimization PR.
3. **CI gate**: `.github/workflows/ci.yml` runs the benchmark suite on every
   push and PR, then calls
   `python scripts/compare_baseline.py benchmarks/baseline.json benchmarks/current.json`.
   Exit non-zero → CI fails. New benchmarks (not in baseline) are reported but
   never block.
4. **Plot**: `scripts/plot_benchmarks.py` regenerates `docs/perf_baseline.png`
   from one results file, or `docs/perf_history.png` from a folder of saved
   CI artifacts.

The threshold (`+20%`) lives in code at
`src/deconv_pipe/regression.py::DEFAULT_REGRESSION_THRESHOLD` so it shows up in
code review, not buried in a CLI flag.

## Project layout

```
.
├── docs/
│   ├── design.md                 # design document (read first)
│   ├── demo_synthetic.png        # README demo: clean / observed / reconstructed
│   ├── demo_cells3d.png          # README demo: real cells3d run
│   └── perf_baseline.png         # current benchmark chart
├── src/deconv_pipe/
│   ├── framework/                # Stage protocol, Pipeline, artifact, bench
│   ├── stages/                   # load (synthetic + cells3d), psf, degrade,
│   │                             #   deconvolve (RL in JAX), metrics
│   ├── regression.py             # benchmark regression analysis (testable core)
│   ├── config.py                 # top-level pydantic config + YAML loader
│   └── cli.py                    # `deconv-pipe` command
├── tests/                        # 38 unit tests (mypy strict, ruff clean)
├── benchmarks/                   # pytest-benchmark suite + committed baseline
├── scripts/
│   ├── compare_baseline.py       # CLI: regression check (used by CI)
│   ├── plot_benchmarks.py        # CLI: render bar / history charts
│   └── generate_demo_images.py   # CLI: refresh README demo images
├── configs/                      # example YAML pipeline configs
└── .github/workflows/ci.yml      # lint, types, tests, benchmark, regression
```

## Versioning

Semantic Versioning ([SemVer](https://semver.org/spec/v2.0.0.html)).

- `0.0.x` — scaffold and pre-feature work
- `0.1.0` — first end-to-end pipeline run on synthetic data
- `0.2.0` — real-data path (`skimage.data.cells3d`)
- `0.3.0` — performance regression tracking in CI
- `1.0.0` — visual demos in README, design choices section, pre-commit gate ← **current**

See [CHANGELOG.md](CHANGELOG.md) for the full history.

## License

[MIT](LICENSE).

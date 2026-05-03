# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-05-04

### Added
- **Performance regression tracking** — the headline engineering feature.
  - `src/deconv_pipe/regression.py`: testable core. `load_results()`,
    `compare()`, `format_report()` plus a `CompareReport` dataclass.
    Default threshold is `+20%` on mean wall time
    (`DEFAULT_REGRESSION_THRESHOLD = 0.20`); kept in code (not a CLI flag)
    so it shows up in code review.
  - `benchmarks/test_deconvolve_bench.py`: real benchmarks for
    Richardson-Lucy at three image sizes (128×128, 512×512, 1024×1024),
    20 iterations each. JIT compile and first run are warmed up outside the
    timed region; `block_until_ready()` ensures we measure the actual
    JAX computation. JAX is pinned to CPU in `benchmarks/conftest.py` for
    stable numbers.
  - `benchmarks/baseline.json`: committed pytest-benchmark JSON for the
    main branch (M2 Pro, CPU): 11.79 ms / 207.55 ms / 620.59 ms for
    128 / 512 / 1024.
  - `scripts/plot_benchmarks.py`: bar chart for one results file
    (`docs/perf_baseline.png`) or a runtime-over-runs line chart for many.
  - `docs/perf_baseline.png`: current baseline chart, embedded in the
    README.
  - `tests/test_regression.py` (9 tests): no-regression / regression /
    speedup / new benchmark / empty baseline / custom threshold /
    formatter output.
- `matplotlib>=3.8` dev dependency for the plot script.

### Changed
- `scripts/compare_baseline.py` is now a thin CLI wrapper that calls into
  `deconv_pipe.regression`. Same exit codes, same threshold.
- `benchmarks/conftest.py` now pins JAX to CPU at session start.
- README rewritten:
  - Embeds `docs/perf_baseline.png` near the top.
  - New "Performance regression workflow" section explains how the gate
    works end-to-end (suite → baseline → CI → plot).

### Removed
- `benchmarks/test_placeholder.py` — replaced by the real RL benchmarks.

## [0.2.0] - 2026-05-04

### Added
- **Real-data path** — `Cells3dLoadStage` reads one (z, channel) slice from
  `skimage.data.cells3d` (mouse cell fluorescence stack, ~9 MB; downloaded
  on first call via `pooch`). Output is the *observed* image directly
  (no synthetic degradation): float32, normalised to [0, 1].
- `Cells3dLoadConfig` (z_slice, channel) added to the discriminated load
  union in `PipelineConfig`.
- `pooch>=1.8` runtime dependency (required by `skimage.data` to fetch
  sample data).
- `tests/test_load_cells3d.py` (4 tests, marked `slow`): loader output
  shape/dtype/range, validation of bad z/channel, stage smoke test.
- `tests/test_pipeline.py`:
  - `test_synthetic_config_requires_degrade` — pydantic validator rejects
    a synthetic config without a degrade block.
  - `test_cells3d_pipeline_skips_degrade_in_build_stages` — verifies the
    cells3d branch builds 4 stages instead of 5.
  - `test_cells3d_pipeline_end_to_end_writes_artifact` (slow) — full real-
    data run; checks that `metrics` returns NaN when no ground truth.

### Changed
- `PipelineConfig.degrade` is now `DegradeConfig | None` (optional). A
  pydantic `model_validator` enforces that synthetic load requires a
  degrade block. Real-data sources skip the forward model.
- `build_stages` in `cli.py` now dispatches on `load.kind` via a `match`
  statement:
  - synthetic → `load -> psf -> degrade -> deconvolve -> metrics` (5 stages)
  - cells3d   → `load -> psf -> deconvolve -> metrics`             (4 stages)
- `configs/cells3d_example.yaml` rewritten to the new shape (no degrade
  block; new `z_slice` / `channel` fields).
- README status block updated.

## [0.1.0] - 2026-05-04

### Added
- **Framework**
  - `Stage` Protocol (`name` + `run`) with `StageInputs` / `StageOutputs` type aliases.
  - `Pipeline` runner that composes stages, benchmarks each one, and writes one HDF5 artifact.
  - `BenchmarkRecord` and `measure()` context manager for per-stage wall-time capture.
  - `write_artifact()`: HDF5 layout `/data/<stage>/<key>` plus `/metadata/{config_json, git_sha, timings_json, versions_json, run_started_at}`.
- **Stages**
  - `SyntheticLoadStage` — random Gaussian blobs on a dark background (deterministic by seed).
  - `PSFStage` — Gaussian PSF, normalised to sum 1.
  - `DegradeStage` — forward model (FFT convolution + Poisson noise).
  - `RichardsonLucyStage` — JAX-jit'd RL with the iteration loop inside `jax.lax.fori_loop`.
  - `MetricsStage` — PSNR and SSIM against the ground truth (NaN if absent).
- **Config**
  - `PipelineConfig` (pydantic) with discriminated `load` union (synthetic only in v0.1.0; cells3d lands in v0.2.0).
  - `load_config(path)` YAML loader that validates at the boundary.
- **CLI**
  - `deconv-pipe run <config.yaml>` now runs the full pipeline and writes an artifact.
- **Tests** (22 total)
  - PSF normalisation and symmetry, plus a `hypothesis` property test over sigma.
  - Degrade shape/dtype/determinism + end-to-end stage chaining.
  - Richardson-Lucy shape and a recovery test that asserts PSNR > 25 dB on synthetic data.
  - Metrics behaviour for perfect, noisy, and missing-ground-truth cases.
  - HDF5 artifact round-trip (data + metadata).
  - End-to-end pipeline test that asserts all 5 stages produced data and PSNR is finite.
- **Configs**: `configs/synthetic_small.yaml` for quick smoke runs.

### Changed
- `Stage` Protocol no longer declares `config` as a required attribute. The
  `config` attribute is still a convention on every concrete stage, but is not
  part of the Protocol because mypy treats Protocol attributes as invariant —
  declaring it would force every concrete stage to widen its config type to
  `BaseModel` and lose specificity. See `framework/stage.py` docstring.

## [0.0.1] - 2026-05-03

### Added
- Initial repository scaffold.
- Project metadata in `pyproject.toml` with the `hatchling` build backend.
- Source layout under `src/deconv_pipe/` with `framework/` and `stages/` subpackages.
- CLI entry point `deconv-pipe` (stub: `version` and `run` commands).
- Test scaffold under `tests/` with a smoke test for package import and version.
- Benchmark scaffold under `benchmarks/` with a placeholder benchmark and an empty baseline.
- Tooling configuration: `ruff` (lint + format), `mypy --strict`, `pytest`,
  `pytest-benchmark`, `hypothesis`, `pre-commit`.
- GitHub Actions CI workflow: lint → type-check → test → benchmark → upload results.
- Regression-check script at `scripts/compare_baseline.py` (compares current vs baseline,
  fails on > 20% slowdown).
- Example pipeline config at `configs/cells3d_example.yaml`.
- Design document at [`docs/design.md`](docs/design.md).
- This changelog.
- MIT license.

[Unreleased]: https://github.com/alireza/deconv-pipe/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/alireza/deconv-pipe/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/alireza/deconv-pipe/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/alireza/deconv-pipe/compare/v0.0.1...v0.1.0
[0.0.1]: https://github.com/alireza/deconv-pipe/releases/tag/v0.0.1

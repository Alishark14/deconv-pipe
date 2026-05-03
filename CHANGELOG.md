# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/alireza/deconv-pipe/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/alireza/deconv-pipe/compare/v0.0.1...v0.1.0
[0.0.1]: https://github.com/alireza/deconv-pipe/releases/tag/v0.0.1

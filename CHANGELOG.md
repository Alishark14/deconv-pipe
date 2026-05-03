# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/alireza/deconv-pipe/compare/v0.0.1...HEAD
[0.0.1]: https://github.com/alireza/deconv-pipe/releases/tag/v0.0.1

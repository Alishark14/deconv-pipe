# deconv-pipe

A small typed pipeline framework for image processing, with a microscopy
deconvolution example built on top of it.

> **Status:** v0.1.0 — first end-to-end pipeline runs on synthetic data.
> Real-data (`cells3d`) lands in v0.2.0 and CI performance regression tracking
> in v0.3.0. See [docs/design.md](docs/design.md) for the full design and
> [CHANGELOG.md](CHANGELOG.md) for the version history.

## What it is

- A framework where every pipeline stage has the same shape: pydantic config and
  a typed `run` method.
- A pipeline runner that composes stages, benchmarks each one, and writes one
  HDF5 artifact per run with full metadata (config snapshot, git SHA, per-stage
  timings, library versions).
- Performance regression tracking in CI: every PR runs benchmarks and the build
  fails if any kernel is more than 20% slower than the committed baseline.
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
```

## Project layout

```
.
├── docs/design.md               # design document (read first)
├── src/deconv_pipe/
│   ├── framework/               # reusable pipeline parts
│   ├── stages/                  # deconvolution-specific stages
│   └── cli.py                   # `deconv-pipe` command
├── tests/                       # unit tests
├── benchmarks/                  # pytest-benchmark suite + baseline
├── scripts/                     # tooling (regression check, plots)
├── configs/                     # example YAML pipeline configs
└── .github/workflows/ci.yml     # lint, type-check, test, benchmark
```

## Versioning

This project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

- `0.0.x` — scaffold and pre-feature work
- `0.1.0` — first end-to-end pipeline run
- `0.2.0` — real-data pipeline (`cells3d`)
- `0.3.0` — performance regression tracking in CI
- `1.0.0` — polished, ready to demo

See [CHANGELOG.md](CHANGELOG.md) for the full history.

## License

[MIT](LICENSE).

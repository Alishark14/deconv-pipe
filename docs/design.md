# Design: `deconv-pipe`

## Purpose of this document

This document locks the design before implementation. It is the reference during the weekend, and the script for explaining the project in the interview.

If a new section is added later, it is written down here first.

## Problem

Image processing pipelines in scientific computing tend to grow without a shared shape. Stages are added one by one. Configuration is scattered across scripts. There is no standard place where outputs and metadata go. Performance silently regresses across commits.

This project is a small Python framework that gives every stage of an imaging pipeline the same shape, plus one realistic example use case (microscopy deconvolution) that uses the framework end-to-end.

## Goals

- Every pipeline stage has a single, predictable shape.
- Every run produces a reproducible HDF5 artifact with full metadata (config snapshot, git SHA, per-stage timings, library versions).
- Performance is tracked across commits in CI. A regression fails the build.
- The example pipeline runs on a real public microscopy dataset, not only synthetic data.
- The whole codebase is small enough that one engineer can understand every line.

## Non-goals

These are out of scope on purpose. Listing them tells the reader what we deliberately decided not to build.

- Distributed execution across machines.
- A full DAG runner with retries and caching (Prefect / Dagster territory).
- Real-time or streaming pipelines.
- Multiple deconvolution algorithms. Richardson-Lucy is enough for the example.
- 3D and multi-channel processing.
- A user interface or web dashboard.

## Architecture overview

The codebase splits into two layers:

```
deconv_pipe.framework      — reusable, no domain knowledge
deconv_pipe.stages         — deconvolution-specific, uses the framework
```

This split is the key design choice. The framework can host other pipelines later (denoising, registration, segmentation) without changing the runner.

## The framework

### Stage protocol

```python
class Stage(Protocol):
    name: str
    config: BaseModel

    def run(self, inputs: StageInputs) -> StageOutputs: ...
```

`StageInputs` and `StageOutputs` are aliases over `dict[str, np.ndarray | jax.Array | float | int | str]`. Each concrete stage declares which keys it reads and which keys it writes in its docstring. The framework does not enforce key contracts at runtime — small framework, low ceremony.

### Pipeline runner

```python
class Pipeline:
    stages: list[Stage]
    artifact_path: Path

    def run(self, initial: StageInputs) -> Artifact: ...
```

Behavior, in order:

1. For each stage in `stages`:
   1. Open a benchmark context (wall time).
   2. Call `stage.run(current_inputs)`.
   3. Update `current_inputs` with the stage's outputs.
   4. Append a per-stage record (name, config, timing) to the run metadata.
2. Write all outputs and metadata to one HDF5 file at `artifact_path`.

### Artifact layout

One HDF5 file per pipeline run.

```
/data/
    /load/image
    /psf/kernel
    /deconvolve/image
    /metrics/psnr          (scalar)
/metadata/
    config_json
    git_sha
    timings_json
    versions_json          (Python, JAX, numpy, h5py, OS)
```

Why this layout:

- One file per run is easy to copy, ship, and audit.
- Outputs grouped by stage. Easy to load only the output you need.
- Metadata is a sibling group, not mixed in with arrays. Easy to scan across many runs.

### Benchmark context manager

```python
@contextmanager
def measure(name: str) -> Iterator[BenchmarkRecord]: ...
```

Used by the runner around each stage. Also usable directly in tests when an extra timing is needed.

## The example use case: microscopy deconvolution

### Pipeline

```
load           cells3d.tiff or skimage.data.cells3d
    ↓
psf            Gaussian PSF (sigma from config)
    ↓
deconvolve     Richardson-Lucy in JAX (jit, GPU)
    ↓
metrics        PSNR / SSIM (only when ground truth is available)
    ↓
artifact       HDF5 + metadata
```

### Algorithm: Richardson-Lucy

Richardson-Lucy is an iterative deconvolution method. Each iteration multiplicatively updates the current estimate so that re-blurring the estimate matches the observed image more closely.

One iteration:

```
estimate_{k+1} = estimate_k * conv( observed / conv(estimate_k, psf), flip(psf) )
```

Implementation notes:

- Written in JAX, wrapped in `jit`.
- Convolution via `jax.scipy.signal.fftconvolve` for large kernels.
- The whole iteration loop is inside `jit` via `jax.lax.fori_loop`. This avoids Python-loop overhead and re-tracing per iteration.
- The number of iterations comes from the config. No early stop on convergence — keeps benchmarks deterministic.

Why Richardson-Lucy:

- Standard in fluorescence microscopy. Recognizable in interview.
- Numerically simple. Easy to verify with a synthetic forward model.
- Well-suited to GPU acceleration.

Why not also Wiener:

- Cut for time. Wiener would add a one-line baseline but little engineering value. Better to spend the time on the framework and the regression tracking.

### Real data: `skimage.data.cells3d`

A 3D mouse-cell fluorescence stack distributed with `scikit-image` (~9 MB). The example pipeline operates on one 2D slice.

Reasons:

- Real microscopy data, not synthetic.
- No download step needed. Ships with `scikit-image`.
- Public domain, no licensing concerns.
- Small enough to run in CI.

For the synthetic evaluation path (used in tests), we generate a clean image, apply the forward model (PSF convolution + Poisson noise), and check that Richardson-Lucy recovers it above a PSNR threshold.

## Configuration

All configuration lives in YAML files and is parsed with pydantic. Validation runs at the boundary (the CLI). The rest of the code can trust its inputs.

```python
class PSFConfig(BaseModel):
    kind: Literal["gaussian"] = "gaussian"
    sigma: PositiveFloat = 2.0
    size: PositiveInt = 31

class DeconvolveConfig(BaseModel):
    iterations: PositiveInt = 30

class LoadConfig(BaseModel):
    source: Literal["cells3d", "tiff"]
    path: Path | None = None        # required if source == "tiff"
    slice_index: int | None = None  # for 3D inputs

class PipelineConfig(BaseModel):
    seed: int = 42
    load: LoadConfig
    psf: PSFConfig
    deconvolve: DeconvolveConfig
    output: Path
```

## I/O

Reading:

- TIFF via `tifffile`.
- `cells3d` directly from `skimage.data`.

Writing:

- One HDF5 file per pipeline run.
- Metadata stored as JSON-encoded string datasets inside the same HDF5 file. One run = one file. No sidecar files.

## Performance regression tracking (main feature)

This is the feature that makes the project memorable. The job description lists *"benchmarking and performance regression tracking"* as a bonus skill. Most portfolio projects do not build it.

### Local

- `benchmarks/test_benchmarks.py` uses `pytest-benchmark` to measure the `deconvolve` stage at three image sizes: 128×128, 512×512, 1024×1024.
- Run locally with `pytest benchmarks/ --benchmark-json=current.json`.

### Baseline

- `benchmarks/baseline.json` is committed to the repo. It is the latest known-good result for the main branch.
- Updated manually after intentional optimization PRs (with a note in the PR description).

### CI comparison

- `scripts/compare_baseline.py` reads two JSON files and exits non-zero if any benchmark is more than +20% slower (mean wall time).
- The threshold is hard-coded in the script, not in CLI flags, so it is reviewable in code review.

### Runtime history plot

- `scripts/plot_benchmarks.py` reads the trail of saved CI artifacts and produces a per-commit runtime PNG.
- The plot is committed under `docs/perf_history.png` and embedded at the top of the README.

### What this answers in interview

> *"How do you stop the imaging pipeline from getting slower over time?"*
>
> *"I built a benchmark harness that runs in CI on every PR, compares against a committed baseline, and fails the build if any kernel is more than 20% slower. The plot of runtime per commit is in the README."*

## Testing strategy

| Layer | What we test | How |
|---|---|---|
| Framework | Stage protocol contract, Pipeline composition, Artifact round-trip | Unit tests with fake stages |
| Stages | Each stage produces correct shape and dtype | Unit tests with small inputs |
| Algorithm | Richardson-Lucy recovers a known image above PSNR threshold | End-to-end test with the synthetic forward model |
| Config | Bad YAML rejected with clear pydantic errors | Parametric tests over good and bad configs |
| Property | PSF normalizes to ~1 for any sigma | `hypothesis` |

Coverage target: above 80% on `framework/`, above 70% on `stages/`. Not a hard CI gate, just a number tracked in the README.

## CI strategy

A single GitHub Actions workflow runs on push and PR:

1. `ruff check` and `ruff format --check`
2. `mypy --strict src/`
3. `pytest tests/` with coverage
4. `pytest benchmarks/ --benchmark-json=current.json`
5. `python scripts/compare_baseline.py benchmarks/baseline.json current.json`
6. Upload `current.json` as a CI artifact

Matrix: Python 3.12 only (one row, keep CI fast). No GPU in CI — benchmarks run on CPU. Local GPU runs are tracked separately and not part of the regression gate.

## Design choices (the interview crib sheet)

| Choice | Why |
|---|---|
| Framework + use case split | Future pipelines (denoising, registration) reuse the runner without copying. Shows API thinking. |
| Pydantic only at the boundary | The runtime code trusts its inputs. No validation noise in hot paths. |
| HDF5 with metadata embedded in the same file | One file per run. Easy to copy, ship, and audit. |
| JAX over CuPy or PyTorch | Closest to NumPy syntactically. `jit` and `vmap` are powerful. Transparent CPU/GPU. |
| `jax.lax.fori_loop` for the iteration loop | Keeps the loop inside `jit`. Avoids re-tracing per iteration. |
| Custom regression script (not only `pytest-benchmark` CLI) | Shows the candidate can write small tooling. The threshold lives in reviewable code. |
| `cells3d` from `skimage.data` | Real microscopy data, no download, no licensing concerns, small enough for CI. |
| One algorithm only | Scope discipline. Better to ship one thing well than two half-done. |
| No DAG runner | A linear list of stages is enough for this project. Move to a DAG only when a real branch in the pipeline appears. |
| Single Python version in CI | Keeps CI fast. The project targets one production version, not a library matrix. |

## Out of scope, and why

- **Wiener filter** — would add little to the design story.
- **3D or multi-channel** — multiplies edge cases without adding engineering insight.
- **Real-time / streaming** — different problem class.
- **Distributed execution** — needs infrastructure decisions that would distract from the polish.
- **Web UI** — not what the JD asks for.

## Future work

Notes for the README "Future work" section. Not built in this iteration.

- Add a denoising stage in front of deconvolve and benchmark the combined pipeline.
- Add a second algorithm (Wiener or unrolled neural network) to compare quality and runtime.
- Move from a linear list of stages to a DAG when a branching use case appears.
- Deterministic mode that hashes inputs and configs and refuses to overwrite an existing artifact with a different hash.
- A GPU benchmark row in CI using a self-hosted runner.

## Time budget

Total: about 16 hours across one weekend.

| When | Hours | What |
|---|---|---|
| Friday evening | 2 | Repo scaffold: `pyproject.toml`, ruff, mypy, pre-commit, CI skeleton, README outline |
| Saturday morning | 4 | Framework: Stage protocol, Pipeline runner, HDF5 artifact writer with metadata + git SHA, framework tests |
| Saturday afternoon | 4 | Stages: cells3d loader, PSF, Richardson-Lucy in JAX (CPU + GPU), metrics |
| Sunday morning | 3 | Performance regression tracking: pytest-benchmark, baseline JSON, CI comparison script, runtime plot |
| Sunday afternoon | 3 | Pydantic config + CLI, README "Design choices" section, push, verify CI green |

If a section runs over its budget, drop a non-goal first. Do not extend the deadline.

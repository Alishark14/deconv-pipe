"""End-to-end pipeline tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import h5py
import jax
import pytest

from deconv_pipe.cli import build_stages
from deconv_pipe.config import PipelineConfig, load_config
from deconv_pipe.framework import Pipeline
from deconv_pipe.stages import (
    Cells3dLoadConfig,
    DeconvolveConfig,
    DegradeConfig,
    MetricsConfig,
    PSFConfig,
    SyntheticLoadConfig,
)


@pytest.fixture(scope="module", autouse=True)
def jax_cpu() -> None:
    jax.config.update("jax_platform_name", "cpu")


def make_tiny_config(output: Path) -> PipelineConfig:
    return PipelineConfig(
        seed=0,
        load=SyntheticLoadConfig(size=64, n_blobs=8, blob_sigma=2.0, seed=0),
        psf=PSFConfig(sigma=1.5, size=9),
        degrade=DegradeConfig(poisson_scale=300.0, seed=0),
        deconvolve=DeconvolveConfig(iterations=10),
        metrics=MetricsConfig(),
        output=output,
    )


def test_pipeline_end_to_end_writes_full_artifact(tmp_path: Path) -> None:
    config = make_tiny_config(tmp_path / "run.h5")
    stages = build_stages(config)
    pipeline = Pipeline(stages=stages, artifact_path=config.output, config=config)

    artifact_path = pipeline.run()
    assert artifact_path == config.output
    assert artifact_path.exists()

    with h5py.File(artifact_path, "r") as f:
        # All five stages produced data.
        assert set(f["data"].keys()) == {"load", "psf", "degrade", "deconvolve", "metrics"}

        psnr = float(f["data/metrics/psnr"][()])
        assert not math.isnan(psnr)
        assert psnr > 15.0  # tiny image, generous threshold

        timings = json.loads(f["metadata/timings_json"][()].decode())
        assert [t["name"] for t in timings] == [
            "load",
            "psf",
            "degrade",
            "deconvolve",
            "metrics",
        ]
        for t in timings:
            assert t["wall_seconds"] >= 0.0


def test_load_config_parses_synthetic_small(tmp_path: Path) -> None:
    repo_root = Path(__file__).parent.parent
    config_path = repo_root / "configs" / "synthetic_small.yaml"
    config = load_config(config_path)
    assert config.load.kind == "synthetic"
    assert config.deconvolve.iterations == 20


def test_load_config_rejects_bad_yaml(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("not_a_mapping: [1, 2, 3]\nload: {}\n")  # missing required fields
    with pytest.raises(Exception):  # noqa: B017, PT011
        load_config(bad)


def test_synthetic_config_requires_degrade() -> None:
    """The model_validator must reject a synthetic load without a degrade block."""
    with pytest.raises(Exception, match="degrade"):
        PipelineConfig(
            seed=0,
            load=SyntheticLoadConfig(size=32),
            psf=PSFConfig(sigma=1.0, size=5),
            degrade=None,
            deconvolve=DeconvolveConfig(iterations=2),
            output=Path("/tmp/should_not_run.h5"),
        )


def test_cells3d_pipeline_skips_degrade_in_build_stages() -> None:
    """Cells3d builds 4 stages (no degrade); synthetic builds 5."""
    cells3d_config = PipelineConfig(
        seed=0,
        load=Cells3dLoadConfig(z_slice=30, channel=1),
        psf=PSFConfig(sigma=2.0, size=11),
        degrade=None,  # not required for cells3d
        deconvolve=DeconvolveConfig(iterations=2),
        output=Path("/tmp/cells3d.h5"),
    )
    stage_names = [s.name for s in build_stages(cells3d_config)]
    assert stage_names == ["load", "psf", "deconvolve", "metrics"]


@pytest.mark.slow
def test_cells3d_pipeline_end_to_end_writes_artifact(tmp_path: Path) -> None:
    """Real-data end-to-end: load cells3d, run RL, write artifact. Metrics are NaN."""
    config = PipelineConfig(
        seed=0,
        load=Cells3dLoadConfig(z_slice=30, channel=1),
        psf=PSFConfig(sigma=2.0, size=15),
        degrade=None,
        deconvolve=DeconvolveConfig(iterations=15),
        output=tmp_path / "cells3d.h5",
    )
    stages = build_stages(config)
    pipeline = Pipeline(stages=stages, artifact_path=config.output, config=config)
    artifact_path = pipeline.run()

    assert artifact_path.exists()
    with h5py.File(artifact_path, "r") as f:
        assert set(f["data"].keys()) == {"load", "psf", "deconvolve", "metrics"}
        observed = f["data/load/observed"][...]
        reconstructed = f["data/deconvolve/reconstructed"][...]
        assert observed.shape == (256, 256)
        assert reconstructed.shape == (256, 256)
        # No ground truth → metrics return NaN.
        assert math.isnan(float(f["data/metrics/psnr"][()]))
        assert math.isnan(float(f["data/metrics/ssim"][()]))

"""Tests for the Richardson-Lucy deconvolution stage."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deconv_pipe.stages import (
    DeconvolveConfig,
    DegradeConfig,
    PSFConfig,
    RichardsonLucyStage,
    SyntheticLoadConfig,
    degrade,
    gaussian_psf,
    richardson_lucy,
    synthetic_image,
)
from deconv_pipe.stages.metrics import compute_metrics


@pytest.fixture(scope="module")
def jax_cpu() -> None:
    """Force JAX onto CPU for deterministic test runs."""
    jax.config.update("jax_platform_name", "cpu")


def test_richardson_lucy_returns_correct_shape_and_dtype(jax_cpu: None) -> None:
    observed = jnp.ones((32, 32), dtype=jnp.float32) * 0.5
    psf = jnp.asarray(gaussian_psf(sigma=1.0, size=7))
    out = richardson_lucy(observed, psf, iterations=5)
    assert out.shape == (32, 32)
    assert out.dtype == jnp.float32


def test_richardson_lucy_recovers_synthetic_image_above_psnr_threshold(
    jax_cpu: None,
) -> None:
    """End-to-end: clean -> degrade -> RL should beat the degraded image's PSNR."""
    cfg_load = SyntheticLoadConfig(size=128, n_blobs=15, blob_sigma=2.0, seed=0)
    cfg_psf = PSFConfig(sigma=1.5, size=11)
    cfg_degrade = DegradeConfig(poisson_scale=500.0, seed=0)
    cfg_decon = DeconvolveConfig(iterations=40)

    clean = synthetic_image(
        size=cfg_load.size,
        n_blobs=cfg_load.n_blobs,
        blob_sigma=cfg_load.blob_sigma,
        seed=cfg_load.seed,
    )
    psf = gaussian_psf(sigma=cfg_psf.sigma, size=cfg_psf.size)
    observed = degrade(
        clean=clean,
        psf=psf,
        poisson_scale=cfg_degrade.poisson_scale,
        seed=cfg_degrade.seed,
    )

    reconstructed = np.asarray(
        richardson_lucy(jnp.asarray(observed), jnp.asarray(psf), cfg_decon.iterations)
    )

    psnr_observed, _ = compute_metrics(reconstructed=observed, ground_truth=clean)
    psnr_recon, _ = compute_metrics(reconstructed=reconstructed, ground_truth=clean)

    # The reconstruction should improve PSNR vs. the raw observed image.
    assert psnr_recon > psnr_observed
    assert psnr_recon > 25.0


def test_deconvolve_stage_passes_arrays_through(jax_cpu: None) -> None:
    stage = RichardsonLucyStage(DeconvolveConfig(iterations=3))
    inputs = {
        "observed": np.ones((16, 16), dtype=np.float32) * 0.4,
        "psf": gaussian_psf(sigma=1.0, size=5),
    }
    outputs = stage.run(inputs)
    assert "reconstructed" in outputs
    assert outputs["reconstructed"].shape == (16, 16)
    assert outputs["reconstructed"].dtype == np.float32

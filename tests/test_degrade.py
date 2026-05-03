"""Tests for the degrade stage."""

from __future__ import annotations

import numpy as np

from deconv_pipe.stages import (
    DegradeConfig,
    DegradeStage,
    PSFConfig,
    PSFStage,
    SyntheticLoadConfig,
    SyntheticLoadStage,
    degrade,
    gaussian_psf,
)


def test_degrade_preserves_shape_and_dtype() -> None:
    clean = np.ones((64, 64), dtype=np.float32)
    psf = gaussian_psf(sigma=1.5, size=11)
    observed = degrade(clean=clean, psf=psf, poisson_scale=100.0, seed=0)
    assert observed.shape == clean.shape
    assert observed.dtype == np.float32


def test_degrade_is_deterministic_for_same_seed() -> None:
    clean = np.full((32, 32), 0.5, dtype=np.float32)
    psf = gaussian_psf(sigma=1.0, size=7)
    a = degrade(clean=clean, psf=psf, poisson_scale=50.0, seed=123)
    b = degrade(clean=clean, psf=psf, poisson_scale=50.0, seed=123)
    np.testing.assert_array_equal(a, b)


def test_degrade_stage_end_to_end() -> None:
    load_stage = SyntheticLoadStage(SyntheticLoadConfig(size=64, n_blobs=10))
    psf_stage = PSFStage(PSFConfig(sigma=1.5, size=11))
    degrade_stage = DegradeStage(DegradeConfig(poisson_scale=200.0))

    state = load_stage.run({})
    state.update(psf_stage.run(state))
    state.update(degrade_stage.run(state))

    assert state["observed"].shape == (64, 64)
    # Degraded version differs from the clean ground truth.
    assert not np.array_equal(state["observed"], state["clean"])

"""Tests for PSF generation."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from deconv_pipe.stages import PSFConfig, PSFStage, gaussian_psf


def test_gaussian_psf_normalizes_to_one() -> None:
    psf = gaussian_psf(sigma=2.0, size=31)
    assert psf.shape == (31, 31)
    assert psf.dtype == np.float32
    assert pytest.approx(psf.sum(), rel=1e-5) == 1.0


def test_gaussian_psf_is_symmetric() -> None:
    psf = gaussian_psf(sigma=1.5, size=21)
    np.testing.assert_allclose(psf, psf[::-1, ::-1], atol=1e-6)
    np.testing.assert_allclose(psf, psf.T, atol=1e-6)


def test_gaussian_psf_rejects_even_size() -> None:
    with pytest.raises(ValueError, match="must be odd"):
        gaussian_psf(sigma=1.0, size=10)


@given(
    sigma=st.floats(min_value=0.5, max_value=5.0, allow_nan=False),
    half_size=st.integers(min_value=4, max_value=20),
)
@settings(max_examples=20, deadline=None)
def test_gaussian_psf_normalization_property(sigma: float, half_size: int) -> None:
    """For any reasonable sigma, the PSF must sum to ~1."""
    size = 2 * half_size + 1
    psf = gaussian_psf(sigma=sigma, size=size)
    assert pytest.approx(psf.sum(), rel=1e-4) == 1.0


def test_psf_stage_runs() -> None:
    stage = PSFStage(PSFConfig(sigma=2.0, size=15))
    outputs = stage.run({})
    assert "psf" in outputs
    assert outputs["psf"].shape == (15, 15)

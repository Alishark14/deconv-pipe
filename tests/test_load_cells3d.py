"""Tests for the Cells3d loader.

Marked `slow` because the first call may download ~9 MB from
data.scikit-image.org. Subsequent calls hit the local pooch cache.
"""

from __future__ import annotations

import numpy as np
import pytest

from deconv_pipe.stages import Cells3dLoadConfig, Cells3dLoadStage, load_cells3d_slice

pytestmark = pytest.mark.slow


def test_load_cells3d_slice_returns_normalised_2d_float32() -> None:
    image = load_cells3d_slice(z_slice=30, channel=1)
    assert image.ndim == 2
    assert image.dtype == np.float32
    assert image.shape == (256, 256)
    assert image.min() >= 0.0
    assert image.max() == pytest.approx(1.0, abs=1e-6)


def test_load_cells3d_slice_rejects_out_of_range_z() -> None:
    with pytest.raises(ValueError, match="z_slice must be in"):
        load_cells3d_slice(z_slice=999, channel=1)


def test_load_cells3d_slice_rejects_invalid_channel() -> None:
    with pytest.raises(ValueError, match="channel must be 0"):
        load_cells3d_slice(z_slice=30, channel=5)


def test_cells3d_stage_runs_and_outputs_observed() -> None:
    stage = Cells3dLoadStage(Cells3dLoadConfig(z_slice=30, channel=1))
    out = stage.run({})
    assert "observed" in out
    assert out["observed"].shape == (256, 256)
    assert out["observed"].dtype == np.float32

"""PSF (point spread function) generation.

Inputs:  none
Outputs: {"psf": np.ndarray, shape (size, size), float32, sum == 1}
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, PositiveFloat, PositiveInt

from deconv_pipe.framework import StageInputs, StageOutputs


class PSFConfig(BaseModel):
    """Config for the PSF stage."""

    kind: Literal["gaussian"] = "gaussian"
    sigma: PositiveFloat = 2.0
    size: PositiveInt = 31


def gaussian_psf(sigma: float, size: int) -> np.ndarray:
    """Return a 2D Gaussian PSF, normalized so it sums to 1."""
    if size % 2 == 0:
        raise ValueError(f"PSF size must be odd, got {size}")
    half = size // 2
    coords = np.arange(-half, half + 1, dtype=np.float64)
    x, y = np.meshgrid(coords, coords)
    psf = np.exp(-(x**2 + y**2) / (2.0 * sigma**2))
    psf /= psf.sum()
    return psf.astype(np.float32)


class PSFStage:
    """Stage that produces a Gaussian PSF kernel."""

    name = "psf"

    def __init__(self, config: PSFConfig) -> None:
        self.config = config

    def run(self, inputs: StageInputs) -> StageOutputs:
        psf = gaussian_psf(self.config.sigma, self.config.size)
        return {"psf": psf}

"""Degrade stage: forward model for synthetic evaluation.

Convolves the clean image with the PSF, then adds Poisson noise scaled by
`poisson_scale` (counts/pixel at unit intensity). Higher scale = lower noise.

Inputs:  {"clean": ndarray, "psf": ndarray}
Outputs: {"observed": ndarray (same shape as clean), float32}
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, PositiveFloat
from scipy.signal import fftconvolve

from deconv_pipe.framework import StageInputs, StageOutputs


class DegradeConfig(BaseModel):
    """Config for the synthetic degradation stage."""

    poisson_scale: PositiveFloat = 100.0
    seed: int = 42


def degrade(
    clean: np.ndarray,
    psf: np.ndarray,
    poisson_scale: float,
    seed: int,
) -> np.ndarray:
    """Apply blur + Poisson noise. Returns float32 image of the same shape as `clean`."""
    blurred = fftconvolve(clean, psf, mode="same")
    blurred = np.clip(blurred, 0.0, None)
    rng = np.random.default_rng(seed)
    noisy_counts = rng.poisson(blurred * poisson_scale)
    observed: np.ndarray = np.asarray(noisy_counts / poisson_scale, dtype=np.float32)
    return observed


class DegradeStage:
    """Forward-model stage. Only meaningful for synthetic evaluation."""

    name = "degrade"

    def __init__(self, config: DegradeConfig) -> None:
        self.config = config

    def run(self, inputs: StageInputs) -> StageOutputs:
        clean = inputs["clean"]
        psf = inputs["psf"]
        observed = degrade(
            clean=np.asarray(clean, dtype=np.float32),
            psf=np.asarray(psf, dtype=np.float32),
            poisson_scale=self.config.poisson_scale,
            seed=self.config.seed,
        )
        return {"observed": observed}

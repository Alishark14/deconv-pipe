"""Metrics stage: PSNR and SSIM against ground truth, when available.

Inputs:  {"reconstructed": ndarray, optional "ground_truth": ndarray}
Outputs: {"psnr": float, "ssim": float}  (NaN if no ground truth)
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from deconv_pipe.framework import StageInputs, StageOutputs


class MetricsConfig(BaseModel):
    """Config for the metrics stage. No options yet, but reserved."""


def compute_metrics(reconstructed: np.ndarray, ground_truth: np.ndarray) -> tuple[float, float]:
    """Return (PSNR, SSIM) of `reconstructed` against `ground_truth`."""
    data_range = float(ground_truth.max() - ground_truth.min())
    if data_range == 0.0:
        return (math.inf, 1.0)
    psnr = peak_signal_noise_ratio(  # type: ignore[no-untyped-call]
        ground_truth, reconstructed, data_range=data_range
    )
    ssim = structural_similarity(  # type: ignore[no-untyped-call]
        ground_truth, reconstructed, data_range=data_range
    )
    return (float(psnr), float(ssim))


class MetricsStage:
    """Stage that compares the reconstructed image to the ground truth."""

    name = "metrics"

    def __init__(self, config: MetricsConfig) -> None:
        self.config = config

    def run(self, inputs: StageInputs) -> StageOutputs:
        reconstructed = np.asarray(inputs["reconstructed"], dtype=np.float32)
        ground_truth = inputs.get("ground_truth")
        if ground_truth is None:
            return {"psnr": math.nan, "ssim": math.nan}
        psnr, ssim = compute_metrics(
            reconstructed=reconstructed,
            ground_truth=np.asarray(ground_truth, dtype=np.float32),
        )
        return {"psnr": psnr, "ssim": ssim}

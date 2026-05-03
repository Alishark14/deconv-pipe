"""Tests for the metrics stage."""

from __future__ import annotations

import math

import numpy as np

from deconv_pipe.stages import MetricsConfig, MetricsStage, compute_metrics


def test_compute_metrics_perfect_reconstruction_is_high_psnr() -> None:
    image = np.random.default_rng(0).random((64, 64)).astype(np.float32)
    psnr, ssim = compute_metrics(reconstructed=image, ground_truth=image)
    assert math.isinf(psnr) or psnr > 100.0
    assert pytest_approx_equal(ssim, 1.0, tol=1e-6)


def test_compute_metrics_noisy_reconstruction_is_low_psnr() -> None:
    rng = np.random.default_rng(0)
    truth = rng.random((64, 64)).astype(np.float32)
    noisy = truth + rng.normal(0.0, 0.5, size=truth.shape).astype(np.float32)
    psnr, _ = compute_metrics(reconstructed=noisy, ground_truth=truth)
    assert psnr < 25.0


def test_metrics_stage_returns_nan_when_no_ground_truth() -> None:
    stage = MetricsStage(MetricsConfig())
    out = stage.run({"reconstructed": np.zeros((8, 8), dtype=np.float32)})
    assert math.isnan(out["psnr"])
    assert math.isnan(out["ssim"])


def pytest_approx_equal(actual: float, expected: float, tol: float) -> bool:
    return abs(actual - expected) <= tol

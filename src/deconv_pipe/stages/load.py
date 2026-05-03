"""Load stage: produces a clean image plus a ground-truth copy.

For v0.1.0 this only supports the synthetic source: a sparse field of Gaussian
blobs on a dark background. Real-data sources (e.g. cells3d) land in v0.2.0.

Outputs:
    {"clean": np.ndarray (H, W) float32, "ground_truth": np.ndarray (H, W) float32}
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, PositiveInt

from deconv_pipe.framework import StageInputs, StageOutputs


class SyntheticLoadConfig(BaseModel):
    """Generate a synthetic image: random Gaussian blobs on a dark background."""

    kind: Literal["synthetic"] = "synthetic"
    size: PositiveInt = 256
    n_blobs: PositiveInt = 40
    blob_sigma: float = 3.0
    seed: int = 42


def synthetic_image(size: int, n_blobs: int, blob_sigma: float, seed: int) -> np.ndarray:
    """Render `n_blobs` Gaussian blobs at random positions inside a (size, size) image."""
    rng = np.random.default_rng(seed)
    image = np.zeros((size, size), dtype=np.float32)

    half = max(int(blob_sigma * 4), 5)
    coords = np.arange(-half, half + 1, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(coords, coords)
    blob_kernel = np.exp(-(grid_x**2 + grid_y**2) / (2.0 * blob_sigma**2)).astype(np.float32)

    margin = half + 1
    for _ in range(n_blobs):
        cx = int(rng.integers(margin, size - margin))
        cy = int(rng.integers(margin, size - margin))
        amplitude = float(rng.uniform(0.5, 1.0))
        image[cy - half : cy + half + 1, cx - half : cx + half + 1] += amplitude * blob_kernel

    image = np.clip(image, 0.0, 1.0)
    return image


class SyntheticLoadStage:
    """Stage that produces a synthetic clean image plus ground truth."""

    name = "load"

    def __init__(self, config: SyntheticLoadConfig) -> None:
        self.config = config

    def run(self, inputs: StageInputs) -> StageOutputs:
        image = synthetic_image(
            size=self.config.size,
            n_blobs=self.config.n_blobs,
            blob_sigma=self.config.blob_sigma,
            seed=self.config.seed,
        )
        return {"clean": image, "ground_truth": image.copy()}

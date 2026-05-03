"""Load stages: produce the input image for the rest of the pipeline.

Two sources are supported:

- `SyntheticLoadStage` — generates a clean image (random Gaussian blobs) and
  a ground-truth copy. Used for synthetic evaluation, where downstream
  `degrade` simulates the forward model and `metrics` compares against the
  ground truth.

  Outputs: {"clean": ndarray (H, W) float32, "ground_truth": ndarray (H, W) float32}

- `Cells3dLoadStage` — reads one (z, channel) slice from the real
  `skimage.data.cells3d` mouse-cell fluorescence stack. The image is
  already blurred by the microscope's PSF and noisy, so it is the *observed*
  image directly. There is no ground truth — `metrics` returns NaN.

  Outputs: {"observed": ndarray (H, W) float32}
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, NonNegativeInt, PositiveInt

from deconv_pipe.framework import StageInputs, StageOutputs


class SyntheticLoadConfig(BaseModel):
    """Generate a synthetic image: random Gaussian blobs on a dark background."""

    kind: Literal["synthetic"] = "synthetic"
    size: PositiveInt = 256
    n_blobs: PositiveInt = 40
    blob_sigma: float = 3.0
    seed: int = 42


class Cells3dLoadConfig(BaseModel):
    """Load one slice from `skimage.data.cells3d` (mouse cell fluorescence)."""

    kind: Literal["cells3d"] = "cells3d"
    z_slice: NonNegativeInt = 30  # middle of the 60-plane stack
    channel: Literal[0, 1] = 1  # 0 = membrane, 1 = nuclei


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


def load_cells3d_slice(z_slice: int, channel: int) -> np.ndarray:
    """Return a 2D float32 image normalised to [0, 1] from the cells3d stack."""
    from skimage.data import cells3d  # imported lazily; first call may download

    stack: np.ndarray = cells3d()  # type: ignore[no-untyped-call]  # (60, 2, 256, 256) uint16
    if not 0 <= z_slice < stack.shape[0]:
        raise ValueError(f"z_slice must be in [0, {stack.shape[0]}), got {z_slice}")
    if channel not in (0, 1):
        raise ValueError(f"channel must be 0 (membrane) or 1 (nuclei), got {channel}")

    plane = stack[z_slice, channel].astype(np.float32)
    peak = float(plane.max())
    if peak > 0.0:
        plane /= peak
    return np.asarray(plane, dtype=np.float32)


class Cells3dLoadStage:
    """Stage that loads one real microscopy slice from `skimage.data.cells3d`."""

    name = "load"

    def __init__(self, config: Cells3dLoadConfig) -> None:
        self.config = config

    def run(self, inputs: StageInputs) -> StageOutputs:
        image = load_cells3d_slice(z_slice=self.config.z_slice, channel=self.config.channel)
        return {"observed": image}

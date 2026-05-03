"""Benchmark Richardson-Lucy deconvolution at three image sizes.

Each benchmark:
- Builds a synthetic image and Gaussian PSF.
- Warms up JAX (JIT compile + first run) outside the timed region.
- Times one 20-iteration RL run, calling `block_until_ready()` so we measure
  the actual computation, not just the dispatch.

JAX is pinned to CPU in `conftest.py` for stable numbers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
import pytest

from deconv_pipe.stages import gaussian_psf, richardson_lucy, synthetic_image

if TYPE_CHECKING:
    from pytest_benchmark.fixture import BenchmarkFixture

ITERATIONS = 20


@pytest.mark.parametrize("size", [128, 512, 1024])
def test_richardson_lucy_runtime(benchmark: BenchmarkFixture, size: int) -> None:
    image = synthetic_image(size=size, n_blobs=20, blob_sigma=2.0, seed=0)
    psf = gaussian_psf(sigma=1.5, size=15)

    image_jax = jnp.asarray(image)
    psf_jax = jnp.asarray(psf)

    # Warm-up: trigger JIT compile + first run, blocking until done.
    warmup = richardson_lucy(image_jax, psf_jax, ITERATIONS)
    warmup.block_until_ready()

    def run() -> None:
        result = richardson_lucy(image_jax, psf_jax, ITERATIONS)
        result.block_until_ready()

    benchmark(run)

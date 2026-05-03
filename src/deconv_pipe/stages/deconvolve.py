"""Richardson-Lucy deconvolution in JAX.

The whole iteration loop is inside `jit` via `jax.lax.fori_loop`. This avoids
re-tracing per iteration and keeps the loop on-device.

Inputs:  {"observed": ndarray, "psf": ndarray}
Outputs: {"reconstructed": ndarray (same shape as observed), float32}
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.signal import fftconvolve as jax_fftconvolve
from pydantic import BaseModel, PositiveInt

from deconv_pipe.framework import StageInputs, StageOutputs

_EPS = 1e-12


def _rl_step(
    estimate: jax.Array,
    observed: jax.Array,
    psf: jax.Array,
    psf_flip: jax.Array,
) -> jax.Array:
    """One Richardson-Lucy multiplicative update."""
    blurred = jax_fftconvolve(estimate, psf, mode="same")
    blurred = jnp.maximum(blurred, _EPS)
    ratio = observed / blurred
    correction = jax_fftconvolve(ratio, psf_flip, mode="same")
    return estimate * correction


@partial(jax.jit, static_argnames=("iterations",))
def richardson_lucy(
    observed: jax.Array,
    psf: jax.Array,
    iterations: int,
) -> jax.Array:
    """Run `iterations` of Richardson-Lucy. Returns the final estimate."""
    psf_flip = jnp.flip(psf)
    initial_value = jnp.mean(observed)
    estimate = jnp.full_like(observed, fill_value=initial_value)

    def body(_: jax.Array, est: jax.Array) -> jax.Array:
        return _rl_step(est, observed, psf, psf_flip)

    result: jax.Array = jax.lax.fori_loop(0, iterations, body, estimate)
    return result


class DeconvolveConfig(BaseModel):
    """Config for the Richardson-Lucy stage."""

    iterations: PositiveInt = 30


class RichardsonLucyStage:
    """Stage that runs Richardson-Lucy on the observed image with the given PSF."""

    name = "deconvolve"

    def __init__(self, config: DeconvolveConfig) -> None:
        self.config = config

    def run(self, inputs: StageInputs) -> StageOutputs:
        observed = jnp.asarray(inputs["observed"], dtype=jnp.float32)
        psf = jnp.asarray(inputs["psf"], dtype=jnp.float32)
        result = richardson_lucy(observed, psf, self.config.iterations)
        result_np = np.asarray(jax.device_get(result), dtype=np.float32)
        return {"reconstructed": result_np}

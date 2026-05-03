"""Pytest configuration for benchmarks (separate from unit tests)."""

from __future__ import annotations

import jax
import pytest


@pytest.fixture(scope="session", autouse=True)
def _force_jax_cpu() -> None:
    """Pin JAX to CPU so benchmark numbers are stable across machines and CI."""
    jax.config.update("jax_platform_name", "cpu")

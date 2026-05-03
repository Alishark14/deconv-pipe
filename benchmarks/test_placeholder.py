"""Placeholder benchmark.

Replaced by real benchmarks (deconvolve at multiple image sizes) in v0.3.0.
This exists so the CI benchmark step has at least one measurement to record
during the scaffold phase.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pytest_benchmark.fixture import BenchmarkFixture


def test_placeholder_sum(benchmark: BenchmarkFixture) -> None:
    benchmark(lambda: sum(range(1_000)))

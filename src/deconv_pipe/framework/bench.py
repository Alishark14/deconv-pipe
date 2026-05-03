"""Per-stage wall-time measurement."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass
class BenchmarkRecord:
    """Wall time for one named operation."""

    name: str
    wall_seconds: float = 0.0


@contextmanager
def measure(name: str) -> Iterator[BenchmarkRecord]:
    """Time the body and write the result into the yielded record."""
    record = BenchmarkRecord(name=name)
    start = time.perf_counter()
    try:
        yield record
    finally:
        record.wall_seconds = time.perf_counter() - start

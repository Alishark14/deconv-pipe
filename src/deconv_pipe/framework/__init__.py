"""Reusable pipeline framework: stages, runner, artifact writer, benchmarks.

This subpackage is intentionally domain-agnostic. It provides the shared shape
that every pipeline stage must follow, plus the runner that composes them.
"""

from .artifact import write_artifact
from .bench import BenchmarkRecord, measure
from .pipeline import Pipeline
from .stage import Stage, StageInputs, StageOutputs

__all__ = [
    "BenchmarkRecord",
    "Pipeline",
    "Stage",
    "StageInputs",
    "StageOutputs",
    "measure",
    "write_artifact",
]

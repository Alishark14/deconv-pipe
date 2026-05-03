"""Top-level pipeline config and YAML loader.

The CLI calls `load_config(path)` and gets back a fully validated
`PipelineConfig`. The runtime trusts these inputs and does no further
validation in hot paths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, Field

from deconv_pipe.stages import (
    DeconvolveConfig,
    DegradeConfig,
    MetricsConfig,
    PSFConfig,
    SyntheticLoadConfig,
)

# v0.1.0: only synthetic. v0.2.0 will add Cells3dLoadConfig as a discriminated
# union member.
LoadConfigUnion = Annotated[SyntheticLoadConfig, Field(discriminator="kind")]


class PipelineConfig(BaseModel):
    """Top-level config for one pipeline run."""

    seed: int = 42
    load: LoadConfigUnion
    psf: PSFConfig
    degrade: DegradeConfig
    deconvolve: DeconvolveConfig
    metrics: MetricsConfig = MetricsConfig()
    output: Path


def load_config(path: Path) -> PipelineConfig:
    """Read a YAML file from disk and return a validated PipelineConfig."""
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {path} must contain a YAML mapping at the top level")
    return PipelineConfig.model_validate(raw)

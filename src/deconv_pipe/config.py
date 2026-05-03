"""Top-level pipeline config and YAML loader.

The CLI calls `load_config(path)` and gets back a fully validated
`PipelineConfig`. The runtime trusts these inputs and does no further
validation in hot paths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, Field, model_validator

from deconv_pipe.stages import (
    Cells3dLoadConfig,
    DeconvolveConfig,
    DegradeConfig,
    MetricsConfig,
    PSFConfig,
    SyntheticLoadConfig,
)

LoadConfigUnion = Annotated[
    SyntheticLoadConfig | Cells3dLoadConfig,
    Field(discriminator="kind"),
]


class PipelineConfig(BaseModel):
    """Top-level config for one pipeline run."""

    seed: int = 42
    load: LoadConfigUnion
    psf: PSFConfig
    # `degrade` is only used by the synthetic-load pipeline (forward model).
    # For real-data sources (e.g. cells3d), the observed image comes straight
    # from the file and no synthetic degradation is applied.
    degrade: DegradeConfig | None = None
    deconvolve: DeconvolveConfig
    metrics: MetricsConfig = MetricsConfig()
    output: Path

    @model_validator(mode="after")
    def _check_synthetic_requires_degrade(self) -> PipelineConfig:
        if isinstance(self.load, SyntheticLoadConfig) and self.degrade is None:
            raise ValueError(
                "`degrade` config is required when `load.kind == 'synthetic'` "
                "(it provides the forward model used to evaluate the deconvolution)."
            )
        return self


def load_config(path: Path) -> PipelineConfig:
    """Read a YAML file from disk and return a validated PipelineConfig."""
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {path} must contain a YAML mapping at the top level")
    return PipelineConfig.model_validate(raw)

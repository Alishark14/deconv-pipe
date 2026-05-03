"""Command-line entry point for deconv-pipe."""

from __future__ import annotations

from pathlib import Path

import typer

from deconv_pipe import __version__
from deconv_pipe.config import PipelineConfig, load_config
from deconv_pipe.framework import Pipeline, Stage
from deconv_pipe.stages import (
    Cells3dLoadConfig,
    Cells3dLoadStage,
    DegradeStage,
    MetricsStage,
    PSFStage,
    RichardsonLucyStage,
    SyntheticLoadConfig,
    SyntheticLoadStage,
)

app = typer.Typer(
    help="Image processing pipeline framework with a microscopy deconvolution example.",
    no_args_is_help=True,
)


def build_stages(config: PipelineConfig) -> list[Stage]:
    """Translate a PipelineConfig into the concrete list of stages to run.

    The shape of the pipeline depends on the load source:

    - synthetic: load -> psf -> degrade -> deconvolve -> metrics (5 stages)
    - cells3d:   load -> psf -> deconvolve -> metrics             (4 stages)

    Cells3d skips the degrade stage because the observed image comes directly
    from the microscope (already blurred + noisy by the real PSF and detector).
    """
    stages: list[Stage] = []

    match config.load:
        case SyntheticLoadConfig():
            stages.append(SyntheticLoadStage(config.load))
        case Cells3dLoadConfig():
            stages.append(Cells3dLoadStage(config.load))

    stages.append(PSFStage(config.psf))

    if isinstance(config.load, SyntheticLoadConfig):
        # The model_validator on PipelineConfig guarantees `degrade` is set.
        assert config.degrade is not None
        stages.append(DegradeStage(config.degrade))

    stages.append(RichardsonLucyStage(config.deconvolve))
    stages.append(MetricsStage(config.metrics))
    return stages


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)


@app.command()
def run(config: Path) -> None:
    """Run a pipeline from a YAML config file."""
    if not config.exists():
        typer.echo(f"Config file not found: {config}", err=True)
        raise typer.Exit(code=2)

    pipeline_config = load_config(config)
    stages = build_stages(pipeline_config)
    pipeline = Pipeline(
        stages=stages,
        artifact_path=pipeline_config.output,
        config=pipeline_config,
    )
    artifact_path = pipeline.run()
    typer.echo(f"Pipeline complete. Artifact: {artifact_path}")


if __name__ == "__main__":
    app()

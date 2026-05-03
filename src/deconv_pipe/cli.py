"""Command-line entry point for deconv-pipe."""

from __future__ import annotations

from pathlib import Path

import typer

from deconv_pipe import __version__
from deconv_pipe.config import PipelineConfig, load_config
from deconv_pipe.framework import Pipeline, Stage
from deconv_pipe.stages import (
    DegradeStage,
    MetricsStage,
    PSFStage,
    RichardsonLucyStage,
    SyntheticLoadStage,
)

app = typer.Typer(
    help="Image processing pipeline framework with a microscopy deconvolution example.",
    no_args_is_help=True,
)


def build_stages(config: PipelineConfig) -> list[Stage]:
    """Translate a PipelineConfig into the concrete list of stages to run."""
    return [
        SyntheticLoadStage(config.load),
        PSFStage(config.psf),
        DegradeStage(config.degrade),
        RichardsonLucyStage(config.deconvolve),
        MetricsStage(config.metrics),
    ]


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

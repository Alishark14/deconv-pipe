"""Command-line entry point for deconv-pipe."""

from __future__ import annotations

import typer

from deconv_pipe import __version__

app = typer.Typer(
    help="Image processing pipeline framework with a microscopy deconvolution example.",
    no_args_is_help=True,
)


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)


@app.command()
def run(config: str) -> None:
    """Run a pipeline from a YAML config file."""
    typer.echo(f"Would run pipeline from: {config}")
    typer.echo("Pipeline runner not implemented yet (v0.0.1 is scaffold only).")


if __name__ == "__main__":
    app()

"""HDF5 artifact writer.

One HDF5 file per pipeline run. Layout:

    /data/<stage_name>/<output_key>     ← arrays and scalars
    /metadata/config_json               ← full pipeline config
    /metadata/git_sha                   ← current commit, or "unknown"
    /metadata/timings_json              ← per-stage wall times
    /metadata/versions_json             ← key library versions
    /metadata/run_started_at            ← ISO 8601 UTC timestamp

This module does not import JAX. Inputs are converted to numpy at write time.
"""

from __future__ import annotations

import json
import platform
import subprocess
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .bench import BenchmarkRecord


def _git_sha(repo_root: Path | None = None) -> str:
    """Return the current git SHA, or 'unknown' if not a repo / git missing."""
    cwd = repo_root if repo_root is not None else Path.cwd()
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
            timeout=2,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return "unknown"
    if out.returncode != 0:
        return "unknown"
    return out.stdout.strip() or "unknown"


def _library_versions() -> dict[str, str]:
    packages = ["deconv-pipe", "numpy", "scipy", "jax", "h5py", "scikit-image", "pydantic"]
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in packages:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = "missing"
    return versions


def _to_numpy(value: Any) -> Any:
    """Convert JAX arrays to numpy. Pass scalars through."""
    if hasattr(value, "__array__"):
        return np.asarray(value)
    return value


def write_artifact(
    path: Path,
    stage_outputs: Mapping[str, Mapping[str, Any]],
    config_json: str,
    timings: list[BenchmarkRecord],
    run_started_at: str,
    repo_root: Path | None = None,
) -> Path:
    """Write one pipeline run to a single HDF5 file. Returns the path."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(path, "w") as f:
        data_group = f.create_group("data")
        for stage_name, outputs in stage_outputs.items():
            stage_group = data_group.create_group(stage_name)
            for key, value in outputs.items():
                arr = _to_numpy(value)
                stage_group.create_dataset(key, data=arr)

        metadata = f.create_group("metadata")
        metadata.create_dataset("config_json", data=config_json)
        metadata.create_dataset("git_sha", data=_git_sha(repo_root))
        metadata.create_dataset(
            "timings_json",
            data=json.dumps([{"name": t.name, "wall_seconds": t.wall_seconds} for t in timings]),
        )
        metadata.create_dataset("versions_json", data=json.dumps(_library_versions()))
        metadata.create_dataset("run_started_at", data=run_started_at)

    return path

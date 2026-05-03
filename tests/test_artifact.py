"""Tests for the HDF5 artifact writer."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from deconv_pipe.framework import BenchmarkRecord, write_artifact


def test_write_artifact_round_trip(tmp_path: Path) -> None:
    out_path = tmp_path / "run.h5"
    stage_outputs = {
        "load": {"clean": np.ones((4, 4), dtype=np.float32)},
        "deconvolve": {"reconstructed": np.zeros((4, 4), dtype=np.float32)},
        "metrics": {"psnr": 42.0, "ssim": 0.9},
    }
    timings = [
        BenchmarkRecord(name="load", wall_seconds=0.01),
        BenchmarkRecord(name="deconvolve", wall_seconds=1.23),
    ]
    config_json = json.dumps({"seed": 7})

    write_artifact(
        path=out_path,
        stage_outputs=stage_outputs,
        config_json=config_json,
        timings=timings,
        run_started_at="2026-05-04T00:00:00+00:00",
    )

    assert out_path.exists()
    with h5py.File(out_path, "r") as f:
        assert "data" in f
        assert "metadata" in f
        np.testing.assert_array_equal(f["data/load/clean"][...], stage_outputs["load"]["clean"])
        assert f["data/metrics/psnr"][()] == 42.0

        stored_config = f["metadata/config_json"][()].decode()
        assert json.loads(stored_config) == {"seed": 7}

        stored_timings = json.loads(f["metadata/timings_json"][()].decode())
        assert {t["name"] for t in stored_timings} == {"load", "deconvolve"}

        assert isinstance(f["metadata/git_sha"][()].decode(), str)
        versions = json.loads(f["metadata/versions_json"][()].decode())
        assert "python" in versions
        assert "numpy" in versions

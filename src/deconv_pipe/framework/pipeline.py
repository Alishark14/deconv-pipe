"""Pipeline runner: composes stages, benchmarks each one, writes one artifact."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .artifact import write_artifact
from .bench import BenchmarkRecord, measure
from .stage import Stage, StageInputs


class Pipeline:
    """A linear list of stages. The runner threads outputs into the next inputs."""

    def __init__(
        self,
        stages: list[Stage],
        artifact_path: Path,
        config: BaseModel,
        repo_root: Path | None = None,
    ) -> None:
        self.stages = stages
        self.artifact_path = artifact_path
        self.config = config
        self.repo_root = repo_root

    def run(self, initial: StageInputs | None = None) -> Path:
        """Run all stages, write the artifact, return its path."""
        run_started_at = datetime.now(tz=UTC).isoformat()
        current: dict[str, Any] = dict(initial) if initial is not None else {}
        per_stage_outputs: dict[str, dict[str, Any]] = {}
        timings: list[BenchmarkRecord] = []

        for stage in self.stages:
            with measure(stage.name) as record:
                outputs = stage.run(current)
            timings.append(record)
            per_stage_outputs[stage.name] = dict(outputs)
            current.update(outputs)

        write_artifact(
            path=self.artifact_path,
            stage_outputs=per_stage_outputs,
            config_json=json.dumps(self.config.model_dump(mode="json"), default=str),
            timings=timings,
            run_started_at=run_started_at,
            repo_root=self.repo_root,
        )
        return self.artifact_path

"""Stage protocol and shared type aliases.

A stage is the unit of work in a pipeline. By convention every concrete stage
also carries a pydantic-validated `config` attribute, but the Protocol does
not require it (Protocol attributes are invariant in mypy, which would force
every concrete stage to declare `config: BaseModel` and lose its specific
config type). The framework keeps the Protocol minimal and treats the
`config` field as a documented convention instead.

The framework intentionally does not enforce input/output key contracts at
runtime either. Each concrete stage declares the keys it reads and writes in
its docstring.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

type StageInputs = dict[str, Any]
type StageOutputs = dict[str, Any]


@runtime_checkable
class Stage(Protocol):
    """The shape every pipeline stage must follow."""

    name: str

    def run(self, inputs: StageInputs) -> StageOutputs: ...

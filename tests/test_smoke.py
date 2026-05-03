"""Smoke tests: package imports and version is set."""

from __future__ import annotations

import deconv_pipe


def test_version_is_set() -> None:
    assert isinstance(deconv_pipe.__version__, str)
    assert deconv_pipe.__version__ != ""


def test_framework_subpackage_imports() -> None:
    from deconv_pipe import framework

    assert framework is not None


def test_stages_subpackage_imports() -> None:
    from deconv_pipe import stages

    assert stages is not None


def test_cli_module_imports() -> None:
    from deconv_pipe import cli

    assert cli.app is not None

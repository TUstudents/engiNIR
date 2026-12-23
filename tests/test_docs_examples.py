"""The example scripts included in the documentation run as shown."""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np

EXAMPLES = Path(__file__).parents[1] / "docs" / "examples"


def test_project_workflow_example_predicts_the_regions(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    namespace = runpy.run_path(str(EXAMPLES / "project_workflow.py"))

    tablet_means = namespace["prediction"].map.reshape(8, 5, 10).mean(axis=(1, 2))
    np.testing.assert_allclose(tablet_means, np.linspace(1, 9, 8), atol=1.0)
    assert namespace["model"].metrics["r2"] > 0.9
    # The workflow guide shows the output; the fit is deterministic, so it must match.
    guide = (EXAMPLES.parent / "user_guide" / "workflows.rst").read_text(encoding="utf-8")
    for line in capsys.readouterr().out.splitlines():
        assert f"   {line}\n" in guide


def test_own_program_example_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(EXAMPLES / "own_program.py"))
    guide = (EXAMPLES.parent / "user_guide" / "own_program.rst").read_text(encoding="utf-8")
    lines = capsys.readouterr().out.splitlines()
    assert lines and all(f"   {line}\n" in guide for line in lines)


def test_method_example_validates_and_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(EXAMPLES / "method_workflow.py"))
    guide = (EXAMPLES.parent / "user_guide" / "method.rst").read_text(encoding="utf-8")
    lines = capsys.readouterr().out.splitlines()
    assert lines and all(f"   {line}\n" in guide for line in lines)

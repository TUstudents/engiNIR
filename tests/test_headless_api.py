"""Contract tests for the headless (Qt-free) workflow API surface."""

from __future__ import annotations

import subprocess
import sys

_HEADLESS_IMPORT_PROBE = """
import sys

import enginir
import enginir.io
import enginir.project
import enginir.modeling
import enginir.prediction
import enginir.preprocessing
import enginir.models
import enginir.validation
from enginir import false_color_image  # noqa: F401 (its module must stay Qt-free)

qt_modules = sorted(name for name in sys.modules if name.startswith("PyQt"))
if qt_modules:
    print("Qt modules imported:", qt_modules)
    raise SystemExit(1)
"""


def test_headless_packages_do_not_import_qt():
    result = subprocess.run(
        [sys.executable, "-c", _HEADLESS_IMPORT_PROBE],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"


_GRID_IMPORT_PROBE = """
import sys

from enginir import GridCell, roi_grid

cells = roi_grid(n_rows=2, n_columns=3, size=(4, 4), flip_frames=True)
assert isinstance(cells[0], GridCell) and cells[0].name == "A01"
heavy = sorted({name.split(".")[0] for name in sys.modules}
               & {"sklearn", "scipy", "pandas", "h5py", "PyQt6", "matplotlib"})
if heavy:
    print("loaded:", heavy)
    raise SystemExit(1)
"""


def test_the_roi_grid_imports_without_the_science_stack():
    """``GridCell`` and ``roi_grid`` are pure geometry: an application naming a tray's cells
    before its window shows (engiNIR-PRINT) must not wait for scikit-learn and friends."""
    result = subprocess.run([sys.executable, "-c", _GRID_IMPORT_PROBE],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"


def test_viewer_writes_projects_only_through_project():
    """ProjectState delegates to enginir.Project; the viewer calls no writer itself, and a
    prediction writes nothing (prediction-runtime contract, Result handling)."""
    import ast
    from pathlib import Path

    import enginir.io.project_store as store

    writers = {name for name in dir(store)
               if name.startswith(("save_", "remove_", "initialize_", "open_prediction"))}
    viewer = Path(__file__).parents[1] / "src" / "enginir" / "viewer"
    found: dict[str, set[str]] = {}
    for path in viewer.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module and "project_store" in node.module:
                used = {alias.name for alias in node.names} & writers
                if used:
                    found.setdefault(path.name, set()).update(used)

    assert found == {}
    for path in viewer.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "persist_artifacts" not in text and "save_prediction_run" not in text, path.name


def test_the_viewer_never_addresses_objects_by_name():
    """Identity in the viewer: the name-based facade functions are for scripts. The viewer
    reaches the library's Project as ``ProjectState.project``, ``_require_project(...)`` or a
    local ``project``; none of those may call a name-based function or a name-keyed view."""
    import ast
    from pathlib import Path

    by_name = {"roi", "target", "model", "dataset", "set_value", "set_sample", "fit", "add_target",
               "add_rois", "rois", "targets", "models"}

    def is_facade(receiver: ast.expr) -> bool:
        if isinstance(receiver, ast.Name):
            return receiver.id == "project"
        if isinstance(receiver, ast.Attribute):
            return receiver.attr == "project"
        return (isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Attribute)
                and receiver.func.attr == "_require_project")

    viewer = Path(__file__).parents[1] / "src" / "enginir" / "viewer"
    found = [f"{path.name}:{node.lineno} .{node.attr}"
             for path in sorted(viewer.glob("*.py"))
             for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
             if isinstance(node, ast.Attribute) and node.attr in by_name
             and is_facade(node.value)]
    assert found == []

"""Method files: validation, routine runs, result files and reports (method contract)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from enginir import Method, PreprocessingRecipe, Project
from enginir._cli import main
from enginir.io import save_hdf5
from enginir.io.project_store import load_result

AXIS = np.linspace(1000, 1580, 24)


def _scan(path, contents, *, seed, odd=(), spread=0.02):
    """A tray of tablets, 4 frames x 6 rows each, two in a column of rows."""
    rng = np.random.default_rng(seed)
    peak, other = (np.exp(-((np.arange(24) - c) / 3) ** 2) for c in (7, 16))
    cube = np.full((4 * len(contents) // 2, 12, 24), 0.4)
    for index, value in enumerate(contents):
        frame, row = 4 * (index // 2), 6 * (index % 2)
        cube[frame:frame + 4, row:row + 6] += (0.03 * value * peak + rng.uniform(-spread, spread) * other
                                               + (0.1 * other if index in odd else 0))
    cube += rng.normal(0, 1e-3, cube.shape)
    save_hdf5(str(path), (128 + 2972 * 10 ** -cube).round().astype(np.uint16), AXIS)
    return path


METHOD = """
[method]
name = "API in tablets"
version = "1.2"
state = "validated"

[model]
project = "calibration.h5"
id = "{model}"

[roi_grid]
rows = 2
columns = 4
size = [4, 6]
empty = ["B4"]
names = "{{file}}-{{row}}{{column}}"

[limits.validation]
rmsep = 0.25
bias = 0.2
samples = 4

[limits.run]
outside_pixels = 40
outside_rois = 0
saturated_pixels = 1
"""


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """A calibration project with six test tablets, one of them of a calibration sample; a
    method; and two scans, the second with an odd tablet."""
    folder = tmp_path_factory.mktemp("method")
    contents = np.linspace(1, 6, 24)
    project = Project.create(folder / "calibration.h5")
    project.add_target("API", unit="%")
    tray = project.add_dataset(_scan(folder / "tray.h5", contents, seed=1))
    for index, value in enumerate(contents):
        frame, row = 4 * (index // 2), 6 * (index % 2)
        roi = tray.add_roi(f"c{index}", frames=(frame, frame + 3), rows=(row, row + 5),
                           values={"API": float(value)},
                           role="prediction" if index % 4 == 3 else "calibration")
        project.set_sample(roi, f"batch {index}" if index != 23 else "batch 22")
    model = project.fit("API", recipe=PreprocessingRecipe(), n_components=2)
    (folder / "method.toml").write_text(METHOD.format(model=model.id), encoding="utf-8")
    _scan(folder / "good.h5", [2, 3, 4, 5, 2.5, 3.5, 4.5, 5.5], seed=2, spread=0.01)
    _scan(folder / "odd.h5", [2, 3, 4, 5, 2.5, 3.5, 4.5, 5.5], seed=3, odd=(2,), spread=0.01)
    return folder


def test_a_validation_uses_independent_samples_only(folder):
    method = Method.load(folder / "method.toml")
    found = method.validate()
    assert found.not_independent == ("c23",) and found.n_samples == 5
    assert [(check.name, check.met) for check in found.checks] == [
        ("RMSEP (per ROI)", True), ("Bias", True), ("Independent samples", True)]
    assert found.status == "limits met"
    strict = Method({**method.content, "limits": {"validation": {"rmsep": 1e-6}, "run": {}}},
                    folder / "strict.toml")
    assert strict.validate().status == "limits not met"
    report = method.validation_report(found, folder / "validation.html").read_text(encoding="utf-8")
    assert "Limits met" in report and "batch 3" in report and method.sha256 in report


def test_a_run_writes_a_result_that_opens_as_a_project(folder):
    method = Method.load(folder / "method.toml")
    calibration = (folder / "calibration.h5").read_bytes()
    result = method.run(folder / "good.h5")
    assert (folder / "calibration.h5").read_bytes() == calibration, "nothing is written there"
    assert result.status == "limits met" and result.path == str(folder / "good.h5.result.h5")
    assert result.roi_names == tuple(f"good-{name}" for name in
                                     ("A1", "A2", "A3", "A4", "B1", "B2", "B3"))
    np.testing.assert_allclose([row.mean for row in result.rois],
                               [2, 4, 2.5, 4.5, 3, 5, 3.5], atol=0.3)
    assert all(np.isfinite(row.interval) for row in result.rois)

    project = Project.open(result.path)
    direct = method.model.predict(folder / "good.h5")
    (stored,) = project.predictions.values()
    np.testing.assert_array_equal(stored.map, direct.map)
    assert len(project.rois) == 7 and all(roi.role == "prediction" for roi in project.rois.values())
    assert project.verify_audit_trail() == ""
    content = load_result(result.path)
    assert content["status"] == "limits met" and content["method"] == method.text
    np.testing.assert_allclose(content["rois"]["mean"], [row.mean for row in result.rois])
    assert json.loads(content["files"])[0]["sha256"]
    with pytest.raises(FileExistsError, match="never replaced"):
        method.run(folder / "good.h5")


def test_a_broken_limit_marks_the_result_and_hides_nothing(folder):
    method = Method.load(folder / "method.toml")
    result = method.run(folder / "odd.h5", folder / "odd-result.h5")
    assert result.status == "limits not met" and len(result.rois) == 7
    broken = {check.name for check in result.checks if check.met is False}
    assert "ROIs mostly outside the model" in broken
    assert load_result(result.path)["status"] == "limits not met"
    page = method.run_report(result, folder / "odd.html").read_text(encoding="utf-8")
    assert "Limits not met" in page and "NOT MET" in page and "odd-A2" in page


def test_the_commands_tell_the_outcome_by_their_exit_code(folder, capsys):
    method = str(folder / "method.toml")
    assert main(["validate", method, "--report", str(folder / "v.html")]) == 0
    assert "Limits met" in capsys.readouterr().out
    assert main(["run", method, str(folder / "good.h5"), "--output", str(folder / "a.h5")]) == 0
    assert main(["run", method, str(folder / "odd.h5"), "--output", str(folder / "b.h5"),
                 "--report", str(folder / "b.html")]) == 2
    assert "ROIs mostly outside the model: 1 (limit 0): NOT MET" in capsys.readouterr().out
    assert main(["run", method, str(folder / "missing.h5")]) == 1
    assert not (folder / "missing.h5.result.h5").exists()


def test_only_accepted_cameras_and_states_run(folder):
    base = Method.load(folder / "method.toml")
    named = Method({**base.content, "scan": {"cameras": ["Helios EC-32"]},
                    "limits": {"run": {}}}, base.path)
    with pytest.raises(ValueError, match="accepts Helios EC-32"):
        named.run(folder / "good.h5", folder / "c.h5", camera="Other")
    assert not (folder / "c.h5").exists()
    assert named.run(folder / "good.h5", folder / "c.h5", camera="helios ec-32").status \
        == "no limits set"
    retired = Method({**base.content, "method": {**base.content["method"], "state": "retired"},
                      "limits": {}}, base.path)
    with pytest.raises(ValueError, match="is retired"):
        retired.run(folder / "good.h5", folder / "d.h5")


@pytest.mark.parametrize(("change", "message"), [
    (("rmsep = 0.25", "rmsepp = 0.25"), "unknown entry 'rmsepp' in \\[limits.validation\\]"),
    (("[limits.run]", "[limits.runs]"), "unknown table"),
    (('state = "validated"', 'state = "final"'), "the state must be one of"),
    (("rmsep = 0.25", 'rmsep = "small"'), "'rmsep' in \\[limits.validation\\] must be int"),
    (("size = [4, 6]", "size = [4]"), "two whole numbers"),
    (('version = "1.2"', ""), "\\[method\\] needs 'version'"),
    (("[method]", "[method"), "is not a method file")])
def test_a_mistake_in_a_method_file_is_named(folder, tmp_path, change, message):
    text = (folder / "method.toml").read_text(encoding="utf-8").replace(*change)
    (tmp_path / "m.toml").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        Method.load(tmp_path / "m.toml")


def test_a_report_shows_every_text_as_text(folder, tmp_path):
    project = Project.open(folder / "calibration.h5")
    model = next(iter(project.models.values()))
    with project.because("<script>alert(1)</script> & more"):
        project.set_sample("c0", "a <b>")
    page = model.report(tmp_path / "r.html", permutations=5, jack_knife=True).read_text(
        encoding="utf-8")
    assert "<script>" not in page and "&lt;script&gt;" in page and "a &lt;b&gt;" in page
    assert model.verdict().summary.split(".")[0] in page and page.count("<img") >= 6

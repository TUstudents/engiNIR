"""engiNIR as another program uses it: what it imports, catches, keeps and passes in."""

from __future__ import annotations

import importlib
import inspect
import json
import typing

import numpy as np
import pytest
from loguru import logger

import enginir
from enginir import EnginirError, Project, SpectralData, roi_grid
from enginir.errors import (CancelledError, IncompatibleInputError, MissingFileError,
                            NotFoundError, ProjectFormatError)
from enginir.io import load_spectra, save_hdf5
from enginir.prediction import ModelLimits, RoiPrediction
from tests._scans import tray_project

_PUBLIC = ("enginir", "enginir.errors", "enginir.io", "enginir.modeling", "enginir.models",
           "enginir.prediction", "enginir.preprocessing", "enginir.project",
           "enginir.validation")


def test_every_type_the_workflow_takes_or_returns_can_be_imported():
    """For annotations in other programs: no class of a public method is in a private module
    only."""
    from enginir import _workflow

    public = {id(getattr(module, name)) for module in map(importlib.import_module, _PUBLIC)
              for name in module.__all__}
    hidden = set()

    def look(annotation, where):
        for part in typing.get_args(annotation):
            look(part, where)
        if inspect.isclass(annotation) and annotation.__module__.startswith("enginir") \
                and id(annotation) not in public:
            hidden.add(f"{annotation.__name__} of {where}")

    for facade in (enginir.Project, enginir.Dataset, enginir.Model, enginir.Prediction,
                   enginir.StoredPrediction):
        for name, member in vars(facade).items():
            function = member.fget if isinstance(member, property) else \
                getattr(member, "__func__", member)
            if not name.startswith("_") and inspect.isfunction(function):
                for hint in typing.get_type_hints(function, vars(_workflow)).values():
                    look(hint, f"{facade.__name__}.{name}")
    assert not hidden


def test_one_except_clause_catches_what_can_go_wrong(tmp_path):
    project, _scan, path = tray_project(tmp_path)
    model = project.fit("API", n_components=2, cv=3)
    text = tmp_path / "notes.h5"
    text.write_text("no project")
    other = tmp_path / "other.h5"
    save_hdf5(other, np.ones((4, 5, 7), dtype=np.uint16), np.linspace(900, 1700, 7))
    for expected, call in (
            (NotFoundError, lambda: project.model("no such model")),
            (NotFoundError, lambda: project.roi("no such ROI")),
            (MissingFileError, lambda: Project.open(tmp_path / "none.h5")),
            (MissingFileError, lambda: model.predict(tmp_path / "none.h5")),
            (ProjectFormatError, lambda: Project.open(text)),
            (ProjectFormatError, lambda: Project.open(path)),
            (IncompatibleInputError, lambda: model.predict(other)),
            (CancelledError, lambda: model.predict(path, cancel=lambda: True))):
        with pytest.raises(EnginirError) as raised:
            call()
        assert type(raised.value) is expected
        assert not str(raised.value).startswith("'"), "shown as it is, not as a key"


def test_errors_are_silent_when_muted_and_complete_in_the_log_file(tmp_path):
    """An error raised for the calling code, not in it, was logged in its name: printed
    although engiNIR was muted, and missing in engiNIR's own log."""
    project, _scan, _path = tray_project(tmp_path)
    seen: list[str] = []
    sink = logger.add(seen.append, format="{message}")  # any other program's own sink
    try:
        enginir.disable_logging()
        with pytest.raises(NotFoundError):
            project.model("no such model")
        assert seen == []
        log = tmp_path / "enginir.log"
        enginir.enable_logging("CRITICAL", file=log)
        with pytest.raises(NotFoundError):
            project.model("no such model")
        assert "No model called 'no such model'" in log.read_text(encoding="utf-8")
    finally:
        logger.remove(sink)
        enginir.disable_logging()


def test_the_only_model_needs_no_name(tmp_path):
    project, _scan, _path = tray_project(tmp_path)
    with pytest.raises(NotFoundError, match="0 active models"):
        project.model()
    first = project.fit("API", n_components=2, cv=3)
    assert project.model().id == first.id
    second = project.fit("API", n_components=1, cv=3)
    with pytest.raises(NotFoundError, match="2 active models"):
        project.model()
    first.retire("superseded")
    assert project.model().id == second.id


# -- Data in memory ------------------------------------------------------------------------


@pytest.mark.parametrize("binning", [1, 2])
def test_data_in_memory_are_predicted_like_the_file_they_came_from(tmp_path, binning):
    """Counts with reference frames of the same cube, also for a model on binned data."""
    path = tmp_path / "scan.h5"
    rng = np.random.default_rng(1)
    cube = rng.integers(900, 1500, (40, 12, 16)).astype(np.uint16)
    cube[:4], cube[36:] = 110 + cube[:4] % 7, 3000 + cube[36:] % 50
    wavelengths = np.linspace(900, 1700, 16)
    save_hdf5(path, cube, wavelengths)
    project = Project.create(tmp_path / "project.h5")
    scan = project.add_dataset(path, dark_frames=(0, 3), white_frames=(36, 39), binning=binning)
    project.add_target("API", unit="%")
    for i in range(6):
        first = (4 + 4 * i) // binning
        scan.add_roi(f"r{i}", frames=(first, first + 1), rows=(0, 12 // binning - 1),
                     values={"API": float(i)})
    model = project.fit("API", n_components=2, cv=3)
    new = tmp_path / "new.h5"  # not registered, as a scan on a line
    save_hdf5(new, cube, wavelengths)
    references = {"dark_frames": (0, 3), "white_frames": (36, 39)}

    expected = model.predict(new, **references)
    for source in (cube, load_spectra(new),
                   SpectralData(cube, wavelengths, {"x_units": "nm"})):
        found = model.predict(source, **references)
        np.testing.assert_array_equal(found.map, expected.map)
        np.testing.assert_array_equal(found.dmodx_map, expected.dmodx_map)
        assert found.provenance["files"] == []
    assert model.check_input(cube, **references) is None
    from_file = expected.contributions(3, 2, "t2").values
    np.testing.assert_array_equal(found.contributions(3, 2, "t2").values, from_file)


def test_a_spectrum_or_a_part_of_a_scan_is_predicted_alone(tmp_path):
    project, _scan, path = tray_project(tmp_path)
    model = project.fit("API", n_components=2, cv=3)
    data = load_spectra(path)
    levels = {"black_level": 0, "white_level": 4000}
    whole = model.predict(data, **levels)
    part = model.predict(data._replace(X=data.X[5:9]), **levels)
    np.testing.assert_allclose(part.map, whole.map[5:9], rtol=1e-5)
    one = model.predict(data.X[5, 2], **levels)
    assert one.y_pred.shape == (1,)
    np.testing.assert_allclose(one.y_pred[0], whole.map[5, 2], rtol=1e-5)


def test_data_in_memory_that_do_not_fit_are_refused_like_a_file(tmp_path):
    project, _scan, path = tray_project(tmp_path)
    model = project.fit("API", n_components=2, cv=3)
    cube = np.asarray(load_spectra(path).X)
    assert "n_bands" in (model.check_input(cube[..., 1:]) or "")
    assert "do not combine" in (model.check_input(cube, black_level=1, dark=cube[0]) or "")
    with pytest.raises(EnginirError, match="spectra \\(n, n_bands\\) or a cube"):
        model.predict(cube[:0])
    with pytest.raises(TypeError, match="not list"):
        model.predict([[1.0, 2.0]])  # pyright: ignore[reportArgumentType]


def test_progress_counts_the_frames(tmp_path, monkeypatch):
    monkeypatch.setattr("enginir.prediction._service.DEFAULT_CHUNK_SIZE", 10)
    project, _scan, path = tray_project(tmp_path)
    model = project.fit("API", n_components=2, cv=3)
    n_frames = load_spectra(path).cube_shape[0]
    seen: list[tuple[int, int]] = []
    model.predict(path, progress=lambda done, total: seen.append((done, total)))
    assert seen[0] == (0, n_frames) and seen[-1] == (n_frames, n_frames)
    assert seen == sorted(set(seen)) and len(seen) > 2


# -- Statistics without the model ------------------------------------------------------------


def test_statistics_of_kept_maps_need_only_the_stored_limits(tmp_path):
    """A program records each scan's maps and the model's limits as JSON; the statistics
    computed again later, also at another exclusion, are those of the day."""
    project, _scan, path = tray_project(tmp_path, odd="t10")
    model = project.fit("API", n_components=2, cv=3,
                        fit_spec={"exclusion": {"method": "dmodx", "level": 0.95}})
    scan = model.predict(path)
    rois = [project.roi(f"t{i:02d}") for i in (8, 9, 10)]
    layout = [enginir.GridCell(row=0, column=i, frames=roi.spatial_bounds[:2],
                               rows=roi.spatial_bounds[2:], name=roi.name)
              for i, roi in enumerate(rois)]
    kept = json.dumps(model.limits.to_dict(), allow_nan=False)

    limits = ModelLimits.from_dict(json.loads(kept))
    assert limits == model.limits and limits != project.fit("API", n_components=1).limits
    again = RoiPrediction.from_maps(limits, layout, scan.map, dmodx=scan.dmodx_map,
                                    t2=scan.t2_map)
    for level in (None, False, 0.5):
        assert repr(again.statistics(exclude_dmodx=level)) \
            == repr(scan.roi_statistics(layout, exclude_dmodx=level))
        np.testing.assert_array_equal(limits.excluded_pixels(scan.map, scan.dmodx_map, level),
                                      scan.excluded_pixels(level))
    # The intervals of stored ROIs need the calibration scores: they survive too.
    stored = model.roi_prediction(rois)
    expected = [row.interval for row in stored.statistics().rois]
    stored.limits = limits
    assert [row.interval for row in stored.statistics().rois] == pytest.approx(expected,
                                                                              nan_ok=True)
    assert np.isfinite(expected).any()
    with pytest.raises(EnginirError, match="unknown: \\['new_rule'\\]"):
        ModelLimits.from_dict({**json.loads(kept), "new_rule": 1})


def test_the_table_of_results_names_the_rois_and_the_unit(tmp_path):
    from enginir.io import read_value_table

    project, _scan, path = tray_project(tmp_path)
    model = project.fit("API", n_components=2, cv=3)
    summary = model.predict_rois()
    assert {row["name"] for row in summary.rows()} == {
        roi.name for roi in project.workspace.rois.values() if roi.role == "prediction"}
    file = tmp_path / "results.csv"
    summary.save_csv(file)
    table = read_value_table(file)
    assert len(table.rows) == len(summary.rois)
    assert {"name", "mean", "outside_model", "target", "unit"} <= set(table.headers)

    layout = roi_grid(n_rows=1, n_columns=2, size=(4, 3), spacing=(1, 0))
    cells = model.predict(path).roi_statistics(layout).rows()
    assert [row["name"] for row in cells] == [cell.name for cell in layout]
    assert all(row["roi_id"] == "" for row in cells)

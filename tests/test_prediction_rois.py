"""Prediction ROIs (roi-target contract ``use``; prediction-runtime contract, Prediction ROIs)."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from enginir import Project
from enginir.io import save_hdf5
from tests._scans import TRAY_BANDS as N_BANDS, TRAY_HEIGHT as HEIGHT, warnings_during


def test_the_api_accepts_only_calibration_and_prediction(tray):
    project, scan, _path = tray
    with pytest.raises(ValueError, match="role must be one of"):
        project.set_role("t01", "training")
    with pytest.raises(ValueError, match="role must be one of"):
        scan.add_roi("t11", frames=(0, 1), rows=(0, 1), role="training")
    assert project.roi("t01").role == "calibration"


def test_prediction_rois_never_enter_a_fit(tray):
    project, _scan, _path = tray
    model = project.fit("API", n_components=2, cv=3)
    calibration_set = project.workspace.calibration_sets[model.record.calibration_set_id]
    names = {project.workspace.rois[roi_id].name for roi_id in calibration_set.roi_ids}
    assert names == {f"t{i:02d}" for i in range(1, 8)}, "t08-t10 are prediction ROIs"

    # A stored calibration set keeps its ROIs: switching one later only warns on refit.
    project.set_role("t03", "prediction")
    refitted, messages = warnings_during(model.refit)
    assert any("no calibration ROIs now" in message for message in messages)
    assert refitted.record.calibration_set_id == model.record.calibration_set_id

    for name in [f"t{i:02d}" for i in range(1, 8)]:
        project.set_role(name, "prediction")
    with pytest.raises(ValueError, match=r"No calibration ROI has a value .*10 other ROI"):
        project.fit("API", n_components=2, cv=3)


def test_an_roi_that_cannot_give_the_models_signal_is_refused_and_the_others_predicted(
        tray, tmp_path):
    project, _scan, _path = tray
    model = project.fit("API", n_components=2, cv=3)  # absorbance
    raw = tmp_path / "raw.h5"
    save_hdf5(raw, np.full((4, HEIGHT, N_BANDS), 2000, dtype=np.uint16),
              np.linspace(1000, 1600, N_BANDS))
    counts = project.add_dataset(raw, unit="DN")
    counts.add_roi("raw", frames=(0, 3), rows=(0, HEIGHT - 1), role="prediction")
    prediction = model.roi_prediction()
    assert set(prediction.refused) == {project.roi("raw").roi_id}
    assert len(prediction.pixels) == 3


def test_predicting_rois_reads_the_project_a_fixed_number_of_times(tray, monkeypatch):
    """The pixels and reference snapshots of all ROIs are read in one batch each, not one
    open per ROI (seconds per tray on a network drive)."""
    from contextlib import contextmanager

    from enginir.io import _file_access

    project, dataset, _path = tray
    model = project.fit("API", n_components=2, cv=3)
    for i in range(6):
        dataset.add_roi(f"extra{i}", frames=(1 + i, 1 + i), rows=(0, 1), role="prediction")
    rois = [roi for roi in project.workspace.rois.values() if roi.role == "prediction"]
    assert len(rois) >= 8
    real = _file_access.reading
    reads: list[str] = []

    @contextmanager
    def counted(path):
        reads.append(str(path))
        with real(path):
            yield

    monkeypatch.setattr(_file_access, "reading", counted)

    def opens(chosen) -> int:
        reads.clear()
        prediction = model.roi_prediction(chosen)
        assert len(prediction.pixels) == len(chosen) and not prediction.refused
        return len(reads)

    assert opens(rois) == opens(rois[:2]), "the reads do not grow with the ROIs"


def test_cancelled_roi_prediction_does_not_read_later_batches(tray, monkeypatch):
    from enginir.prediction import _rois

    project, _dataset, _path = tray
    model = project.fit("API", n_components=2)
    ws = project.workspace
    rois = [r for r in ws.rois.values() if r.role == "prediction"]
    expected = model.roi_prediction(rois).pixels[rois[0].roi_id]
    read = _rois.load_roi_spectra_batch
    predict = _rois._predict_chunk
    completed = False
    seen = []

    def record(path, keys):
        stored = read(path, keys)
        seen.extend(stored)
        return stored

    def finish_first(*args):
        nonlocal completed
        result = predict(*args)
        completed = True
        return result

    monkeypatch.setattr("enginir.io.project_store._ROI_BATCH_BYTES", 1)
    monkeypatch.setattr(_rois, "_predict_chunk", finish_first)
    monkeypatch.setattr(_rois, "load_roi_spectra_batch", record)
    prediction = _rois.predict_rois(
        project_path=project.path, model_record=model.record, model_name=model.name,
        rois=rois, datasets=ws.datasets, reference_corrections=ws.reference_corrections,
        input_contracts=ws.input_contracts, recipes=ws.recipes, calibration_sets=ws.calibration_sets,
        cancelled=lambda: completed)
    assert seen == [rois[0].spectra_storage_key]
    assert list(prediction.pixels) == [rois[0].roi_id]
    for field in ("y", "dmodx", "t2", "scores"):
        np.testing.assert_array_equal(getattr(prediction.pixels[rois[0].roi_id], field),
                                      getattr(expected, field))


def test_the_default_exclusion_is_the_models_own(tray):
    project, _scan, _path = tray
    plain = project.fit("API", n_components=2, cv=3)
    excluding = project.fit("API", n_components=2, cv=3,
                            fit_spec={"exclusion": {"method": "dmodx", "level": 0.95}})
    assert plain.roi_prediction().default_exclusion is None
    assert excluding.roi_prediction().default_exclusion == 0.95
    assert excluding.predict_rois().exclusion == 0.95
    assert excluding.predict_rois(exclude_dmodx=False).exclusion is None


# -- Prediction ROIs outside the model (one rule: the check and the Predict ring) ------


def test_a_model_without_calibration_shares_has_no_rule(tmp_path):
    """A converted model (shares renamed to *_099) is never judged with the 0.99 shares."""
    from enginir.prediction import unusual_rois
    from tests._scans import tray_project

    project, _dataset, _path = tray_project(tmp_path, odd="t09")
    model = project.fit("API", n_components=2, cv=3)
    with h5py.File(project.path, "r+") as f:
        diagnostics = f[f"models/{model.record.model_id}/artifact_refs/diagnostics"]
        diagnostics.attrs["roi_share_above_dcrit_099"] = diagnostics.attrs["roi_share_above_dcrit"]
        del diagnostics.attrs["roi_share_above_dcrit"]
    model = Project.open(project.path).model(model_id=model.record.model_id)
    assert unusual_rois(model.roi_prediction([project.roi("t09")])) == ()


# -- A layout on a scan (Prediction.roi_statistics): the statistics of stored ROIs -------


def test_a_layout_on_a_scan_gives_the_statistics_of_the_same_stored_rois(tmp_path):
    """Per-tablet values on a production line are those of the same pixels stored as
    prediction ROIs: one function, so a tablet has one value everywhere."""
    from enginir import GridCell
    from enginir.prediction import unusual_rois
    from tests._scans import tray_project

    project, _dataset, path = tray_project(tmp_path, odd="t10")
    model = project.fit("API", n_components=2, cv=3,
                        fit_spec={"exclusion": {"method": "dmodx", "level": 0.95}})
    rois = [project.roi(f"t{i:02d}") for i in (8, 9, 10)]
    layout = [GridCell(row=0, column=i, frames=roi.spatial_bounds[:2],
                       rows=roi.spatial_bounds[2:], name=roi.name) for i, roi in enumerate(rois)]
    stored = {project.workspace.rois[row.roi_id].name: row for row in model.predict_rois(rois).rois}
    scan = model.predict(path)
    on_scan = {row.roi_id: row for row in scan.roi_statistics(layout).rois}

    assert set(on_scan) == set(stored) == {"t08", "t09", "t10"}
    for name, row in on_scan.items():
        expected = stored[name]
        assert (row.n_pixels, row.n_removed) == (expected.n_pixels, expected.n_removed), name
        for field in ("mean", "sd", "median", "share_above_dcrit", "share_above_t2crit"):
            assert getattr(row, field) == pytest.approx(getattr(expected, field), rel=1e-4, nan_ok=True,
                                                        abs=1e-6), (name, field)
    assert unusual_rois(scan.roi_prediction(layout)) == ("t10",)
    assert scan.roi_statistics(layout, exclude_dmodx=False).exclusion is None


def test_a_layout_cell_outside_the_scan_or_a_repeated_name_is_refused(tray):
    from enginir import GridCell

    project, _scan, path = tray
    prediction = project.fit("API", n_components=2, cv=3).predict(path)
    n_frames, height = prediction.map.shape
    inside = GridCell(row=0, column=0, frames=(2, 5), rows=(0, height - 1), name="A1")
    with pytest.raises(ValueError, match="Cell 'B1' .* is outside the scan"):
        prediction.roi_statistics([inside, GridCell(row=1, column=0, frames=(2, 5),
                                                    rows=(0, height), name="B1")])
    with pytest.raises(ValueError, match="Cell names must be unique"):
        prediction.roi_statistics([inside, inside])


# -- The reference correction of a prediction (Model.predict, as Project.add_dataset) -----


def test_predict_takes_the_reference_choices_of_add_dataset(tray, tmp_path):
    """A line chooses how each new scan is corrected: frames of the scan or detector levels
    give the same correction as the registered scan's own (its frames are dark 120 and white
    3400 counts); nothing given uses the defaults; levels exclude references."""
    import shutil

    project, _scan, path = tray
    model = project.fit("API", n_components=2, cv=3)
    registered = model.predict(path).map
    new = shutil.copy(path, tmp_path / "new_scan.h5")
    n = registered.shape[0]  # every frame of the scan, its 2 dark and 2 white frames too
    by_frames = model.predict(new, dark_frames=(0, 1), white_frames=(n - 2, n - 1)).map
    by_levels = model.predict(new, black_level=120, white_level=3400).map
    np.testing.assert_allclose(by_frames, registered, rtol=1e-5)
    np.testing.assert_allclose(by_levels, registered, rtol=1e-5)
    assert not np.allclose(model.predict(new).map, registered, rtol=1e-3)
    assert not np.allclose(model.predict(path, black_level=0, white_level=4000).map, registered,
                           rtol=1e-3), "a registered scan with levels given is corrected anew"
    with pytest.raises(ValueError, match="Detector levels correct without references"):
        model.predict(new, black_level=120, dark_frames=(0, 1))


def test_check_file_gives_the_refusal_of_predict_without_predicting(tray, tmp_path, monkeypatch):
    """A line's job template is checked before scans arrive: check_file says what predict
    would refuse (the same words; the in-memory dataset's id is new each time), and accepts
    what predict accepts, without predicting."""
    import re
    import shutil

    import enginir._workflow as workflow

    project, _scan, path = tray
    model = project.fit("API", n_components=2, cv=3)
    new = str(shutil.copy(path, tmp_path / "new_scan.h5"))
    other = str(tmp_path / "other_bands.h5")
    save_hdf5(other, np.full((6, HEIGHT, N_BANDS - 4), 2000, dtype=np.uint16),
              np.linspace(1000, 1600, N_BANDS - 4))
    def without_ids(text):
        return re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "<id>", text)

    refused = [(other, {}), (new, {"black_level": 120, "dark_frames": (0, 1)}),
               (new, {"dark_frames": (0, 999)}), (str(tmp_path / "missing.h5"), {})]
    for file, choice in refused:
        with pytest.raises((ValueError, OSError)) as raised:
            model.predict(file, **choice)
        reason = model.check_file(file, **choice)
        assert reason is not None and without_ids(reason) == without_ids(str(raised.value)), \
            (file, choice, reason)

    reason = model.check_file(new, wavelength_table="no such table")
    assert reason is not None and reason.startswith("Unknown wavelength table 'no such table'")

    def no_prediction(**_kwargs):
        raise AssertionError("check_file predicted the file")

    monkeypatch.setattr(workflow, "predict_with_model", no_prediction)
    assert model.check_file(new, black_level=120, white_level=3400) is None
    assert model.check_file(path) is None
    model.retire("replaced")
    assert "is retired" in (model.check_file(new) or "")


def test_predicting_rois_reads_only_the_per_roi_training_diagnostics(tray, monkeypatch):
    """The model's diagnostics also hold per-pixel arrays of every calibration pixel; an ROI
    prediction reads only the per-ROI shares and scores it uses."""
    import h5py

    project, _dataset, _path = tray
    model = project.fit("API", n_components=2, cv=3)
    read: list[str] = []
    real = h5py.Dataset.__getitem__

    def recording(self, key):
        read.append(self.name)
        return real(self, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", recording)
    prediction = model.roi_prediction()
    assert prediction.pixels and prediction.training_share_range is not None
    diagnostics = [name for name in read if "/artifact_refs/diagnostics/" in name]
    assert not any(name.rsplit("/", 1)[1] in ("x_scores_", "scores_", "t2", "dmodx")
                   for name in diagnostics), diagnostics


# -- The excluded pixels of a scan (Prediction.excluded_pixels): the statistics' own rule ---


def test_the_excluded_pixels_are_the_ones_the_statistics_leave_out(tmp_path):
    """Inside every cell, the mask holds exactly the pixels roi_statistics removes, at the
    model's own setting, with nothing excluded and at another level."""
    from enginir import GridCell
    from tests._scans import tray_project

    project, _dataset, path = tray_project(tmp_path, odd="t10")
    model = project.fit("API", n_components=2, cv=3,
                        fit_spec={"exclusion": {"method": "dmodx", "level": 0.95}})
    scan = model.predict(path)
    rois = [project.roi(f"t{i:02d}") for i in range(1, 11)]
    layout = [GridCell(row=0, column=i, frames=roi.spatial_bounds[:2],
                       rows=roi.spatial_bounds[2:], name=roi.name) for i, roi in enumerate(rois)]
    total = 0
    for setting in (None, False, 0.5):
        mask = scan.excluded_pixels(setting)
        assert mask.dtype == bool and mask.shape == scan.map.shape
        rows = {row.roi_id: row for row in scan.roi_statistics(layout, exclude_dmodx=setting).rois}
        for cell in layout:
            window = (slice(cell.frames[0], cell.frames[1] + 1),
                      slice(cell.rows[0], cell.rows[1] + 1))
            left_out = mask[window]
            row = rows[cell.name]
            assert int(left_out.sum()) == row.n_removed, (setting, cell.name)
            kept = scan.map[window][~left_out & np.isfinite(scan.map[window])]
            mean = float(kept.mean()) if kept.size else float("nan")
            assert mean == pytest.approx(row.mean, rel=1e-6, nan_ok=True), (setting, cell.name)
            total += row.n_removed
        if setting is False:
            assert not mask.any()
    assert total > 0, "the levels exclude pixels, so the comparison means something"
    with pytest.raises(ValueError, match="between 0 and 1"):
        scan.excluded_pixels(1.5)


def test_a_model_without_its_own_exclusion_leaves_nothing_out_by_default(tray):
    project, _scan, path = tray
    scan = project.fit("API", n_components=2, cv=3).predict(path)
    assert not scan.excluded_pixels().any()
    assert scan.excluded_pixels(0.5).any()

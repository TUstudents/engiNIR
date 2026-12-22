"""Smoke tests for the split prediction view."""

from __future__ import annotations

from enginir.project import FitSpec

from pathlib import Path
import types
from threading import Event

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QMessageBox

from enginir import Project
from enginir.project import PredictionRun
from tests._qt import wait_until
from tests import _project_payloads as build


@pytest.fixture()
def project_state(tmp_path):
    from enginir.viewer._state import ProjectState

    state = ProjectState()
    state.new_project(str(tmp_path / "prediction.h5"))
    return state


def _seed_model_run(project_state):
    project_state.model_runs["model_1"] = build.model_run(
        fit_spec=FitSpec().to_dict(),
        model_run_id="model_1",
        sample_set_id="sample_set_1",
        signal_domain_id="signal_domain_1",
        hyperparameters={},
        cv_spec={},
        metrics={},
        artifact_refs={},
    )
    project_state.active_model_name = "model_1"


def test_prediction_view_warns_when_no_models(qapp, project_state, monkeypatch):
    from enginir.viewer._prediction import PredictionView

    infos: list[str] = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: infos.append("info"))

    view = PredictionView(project_state)
    view.predict_btn_clicked()

    assert infos == ["info"]
    assert "fit or load a model" in view._readiness_status.text().lower()


def test_prediction_view_cancel_button_requests_cooperative_cancel(qapp, project_state):
    from enginir.viewer._prediction import PredictionView

    view = PredictionView(project_state)
    cancel_event = Event()
    view._job_cancel_event = cancel_event
    view._set_busy(True, "Running prediction...")

    assert view._btn_cancel.isEnabled()
    view._cancel_prediction_clicked()

    assert cancel_event.is_set()
    assert not view._btn_cancel.isEnabled()
    assert "canceling" in view._service_status.label.text().lower()


def test_prediction_map_widget_orients_map_like_spatial_canvas_and_adds_colorbar(qapp):
    from enginir.viewer._prediction import PredictionMapWidget

    widget = PredictionMapWidget()
    spatial_map = np.array(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ],
        dtype=np.float32,
    )

    widget.update_data({"spatial_map": spatial_map, "target_unit": "mg"})

    rendered = np.asarray(widget._ax.images[0].get_array(), dtype=np.float32)
    np.testing.assert_allclose(rendered, spatial_map.T)
    assert widget._ax.get_xlabel() == "Frame"
    assert widget._ax.get_ylabel() == "Row"
    assert widget._colorbar is not None
    assert widget._colorbar.ax.get_ylabel() == "Prediction (mg)"
    assert len(widget._fig.axes) == 2
    assert "2 frames x 3 rows shown" in widget._stats_label.text()

    widget.clear()

    assert widget._colorbar is None
    assert len(widget._fig.axes) == 1


def _subsampled_map_payload() -> dict:
    frames, rows = np.meshgrid(np.arange(12), np.arange(5), indexing="ij")
    spatial_map = np.stack([frames + 0.1 * rows, -frames.astype(float)], axis=-1)
    return {"spatial_map": spatial_map.astype(np.float32), "target_unit": "%",
            "output_names": ["moisture", "fat"], "map_step": 3, "full_map_shape": (36, 15)}


def test_a_subsampled_map_shows_and_exports_true_frames_and_rows(qapp, tmp_path):
    """The preview keeps every 3rd frame and row; axes, hover and CSV use true indices."""
    import csv

    from enginir.viewer._plot_panel import PlotFrame
    from enginir.viewer._prediction import PredictionMapWidget

    widget = PredictionMapWidget()
    frame = PlotFrame("predict.map", widget.plot_title, widget, widget,
                      provenance=lambda: {"project_id": "p"})
    frame.show()
    payload = _subsampled_map_payload()
    widget.update_data(payload)
    assert frame.title == "Prediction map (%)"
    assert widget._ax.get_xlim()[1] == pytest.approx(12 * 3 - 0.5)

    widget._on_motion(types.SimpleNamespace(inaxes=widget._ax, xdata=7.2, ydata=4.0))
    assert widget.hover_text.startswith("Frame 6 | Row 3 |")  # preview pixel (2, 1)

    frame.export_csv(tmp_path / "map.csv")
    lines = (tmp_path / "map.csv").read_text(encoding="utf-8").splitlines()
    provenance = dict(line[2:].split(": ", 1) for line in lines if line.startswith("# "))
    assert provenance["preview_step"] == "3"
    assert provenance["full_map_shape"] == "36 frames x 15 rows"
    assert provenance["output"] == "moisture"
    header, *rows = list(csv.reader(line for line in lines if not line.startswith("# ")))
    assert header == ["row\\frame", *(str(3 * i) for i in range(12))]
    assert [row[0] for row in rows] == [str(3 * i) for i in range(5)]
    np.testing.assert_allclose(np.array([row[1:] for row in rows], dtype=float),
                               payload["spatial_map"][..., 0].T, rtol=1e-6)


def test_header_controls_select_the_output_and_pan_zoom_and_reset_the_view(qapp):
    from enginir.viewer._plot_panel import PlotPanel
    from enginir.viewer._prediction import PREDICTION_HISTOGRAM, PredictionMapWidget

    widget = PredictionMapWidget()
    histogram = PlotPanel(PREDICTION_HISTOGRAM)
    widget.displayed_map_changed.connect(histogram.update_data)
    widget.resize(600, 400)
    widget.show()
    histogram.show()
    payload = _subsampled_map_payload()
    widget.update_data(payload)
    _layer, combo, pan, zoom, reset = widget.header_widgets()

    def histogram_total():
        table = histogram.table()
        assert table is not None
        return int(np.sum(table.columns[2].values))

    assert histogram_total() == 12 * 5
    combo.setCurrentIndex(1)  # the histogram follows the selected output
    np.testing.assert_allclose(widget._ax.images[0].get_array(), payload["spatial_map"][..., 1].T)
    edges = histogram.table().columns[0].values  # type: ignore[union-attr]
    assert edges.min() == pytest.approx(-11.0)

    pan.click()
    assert pan.isChecked() and not zoom.isChecked()
    zoom.click()
    assert zoom.isChecked() and not pan.isChecked()
    zoom.click()
    assert not zoom.isChecked()

    full = widget._ax.get_xlim()
    widget._ax.set_xlim(3.0, 9.0)  # as after zooming in
    widget._toolbar.push_current()
    reset.click()
    assert widget._ax.get_xlim() == pytest.approx(full)


def _session_result(run_id, spatial_map, *, dmodx=None, t2=None, diagnostics=None,
                    artifact_refs=None, source="/data/scan.h5"):
    """An in-memory prediction as the service returns it."""
    from enginir.prediction import PredictionResult

    frames, height = spatial_map.shape[:2]
    dataset = build.dataset(
        np.array([1.0, 2.0, 3.0], dtype=np.float32),
        dataset_id="dataset_1",
        source_path=source,
        source_format="hdf5",
        cube_shape=(frames, height, 3),
        n_bands=3,
    )
    reference_correction = build.reference_correction(reference_correction_id="cal_1", dataset_id="dataset_1")
    run = PredictionRun(prediction_run_id=run_id, dataset_id="dataset_1",
                        reference_correction_id="cal_1", model_run_id="model_1",
                        signal_domain_id="signal_domain_1", preprocessing_recipe_id="recipe_1",
                        artifact_refs=dict(artifact_refs or {"spatial_map_shape": (frames, height)}),
                        created_at="2026-11-07T10:00:00+00:00")
    return PredictionResult(dataset=dataset, reference_correction=reference_correction, prediction_run=run,
                            y_pred=spatial_map.reshape(-1), spatial_map=spatial_map,
                            t2=None if t2 is None else t2.reshape(-1),
                            dmodx=None if dmodx is None else dmodx.reshape(-1),
                            diagnostics=diagnostics, provenance={"created_at": "now"})


def test_session_predictions_are_bounded_and_the_latest_is_shown(qapp, project_state):
    from enginir.viewer._prediction import PredictionView
    from enginir.viewer._state import SESSION_PREDICTIONS

    _seed_model_run(project_state)
    view = PredictionView(project_state)
    for index in range(SESSION_PREDICTIONS + 1):
        project_state.add_prediction(_session_result(
            f"p{index}", np.full((2, 3), float(index), dtype=np.float32)))
    assert list(project_state.predictions) == [f"p{i}" for i in range(1, SESSION_PREDICTIONS + 1)]
    payload = view.workspace_visual_payload()
    assert payload is not None
    np.testing.assert_allclose(payload["spatial_map"], SESSION_PREDICTIONS)
    assert payload["layers"] == {}, "no diagnostics without projection data"

    project_state.new_project(str(project_state.project_path) + ".other.h5")
    assert project_state.predictions == {}, "a project switch drops the session predictions"


def test_prediction_summary_reports_run_metadata_and_applicability(qapp, project_state):
    from enginir.viewer._prediction import PredictionView

    _seed_model_run(project_state)
    view = PredictionView(project_state)
    refs = {"spatial_shape": (2, 3), "prediction_min": 1.0, "prediction_max": 4.0,
            "clip_low_count": 2, "clip_high_count": 3, "near_zero_denominator_count": 1}
    summary = {"dcrit_095": 2.0, "t2_crit_095": 9.0, "n_pixels": 6, "n_above_dcrit": 3,
               "share_above_dcrit": 0.5, "n_above_t2crit": 0, "share_above_t2crit": 0.0,
               "mean_prediction_within_limits": 1.5, "mean_prediction_outside_limits": 3.5}
    grid = np.ones((2, 3), dtype=np.float32)
    project_state.add_prediction(_session_result("p", grid, dmodx=grid, t2=grid,
                                                 diagnostics=summary, artifact_refs=refs))
    text = view.workspace_summary()
    assert text["map_shape"] == "3 x 2" and text["map_range"] == "1 .. 4"
    assert text["clipping"] == ("reflectance clipped: 2 below 1e-6, 3 above 1, "
                                "1 with white ≈ dark")
    assert text["diagnostics"] == ("50 % above DCrit, 0 % above T²Crit (whole map, background "
                                   "included)\nMean prediction: 1.5 within the limits, "
                                   "3.5 outside")
    assert text["dataset"] == "scan.h5" and "not stored" in text["status"]

    project_state.add_prediction(_session_result("old", grid))
    assert view.workspace_summary()["diagnostics"] == "not available"


def test_the_layer_selector_shows_the_diagnostics_and_marks_pixels_above_the_limit(qapp):
    from enginir.viewer._prediction import PredictionMapWidget

    widget = PredictionMapWidget()
    prediction = np.arange(6, dtype=np.float32).reshape(3, 2)
    dmodx = np.array([[0.5, 0.7], [3.0, 0.2], [0.1, 0.9]], dtype=np.float32)
    payload = {"spatial_map": prediction, "layers": {"DModXPS": dmodx, "T²PS": dmodx * 2},
               "diagnostics": {"dcrit_095": 1.0, "n_above_dcrit": 1, "share_above_dcrit": 1 / 6,
                               "t2_crit_095": 4.0, "n_above_t2crit": 1,
                               "share_above_t2crit": 1 / 6}}
    shown: list = []
    widget.displayed_map_changed.connect(shown.append)
    widget.update_data(payload)
    assert len(widget._ax.images) == 1

    widget.set_layer("DModXPS")
    np.testing.assert_allclose(widget._ax.images[0].get_array(), dmodx.T)
    overlay = widget._ax.images[1].get_array()
    assert int((~np.ma.getmaskarray(overlay)).sum()) == 1, "one pixel above DCrit is marked"
    assert not np.ma.getmaskarray(overlay)[0, 1]  # frame 1, row 0 (shown transposed)
    assert "above DCrit 1: 1 pixels (16.7 %)" in widget._stats_label.text()
    assert widget.plot_title == "DModXPS map"
    assert shown[-1]["quantity"] == "DModXPS" and shown[-1]["limit"] == 1.0
    assert widget.plot_table_metadata()["layer"] == "DModXPS"

    widget.update_data({"spatial_map": prediction})  # a model without projection data
    model = widget._layer_combo.model()
    assert not any(model.item(i).isEnabled() for i in (1, 2, 3))
    assert widget._current_display_map is None
    texts = " ".join(text.get_text() for text in widget._ax.texts)
    assert "not available" in texts


# -- Predict ROIs and Predict map on a real project (viewer contract §3) ---------------------


@pytest.fixture()
def fitted_tray(tray):
    from enginir import PreprocessingRecipe
    from enginir.viewer._state import ProjectState

    project, _dataset, path = tray
    model = project.fit("API", recipe=PreprocessingRecipe(snv=True), n_components=2, cv=3)
    state = ProjectState()
    state.open_project(str(project.path))
    return project, model, state, path


def test_predict_map_names_the_chain_and_refuses_an_incompatible_file(
        qapp, fitted_tray, tmp_path):
    from enginir.io import save_hdf5
    from enginir.viewer._predict_dialogs import PredictMapDialog
    from enginir.viewer._prediction import PredictionView

    project, model, state, _path = fitted_tray
    raw = tmp_path / "raw.h5"
    save_hdf5(raw, np.full((4, 5, 24), 2000, dtype=np.uint16), np.linspace(1000, 1600, 24))
    raw_id = project.add_dataset(raw, unit="DN").record.dataset_id
    state.open_project(str(project.path))
    view = PredictionView(state)
    choices = view._model_choices()
    assert [choice.name for choice in choices] == [model.name], "names, not ids"
    assert "Absorbance → SNV" in choices[0].chain and "dark/white references" in choices[0].chain
    tray_id = next(d for d in state.datasets if d != raw_id)
    assert view._map_check(model.record.model_run_id, tray_id) is None
    reason = view._map_check(model.record.model_run_id, raw_id)
    assert reason is not None and "raw_dn" in reason
    dialog = PredictMapDialog(choices, [(tray_id, "tray"), (raw_id, "raw")],
                              check=view._map_check, default_file=raw_id)
    ok = dialog._buttons.button(dialog._buttons.StandardButton.Ok)
    assert ok is not None and not ok.isEnabled() and "Cannot predict" in dialog._reason.text()
    dialog._file_combo.setCurrentIndex(dialog._file_combo.findData(tray_id))
    assert ok.isEnabled()


def test_the_prediction_interval_layer_shows_the_pixel_intervals_and_none_outside_the_model(
        qapp, fitted_tray, monkeypatch):
    """The half-width at 0.95 of the library, its own scale, pixels outside the model marked,
    the median and the share without an interval, and ± in the hover readout."""
    from enginir.viewer._predict_dialogs import PredictMapDialog
    from enginir.viewer._prediction import PredictionMapWidget, PredictionView

    _project, model, state, path = fitted_tray
    monkeypatch.setattr(PredictMapDialog, "exec", lambda self: self.DialogCode.Accepted)
    view = PredictionView(state)
    view.predict_btn_clicked()
    wait_until(qapp, lambda: bool(state.predictions), timeout=30)
    predicted = model.predict(path)
    expected = predicted.interval_map(0.95)
    assert expected is not None
    outside = np.isnan(expected)
    assert outside.any() and not outside.all(), "the dark and white frames are outside"

    widget = PredictionMapWidget()
    payload = view.workspace_visual_payload()
    assert payload is not None
    widget.update_data(payload)
    widget.set_layer("Prediction interval")
    shown = widget._ax.images[0].get_array()
    np.testing.assert_allclose(np.ma.filled(shown, np.nan), expected.T, rtol=1e-6)
    assert widget._ax.images[0].get_clim() == pytest.approx(
        (np.nanmin(expected), np.nanmax(expected)), rel=1e-6)
    label = widget._stats_label.text()
    median = float(np.median(expected[~outside]))
    assert f"95 % interval: median ± {median:.3g}" in label
    assert f"no interval for {int(outside.sum())} pixels" in label
    assert widget.plot_title.startswith("± 95 % prediction interval")

    frame, row = np.argwhere(~outside)[0]
    assert f"± {expected[frame, row]:.3g} (95 %)" in widget.describe_pixel(int(frame), int(row))
    frame, row = np.argwhere(outside)[0]
    assert "no interval (outside the model)" in widget.describe_pixel(int(frame), int(row))
    assert "95 % interval: median ±" in view.workspace_summary()["diagnostics"]

    # The model's (N, K, A) come with the map: the DModXPS bar's level scale and the
    # hover's level use the limits of the model's own DCrit.
    from enginir.validation import dmodx_limit

    args = payload["limit_args"]
    assert args is not None
    assert dmodx_limit(*args, 0.95) == pytest.approx(payload["diagnostics"]["dcrit_095"])
    assert predicted.limit_args == args, "a script's Prediction has the same (N, K, A)"
    widget.set_layer("DModXPS")
    assert widget._level_axis.get_visible() == bool(widget._view.levels)
    assert "level " in widget.describe_pixel(int(frame), int(row))


def test_predict_rois_compares_models_and_the_exclusion_needs_no_new_prediction(
        qapp, fitted_tray, monkeypatch):
    from enginir.viewer import _prediction
    from enginir.viewer._predict_dialogs import PredictRoisDialog
    from enginir.viewer._prediction import PredictionView

    project, model, state, _path = fitted_tray
    other = project.fit("API", n_components=3, cv=3)
    state.open_project(str(project.path))

    def accept(self):
        for row in range(self._model_list.count()):
            item = self._model_list.item(row)
            item.setCheckState(item.checkState().Checked)
        return self.DialogCode.Accepted

    monkeypatch.setattr(PredictRoisDialog, "exec", accept)
    calls: list[str] = []
    real = _prediction.predict_rois
    monkeypatch.setattr(_prediction, "predict_rois",
                        lambda **kw: calls.append(kw["model_name"]) or real(**kw))
    view = PredictionView(state)
    view.predict_rois_clicked()
    wait_until(qapp, lambda: len(view._roi_predictions) == 2, timeout=30)
    rows = view.roi_results_payload()["roi_rows"]
    assert {row["model"] for row in rows} == {model.name, other.name} and len(rows) == 6
    assert set(view.roi_results_payload()["rmsep"]) == {model.name, other.name}

    before = view.roi_results_payload()
    view._exclusion_check.setChecked(True)
    view._exclusion_level.setValue(0.5)  # a strict limit removes pixels
    after = view.roi_results_payload()
    assert after is not before and sum(row["removed"] for row in after["roi_rows"]) > 0
    assert len(calls) == 2, "recalculated from the predicted pixels"
    assert "excluded" in after["exclusion_text"]

    # The histogram shows the pixels behind the statistics: the kept ROI pixels per model.
    shown = {"values": np.full((4, 4), -60.0), "provenance": {}}  # a background-only map
    histogram = view.histogram_payload(shown)
    assert histogram is not None
    series = dict(histogram["series"])
    assert set(series) == {model.name, other.name}, "the ROI pixels, not the map"
    for name in series:
        kept = sum(row["pixels"] - row["removed"] for row in after["roi_rows"]
                   if row["model"] == name)
        assert series[name].size == kept
    view._exclusion_check.setChecked(False)
    every = view.histogram_payload(shown)["series"]
    assert sum(values.size for _name, values in every) > sum(v.size for v in series.values())


def test_an_roi_prediction_of_a_project_left_meanwhile_is_not_shown(
        qapp, fitted_tray, monkeypatch, tmp_path):
    """One project's ROI results never appear in another project opened while they ran."""
    import threading

    from enginir.viewer import _prediction
    from enginir.viewer._predict_dialogs import PredictRoisDialog
    from enginir.viewer._prediction import PredictionView

    project, _model, state, _path = fitted_tray
    state.open_project(str(project.path))
    monkeypatch.setattr(PredictRoisDialog, "exec", lambda self: self.DialogCode.Accepted)
    release = threading.Event()
    real = _prediction.predict_rois

    def held(**kw):
        release.wait(30)
        return real(**kw)

    monkeypatch.setattr(_prediction, "predict_rois", held)
    shown: list[str] = []
    monkeypatch.setattr(_prediction.QMessageBox, "information",
                        lambda _parent, title, text: shown.append(text))
    view = PredictionView(state)
    view.predict_rois_clicked()
    other = Project.create(tmp_path / "other.h5")
    state.open_project(str(other.path))
    release.set()
    wait_until(qapp, lambda: view._job_cancel_event is None, timeout=30)
    assert view._roi_predictions == []
    assert len(shown) == 1 and "ROI prediction finished for project" in shown[0]


def test_a_map_prediction_of_a_project_left_meanwhile_brings_no_roi_results(
        qapp, fitted_tray, monkeypatch, tmp_path):
    """The map job also predicts the file's prediction ROIs; when it ends after another
    project was opened, neither the map nor those ROI results reach the new project."""
    import threading

    from enginir.viewer import _prediction
    from enginir.viewer._predict_dialogs import PredictMapDialog
    from enginir.viewer._prediction import PredictionView

    project, _model, state, _path = fitted_tray
    state.open_project(str(project.path))
    dataset_id = next(iter(project.workspace.datasets))
    monkeypatch.setattr(PredictMapDialog, "exec", lambda self: self.DialogCode.Accepted)
    monkeypatch.setattr(PredictMapDialog, "dataset_id", property(lambda self: dataset_id))
    release = threading.Event()
    real = _prediction.predict_rois

    def held(**kw):
        release.wait(30)
        return real(**kw)

    monkeypatch.setattr(_prediction, "predict_rois", held)
    shown: list[str] = []
    monkeypatch.setattr(_prediction.QMessageBox, "information",
                        lambda _parent, title, text: shown.append(text))
    view = PredictionView(state)
    view.predict_btn_clicked()
    other = Project.create(tmp_path / "other.h5")
    state.open_project(str(other.path))
    release.set()
    wait_until(qapp, lambda: view._job_cancel_event is None and bool(shown), timeout=30)
    assert view._roi_predictions == [], "no ROI rows of the project left"
    assert not state.predictions and len(shown) == 1


def test_a_map_of_a_file_without_prediction_rois_drops_the_old_roi_results(
        qapp, fitted_tray, monkeypatch, tmp_path):
    """Map and ROI results always describe the same data file."""
    import shutil

    from enginir.viewer._predict_dialogs import PredictMapDialog
    from enginir.viewer._prediction import PredictionView

    project, model, state, path = fitted_tray
    copy = tmp_path / "other" / "tray.h5"
    copy.parent.mkdir()
    shutil.copy(path, copy)
    n = 2 + 10 * 4 + 2
    other_id = project.add_dataset(copy, dark_frames=(0, 1),
                                   white_frames=(n - 2, n - 1)).record.dataset_id
    state.open_project(str(project.path))
    view = PredictionView(state)
    view._set_roi_predictions([model.roi_prediction()], scope="tray")
    assert view.roi_results_payload()["roi_rows"]
    label = view._map_file_label(other_id)
    assert label.endswith("no prediction ROIs") and "other" in label
    monkeypatch.setattr(PredictMapDialog, "exec", lambda self: self.DialogCode.Accepted)
    monkeypatch.setattr(PredictMapDialog, "dataset_id", property(lambda self: other_id))
    view.predict_btn_clicked()
    wait_until(qapp, lambda: bool(state.predictions), timeout=30)
    wait_until(qapp, lambda: not view._roi_predictions, timeout=10)
    payload = view.roi_results_payload()
    assert not payload["roi_rows"] and "No prediction ROIs on" in payload["message"]
    assert view.workspace_summary()["rois"].startswith("No prediction ROIs on")


def test_hovering_a_map_pixel_describes_it_in_the_status_line(qapp):
    """Frame, row, prediction against the color range, DModX against DCrit and the
    exclusion limit, T² and the prediction ROI under the cursor; leaving clears it."""
    from enginir.viewer._prediction import PredictionMapWidget

    widget = PredictionMapWidget()
    shown: list[str] = []
    widget.hovered.connect(shown.append)
    prediction = np.array([[2.0, 12.0], [5.0, 0.5], [4.0, 6.0]], dtype=np.float32)
    dmodx = np.array([[0.5, 3.0], [1.2, 0.1], [0.2, 0.9]], dtype=np.float32)
    widget.update_data({"spatial_map": prediction, "layers": {"DModXPS": dmodx, "T²PS": dmodx * 2},
                        "diagnostics": {"dcrit_095": 1.0}, "colour_range": (1.0, 10.0),
                        "removed_limit": 2.0,
                        "roi_overlays": [((0, 0, 1, 1), "03  12", "03")]})
    # spatial_map is (frames, rows): the shown map is (rows, frames).
    text = widget.describe_pixel(1, 0)
    assert text == ("Frame 1 | Row 0 | Prediction 5 | DModXPS 1.2 (DCrit 0.95 1: above, "
                    "exclusion limit 2) | T²PS 2.4")
    text = widget.describe_pixel(0, 1)
    assert "Prediction 12 (above the color range)" in text
    assert "DModXPS 3 (DCrit 0.95 1: above, exclusion limit 2: excluded)" in text
    assert text.endswith("ROI 03")
    widget._on_motion(types.SimpleNamespace(inaxes=widget._ax, xdata=0.0, ydata=1.0))
    widget._on_motion(types.SimpleNamespace(inaxes=None, xdata=None, ydata=None))
    assert shown[-2].endswith("ROI 03") and shown[-1] == ""


def test_the_roi_table_shows_the_session_results_and_sorts_by_them(qapp, fitted_tray):
    """Per model: mean, SD, % excluded, % above DCrit, residual; read-only, following the
    pixel removal, sortable, and gone with another project (never stored)."""
    from enginir.viewer._prediction import PredictionView
    from enginir.viewer._roi_table import RoiTableModel

    project, model, state, _path = fitted_tray
    table = RoiTableModel(state)
    n_columns = table.columnCount()
    view = PredictionView(state)
    prediction = model.roi_prediction()
    glare = prediction.pixels[project.roi("t09").roi_id]
    dmodx = glare.dmodx.copy()
    dmodx[:4] = 1e3  # four pixels far outside the model
    prediction.pixels[project.roi("t09").roi_id] = type(glare)(y=glare.y, dmodx=dmodx,
                                                               t2=glare.t2)
    view._set_roi_predictions([prediction], scope="tray")
    assert table.columnCount() == n_columns + 5
    headers = [table.headerData(c, Qt.Orientation.Horizontal) for c in
               range(n_columns, n_columns + 5)]
    assert headers == [f"{model.name}: {h}" for h in
                       ("mean", "SD", "% excluded", "% above DCrit", "residual")]
    mean_column = n_columns
    row = table.row_of(project.roi("t09").roi_id)
    assert row is not None
    expected = next(r for r in view._roi_summaries[0].rois
                    if r.roi_id == project.roi("t09").roi_id)
    assert table.data(table.index(row, mean_column)) == f"{expected.mean:.3g}"
    assert not table.flags(table.index(row, mean_column)) & Qt.ItemFlag.ItemIsEditable
    training_row = table.row_of(project.roi("t01").roi_id)
    assert training_row is not None and table.data(table.index(training_row, mean_column)) == ""

    assert table.data(table.index(row, n_columns + 2)) == "0"
    view._exclusion_check.setChecked(True)
    removed = float(table.data(table.index(row, n_columns + 2)))
    assert removed >= 100 * 4 / glare.y.size - 0.5, "the table follows the pixel removal"

    table.sort(mean_column, Qt.SortOrder.DescendingOrder)
    means = [table.data(table.index(r, mean_column)) for r in range(table.rowCount())]
    filled = [float(m) for m in means if m]
    assert filled == sorted(filled, reverse=True) and means[len(filled):] == [""] * (
        len(means) - len(filled)), "by value, empty cells last"

    other = Project.create(Path(project.path).parent / "other.h5")
    state.open_project(str(other.path))
    assert state.roi_results == [] and table.columnCount() == len(
        ("Data file", "ROI", "Pixels", "Predict", "Sample"))


def test_the_per_roi_plot_rings_unusual_tablets_and_has_no_share_axis(qapp):
    from matplotlib.figure import Figure

    from enginir.viewer._predict_dialogs import _render_roi_results
    from enginir.viewer._theme import panel_colors

    def row(name, unusual):
        return {"roi": name, "roi_id": name, "model": "PLS", "mean": 5.0, "p05": 4.0,
                "p95": 6.0, "reference": None, "share_above_dcrit": 0.5, "unusual": unusual}

    def legend_texts(rows):
        fig = Figure()
        _render_roi_results(fig, {"roi_rows": rows}, panel_colors())
        assert len(fig.axes) == 1, "no right axis"
        return [text.get_text() for text in fig.axes[0].get_legend().get_texts()]

    # The ring follows the library's mark only, not a share the viewer compares itself.
    assert not any("unusual" in t for t in legend_texts([row("01", False), row("02", False)]))
    assert any("unusual" in t for t in legend_texts([row("01", False), row("02", True)]))


def test_the_summary_names_file_and_model_once_and_controls_change_the_map(
        qapp, fitted_tray, monkeypatch):
    from enginir.viewer._predict_dialogs import PredictMapDialog
    from enginir.viewer._prediction import PredictionView

    _project, model, state, _path = fitted_tray
    monkeypatch.setattr(PredictMapDialog, "exec", lambda self: self.DialogCode.Accepted)
    view = PredictionView(state)
    view.predict_btn_clicked()
    wait_until(qapp, lambda: bool(state.predictions) and bool(view._roi_predictions),
                timeout=30)
    summary = view.workspace_summary()
    assert summary["headline"].startswith("Map of tray.h5 with " + model.name)
    shown = "\n".join(summary[key] for key in ("headline", "rois", "signal", "target",
                                                 "reference_correction", "map_shape", "clipping"))
    assert shown.count("tray.h5") == 1 and shown.count(model.name) == 1
    assert "Map: tray.h5" in view.status_text() and model.name in view.status_text()

    before = view.workspace_visual_payload()
    assert before is not None and before["show_roi_outlines"]
    view.set_colour_limits((2.0, 4.0))
    assert view.colour_limits == (2.0, 4.0) and view._colour_mode.currentData() == "own"
    view._show_outlines.setChecked(False)
    after = view.workspace_visual_payload()
    assert after is not before and not after["show_roi_outlines"]
    view._histogram_source.setCurrentIndex(view._histogram_source.findData("map"))
    map_payload = {"values": np.ones((2, 2)), "provenance": {}}
    assert view.histogram_payload(map_payload) is map_payload
    view.set_colour_limits(None)
    assert view.colour_limits is None


# -- Waiting prediction ROIs -----------------------------------------------------------


def test_an_roi_with_some_pixels_above_dcrit_inside_the_model_is_not_ringed(qapp, tmp_path):
    """Between the calibration median and 90th percentile: inside, no ring (one rule)."""
    from enginir.prediction import RoiPixels, RoiPrediction, roi_prediction_statistics
    from enginir.viewer._prediction import PredictionView
    from enginir.viewer._state import ProjectState

    def pixels(share):
        dmodx = np.where(np.arange(20) < round(20 * share), 2.0, 0.5).astype(np.float32)
        return RoiPixels(y=np.ones(20, np.float32), dmodx=dmodx, t2=np.zeros(20, np.float32))

    prediction = RoiPrediction(model_run_id="m", model_name="PLS", target_id="t",
                               pixels={"inside": pixels(0.1), "outside": pixels(0.5)},
                               dcrit_095=1.0, training_share_range=(0.0, 0.02, 0.3))
    view = PredictionView(ProjectState())
    view._roi_predictions = [prediction]
    view._roi_summaries = [roi_prediction_statistics(prediction, target_assignments={})]
    view._results_revision += 1
    rows = {row["roi_id"]: row for row in view.roi_results_payload()["roi_rows"]}
    assert rows["inside"]["share_above_dcrit"] == pytest.approx(0.1)
    assert (rows["inside"]["unusual"], rows["outside"]["unusual"]) == (False, True)


def test_the_map_colours_keep_the_range_the_model_was_fitted_on(qapp, fitted_tray):
    """Editing a target value after the fit does not stretch a fitted model's map range."""
    from enginir.viewer._prediction import PredictionView

    project, model, state, _path = fitted_tray
    fitted = model.calibration_range
    assert fitted is not None and fitted[1] < 75.0
    calibration_roi = next(roi for roi in project.workspace.rois.values()
                           if roi.job == "calibration")
    target_id = project.workspace.sample_sets[model.record.sample_set_id].target_id
    state.set_roi_values([(calibration_roi.roi_id, target_id, 75.0)])
    state.wait_for_writes()
    view = PredictionView(state)
    dataset_id = next(iter(project.workspace.datasets))
    assert view._map_extras(model.record.model_run_id, dataset_id)["colour_range"] == fitted


def test_dim_outside_rois_gives_the_prediction_rois_as_regions(qapp, fitted_tray):
    """Display > Dim outside ROIs: the map fades everything but the prediction ROIs of the
    shown dataset; off (the default) leaves the map as it was."""
    from enginir.viewer._prediction import PredictionView

    project, model, state, _path = fitted_tray
    view = PredictionView(state)
    dataset_id = next(iter(project.workspace.datasets))
    assert "regions" not in view._map_extras(model.record.model_run_id, dataset_id)
    view._dim_outside.setChecked(True)
    regions = view._map_extras(model.record.model_run_id, dataset_id)["regions"]
    expected = {roi.spatial_bounds for roi in project.workspace.rois.values()
                if roi.job == "prediction" and roi.dataset_id == dataset_id}
    assert set(regions) == expected and len(expected) == 3


def test_the_prediction_progress_bar_fills_when_the_totals_are_known(qapp, project_state):
    from enginir.prediction import PredictionProgressEvent
    from enginir.viewer._prediction import PredictionView

    view = PredictionView(project_state)
    bar = view._service_status.progress
    view._on_prediction_progress(PredictionProgressEvent(
        phase="predict", message="", completed=3, total=10, unit="chunk", indeterminate=False))
    assert (bar.minimum(), bar.maximum(), bar.value()) == (0, 10, 3)
    assert "3/10" in view._service_status.label.text()
    view._on_prediction_progress(PredictionProgressEvent(phase="preflight", message=""))
    assert bar.maximum() == 0, "busy while the totals are unknown"


def test_predict_starts_with_the_model_fitted_last(qapp, fitted_tray, boxes):
    """A reopened project lists its models by id; the last of them is any model."""
    from dataclasses import replace

    from enginir.viewer._prediction import PredictionView

    _project, model, state, _path = fitted_tray
    fitted = {"m1": "2026-12-01T12:30:00+02:00",  # 10:30 UTC, the last one as text
              "m2": "2026-12-01T11:00:00+00:00", "m3": "2026-11-01T11:00:00+00:00"}
    state.active_model_name = None
    state.model_runs = {run_id: replace(model.record, model_run_id=run_id, created_at=time,
                                        name=run_id) for run_id, time in fitted.items()}
    view = PredictionView(state)
    assert view._default_model_id() == "m2"
    view._update_status()
    assert view._prediction_status.text() == "Ready: model m2"
    state.model_runs["m2"] = replace(state.model_runs["m2"], retired_enginir="1.9.7",
                                     retired_at="2026-12-02T11:00:00+00:00")
    assert view._default_model_id() == "m1", "a retired model predicts nothing"
    state.active_model_name = "m3"
    assert view._default_model_id() == "m3", "the model chosen or fitted in this session"
    assert view._require_models()
    state.model_runs = {run_id: replace(run, retired_enginir="1.9.7",
                                        retired_at="2026-12-02T11:00:00+00:00")
                        for run_id, run in state.model_runs.items()}
    assert not view._require_models()
    assert boxes.information == ["Every model of the project is retired. Fit a model before "
                                 "predicting."]


def test_the_colour_limits_dialog_takes_what_was_typed(qapp, fitted_tray, monkeypatch, boxes):
    from PyQt6.QtWidgets import QInputDialog

    from enginir.viewer._prediction import PredictionView
    from enginir.viewer._viewer import HSIViewer

    view = PredictionView(fitted_tray[2])
    typed, shown = [], []

    def get_text(*_args, text="", **_kwargs):
        shown.append(text)
        return typed.pop(0), True

    monkeypatch.setattr(QInputDialog, "getText", get_text)

    def ask(text):
        typed.append(text)
        window = types.SimpleNamespace(
            _prediction_view=view,
            _predict_map_widget=types.SimpleNamespace(user_limits=view.colour_limits))
        HSIViewer._ask_colour_limits(window)
        return view.colour_limits

    assert ask("0,5; 1,2") == (0.5, 1.2) and not boxes.warning
    assert ask("1, 2, 3") == (0.5, 1.2) and "not two numbers" in boxes.warning[0]
    assert ask("0.00012; 0.00034") == (0.00012, 0.00034), "small limits are not 0"
    assert ask("12.3456789; 13") == (12.3456789, 13.0)
    assert ask("") is None
    assert shown[1] == "0.5; 1.2" and shown[4] == "12.3456789; 13"


def test_the_legend_of_the_roi_results_covers_no_roi():
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    from enginir.viewer._predict_dialogs import _render_roi_results
    from enginir.viewer._theme import panel_colors

    rows = [{"roi_id": f"r{i}", "roi": f"T{i}", "model": "PLS 2 LV", "mean": 9.0 - i, "p05": 8.5 - i,
             "p95": 9.5 - i, "reference": None, "unusual": i == 0} for i in range(5)]
    fig = Figure(figsize=(4.5, 1.7))
    FigureCanvasAgg(fig)
    _render_roi_results(fig, {"roi_rows": rows}, panel_colors())
    fig.tight_layout()
    fig.canvas.draw()
    ax = fig.axes[0]
    renderer = fig.canvas.get_renderer()
    legend = ax.get_legend().get_window_extent(renderer)
    assert legend.y0 >= ax.get_window_extent(renderer).y1 - 1
    assert legend.y1 <= fig.bbox.height and legend.x1 <= fig.bbox.width

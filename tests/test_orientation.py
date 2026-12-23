"""A dataset's display orientation: flips shown, data kept as recorded."""

from __future__ import annotations

import h5py
import numpy as np
import pytest
from PyQt6.QtCore import QPointF

from enginir import Project, roi_grid
from enginir.io import project_store as store
from tests._scans import (
    CONTENT,
    FRAMES_PER_SAMPLE,
    HEIGHT,
    labelled_project,
    scan_file,
    tray_project,
)


def _dataset_attrs(path, dataset_id) -> dict:
    with h5py.File(path, "r") as f:
        return dict(f["datasets"][dataset_id].attrs)


# -- the library ------------------------------------------------------------------------


def test_the_flags_are_labels_stored_only_when_set(tmp_path):
    project, dataset = labelled_project(tmp_path)
    dataset_id = dataset.record.dataset_id
    before = {k: v for k, v in _dataset_attrs(project.path, dataset_id).items()}
    pixels = {name: roi.load_spectra(project.path).copy()
              for name, roi in project.rois.items()}
    assert "flip_frames" not in before and "flip_rows" not in before, "not set: not stored"
    assert (dataset.flip_frames, dataset.flip_rows) == (False, False)

    dataset.set_orientation(flip_frames=True, flip_rows=False)
    reopened = Project.open(project.path)
    shown = reopened.dataset(dataset.record.source_path)
    assert (shown.flip_frames, shown.flip_rows) == (True, False)
    after = _dataset_attrs(project.path, dataset_id)
    assert after.pop("flip_frames") is not None
    assert after.keys() == before.keys(), "only the flags change"
    for name, roi in reopened.rois.items():
        np.testing.assert_array_equal(roi.load_spectra(reopened.path), pixels[name])
        assert roi.spatial_bounds == project.rois[name].spatial_bounds

    shown.set_orientation(flip_frames=False, flip_rows=False)
    assert "flip_frames" not in _dataset_attrs(project.path, dataset_id)

    other = Project.create(tmp_path / "other.h5").add_dataset(dataset.record.source_path,
                                                             flip_rows=True)
    added = Project.open(other.project.path).dataset(dataset.record.source_path)
    assert (added.flip_frames, added.flip_rows) == (False, True), "a new dataset's flags"
    with pytest.raises(ValueError, match="True or False"):
        shown.set_orientation(flip_frames=1, flip_rows=False)


def test_a_re_save_and_a_registration_keep_the_flags(tmp_path):
    project, dataset = labelled_project(tmp_path)
    record = dataset.record
    dataset.set_orientation(flip_frames=True, flip_rows=True)
    # The record of before the change, saved again: the flags are labels, not content.
    store.save_dataset_record(project.path, record.dataset_id, record.to_dict())
    again = Project.open(project.path)
    path = record.source_path
    assert (again.dataset(path).flip_frames, again.dataset(path).flip_rows) == (True, True)
    again.add_dataset(path)  # registered: kept
    assert Project.open(project.path).dataset(path).flip_rows
    again.add_dataset(path, flip_rows=False)  # registered: changed, the other kept
    reread = Project.open(project.path).dataset(path)
    assert (reread.flip_frames, reread.flip_rows) == (True, False)


def test_a_missing_or_malformed_flag_reads_as_not_flipped(tmp_path):
    project, dataset = labelled_project(tmp_path)
    with h5py.File(project.path, "r+") as f:
        f["datasets"][dataset.record.dataset_id].attrs["flip_rows"] = "yes"
    reopened = Project.open(project.path).dataset(dataset.record.source_path)
    assert (reopened.flip_frames, reopened.flip_rows) == (False, False)


def test_a_copied_model_meets_its_dataset_shown_otherwise(tmp_path):
    project, dataset, _path = tray_project(tmp_path)
    model = project.fit("API", n_components=2)
    target = tmp_path / "job.h5"
    project.copy_model(model, target, rois=False)
    dataset.set_orientation(flip_frames=True, flip_rows=False)
    # The same dataset, shown otherwise: the same object, so the copy reuses it.
    project.copy_model(model, target, rois=False)
    copied = Project.open(target)
    assert not copied.dataset(dataset.record.source_path).flip_frames, "the target's own"



def _two_scan_project(tmp_path):
    """Two datasets of :func:`scan_file`, each with ROIs of every sample."""
    project = Project.create(tmp_path / "two.h5")
    project.add_target("API", unit="%")
    datasets = []
    for k in range(2):
        dataset = project.add_dataset(scan_file(tmp_path / f"scan{k}.h5", offset=5.0 * k))
        for i, value in enumerate(CONTENT):
            first = FRAMES_PER_SAMPLE * i
            dataset.add_roi(f"d{k}s{i}", frames=(first, first + FRAMES_PER_SAMPLE - 1),
                            rows=(0, HEIGHT - 1), values={"API": value})
        datasets.append(dataset)
    return project, datasets


def test_the_calibration_orientation_is_that_of_its_datasets_when_they_agree(tmp_path):
    project, (first, second) = _two_scan_project(tmp_path)
    model = project.fit("API", n_components=2)
    assert model.calibration_orientation == (False, False)
    first.set_orientation(flip_frames=True, flip_rows=False)
    assert model.calibration_orientation is None, "shown differently: no default"
    second.set_orientation(flip_frames=True, flip_rows=False)
    assert model.calibration_orientation == (True, False)
    # A model copied without ROIs (as engiNIR-PRINT copies one) keeps it.
    target = tmp_path / "job.h5"
    project.copy_model(model, target, rois=False)
    copied = Project.open(target).model(model.name)
    assert not Project.open(target).workspace.rois
    assert copied.calibration_orientation == (True, False)


def test_the_calibration_orientation_skips_datasets_no_longer_known(tmp_path):
    from enginir._workflow import calibration_orientation

    project, (first, second) = _two_scan_project(tmp_path)
    model = project.fit("API", n_components=2)
    second.set_orientation(flip_frames=False, flip_rows=True)
    ws = project.workspace
    known = {first.record.dataset_id: first.record}  # the other one is not in the mapping
    assert calibration_orientation(model.record, ws.calibration_sets, known) == (False, False)
    assert calibration_orientation(model.record, ws.calibration_sets, {}) is None


# -- the ROI grid -----------------------------------------------------------------------


GRID = dict(n_rows=2, n_columns=3, size=(10, 4), origin=(5, 2), spacing=(5, 2))


def _pixels(cells) -> set:
    return {(cell.frames, cell.rows) for cell in cells}


@pytest.mark.parametrize(("flip_frames", "flip_rows"), [(True, False), (False, True),
                                                         (True, True)])
def test_the_grid_names_its_cells_as_shown(flip_frames, flip_rows):
    plain = roi_grid(**GRID)
    shown = roi_grid(**GRID, flip_frames=flip_frames, flip_rows=flip_rows)
    assert _pixels(shown) == _pixels(plain), "the same pixels"
    a1 = next(cell for cell in shown if cell.name == "A01")
    # A01 is the shown top-left cell: the largest frames and/or rows when flipped.
    assert a1.frames == (max if flip_frames else min)(c.frames for c in plain)
    assert a1.rows == (max if flip_rows else min)(c.rows for c in plain)
    by_position = {(c.row, c.column): c for c in shown}
    if flip_frames:  # columns count right to left on the recorded axis
        assert by_position[(0, 0)].frames[0] > by_position[(0, 1)].frames[0]
    skipped = roi_grid(**GRID, skip=[(0, 0)], flip_frames=flip_frames, flip_rows=flip_rows)
    assert a1.frames + a1.rows not in {c.frames + c.rows for c in skipped}, "skip as shown"
    assert "flipped" in a1.grid


# -- the canvas and its linked panels ---------------------------------------------------


def _scene_x(canvas, frame: float, row: float) -> float:
    return canvas.view_box.mapViewToScene(QPointF(frame, row)).x()


def test_a_flipped_canvas_keeps_recorded_coordinates(qapp):
    from enginir.viewer import FalseColorCanvas

    canvas = FalseColorCanvas()
    canvas.resize(900, 400)
    canvas.show()
    try:
        canvas.set_image(np.random.default_rng(0).random((20, 60, 3)).astype(np.float32),
                         flip_frames=True)
        qapp.processEvents()
        assert canvas.orientation == (True, False)
        assert _scene_x(canvas, 50, 5) < _scene_x(canvas, 10, 5), "frames run right to left"
        point = canvas.view_box.mapViewToScene(QPointF(12.2, 7.1))
        assert canvas._scene_pos_to_image(point) == (12, 7), "recorded frame and row"

        cell = roi_grid(n_rows=1, n_columns=1, size=(10, 4), origin=(5, 2))[0]
        canvas.show_cells([cell])
        label = canvas._labels[-1][0]
        assert (label.pos().x(), label.pos().y()) == (cell.frames[1] + 1, cell.rows[0]), \
            "the label at the shown top-left corner"
        assert canvas.cell_at(cell.frames[0], cell.rows[0]) == cell.name

        figure = canvas.print_figure()
        low, high = figure.axes[0].get_xlim()
        assert low > high, "the export as shown"

        canvas.set_orientation(flip_frames=False, flip_rows=True)
        assert label.pos().x() == cell.frames[0] and label.pos().y() == cell.rows[1] + 1
        assert not canvas.view_box.yInverted(), "rows run up"
    finally:
        canvas.close()


def test_the_sensor_frame_and_profile_rows_run_with_the_image(qapp):
    from enginir.viewer._canvas import FalseColorCanvas
    from enginir.viewer._panels import SensorPanel, SpatialProfilePanel
    from enginir.viewer._state import ViewerState

    def exported_rows_down(panel) -> bool:
        low, high = panel.print_figure().axes[0].get_ylim()
        return low > high

    state = ViewerState(np.full((6, 5, 4), 900, dtype=np.uint16), np.linspace(1000, 1300, 4))
    canvas = FalseColorCanvas()
    panels = [SensorPanel(state), SpatialProfilePanel(state)]
    try:
        for panel in panels:
            panel.link_rows(canvas.view_box)
            assert panel.view_box.yInverted()
        assert [exported_rows_down(panel) for panel in panels] == [True, True]
        canvas.set_orientation(flip_frames=False, flip_rows=True)
        assert [panel.view_box.yInverted() for panel in panels] == [False, False]
        assert [exported_rows_down(panel) for panel in panels] == [False, False], \
            "the exports as shown"
        canvas.set_orientation(flip_frames=True, flip_rows=False)
        assert [panel.view_box.yInverted() for panel in panels] == [True, True]
        assert [exported_rows_down(panel) for panel in panels] == [True, True]
    finally:
        canvas.close()
        for panel in panels:
            panel.close()


# -- the prediction map -----------------------------------------------------------------


def test_the_map_runs_its_axes_as_the_dataset_is_shown(qapp):
    from enginir.prediction import ModelLimits
    from enginir.viewer import PredictionMapWidget

    rng = np.random.default_rng(3)
    prediction = rng.normal(5, 1, (40, 12)).astype(np.float32)
    dmodx = rng.uniform(0, 2, (40, 12)).astype(np.float32)
    widget = PredictionMapWidget()
    widget._canvas.resize(900, 450)
    widget.show_maps(prediction, dmodx=dmodx, flip_frames=True, flip_rows=True,
                     limits=ModelLimits("m", "PLS", "t", dcrit_095=1.5))
    places = set()
    for layer in ("Prediction", "DModXPS", "Prediction"):
        widget.set_layer(layer)
        x_low, x_high = widget._ax.get_xlim()
        y_low, y_high = widget._ax.get_ylim()
        assert x_low > x_high and y_low < y_high, layer
        places.add(tuple(widget._ax.get_position().bounds))
    assert len(places) == 1, "the map stays in place"
    assert widget.describe_pixel(3, 2).startswith("Frame 3 | Row 2 | Prediction "
                                                  f"{prediction[3, 2]:.4g}")
    widget.show_maps(prediction)
    x_low, x_high = widget._ax.get_xlim()
    assert x_low < x_high, "unflipped by default"


# -- the mosaic -------------------------------------------------------------------------


def test_the_mosaic_places_and_shows_tiles_as_the_dataset_is_shown(tmp_path):
    from enginir.viewer._project_rois import SCAN, grid_cells, mosaic_layout, shown_patch

    project, dataset = labelled_project(tmp_path)
    rois = [roi for roi in project.workspace.rois.values()]
    dataset_id = dataset.record.dataset_id
    plain = mosaic_layout(rois, {}, SCAN)
    flipped = mosaic_layout(rois, {}, SCAN, flips={dataset_id: (True, False)})
    first, last = (min(rois, key=lambda r: r.spatial_bounds[0]),
                   max(rois, key=lambda r: r.spatial_bounds[0]))
    assert plain.places[first.roi_id][0] < plain.places[last.roi_id][0]
    assert flipped.places[first.roi_id][0] > flipped.places[last.roi_id][0]
    cells = grid_cells(rois, (True, False))
    assert cells[last.roi_id] == (0, 0), "the last recorded frames first"

    patch = np.arange(24).reshape(3, 4, 2)
    np.testing.assert_array_equal(shown_patch(patch, (True, True)), patch[::-1, ::-1])
    assert shown_patch(patch, (False, False)) is patch


ORIENTATIONS = [(False, False), (True, False), (False, True), (True, True)]


@pytest.mark.parametrize("drawn", ORIENTATIONS)
def test_the_mosaic_places_a_grid_as_its_dataset_is_shown_now(tmp_path, drawn):
    """A grid drawn in one orientation and shown in any: the places follow the scan as
    shown, and the empty well keeps its place (the grid's positions, not scan order)."""
    from enginir.viewer._project_rois import grid_cells

    project = Project.create(tmp_path / "project.h5")
    dataset = project.add_dataset(scan_file(tmp_path / "scan.h5"))
    dataset.add_rois(roi_grid(n_rows=2, n_columns=3, size=(2, 1), origin=(0, 0),
                              spacing=(1, 1), skip=[(0, 1)], flip_frames=drawn[0],
                              flip_rows=drawn[1]))
    rois = list(project.workspace.rois.values())
    for shown in ORIENTATIONS:
        frames = sorted({roi.spatial_bounds[0] for roi in rois}, reverse=shown[0])
        rows = sorted({roi.spatial_bounds[2] for roi in rois}, reverse=shown[1])
        expected = {roi.roi_id: (rows.index(roi.spatial_bounds[2]),
                                 frames.index(roi.spatial_bounds[0])) for roi in rois}
        assert grid_cells(rois, shown) == expected, f"drawn {drawn}, shown {shown}"


# -- the window -------------------------------------------------------------------------


def test_the_window_shows_a_dataset_as_set_and_defaults_from_preferences(qapp, tmp_path,
                                                                        monkeypatch):
    from enginir.viewer import open_viewer
    from enginir.viewer import _preferences
    from enginir.viewer._data_files import AddDataFileDialog, DatasetOrientationDialog

    project, dataset = labelled_project(tmp_path)
    model = project.fit("API", n_components=2)
    window = open_viewer(dataset.record.source_path, project=project.path)
    qapp.processEvents()
    try:
        assert window._canvas.orientation == (False, False)

        def choose(self):
            self.flip_frames.setChecked(True)
            return 1

        monkeypatch.setattr(DatasetOrientationDialog, "exec", choose)
        assert window.orient_dataset()
        qapp.processEvents()
        assert window._canvas.orientation == (True, False), "shown at once"
        assert Project.open(project.path).dataset(dataset.record.source_path).flip_frames
        # Predict: a scan to predict starts as the calibration was shown, the map is shown so.
        given = {}
        monkeypatch.setattr(window, "add_data_file", lambda **kwargs: given.update(kwargs))
        window._add_prediction_data_file(model.id)
        assert given["flips"] == (True, False)
        extras = window._prediction_view._map_extras(model.id, dataset.record.dataset_id)
        assert extras["flips"] == (True, False)

        _preferences.save(_preferences.Preferences(flip_rows=True))
        from enginir import read_header

        header = read_header(dataset.record.source_path)
        dialog = AddDataFileDialog(dataset.record.source_path, header, {}, {})
        request = dialog.build_request()
        assert (request.flip_frames, request.flip_rows) == (False, True)
        assert request.add_dataset_kwargs()["flip_rows"] is True
        given = AddDataFileDialog(dataset.record.source_path, header, {}, {},
                                  flips=(True, False)).build_request()
        assert (given.flip_frames, given.flip_rows) == (True, False), "Predict's default"
    finally:
        window.close()

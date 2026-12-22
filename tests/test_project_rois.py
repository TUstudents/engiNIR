"""The Project ROIs tab: stored ROIs shown from the project file alone (viewer UI contract)."""

from __future__ import annotations

import time

import numpy as np
import pytest
from PyQt6.QtCore import Qt

from enginir import Project
from enginir.io import save_hdf5


@pytest.fixture()
def trays(tmp_path):
    """Two trays with references from frames; tray_a has A1 (API 2), A2 (API 5); tray_b has B1."""
    rng = np.random.default_rng(12)
    wavelengths = np.linspace(1000.0, 1700.0, 12)
    paths = {}
    for name in ("tray_a", "tray_b"):
        cube = rng.integers(1500, 2500, (24, 10, 12)).astype(np.uint16)
        cube[:2], cube[-2:] = 100, 3600
        paths[name] = tmp_path / f"{name}.h5"
        save_hdf5(str(paths[name]), cube, wavelengths)
    project = Project.create(tmp_path / "trays.h5")
    project.add_target("API", unit="%")
    tray_a = project.add_dataset(paths["tray_a"], dark_frames=(0, 1), white_frames=(22, 23))
    tray_a.add_roi("tray_a-A1", frames=(3, 6), rows=(1, 3), values={"API": 2.0})
    tray_a.add_roi("tray_a-A2", frames=(9, 12), rows=(5, 8), values={"API": 5.0})
    tray_b = project.add_dataset(paths["tray_b"], dark_frames=(0, 1), white_frames=(22, 23))
    tray_b.add_roi("tray_b-B1", frames=(4, 7), rows=(2, 4))
    return project, paths


def _settle(qapp, view, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qapp.processEvents()
        if not view.busy() and not view.mosaic.missing_patches() \
                and not view._rebuild_timer.isActive():
            return
        time.sleep(0.01)
    raise AssertionError("Project ROIs did not finish loading")


def _open(qapp, project, target="API"):
    from enginir.viewer import open_project

    window = open_project(project.path)
    window.resize(1400, 900)
    window.show()
    modeling = window._modeling_view
    modeling._selected_target_id = next(t for t, ref in window.project_state.targets.items()
                                        if ref.name == target)
    modeling._update_target_status()
    qapp.processEvents()
    return window


def test_the_scan_layout_keeps_positions_and_stacks_data_files(trays):
    from enginir.project._data_paths import stored_path
    from enginir.viewer._project_rois import SCAN, mosaic_layout

    project, _paths = trays
    rois = list(project.workspace.rois.values())
    names = {d: stored_path(ref.source_path).name for d, ref in project.workspace.datasets.items()}
    layout = mosaic_layout(rois, names, SCAN)
    places = layout.places
    a1, a2, b1 = (project.roi(n).roi_id for n in ("tray_a-A1", "tray_a-A2", "tray_b-B1"))
    assert [name for _d, name, _x, _y, _w in layout.headers] == ["tray_a.h5", "tray_b.h5"]
    (x1, y1, w1, h1), (x2, y2, w2, h2) = places[a1], places[a2]
    assert (x1, w1, h1) == (3.0, 4.0, 3.0) and (x2, w2, h2) == (9.0, 4.0, 4.0)
    assert y2 - y1 == 5 - 1, "rows keep their distance within a data file"
    header_b = layout.headers[1][3]
    assert header_b >= y2 + h2 + layout.unit, "the labels below keep their room"
    assert places[b1][1] >= header_b + 1.5 * layout.unit, "the header keeps its room"


def test_selecting_and_opening_a_tile(qapp, trays):
    project, paths = trays
    window = _open(qapp, project)
    try:
        view = window._project_rois
        _settle(qapp, view)
        a2 = project.roi("tray_a-A2").roi_id
        x, y, w, h = view.mosaic.places[a2]
        assert view.mosaic.roi_at(x + w / 2, y + h / 2) == a2

        view.mosaic.roi_selected.emit(a2)  # a click on the tile
        view.mosaic.select_roi(a2)
        view._on_tile_selected(a2)
        qapp.processEvents()
        assert view.pixels.payload["selected_name"] == "tray_a-A2"
        assert window._roi_table.view.currentIndex().isValid()

        view.mosaic.roi_opened.emit(a2)  # a double-click: show its data file
        window.wait_for_data_file()
        assert window._explore_tabs.currentWidget() is window._data_file_page
        assert window._cube_path == str(paths["tray_a"].resolve())
        assert window._canvas._selected_roi_id == a2
    finally:
        window.close()


def test_a_hidden_tab_reads_nothing(qapp, trays, monkeypatch):
    from enginir.viewer import _project_rois, open_viewer

    project, paths = trays
    calls: list[int] = []
    original = _project_rois.load_roi_band_images
    monkeypatch.setattr(_project_rois, "load_roi_band_images",
                        lambda *a, **k: calls.append(1) or original(*a, **k))
    window = open_viewer(paths["tray_a"], project=project.path)  # opens on the data file
    try:
        window.show()
        for _ in range(20):
            qapp.processEvents()
            time.sleep(0.01)
        assert window._explore_tabs.currentWidget() is window._data_file_page
        assert calls == [] and not window._project_rois.busy()
        window.show_step("rois")
        _settle(qapp, window._project_rois)
        assert calls
    finally:
        window.close()


def test_raw_counts_are_shown_in_dn_and_skipped_rois_are_explained(trays, tmp_path):
    from enginir.modeling import roi_spectrum_summaries

    project, paths = trays
    ws = project.workspace
    summaries, skipped = roi_spectrum_summaries(project.path, list(ws.rois.values()),
                                                datasets=ws.datasets,
                                                reference_corrections=ws.reference_corrections, signal_unit="DN")
    a1 = project.roi("tray_a-A1")
    from enginir.io.project_store import load_roi_spectra

    raw = load_roi_spectra(project.path, f"/rois/{a1.roi_id}/spectra")
    np.testing.assert_allclose(summaries[a1.roi_id].mean, raw.mean(axis=0), rtol=1e-6)
    assert skipped == {}

    calibrated = tmp_path / "calibrated.h5"
    save_hdf5(str(calibrated), np.full((4, 3, 12), 0.5, np.float32), np.linspace(1000, 1700, 12))
    project.add_dataset(calibrated, unit="Reflectance").add_roi("F1", frames=(0, 1), rows=(0, 1))
    ws = project.workspace
    _summaries, skipped = roi_spectrum_summaries(project.path, list(ws.rois.values()),
                                                 datasets=ws.datasets,
                                                 reference_corrections=ws.reference_corrections, signal_unit="DN")
    assert skipped == {project.roi("F1").roi_id: "already corrected data has no raw counts"}


def test_a_new_value_relabels_the_tile_without_laying_out_again(qapp, trays, monkeypatch):
    project, _paths = trays
    window = _open(qapp, project)
    try:
        view = window._project_rois
        _settle(qapp, view)
        layouts: list[int] = []
        original = view.mosaic.set_rois
        monkeypatch.setattr(view.mosaic, "set_rois",
                            lambda *a, **k: layouts.append(1) or original(*a, **k))
        state = window.project_state
        b1 = project.roi("tray_b-B1").roi_id
        api = project.target("API").target_id
        state.set_roi_values([(b1, api, 7.0)])
        state.set_roi_values([(b1, api, 8.0)])  # a burst: one label update
        _settle(qapp, view)
        assert view.mosaic.label_text(b1) == "B1  8"
        assert view.mosaic.outline_color(b1) != view.mosaic.outline_color(
            project.roi("tray_a-A1").roi_id), "the outline takes the value's colour"
        assert view.mosaic.tile_count() == 3 and layouts == []
    finally:
        window.close()


def test_tiles_loaded_in_batches_share_one_stretch_at_the_end(qapp, trays, monkeypatch):
    from enginir.viewer import _project_rois

    monkeypatch.setattr(_project_rois, "_TILE_BATCH", 1)  # three batches, three stretches
    project, _paths = trays
    window = _open(qapp, project)
    try:
        view = window._project_rois
        _settle(qapp, view)
        mosaic = view.mosaic
        expected = _project_rois.stretch_to_rgb(mosaic._patches)
        assert mosaic.tile_count() == 3
        for roi_id, item in mosaic._images.items():
            np.testing.assert_allclose(item.image, np.transpose(expected[roi_id], (1, 0, 2)),
                                       atol=1e-6)
    finally:
        window.close()


def test_data_file_docks_and_the_roi_table_follow_the_explore_tab(qapp, trays):
    project, _paths = trays
    window = _open(qapp, project)
    try:
        tabs, plots = window._explore_tabs, (window._sensor_frame, window._spatial_frame)
        table = window._roi_table_dock
        # Project ROIs: the table in the bottom panel; nothing at the cursor.
        assert tabs.currentWidget() is window._project_rois
        assert not table.isHidden() and not any(plot.isVisible() for plot in plots)
        assert window._roi_table._file_filter.currentIndex() == 0, "all data files"
        a_id = next(iter(project.workspace.datasets))
        window._project_rois._file_filter.setCurrentIndex(
            window._project_rois._file_filter.findData(a_id))
        assert window._roi_table._file_filter.currentData() == a_id, "follows the tab's filter"

        # Dataset: its plots; the table stays a tab of the bottom panel.
        tabs.setCurrentWidget(window._data_file_page)
        qapp.processEvents()
        assert not table.isHidden() and all(plot.isVisible() for plot in plots)
        assert window.dockWidgetArea(table) == Qt.DockWidgetArea.BottomDockWidgetArea
        window._on_page_plot_visibility_action("spatial", False)  # the user closes one
        tabs.setCurrentWidget(window._project_rois)
        tabs.setCurrentWidget(window._data_file_page)
        qapp.processEvents()
        assert window._sensor_frame.isVisible() and not window._spatial_frame.isVisible()
        window._page_plot_actions["spatial"].trigger()

        # Asked for on the Data file tab, the table is the bottom panel's tab in front.
        window._eda_view.roi_table_requested.emit()
        qapp.processEvents()
        assert not table.isHidden() and table in window.tabifiedDockWidgets(window._checks_dock)
        assert table.visibleRegion().isEmpty() is False

        # Closed on Project ROIs, it stays closed there.
        tabs.setCurrentWidget(window._project_rois)
        table.close()
        tabs.setCurrentWidget(window._data_file_page)
        tabs.setCurrentWidget(window._project_rois)
        qapp.processEvents()
        assert table.isHidden()
    finally:
        window.close()


def _roi(roi_id, dataset_id, frames, rows, name=None, position=None):
    from types import SimpleNamespace

    return SimpleNamespace(roi_id=roi_id, dataset_id=dataset_id, name=name or roi_id,
                           spatial_bounds=(frames[0], frames[1], rows[0], rows[1]),
                           provenance={} if position is None else {"grid_position": position})


def test_the_grid_layout_uses_grid_positions_or_scan_order_with_room_for_text():
    from enginir.viewer._project_rois import GRID, grid_cells, mosaic_layout

    # A grid with an empty well (A2): B1 keeps its column, A3 its place.
    tray = [_roi("a1", "t", (0, 99), (0, 49), position="A1"),
            _roi("a3", "t", (400, 499), (0, 49), position="A3"),
            _roi("b1", "t", (0, 99), (200, 249), position="B1")]
    assert grid_cells(tray) == {"a1": (0, 0), "a3": (0, 2), "b1": (1, 0)}
    # Hand-drawn ROIs: rows by overlap, columns along the frames, gaps closed.
    drawn = [_roi("x2", "s", (900, 999), (12, 60)), _roi("x1", "s", (100, 199), (10, 58)),
             _roi("y1", "s", (500, 599), (300, 350))]
    assert grid_cells(drawn) == {"x1": (0, 0), "x2": (0, 1), "y1": (1, 0)}
    # Repeated positions (two grids on one file) fall back to scan order.
    twice = [_roi("p", "u", (0, 9), (0, 9), position="A1"),
             _roi("q", "u", (50, 59), (0, 9), position="A1")]
    assert grid_cells(twice) == {"p": (0, 0), "q": (0, 1)}

    layout = mosaic_layout(tray + drawn, {"t": "tray.h5", "s": "scan.h5"}, GRID)
    places, unit = layout.places, layout.unit
    assert places["x1"][1] == places["x2"][1] and places["x2"][0] > places["x1"][0]
    assert places["x2"][0] - (places["x1"][0] + 100) < 100, "the 700-frame gap is closed"
    for upper, lower in (("x1", "y1"), ("a1", "b1")):
        assert places[lower][1] >= places[upper][1] + places[upper][3] + 1.5 * unit
    scan_header, tray_header = (y for _d, _n, _x, y, _w in layout.headers)
    assert places["a1"][1] >= tray_header + 1.5 * unit
    assert tray_header >= places["y1"][1] + places["y1"][3] + 1.5 * unit


def test_the_view_button_switches_layout_and_stretch(qapp, trays):
    from enginir.viewer import _project_rois

    project, _paths = trays
    window = _open(qapp, project)
    try:
        view = window._project_rois
        _settle(qapp, view)
        mosaic = view.mosaic
        a2 = project.roi("tray_a-A2").roi_id
        grid_place = mosaic.places[a2]
        mosaic.set_layout_mode(_project_rois.SCAN)
        assert mosaic.places[a2][0] == 9.0 and mosaic.places[a2] != grid_place
        assert mosaic.tile_count() == 3, "tiles are redrawn, not reloaded"

        shared = {k: item.image.copy() for k, item in mosaic._images.items()}
        mosaic.set_stretch_mode(_project_rois.PER_FILE)
        groups = {roi_id: mosaic._rois[roi_id].dataset_id for roi_id in mosaic._patches}
        expected = _project_rois.stretch_to_rgb(mosaic._patches, groups)
        for roi_id, item in mosaic._images.items():
            np.testing.assert_allclose(item.image, np.transpose(expected[roi_id], (1, 0, 2)),
                                       atol=1e-6)
        assert any(not np.allclose(shared[k], mosaic._images[k].image) for k in shared)
        assert mosaic.plot_table().metadata == {"layout": "scan", "stretch": "per_file"}
    finally:
        window.close()


# -- Mosaic layout and labels ----------------------------------------------------------


def test_the_mosaic_puts_blocks_side_by_side_in_a_wide_view_and_widens_label_columns():
    from enginir.viewer._project_rois import GRID, mosaic_layout

    rois = [_roi(f"{d}{i}", d, (10 * i, 10 * i + 5), (0, 19)) for d in "abcd" for i in range(5)]
    names = {d: f"{d}.h5" for d in "abcd"}
    stacked = mosaic_layout(rois, names, GRID)
    assert len({x for _d, _n, x, _y, _w in stacked.headers}) == 1, "one column by default"

    wide = mosaic_layout(rois, names, GRID, aspect=3.0)
    columns = sorted({x for _d, _n, x, _y, _w in wide.headers})
    assert len(columns) > 1, "blocks beside each other fill a wide view"
    assert [name for _d, name, _x, _y, _w in wide.headers] == ["a.h5", "b.h5", "c.h5", "d.h5"]
    for _d, _n, x, _y, width in wide.headers:  # no block reaches into its neighbour
        later = [c for c in columns if c > x]
        assert not later or x + width < later[0]
    tall = mosaic_layout(rois, names, GRID, aspect=0.3)
    assert len({x for _d, _n, x, _y, _w in tall.headers}) == 1

    def pitch(layout):
        return layout.places["a1"][0] - layout.places["a0"][0]

    labelled = mosaic_layout(rois, names, GRID, label_chars=10)
    assert pitch(labelled) > pitch(stacked), "room for the label under a narrow tile"
    assert pitch(mosaic_layout(rois, names, GRID, label_chars=200)) \
        == pitch(mosaic_layout(rois, names, GRID, label_chars=14)), "long labels are cut"




def test_the_summaries_read_small_rois_together_and_give_the_same_spectra(trays, monkeypatch):
    """One file open per short batch instead of two per ROI (plan network-speed, P3)."""
    from enginir.modeling import _service, roi_spectrum_summaries

    project, _paths = trays
    ws = project.workspace
    rois = list(ws.rois.values())
    calls = {"spectra": 0, "snapshots": 0}
    real_spectra, real_snapshots = _service.load_roi_spectra_batch, _service.iter_roi_reference_spectra

    def spectra(*args):
        calls["spectra"] += 1
        return real_spectra(*args)

    def snapshots(*args):
        calls["snapshots"] += 1
        return real_snapshots(*args)

    monkeypatch.setattr(_service, "load_roi_spectra_batch", spectra)
    monkeypatch.setattr(_service, "iter_roi_reference_spectra", snapshots)

    def summarize():
        return roi_spectrum_summaries(project.path, rois, datasets=ws.datasets,
                                      reference_corrections=ws.reference_corrections,
                                      signal_unit="Absorbance")

    together, skipped = summarize()
    assert calls == {"spectra": 1, "snapshots": 1} and not skipped
    monkeypatch.setattr("enginir.io.project_store._ROI_BATCH_BYTES", 1)  # each ROI alone
    calls.update(spectra=0, snapshots=0)
    alone, _skipped = summarize()
    assert calls == {"spectra": len(rois), "snapshots": len(rois)}
    for roi in rois:
        np.testing.assert_array_equal(together[roi.roi_id].mean, alone[roi.roi_id].mean)
        np.testing.assert_array_equal(together[roi.roi_id].p95, alone[roi.roi_id].p95)


@pytest.mark.parametrize("scatter", ["snv", "msc", "emsc"])
def test_summaries_release_pixels_between_batches_and_use_one_reference(trays, monkeypatch, scatter):
    """Uncached pixels can be released without changing the reference learned across ROIs."""
    import weakref

    from enginir import PreprocessingRecipe
    from enginir.modeling import _service, roi_spectrum_summaries

    project, _paths = trays
    ws = project.workspace
    rois = list(ws.rois.values())
    recipe = PreprocessingRecipe(**{scatter: True})

    def summarize():
        summaries, skipped = roi_spectrum_summaries(
            project.path, rois, datasets=ws.datasets, reference_corrections=ws.reference_corrections,
            signal_unit="Absorbance", recipe=recipe)
        assert not skipped
        return summaries

    together = summarize()
    monkeypatch.setattr("enginir.io.project_store._ROI_BATCH_BYTES", 1)
    monkeypatch.setattr(_service, "_SCATTER_CACHE_BYTES", 0)
    convert = _service.roi_to_signal_domain
    signals = []

    def track_pixels(*args, **kwargs):
        pixels = convert(*args, **kwargs)
        signals.append(weakref.ref(pixels))
        if len(signals) >= 3:
            assert signals[-3]() is None, "pixels from earlier batches are still in memory"
        return pixels

    monkeypatch.setattr(_service, "roi_to_signal_domain", track_pixels)
    streamed = summarize()
    assert len(signals) >= len(rois)
    for roi_id, expected in together.items():
        for field in ("mean", "p05", "median", "p95"):
            np.testing.assert_array_equal(getattr(streamed[roi_id], field), getattr(expected, field))


def test_cancelled_msc_summary_stops_before_reading_uncached_pixels_again(trays, monkeypatch):
    from enginir import PreprocessingRecipe
    from enginir.modeling import _service

    project, _paths = trays
    ws = project.workspace
    rois = list(ws.rois.values())
    first = rois[0]
    monkeypatch.setattr(_service, "_SCATTER_CACHE_BYTES", first.n_pixels * len(first.wavelengths) * 4)
    original = _service.load_roi_spectra_batch
    reads = []

    def load(path, keys):
        stored = original(path, keys)
        reads.extend(stored)
        return stored

    monkeypatch.setattr(_service, "load_roi_spectra_batch", load)
    kwargs = dict(datasets=ws.datasets, reference_corrections=ws.reference_corrections,
                  signal_unit="Absorbance", recipe=PreprocessingRecipe(msc=True))
    summaries, _ = _service.roi_spectrum_summaries(
        project.path, rois, **kwargs, cancelled=lambda: len(reads) >= len(rois))
    assert not summaries
    assert reads == [roi.spectra_storage_key for roi in rois]

    reads.clear()
    summaries, skipped = _service.roi_spectrum_summaries(project.path, rois, **kwargs)
    assert not skipped and list(summaries) == [roi.roi_id for roi in rois]
    assert reads == [roi.spectra_storage_key for roi in rois + rois[1:]]


def test_the_tab_reads_only_rois_it_has_not_summarized_yet(qapp, trays, monkeypatch):
    """A stored ROI's spectra never change: 1.8.1 read every ROI again after each sample
    label, job or dataset change, about 30 s on a network drive (plan network-speed, P3)."""
    from enginir.viewer import _project_rois

    project, _paths = trays
    summarized: list[list[str]] = []
    tiles: list[list[str]] = []
    real_summaries, real_tiles = _project_rois.roi_spectrum_summaries, _project_rois.load_roi_band_images

    def summaries(path, rois, **kwargs):
        summarized.append(sorted(roi.name for roi in rois))
        return real_summaries(path, rois, **kwargs)

    def band_images(path, rois, bands):
        tiles.append(sorted(roi.name for roi in rois.values()))
        return real_tiles(path, rois, bands)

    monkeypatch.setattr(_project_rois, "roi_spectrum_summaries", summaries)
    monkeypatch.setattr(_project_rois, "load_roi_band_images", band_images)
    names = sorted(project.workspace.rois[roi_id].name for roi_id in project.workspace.rois)
    window = _open(qapp, project)
    try:
        window.show_step("rois")
        view = window._project_rois
        _settle(qapp, view)
        assert summarized == [names] and tiles == [names], "one call for all, one tile read"

        state = window.project_state
        a1 = next(roi for roi in state.rois.values() if roi.name == "tray_a-A1")
        summarized.clear(), tiles.clear()
        state.set_roi_samples([(a1.roi_id, "S1")])
        _settle(qapp, view)
        state.set_roi_jobs([(a1.roi_id, "prediction")])
        _settle(qapp, view)
        assert summarized == [] and tiles == [], "a label or job change reads no spectra"
        assert set(view._summaries) == set(state.rois)

        state.project.dataset(dataset_id=a1.dataset_id).add_roi("tray_a-A3", frames=(14, 17),
                                                                 rows=(1, 3))
        state._written()
        state.rois_changed.emit()
        _settle(qapp, view)
        assert summarized == [["tray_a-A3"]] and tiles == [["tray_a-A3"]]

        window.state.set_preprocess_msc(True)  # MSC learns from all shown ROIs
        _settle(qapp, view)
        assert summarized[-1] == sorted(roi.name for roi in state.rois.values())
        state.project.dataset(dataset_id=a1.dataset_id).add_roi("tray_a-A4", frames=(18, 20),
                                                                 rows=(5, 8))
        state._written()
        state.rois_changed.emit()
        _settle(qapp, view)
        assert summarized[-1] == sorted(roi.name for roi in state.rois.values()), \
            "with MSC a new ROI changes every summary"
        assert set(view._summaries) == set(state.rois)
    finally:
        window.close()


def test_the_plots_redraw_only_when_what_they_show_changed(qapp, trays, monkeypatch):
    """Every value edit redrew the means and pixel plots and built the value color map
    once per tile (plan network-speed, P5)."""
    from enginir.viewer import _project_rois

    project, _paths = trays
    project.add_target("Moisture", unit="%")
    window = _open(qapp, project)  # the Project ROIs tab shows API
    try:
        window.show_step("rois")
        view = window._project_rois
        _settle(qapp, view)
        means: list[int] = []
        pixels: list[int] = []
        real_means, real_pixels = view.means.update_data, view.pixels.update_data
        monkeypatch.setattr(view.means, "update_data",
                            lambda payload: means.append(1) or real_means(payload))
        monkeypatch.setattr(view.pixels, "update_data",
                            lambda payload: pixels.append(1) or real_pixels(payload))
        colormaps: list[int] = []
        real_colormap = _project_rois.value_colormap
        monkeypatch.setattr(_project_rois, "value_colormap",
                            lambda *a: colormaps.append(1) or real_colormap(*a))
        state = window.project_state
        ids = {roi.name: roi.roi_id for roi in state.rois.values()}
        moisture = next(t for t, ref in state.targets.items() if ref.name == "Moisture")
        api = next(t for t, ref in state.targets.items() if ref.name == "API")

        state.set_roi_values([(ids["tray_a-A1"], moisture, 9.0)])
        _settle(qapp, view)
        assert means == [] and pixels == [], "a value of a target not shown changes no plot"
        assert len(colormaps) <= 1, "one color map per recoloring, not one per tile"

        state.set_roi_values([(ids["tray_a-A2"], api, 6.5)])
        _settle(qapp, view)
        assert means == [1] and pixels == [], "the shown target's value: the means plot"

        window.show_step("model")
        qapp.processEvents()
        state.set_roi_values([(ids["tray_a-A1"], api, 3.5)])
        _settle(qapp, view)
        assert means == [1], "a hidden tab draws nothing"
        window.show_step("rois")
        _settle(qapp, view)
        assert means == [1, 1], "it draws once when shown"
    finally:
        window.close()


@pytest.fixture()
def cameras(tmp_path):
    """Three scans of two cameras' axes: a1, a2 on 1000-1700 nm (12 bands), b1, b2 on
    1500-2300 nm (12 bands), c1 on 1000-1700 nm with 9 bands; target API on all."""
    rng = np.random.default_rng(4)
    project = Project.create(tmp_path / "cameras.h5")
    project.add_target("API", unit="%")
    for name, axis in (("a", np.linspace(1000, 1700, 12)), ("b", np.linspace(1500, 2300, 12)),
                       ("c", np.linspace(1000, 1700, 9))):
        path = tmp_path / f"{name}.h5"
        save_hdf5(path, rng.integers(500, 3000, (12, 6, axis.size)).astype(np.uint16), axis)
        dataset = project.add_dataset(path)
        for number in (1, 2) if name != "c" else (1,):
            dataset.add_roi(f"{name}{number}", frames=(3 * number, 3 * number + 2), rows=(1, 3),
                            values={"API": float(number)})
    return project


@pytest.mark.parametrize("recipe", [
    {}, {"msc": True}, {"emsc": True, "filter": "sg_smooth", "sg_window": 5},
    {"bands_keep": [(1500, 1650)]}, {"snv": True, "detrend": True}])
def test_rois_of_other_cameras_are_summarized_on_their_own_axis(cameras, recipe):
    """The first ROI's axis was used for all: other bands selected, and MSC failed when the
    band counts differ."""
    from enginir import PreprocessingRecipe
    from enginir.modeling import roi_spectrum_summaries

    recipe = PreprocessingRecipe(**recipe)
    ws = cameras.workspace

    def summarize(rois):
        return roi_spectrum_summaries(
            cameras.path, rois, datasets=ws.datasets, signal_unit="Absorbance", recipe=recipe,
            reference_corrections=ws.reference_corrections)

    together, skipped = summarize(list(ws.rois.values()))
    assert not skipped and len(together) == 5
    for name in "abc":
        rois = [roi for roi in ws.rois.values() if roi.name.startswith(name)]
        for roi_id, alone in summarize(rois)[0].items():
            assert alone.mean.size == recipe.output_wavelengths(ws.rois[roi_id].wavelengths).size
            np.testing.assert_array_equal(together[roi_id].mean, alone.mean)
            np.testing.assert_array_equal(together[roi_id].p95, alone.p95)


def test_an_axis_the_recipe_does_not_fit_leaves_out_its_rois_only(cameras):
    from enginir import PreprocessingRecipe
    from enginir.modeling import roi_spectrum_summaries

    ws = cameras.workspace
    kwargs = dict(datasets=ws.datasets, reference_corrections=ws.reference_corrections,
                  signal_unit="Absorbance", recipe=PreprocessingRecipe(bands_keep=[(1800, 2200)]))
    summaries, skipped = roi_spectrum_summaries(cameras.path, list(ws.rois.values()), **kwargs)
    assert {ws.rois[roi_id].name for roi_id in summaries} == {"b1", "b2"}
    assert all("selects none" in reason for reason in skipped.values()) and len(skipped) == 3
    with pytest.raises(ValueError, match="selects none"):
        roi_spectrum_summaries(cameras.path, [cameras.roi("a1")], **kwargs)


def test_mean_spectra_are_drawn_and_exported_on_their_own_wavelengths(qapp, cameras):
    window = _open(qapp, cameras)
    try:
        window.show_step("rois")
        view = window._project_rois
        _settle(qapp, view)
        rois = window.project_state.rois
        payload = view.means.payload
        lines = view.means.figure.axes[0].get_lines()
        assert len(lines) == 5
        for line, roi_id in zip(lines, payload["means"], strict=True):
            np.testing.assert_allclose(line.get_xdata(), rois[roi_id].wavelengths)

        table = view.means.table()
        x = np.asarray(table.columns[0].values)
        assert np.all(np.diff(x) > 0) and x[-1] == 2300
        by_name = {column.name: np.asarray(column.values) for column in table.columns[1:]}
        for roi_id, mean in payload["means"].items():
            values = by_name[rois[roi_id].name]
            present = np.isfinite(values)
            np.testing.assert_allclose(x[present], rois[roi_id].wavelengths)
            np.testing.assert_array_equal(values[present], mean)

        for name in ("a1", "b1", "c1"):
            roi = cameras.roi(name)
            view.mosaic.select_roi(roi.roi_id)
            view._update_pixels_plot()
            np.testing.assert_allclose(view.pixels.payload["wavelengths"], roi.wavelengths)

        # Select on Plot: the mean of the ROIs one model can use.
        target_id = next(iter(window.project_state.targets))
        from enginir import PreprocessingRecipe

        source = window._modeling_view._band_source(target_id, "Absorbance",
                                                    PreprocessingRecipe())
        axis, mean = source.load()
        first = next(iter(rois.values()))
        np.testing.assert_allclose(axis, first.wavelengths)
        same = [payload["means"][roi_id] for roi_id, roi in rois.items()
                if np.array_equal(roi.wavelengths, first.wavelengths)]
        np.testing.assert_allclose(mean, np.mean(same, axis=0), rtol=1e-5)
    finally:
        window.close()


def test_tiles_that_cannot_be_read_are_not_requested_in_a_loop(qapp, trays, monkeypatch):
    """The project's drive is gone: one try, a message, and another try when the tab opens."""
    from enginir.viewer import _project_rois

    tries: list[int] = []
    gone = True
    original = _project_rois.load_roi_band_images

    def read(*args, **kwargs):
        tries.append(1)
        if gone:
            raise OSError("the drive is gone")
        return original(*args, **kwargs)

    monkeypatch.setattr(_project_rois, "load_roi_band_images", read)
    window = _open(qapp, trays[0])
    try:
        view = window._project_rois
        window.show_step("rois")
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.005)
        assert len(tries) == 1 and not view.busy()
        assert "3 images could not be read" in view._status.text()
        assert "the drive is gone" in view._status.toolTip()

        gone = False
        window._explore_tabs.setCurrentWidget(window._data_file_page)
        window.show_step("rois")
        window._explore_tabs.setCurrentWidget(view)
        _settle(qapp, view)
        assert "could not be read" not in view._status.text()
    finally:
        window.close()


def test_an_roi_deleted_while_tiles_load_is_left_out(qapp, trays):
    window = _open(qapp, trays[0])
    try:
        view = window._project_rois
        window.show_step("rois")
        _settle(qapp, view)
        view.mosaic._patches.clear()  # all three wait for their tile
        deleted = trays[0].roi("tray_a-A1").roi_id
        monkey = dict(window.project_state.rois)
        del monkey[deleted]
        window.project_state.rois = monkey  # deleted; the layout follows 150 ms later
        view._load_next_tiles()
        assert view.busy() and deleted not in view._tiles_to_load()
        while view.busy():
            qapp.processEvents()
        assert view.mosaic.missing_patches() == [deleted]
    finally:
        window.close()

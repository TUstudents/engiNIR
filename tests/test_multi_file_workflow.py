"""Projects with ROIs from several data files (attachment contract)."""

from __future__ import annotations

import numpy as np
import pytest

from tests._qt import wait_for_writes



@pytest.fixture()
def two_file_project(tmp_path):
    """A project with two ROIs drawn on tray_a.h5 and one on tray_b.h5."""
    from enginir import Project
    from enginir.io import save_hdf5

    rng = np.random.default_rng(1)
    wavelengths = np.linspace(1000.0, 1700.0, 12)
    paths = {}
    for name in ("tray_a", "tray_b"):
        paths[name] = tmp_path / f"{name}.h5"
        save_hdf5(str(paths[name]), rng.integers(500, 3000, (16, 8, 12)).astype(np.uint16),
                  wavelengths)
    project_path = tmp_path / "trays.h5"
    project = Project.create(project_path)
    project.add_target("API", unit="%")
    tray_a = project.add_dataset(paths["tray_a"])
    tray_a.add_roi("A1", frames=(0, 3), rows=(0, 3), values={"API": 2.0})
    tray_a.add_roi("A2", frames=(5, 8), rows=(0, 3), values={"API": 4.0})
    project.add_dataset(paths["tray_b"]).add_roi("B1", frames=(2, 6), rows=(2, 5),
                                                 values={"API": 6.0})
    return project_path, paths


def _drawn_roi_names(viewer) -> list[str]:
    rois = viewer.project_state.rois
    return sorted(rois[roi_id].name for roi_id in viewer._canvas._roi_item_map)


@pytest.fixture()
def tray_c(tmp_path):
    """A third data file, not in the project: dark frames 0-1, white tile in frames 14-15."""
    from enginir.io import save_hdf5

    rng = np.random.default_rng(9)
    cube = rng.integers(1000, 2000, (16, 8, 12)).astype(np.uint16)
    cube[:2] = 100
    cube[14:] = 3500
    path = tmp_path / "tray_c.h5"
    save_hdf5(str(path), cube, np.linspace(1000.0, 1700.0, 12))
    return path, cube


def _dialog_answers(monkeypatch, configure):
    """Make AddDataFileDialog.exec apply ``configure`` and press OK."""
    from PyQt6.QtWidgets import QDialog

    from enginir.viewer._data_files import AddDataFileDialog

    seen: list[AddDataFileDialog] = []

    def exec_(self):
        seen.append(self)
        configure(self)
        self._accept()
        return (QDialog.DialogCode.Accepted if self.request is not None
                else QDialog.DialogCode.Rejected)

    monkeypatch.setattr(AddDataFileDialog, "exec", exec_)
    return seen


def test_open_data_adds_the_file_with_frame_references_in_the_same_window(
        qapp, two_file_project, tray_c, monkeypatch):
    from enginir.viewer import open_viewer
    from enginir.viewer._windows import open_windows

    project_path, paths = two_file_project
    path_c, cube_c = tray_c
    dialogs = _dialog_answers(monkeypatch, lambda d: (
        d.set_choice("references"), d.dark_source().use_frames(0, 1),
        d.white_source().use_frames(14, 15)))
    window = open_viewer(paths["tray_a"], project=project_path)
    try:
        windows = len(open_windows())
        window._open_data_path(str(path_c))  # Open Recent: a data file, in a window showing tray_a
        window.wait_for_data_file()
        assert len(dialogs) == 1 and len(open_windows()) == windows  # no new window
        state = window.project_state
        dataset_id = window._eda_view.shown_dataset_id()
        assert state.datasets[dataset_id].source_path == str(path_c.resolve())
        reference_correction = state.active_reference_correction(dataset_id)
        assert reference_correction is not None
        assert str(reference_correction.white_ref_source) == f"{path_c.resolve()} frames 14-15"
        np.testing.assert_allclose(reference_correction.white_ref_data, cube_c[14:].mean(axis=0))
        np.testing.assert_array_equal(window.state.white_ref, reference_correction.white_ref_data)
        assert window.state.y_unit == "Absorbance"  # the working signal, no choice made yet
        assert reference_correction.output_signal_unit == "Absorbance"
        assert _drawn_roi_names(window) == []  # tray_c has no ROIs yet
        assert "White: mean 3500 counts, 0.00 % saturated" in dialogs[0].check_text()
        combo = window._data_file_combo
        assert [combo.itemText(i) for i in range(combo.count()) if combo.itemData(i)] == [
            "tray_a.h5", "tray_b.h5", "tray_c.h5", "Add Dataset..."]
        assert window._saved_label.text() == "✓ Dataset 'tray_c.h5' added to project"
    finally:
        window.close()


def test_explore_signals_follow_the_shown_file_and_keep_the_choice(qapp, tmp_path, tray_c):
    """Raw counts are always stored; the shown file decides which signals it can give."""
    from enginir import Project
    from enginir.io import save_hdf5
    from enginir.viewer import open_viewer

    path_c, cube = tray_c
    raw = tmp_path / "raw.h5"
    save_hdf5(str(raw), cube, np.linspace(1000.0, 1700.0, 12))
    project = Project.create(tmp_path / "s.h5")
    calibrated = project.add_dataset(path_c, dark_frames=(0, 1), white_frames=(14, 15))
    project.add_dataset(raw, unit="DN")
    window = open_viewer(path_c, project=project.path)
    try:
        eda = window._eda_view
        buttons = eda._signal_buttons()
        assert window.state.y_unit == "Absorbance" and buttons["Absorbance"].isChecked()
        assert all(button.isEnabled() for button in buttons.values())

        buttons["Reflectance"].click()  # the user's choice
        assert window.state.y_unit == "Reflectance"
        window.show_data_file(window._registered_dataset_id(str(raw)))
        window.wait_for_data_file()
        assert window.state.y_unit == "DN" and buttons["DN"].isChecked()
        assert not buttons["Reflectance"].isEnabled() and "no references" in \
            buttons["Reflectance"].toolTip()

        window.show_data_file(calibrated.record.dataset_id)  # back: the choice returns
        window.wait_for_data_file()
        assert window.state.y_unit == "Reflectance" and buttons["Reflectance"].isChecked()
        assert buttons["Reflectance"].isEnabled()

        floats = tmp_path / "calibrated.h5"  # already absorbance: no raw counts to show
        save_hdf5(str(floats), np.full((4, 8, 12), 0.3), np.linspace(1000.0, 1700.0, 12))
        window.project_state.add_data_file(str(floats), unit="Absorbance")
        window.show_data_file(window._registered_dataset_id(str(floats)))
        window.wait_for_data_file()
        assert not buttons["DN"].isEnabled() and window.state.y_unit == "Reflectance"
    finally:
        window.close()


def test_the_dialog_asks_the_unit_only_for_calibrated_files(qapp, tmp_path, tray_c):
    from enginir._workflow import read_header
    from enginir.io import save_hdf5
    from enginir.viewer._data_files import AddDataFileDialog

    path_c, _cube = tray_c
    counts = AddDataFileDialog(str(path_c), read_header(str(path_c)), {}, {})
    assert not counts._unit.isVisibleTo(counts)
    assert counts.choice() == "levels", "the instrument's detector levels are preselected"
    for choice, unit in (("references", "Absorbance"), ("levels", "Absorbance"),
                         ("raw", "DN")):
        counts.set_choice(choice)
        assert counts.build_request().unit == unit
    floats = tmp_path / "f.h5"
    save_hdf5(str(floats), np.full((4, 8, 12), 0.5), np.linspace(1000.0, 1700.0, 12))
    dialog = AddDataFileDialog(str(floats), read_header(str(floats)), {}, {})
    assert dialog._unit.isVisibleTo(dialog)
    dialog.set_unit("Reflectance")
    assert dialog.build_request().unit == "Reflectance"


def test_rois_on_an_added_file_keep_its_calibration(qapp, two_file_project, tray_c,
                                                    monkeypatch):
    from PyQt6.QtWidgets import QDialog

    import enginir.viewer._eda as eda
    from enginir.viewer import open_project

    project_path, _paths = two_file_project
    path_c, _cube = tray_c
    _dialog_answers(monkeypatch, lambda d: (
        d.set_choice("references"), d.dark_source().use_frames(0, 1),
        d.white_source().use_frames(14, 15)))
    monkeypatch.setattr(eda.NewROIDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
    monkeypatch.setattr(eda.NewROIDialog, "roi_name", property(lambda self: "C1"))
    monkeypatch.setattr(eda.NewROIDialog, "target_value", property(lambda self: None))
    window = open_project(project_path)
    try:
        dataset_id = window.add_data_file(str(path_c))
        window.wait_for_data_file()
        reference_correction = window.project_state.active_reference_correction(str(dataset_id))
        n_calibrations = len(window.project_state.reference_corrections)
        window.state.set_y_unit("DN")  # a preview only
        window._eda_view.on_training_roi_selected(3, 5, 1, 3)
        wait_for_writes(qapp, window.project_state)
        roi = window.project_state.rois[next(r for r, v in window.project_state.rois.items()
                                             if v.name == "C1")]
        assert reference_correction is not None and roi.reference_correction_id == reference_correction.reference_correction_id
        assert len(window.project_state.reference_corrections) == n_calibrations
    finally:
        window.close()


def test_new_references_on_a_file_with_rois_ask_first(qapp, two_file_project, monkeypatch):
    from PyQt6.QtWidgets import QDialog, QMessageBox

    import enginir.viewer._eda as eda
    from enginir.viewer import open_viewer

    project_path, paths = two_file_project
    asked: list[str] = []
    monkeypatch.setattr(QMessageBox, "question", staticmethod(
        lambda _p, _t, text, *a, **k: asked.append(text) or QMessageBox.StandardButton.No))
    monkeypatch.setattr(eda.NewROIDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
    monkeypatch.setattr(eda.NewROIDialog, "roi_name", property(lambda self: "A3"))
    monkeypatch.setattr(eda.NewROIDialog, "target_value", property(lambda self: None))
    window = open_viewer(paths["tray_a"], project=project_path)
    try:
        window.state.set_dark_ref(np.full((8, 12), 90.0))
        window.state.set_white_ref(np.full((8, 12), 3600.0))
        window._eda_view.on_training_roi_selected(10, 13, 4, 7)
        wait_for_writes(qapp, window.project_state)
        assert asked and "2 ROI(s) drawn before keep their own reference correction" in asked[0]
        assert "A3" not in {roi.name for roi in window.project_state.rois.values()}
    finally:
        window.close()


def test_the_reference_correction_of_a_dataset_is_changed_with_its_rois(
        qapp, tmp_path, tray_c, monkeypatch, boxes):
    from enginir import Project
    from enginir.viewer import open_project

    path_c, cube = tray_c
    project = Project.create(tmp_path / "p.h5")
    project.add_target("API", unit="%")
    dataset = project.add_dataset(path_c)  # the default levels
    for i in range(3):
        dataset.add_roi(f"T{i}", frames=(2 + 3 * i, 4 + 3 * i), rows=(0, 3),
                        values={"API": float(i)})
    window = open_project(project.path)
    try:
        window.show_data_file(dataset.record.dataset_id)
        window.wait_for_data_file()
        dialogs = _dialog_answers(monkeypatch, lambda d: (
            d.set_choice("references"), d.dark_source().use_frames(0, 1),
            d.white_source().use_frames(14, 15)))
        window.change_reference_correction()
        wait_for_writes(qapp, window.project_state)
        assert "3 ROI(s)" in boxes.question[0]
        np.testing.assert_allclose(window.state.white_ref, cube[14:].mean(axis=0), rtol=1e-6)
        assert _drawn_roi_names(window) == ["T0", "T1", "T2"], "drawn again under their new ids"

        def keep(dialog):  # opens with the choices the correction was made with
            assert dialog.choice() == "references"
            assert dialog.white_source().source() == (None, (14, 15))

        dialogs.clear()
        _dialog_answers(monkeypatch, keep)
        window.change_reference_correction()
        wait_for_writes(qapp, window.project_state)

        window.project_state.project.fit("API", n_components=1, cv=3, name="API 1")
        window.change_reference_correction()
        assert "model 'API 1' was made with it" in boxes.information[0]
        assert boxes.warning == boxes.critical == []
    finally:
        window.close()


def test_switching_data_files_and_sharing_references(qapp, two_file_project, tray_c,
                                                     monkeypatch):
    from enginir.viewer import open_project

    project_path, paths = two_file_project
    path_c, _cube = tray_c
    window = open_project(project_path)
    try:
        dialogs = _dialog_answers(monkeypatch, lambda d: (
            d.set_choice("references"), d.dark_source().use_frames(0, 1),
            d.white_source().use_frames(14, 15)))
        window.add_data_file(str(path_c))
        window.wait_for_data_file()
        combo = window._data_file_combo
        combo.setCurrentIndex(combo.findText("tray_a.h5"))
        window._on_data_file_chosen(combo.currentIndex())
        window.wait_for_data_file()
        assert _drawn_roi_names(window) == ["A1", "A2"]
        assert window._cube_path == str(paths["tray_a"].resolve())

        # tray_b is registered already, so it is shown without the dialog.
        window._open_data_path(str(paths["tray_b"]))
        window.wait_for_data_file()
        assert _drawn_roi_names(window) == ["B1"]
        assert len(dialogs) == 1, "only the new file asked for its calibration"
    finally:
        window.close()


def test_a_missing_data_file_is_reported_and_nothing_changes(qapp, two_file_project,
                                                             monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    from enginir.viewer import open_project

    project_path, paths = two_file_project
    warnings: list[str] = []
    monkeypatch.setattr(QMessageBox, "exec", lambda self: warnings.append(
        f"{self.windowTitle()}: {self.text()}") or 0)  # then Cancel: nothing is located
    paths["tray_b"].unlink()
    window = open_project(project_path)
    try:
        window.wait_for_data_file()  # the files are looked up in the background
        combo = window._data_file_combo
        assert "tray_b.h5 (not found)" in [combo.itemText(i) for i in range(combo.count())]
        dataset_id = window._registered_dataset_id(str(paths["tray_b"]))
        window.show_data_file(str(dataset_id))
        # The text says it on its own: macOS shows no title on a message box.
        assert warnings and "was not found" in warnings[0]
        assert window._cube_path is None
    finally:
        window.close()


def test_a_reference_file_of_another_band_count_is_an_invalid_reference(
        qapp, tray_c, tmp_path, monkeypatch):
    """Refused from its header, before its pixels are read, and shown, not raised; a
    reference chosen again is not read again."""
    from PyQt6.QtWidgets import QDialogButtonBox

    from enginir._workflow import read_header
    from enginir.io import save_hdf5
    from enginir.viewer import _data_files
    from enginir.viewer._data_files import AddDataFileDialog

    path_c, _cube = tray_c
    other = tmp_path / "dark_100.h5"
    save_hdf5(str(other), np.full((2, 8, 100), 100, np.uint16), np.linspace(900, 1700, 100))
    dialog = AddDataFileDialog(str(path_c), read_header(str(path_c)), {}, {})
    dialog.set_choice("references")
    reads: list[str] = []
    real_load = _data_files.load_spectra
    monkeypatch.setattr(_data_files, "load_spectra",
                        lambda path, *a, **k: reads.append(str(path)) or real_load(path, *a, **k))
    dialog.dark_source().use_file(str(other))
    assert not dialog.check_references()
    assert "dark_100.h5 has 100 bands, the file has 12" in dialog.check_text()
    ok = dialog._buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert ok is not None and not ok.isEnabled()
    assert reads == [], "refused from the header"
    real_frames = _data_files.read_frames
    monkeypatch.setattr(_data_files, "read_frames",
                        lambda *a, **k: reads.append("frames") or real_frames(*a, **k))
    dialog.dark_source().use_frames(0, 1)
    dialog.white_source().use_frames(14, 15)
    assert dialog.check_references()
    calls = len(reads)
    assert reads.count("frames") >= 2
    dialog.check_references()
    assert len(reads) == calls, "a reference already read is not read again"


def test_the_dialog_blocks_ok_until_the_references_are_valid(qapp, tray_c):
    from PyQt6.QtWidgets import QDialogButtonBox

    from enginir._workflow import read_header
    from enginir.viewer._data_files import AddDataFileDialog, reference_summary

    path_c, cube = tray_c
    dialog = AddDataFileDialog(str(path_c), read_header(str(path_c)), {}, {})
    dialog.set_choice("references")
    dialog.white_source().use_file("")  # no white file chosen
    assert not dialog.check_references()
    ok = dialog._buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert ok is not None and not ok.isEnabled()
    dialog.white_source().use_frames(14, 15)
    assert dialog.check_references() and ok.isEnabled()
    request = dialog.build_request()
    assert (request.dark_frames, request.white_frames) == ((0, 2), (14, 15))

    dialog.white_source().use_file(str(path_c), (12, 15))  # frames 12 and 13 are the sample
    assert dialog.check_references(), "a warning, not a refusal"
    assert "White reference: in 2 of 4 frames some rows are darker" in dialog.check_text()
    assert "frames 14 to 15 are even in every row" in dialog.check_text()
    request = dialog.build_request()
    assert (request.white, request.white_frames) == (str(path_c), (12, 15))

    saturated = cube[14:].copy()
    saturated[0, 0, :6] = 65535  # 6 of 192 values at the uint16 maximum
    _mean, share = reference_summary(saturated, 65535.0)
    assert share == pytest.approx(6 / saturated.size * 100)


def test_the_dialog_plot_shows_the_data_and_what_each_choice_uses(qapp, tmp_path, tray_c):
    """Every choice plots the file's counts; levels and shared references are drawn too."""
    from enginir import Project
    from enginir._workflow import read_header
    from enginir.viewer._data_files import AddDataFileDialog

    path_c, cube = tray_c
    project = Project.create(tmp_path / "c.h5")
    shared = project.add_dataset(path_c, dark_frames=(0, 1), white_frames=(14, 15))
    ws = project.workspace
    other = tmp_path / "tray_d.h5"
    from enginir.io import save_hdf5

    save_hdf5(str(other), cube, np.linspace(1000.0, 1700.0, 12))
    dialog = AddDataFileDialog(str(other), read_header(str(other)), ws.datasets,
                               {d: ws.reference_corrections[c] for d, c in ws.active_reference_correction_ids.items()})

    def drawn() -> dict[str, np.ndarray]:
        dialog.check_references()
        ax = dialog._figure.axes[0]
        assert ax.get_ylabel() == "Counts"
        return {line.get_label(): np.asarray(line.get_ydata()) for line in ax.get_lines()}

    middle = cube[6:11].reshape(-1, 12).mean(axis=0)  # frames 6..10 of 16
    for choice in ("references", "shared", "levels", "raw"):
        dialog.set_choice(choice)
        lines = drawn()
        np.testing.assert_allclose(lines["Data (mean)"], middle)
    dialog.set_choice("shared")
    np.testing.assert_allclose(drawn()["White"],
                               shared.reference_correction.white_ref_data.mean(axis=0), rtol=1e-6)
    dialog.set_choice("levels")
    levels = drawn()
    assert levels["Black level 128"][0] == 128 and levels["White level 3100"][0] == 3100
    dialog.set_choice("raw")
    assert set(drawn()) == {"Data (mean)"}


def test_the_dialog_levels_are_editable_and_checked(qapp, tray_c):
    from PyQt6.QtWidgets import QDialogButtonBox

    from enginir._workflow import read_header
    from enginir.viewer._data_files import AddDataFileDialog

    path_c, _cube = tray_c
    dialog = AddDataFileDialog(str(path_c), read_header(str(path_c)), {}, {})
    dialog.set_choice("levels")
    assert dialog.build_request().add_dataset_kwargs()["black_level"] == 128.0  # the default
    dialog.set_levels(90.0, 3600.0)
    assert dialog.check_references()
    (ax,) = dialog._figure.axes
    assert {line.get_label() for line in ax.get_lines()} >= {"Black level 90",
                                                            "White level 3600"}
    request = dialog.build_request()
    assert (request.black_level, request.white_level) == (90.0, 3600.0)
    dialog.set_levels(3600.0, 3600.0)
    assert not dialog.check_references()
    ok = dialog._buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert ok is not None and not ok.isEnabled()
    assert "must be above" in dialog.check_text()
    dialog.set_choice("references")  # references take no levels
    assert dialog.build_request().black_level is None


def _grid_answers(monkeypatch, configure, seen_preview=None):
    """Make RoiGridDialog.exec apply ``configure`` and press OK (or Cancel if no cells)."""
    from PyQt6.QtWidgets import QDialog

    from enginir.viewer._roi_grid import RoiGridDialog

    def exec_(self):
        configure(self)
        if seen_preview is not None:
            seen_preview.append(self.parent()._canvas.grid_preview_count)
        return QDialog.DialogCode.Accepted if self.cells else QDialog.DialogCode.Rejected

    monkeypatch.setattr(RoiGridDialog, "exec", exec_)


def test_a_grid_starts_from_the_options_defaults_every_time(qapp, two_file_project,
                                                             monkeypatch):
    from enginir.viewer import open_viewer
    from enginir.viewer._grid_settings import GridDefaults, save_grid_defaults

    project_path, paths = two_file_project
    defaults = GridDefaults(n_rows=2, n_columns=2, width=4, height=4, origin_x=8,
                            origin_y=0, spacing_x=0, spacing_y=0)
    save_grid_defaults(defaults)
    opened: list[GridDefaults] = []
    previews: list[int] = []

    def first(dialog):
        opened.append(dialog.form.values())
        # The grid is on the image as soon as the dialog opens: 4 cells with labels.
        assert dialog.parent()._canvas.grid_preview_count == 8
        dialog.toggle_cell(0, 1)  # an empty position

    _grid_answers(monkeypatch, first, previews)
    window = open_viewer(paths["tray_b"], project=project_path)
    try:
        eda = window._eda_view
        eda._btn_roi_grid.click()  # opens the dialog at once; no dragging
        wait_for_writes(qapp, window.project_state)
        state = window.project_state
        names = sorted(r.name for r in state.rois.values() if r.name.startswith("tray_b-"))
        assert names == ["tray_b-A01", "tray_b-B01", "tray_b-B02"]
        roi = next(r for r in state.rois.values() if r.name == "tray_b-B02")
        assert roi.spatial_bounds == (12, 15, 4, 7)
        assert roi.provenance["grid_position"] == "B2"
        from enginir.io.project_store import load_roi_spectra

        stored = load_roi_spectra(str(project_path), f"/rois/{roi.roi_id}/spectra")
        np.testing.assert_array_equal(
            stored, window.state.cube[12:16, 4:8].reshape(-1, window.state.n_bands))
        assert window._saved_label.text() == "✓ 3 ROIs saved to project"
        # 3 cells with labels and 1 empty cell were previewed, then removed.
        assert previews == [7] and window._canvas.grid_preview_count == 0

        def second(dialog):  # starts from the defaults, not from the first grid's changes
            opened.append(dialog.form.values())
            dialog.set_grid(width=2, name_pattern="{file}-X{n}")

        _grid_answers(monkeypatch, second)
        eda._btn_roi_grid.click()
        wait_for_writes(qapp, window.project_state)
        _grid_answers(monkeypatch, lambda d: opened.append(d.form.values()) or
                      d.set_grid(n_rows=1, n_columns=1, name_pattern="{file}-Y"))
        eda._btn_roi_grid.click()
        wait_for_writes(qapp, window.project_state)
        assert opened == [defaults, defaults, defaults]
    finally:
        window.close()


def test_two_trays_with_the_same_file_name_work_by_id(qapp, tmp_path, monkeypatch):
    """Scans called stream_hsi.h5 in two folders get the same grid names; the viewer stores
    both grids, tells them apart and models, selects and exports them by id."""
    from enginir import Project
    from enginir.io import load_csv, save_hdf5
    from enginir.viewer import open_viewer
    from enginir.viewer._grid_settings import GridDefaults, save_grid_defaults

    paths = []
    for folder, level in (("run1", 1000), ("run2", 2000)):
        (tmp_path / folder).mkdir()
        paths.append(tmp_path / folder / "stream_hsi.h5")
        save_hdf5(str(paths[-1]), np.full((16, 8, 6), level, np.uint16),
                  np.linspace(1000.0, 1500.0, 6))
    project = Project.create(tmp_path / "p.h5")
    project.add_target("API", unit="%")
    for path in paths:
        project.add_dataset(path)
    save_grid_defaults(GridDefaults(n_rows=1, n_columns=2, width=4, height=4, origin_x=0,
                                    origin_y=0, spacing_x=0))
    notes: list[str] = []

    def answer(dialog):
        notes.append(dialog.status_text)

    _grid_answers(monkeypatch, answer)
    window = open_viewer(paths[0], project=project.path)
    try:
        state = window.project_state
        window._eda_view._btn_roi_grid.click()
        wait_for_writes(qapp, window.project_state)
        window.show_data_file(window._registered_dataset_id(str(paths[1])))
        window.wait_for_data_file()
        window._eda_view._btn_roi_grid.click()  # the same names on the second tray
        wait_for_writes(qapp, window.project_state)
        assert notes[0] == "2 ROIs will be created"
        assert "2 name(s) repeat ROIs of the project, e.g. 'stream_hsi-A01'" in notes[1]
        rois = sorted(state.rois.values(), key=lambda r: (r.dataset_id, r.name))
        assert [r.name for r in rois].count("stream_hsi-A01") == 2 and len(rois) == 4

        # The table tells them apart by data file (the Dataset tooltip) and writes by id.
        window.show_roi_table()
        table = window._roi_table
        table.show_data_file(None)
        model = table.model
        rows = {(str(model.data(model.index(r, 0), 3)), str(model.data(model.index(r, 1)))): r
                for r in range(model.rowCount())}
        assert set(rows) == {(f"stream_hsi.h5 ({run})", f"stream_hsi-A0{n}")
                             for run in ("run1", "run2") for n in (1, 2)}
        api_column = model.column_of(next(iter(state.targets)))
        for (file, name), row in rows.items():
            value = ("1" if "run1" in file else "2") + name[-1]
            assert model.setData(model.index(row, api_column), value)
        values = {(state.data_file_label(r.dataset_id), r.name): a.value
                  for (roi_id, _t), a in state.target_assignments.items()
                  for r in [state.rois[roi_id]]}
        assert values[("stream_hsi.h5 (run2)", "stream_hsi-A01")] == 21.0
        assert values[("stream_hsi.h5 (run1)", "stream_hsi-A01")] == 11.0

        # Selecting a row selects that ROI (by id) on its own tray.
        run1_a1 = next(r for r in rois if r.name == "stream_hsi-A01"
                       and state.data_file_label(r.dataset_id).endswith("(run1)"))
        window.open_roi(run1_a1.roi_id)
        window.wait_for_data_file()
        assert window._canvas._selected_roi_id == run1_a1.roi_id
        assert window._cube_path == str(paths[0].resolve())

        # A fit uses all four ROIs; the export carries four distinct ids.
        fitted = Project.open(project.path).fit(project.target("API"), n_components=1)
        calibration_set = Project.open(project.path).workspace.calibration_sets[fitted.record.calibration_set_id]
        assert sorted(calibration_set.roi_ids) == sorted(r.roi_id for r in rois)
        window._eda_view.export_csv(str(tmp_path / "rois.csv"))
        exported = load_csv(tmp_path / "rois.csv")
        assert set(exported.meta["sample_names"]) == {r.roi_id for r in rois}
        names = exported.meta["sample_columns"]["roi_name"]
        assert names.count("stream_hsi-A01") == 2 * 16  # 16 pixels per ROI, two ROIs
        assert set(exported.meta["sample_columns"]["data_file"]) == {
            "stream_hsi.h5 (run1)", "stream_hsi.h5 (run2)"}
    finally:
        window.close()


def test_the_grid_dialog_reports_counts_outside_cells_and_invalid_patterns(qapp):
    from PyQt6.QtWidgets import QDialogButtonBox

    from enginir.viewer._grid_settings import GridDefaults
    from enginir.viewer._roi_grid import RoiGridDialog

    dialog = RoiGridDialog((40, 20), file="tray03", defaults=GridDefaults(
        n_rows=2, n_columns=4, width=10, height=10, origin_x=0, origin_y=0, spacing_x=0,
        spacing_y=0))
    previews: list[tuple[int, int, int]] = []
    dialog.preview_changed.connect(lambda cells, skipped, outside: previews.append(
        (len(cells), len(skipped), len(outside))))
    assert dialog.status_text == "8 ROIs will be created"
    dialog.toggle_cell(1, 3)
    assert dialog.status_text == "7 ROIs will be created, 1 position(s) empty"
    assert previews[-1] == (7, 1, 0)
    assert [cell.name for cell in dialog.cells][:2] == ["tray03-A01", "tray03-A02"]
    ok = dialog._buttons_box.button(QDialogButtonBox.StandardButton.Ok)
    assert ok is not None and ok.isEnabled()

    dialog.set_grid(origin_x=5)  # the last column now ends at frame 44 of 40
    assert not ok.isEnabled() and dialog.cells == []
    assert "1 ROI(s) lie outside the image" in dialog.status_text
    assert previews[-1] == (6, 1, 1)
    dialog.toggle_cell(0, 3)  # marking it empty brings the grid back inside
    assert ok.isEnabled() and len(dialog.cells) == 6

    dialog._select_all(False)
    assert not ok.isEnabled() and dialog.cells == []
    dialog._select_all(True)  # A4 and B4 are outside again
    assert not ok.isEnabled() and previews[-1] == (6, 0, 2)
    dialog.set_grid(origin_x=0, name_pattern="{file}")
    assert not ok.isEnabled() and "repeated names" in dialog.status_text
    dialog.set_grid(name_pattern="T{n:02d}", order="columns")
    assert ok.isEnabled() and [c.name for c in dialog.cells][:3] == ["T01", "T02", "T03"]
    assert [(c.row, c.column) for c in dialog.cells][:2] == [(0, 0), (1, 0)]


def test_options_grid_defaults_are_stored_in_the_user_settings(qapp, monkeypatch):
    from enginir.viewer._grid_settings import GridDefaults, load_grid_defaults
    from enginir.viewer._roi_grid import GridDefaultsDialog
    from enginir.viewer._viewer import HSIViewer

    assert load_grid_defaults() == GridDefaults()  # built-in values without settings

    def exec_(self):
        self.form.set_values(GridDefaults(n_rows=8, n_columns=12, width=30, height=30,
                                          origin_x=12, origin_y=5, spacing_x=6, spacing_y=6,
                                          name_pattern="{n:03d}", order="columns"))
        self._accept()
        return self.result()

    monkeypatch.setattr(GridDefaultsDialog, "exec", exec_)
    window = HSIViewer(np.zeros((4, 4, 4), np.uint16), np.arange(4.0), {})
    try:
        assert window.edit_grid_defaults()
    finally:
        window.close()
    stored = load_grid_defaults()
    assert (stored.n_rows, stored.n_columns, stored.origin_x, stored.name_pattern,
            stored.order) == (8, 12, 12, "{n:03d}", "columns")


def test_make_defaults_in_the_grid_dialog_sets_the_next_grid(qapp):
    from enginir.viewer._grid_settings import GridDefaults, load_grid_defaults
    from enginir.viewer._roi_grid import RoiGridDialog

    built_in = GridDefaults()
    assert (built_in.n_columns, built_in.n_rows, built_in.width, built_in.height,
            built_in.origin_x, built_in.origin_y, built_in.spacing_x, built_in.spacing_y) \
        == (5, 1, 180, 110, 150, 64, 214, 10)
    dialog = RoiGridDialog((2000, 300), file="tray", defaults=load_grid_defaults())
    dialog.set_grid(n_rows=2, width=170, spacing_y=20)
    assert load_grid_defaults() == built_in  # a change in the dialog is for this grid only
    dialog._make_defaults.click()
    assert load_grid_defaults() == dialog.form.values()
    assert load_grid_defaults().width == 170
    following = RoiGridDialog((2000, 300), file="tray", defaults=load_grid_defaults())
    assert following.form.values() == dialog.form.values()


def test_the_grid_names_rois_after_the_datasets_name(qapp, two_file_project, monkeypatch):
    """The default pattern uses {name}: the dataset's name, not its (shared) file name."""
    from enginir.viewer import open_viewer
    from enginir.viewer._grid_settings import GridDefaults, save_grid_defaults

    project_path, paths = two_file_project
    save_grid_defaults(GridDefaults(n_rows=1, n_columns=2, width=2, height=2, origin_x=8,
                                    origin_y=0, spacing_x=0, spacing_y=0))
    window = open_viewer(paths["tray_b"], project=project_path)
    try:
        state = window.project_state
        dataset_id = window._registered_dataset_id(str(paths["tray_b"]))
        state.set_dataset_label(dataset_id, "Layer 7")
        _grid_answers(monkeypatch, lambda dialog: None)
        window._eda_view._btn_roi_grid.click()
        wait_for_writes(qapp, window.project_state)
        assert sorted(r.name for r in state.rois.values() if r.name.startswith("Layer 7")) \
            == ["Layer 7-A01", "Layer 7-A02"]
        folder = paths["tray_b"].parent.name
        _grid_answers(monkeypatch, lambda d: d.set_grid(name_pattern="{folder}+{n}"))
        window._eda_view._btn_roi_grid.click()
        wait_for_writes(qapp, window.project_state)
        assert {f"{folder}+1", f"{folder}+2"} <= {r.name for r in state.rois.values()}
    finally:
        window.close()


# -- Add ROI and Add ROI Grid from anywhere -----------------------


def _project_rois_window(qapp, project_path):
    from enginir.viewer import open_project

    window = open_project(str(project_path))  # a project with ROIs opens on them
    window.resize(1400, 850)
    window.show()
    qapp.processEvents()
    window.wait_for_data_file()
    assert window._explore_tabs.currentWidget() is window._project_rois
    assert not window.has_attached_dataset(), "no image shown"
    return window


def test_add_roi_grid_without_an_image_asks_shows_and_opens_the_dialog(
        qapp, two_file_project, monkeypatch):
    from PyQt6.QtWidgets import QInputDialog

    project_path, paths = two_file_project
    opened: list[str] = []
    asked: list[list[str]] = []

    def pick(_parent, _title, _label, items, *_args):
        asked.append(list(items))
        return next(item for item in items if "tray_b" in item), True

    monkeypatch.setattr(QInputDialog, "getItem", pick)
    _grid_answers(monkeypatch, lambda dialog: opened.append(dialog._file))
    window = _project_rois_window(qapp, project_path)
    try:
        assert window._eda_view._btn_roi_grid.isEnabled(), "also without an image"
        window._eda_view._btn_roi_grid.click()
        wait_for_writes(qapp, window.project_state)
        window.wait_for_data_file()
        qapp.processEvents()
        assert asked, "two datasets and none shown before: the user picks"
        assert window._explore_tabs.currentWidget() is window._data_file_page
        assert window._cube_path == str(paths["tray_b"].resolve())
        assert opened == ["tray_b"], "then the grid dialog opens on it"
    finally:
        window.close()


def test_the_project_rois_tab_adds_rois_on_its_dataset(qapp, two_file_project):
    project_path, paths = two_file_project
    window = _project_rois_window(qapp, project_path)
    try:
        view = window._project_rois
        combo = view._file_filter
        tray_a = window._registered_dataset_id(str(paths["tray_a"]))
        combo.setCurrentIndex(combo.findData(tray_a))
        view._add_buttons[0].click()  # Add ROI
        window.wait_for_data_file()
        qapp.processEvents()
        assert window._cube_path == str(paths["tray_a"].resolve())
        assert window._eda_view._btn_roi_training.isChecked(), "drawing starts"
        assert window._canvas._interaction_mode == "draw_roi"
    finally:
        window.close()


def test_the_add_roi_fix_starts_drawing_and_without_datasets_adds_one(qapp, tmp_path,
                                                                      monkeypatch):
    from enginir import Project
    from enginir._guidance import Fix
    from enginir.viewer import open_project
    from tests._scans import scan_file

    project = Project.create(tmp_path / "p.h5")
    window = open_project(str(project.path))
    try:
        asked: list[bool] = []
        monkeypatch.setattr(window, "add_data_file", lambda *a, **k: asked.append(True))
        window.run_fix(Fix("add_roi", "Add ROI"))
        assert asked == [True], "no dataset yet: Add Dataset"
        assert window._after_shown is None, "cancelled: nothing waits"
    finally:
        window.close()
    project.add_dataset(scan_file(tmp_path / "scan.h5"))
    window = open_project(str(project.path))
    try:
        window.wait_for_data_file()
        window.run_fix(Fix("add_roi", "Add ROI"))
        window.wait_for_data_file()
        qapp.processEvents()
        assert window.has_attached_dataset() and window._eda_view._btn_roi_training.isChecked()
    finally:
        window.close()


def test_explore_shows_an_already_corrected_absorbance_file_in_its_own_unit(qapp, tmp_path):
    """Explore converts an absorbance file as a fit does (A as it is, R = 10^-A), not as if
    it held reflectance: 0.5 A was shown as 0.30103 A (review, 2026-11-29)."""
    from enginir import Project
    from enginir.io import save_hdf5
    from enginir.viewer import open_project

    absorbance, reflectance = tmp_path / "absorbance.h5", tmp_path / "reflectance.h5"
    save_hdf5(str(absorbance), np.full((4, 8, 12), 0.5), np.linspace(1000.0, 1700.0, 12))
    save_hdf5(str(reflectance), np.full((4, 8, 12), 0.5), np.linspace(1000.0, 1700.0, 12))
    project = Project.create(tmp_path / "p.h5")
    as_absorbance = project.add_dataset(absorbance, unit="Absorbance")
    as_reflectance = project.add_dataset(reflectance, unit="Reflectance")
    window = open_project(str(project.path))
    try:
        expected = {as_absorbance: {"Absorbance": 0.5, "Reflectance": 10 ** -0.5},
                    as_reflectance: {"Absorbance": -np.log10(0.5), "Reflectance": 0.5}}
        for dataset, values in expected.items():
            window.show_data_file(dataset.record.dataset_id)
            window.wait_for_data_file()
            for unit, value in values.items():
                window.state.set_y_unit(unit)
                np.testing.assert_allclose(window.state.current_frame_image(), value,
                                           rtol=1e-6, err_msg=f"{dataset.record.label} {unit}")
    finally:
        window.close()


def test_the_second_of_two_datasets_named_alike_is_the_one_removed(qapp, tmp_path, monkeypatch):
    """A picker returns the chosen text; two datasets of one label are told apart by file,
    and the one chosen is the one acted on (not the first of that label)."""
    from PyQt6.QtWidgets import QInputDialog, QMessageBox

    from enginir import Project
    from enginir.io import save_hdf5
    from enginir.viewer import open_project
    from enginir.viewer._ui_helpers import unique_labels

    project = Project.create(tmp_path / "p.h5")
    ids = {}
    for name in ("tray_a", "tray_b"):
        path = tmp_path / f"{name}.h5"
        save_hdf5(str(path), np.full((4, 2, 12), 1000, np.uint16), np.linspace(1000, 1700, 12))
        dataset = project.add_dataset(path)
        dataset.set_label("Layer")
        ids[name] = dataset.record.dataset_id
    asked: list[list[str]] = []

    def pick(_parent, _title, _label, items, *_args):
        asked.append(list(items))
        return next(item for item in items if "tray_b" in item), True

    monkeypatch.setattr(QInputDialog, "getItem", pick)
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *args, **kwargs: QMessageBox.StandardButton.Yes)
    window = open_project(project.path)
    try:
        assert window.remove_dataset()
        assert sorted(asked[0]) == ["Layer (tray_a.h5)", "Layer (tray_b.h5)"]
        assert set(window.project_state.datasets) == {ids["tray_a"]}
    finally:
        window.close()
    assert unique_labels(["x", "x", "y"], ["a", "a", "b"]) == ["x (a) #1", "x (a) #2", "y"]


def test_a_data_file_loaded_after_another_project_was_opened_is_not_shown(
        qapp, two_file_project, tmp_path, monkeypatch):
    """A scan takes minutes on a network drive and File > Open Project can run meanwhile:
    the scan of the project left is dropped, not applied to the new one (KeyError)."""
    import threading

    from enginir import Project
    from enginir.viewer import _viewer, open_project

    project_path, paths = two_file_project
    release = threading.Event()
    real = _viewer.load_spectra

    def held(path, **kwargs):
        release.wait(30)
        return real(path, **kwargs)

    monkeypatch.setattr(_viewer, "load_spectra", held)
    window = open_project(project_path)
    try:
        dataset_id = next(iter(window.project_state.datasets))
        window.show_dataset(dataset_id)
        other = Project.create(tmp_path / "other.h5")
        window.project_state.open_project(str(other.path))
        release.set()
        window.wait_for_data_file()
        qapp.processEvents()
        assert window.project_state.datasets == {}
        assert not window.has_attached_dataset(), "the old project's scan is not shown"
    finally:
        release.set()
        window.close()

"""The ROI table: target values of all ROIs, typed, removed and pasted (ROI/target contract)."""

from __future__ import annotations

import numpy as np
import pytest
from PyQt6.QtCore import Qt

from enginir import Project
from enginir.io import save_hdf5


@pytest.fixture()
def project(tmp_path):
    """Two trays: tray_a with A1, A2, A10 (API of A1 = 2), tray_b with B1; targets API and fat."""
    rng = np.random.default_rng(6)
    wavelengths = np.linspace(1000.0, 1700.0, 6)
    paths = {}
    for name in ("tray_a", "tray_b"):
        paths[name] = tmp_path / f"{name}.h5"
        save_hdf5(str(paths[name]), rng.integers(500, 3000, (20, 6, 6)).astype(np.uint16),
                  wavelengths)
    project = Project.create(tmp_path / "trays.h5")
    project.add_target("API", unit="%")
    project.add_target("fat", unit="%")
    tray_a = project.add_dataset(paths["tray_a"])
    tray_a.add_roi("A10", frames=(12, 13), rows=(0, 1))
    tray_a.add_roi("A2", frames=(4, 5), rows=(0, 1))
    tray_a.add_roi("A1", frames=(0, 1), rows=(0, 1), values={"API": 2.0})
    project.add_dataset(paths["tray_b"]).add_roi("B1", frames=(0, 1), rows=(0, 1))
    return project, paths


@pytest.fixture()
def table(qapp, project):
    from enginir.viewer._roi_table import RoiTableWidget
    from enginir.viewer._state import ProjectState

    state = ProjectState()
    state.open_project(project[0].path)
    widget = RoiTableWidget(state)
    widget.resize(600, 300)
    widget.show()
    return widget


def _cells(widget) -> list[list[str]]:
    model = widget.model
    return [[str(model.data(model.index(r, c)) or "") for c in range(model.columnCount())]
            for r in range(model.rowCount())]


def _stored(project_path, roi_name, target):
    reopened = Project.open(project_path)
    key = (reopened.roi(roi_name).roi_id, reopened.target(target).target_id)
    assignment = reopened.workspace.target_assignments.get(key)
    return None if assignment is None else assignment.value


@pytest.fixture()
def errors(boxes):
    """The texts of the warning boxes the table shows."""
    return boxes.warning


def test_invalid_text_is_refused_and_nothing_changes(table, project, errors):
    model = table.model
    assert not model.setData(model.index(0, 5), "two")
    assert not model.setData(model.index(0, 5), "inf")
    assert len(errors) == 2 and "not a number" in errors[0]
    assert _stored(project[0].path, "A1", "API") == 2.0


def test_enter_stores_and_moves_to_the_next_row(qapp, table, project):
    from PyQt6.QtCore import QDeadlineTimer, Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QAbstractItemView

    view = table.view
    view.setCurrentIndex(table.model.index(1, 6))
    view.edit(view.currentIndex())
    QTest.keyClicks(view.focusWidget() or view, "7.25")
    QTest.keyClick(view.focusWidget() or view, Qt.Key.Key_Return)
    # The next editor opens from a 0 ms timer; on Windows the key itself is
    # handled one event round later, so wait for the editor (at most 1 s).
    deadline = QDeadlineTimer(1000)
    def next_editor_open() -> bool:
        return (view.currentIndex().row() == 2
                and view.state() == QAbstractItemView.State.EditingState)

    qapp.processEvents()
    while not next_editor_open() and not deadline.hasExpired():
        qapp.processEvents()
    assert _stored(project[0].path, "A2", "fat") == 7.25
    assert view.currentIndex().row() == 2 and view.currentIndex().column() == 6
    assert view.state() == QAbstractItemView.State.EditingState


def test_pasting_a_column_fills_rows_downwards(table, project):
    view, model, path = table.view, table.model, project[0].path
    view.setCurrentIndex(model.index(0, 5))
    assert table.paste_clipboard("1.5\n\n2.5\tignored\n")  # A1, A2 (cleared), A10
    assert (_stored(path, "A1", "API"), _stored(path, "A2", "API"),
            _stored(path, "A10", "API")) == (1.5, None, 2.5)


@pytest.mark.parametrize(("text", "message"), [
    ("1\nx\n3", "Line 2: 'x' is not a number"),
    ("1\n2\n3\n4\n5", "5 values do not fit below this row"),
])
def test_an_invalid_paste_writes_nothing(table, project, errors, text, message):
    table.view.setCurrentIndex(table.model.index(0, 5))
    assert not table.paste_clipboard(text)
    assert errors and errors[0].startswith(message)
    assert _stored(project[0].path, "A1", "API") == 2.0
    assert _stored(project[0].path, "A2", "API") is None


def test_filters_by_data_file_and_missing_values(table):
    state = table.project_state
    tray_b = next(d for d, ref in state.datasets.items() if ref.source_path.endswith("tray_b.h5"))
    table.show_data_file(tray_b)
    assert [row[1] for row in _cells(table)] == ["B1"]
    table.show_data_file(None)
    table._missing.setChecked(True)  # without a value for API (the first target)
    assert [row[1] for row in _cells(table)] == ["A2", "A10", "B1"]
    assert table._count.text().startswith("3 ROIs | API: 0 of 3")


def test_target_values_button_opens_the_table_on_the_shown_file_and_target(qapp, project):
    from enginir.viewer import open_viewer

    project_obj, paths = project
    window = open_viewer(paths["tray_b"], project=project_obj.path)
    qapp.processEvents()  # the browser fills its tree on the next event-loop pass
    try:
        modeling = window._modeling_view
        fat = next(t for t, ref in window.project_state.targets.items() if ref.name == "fat")
        modeling._selected_target_id = fat
        modeling._btn_assign_target.click()
        table = window._roi_table
        assert window._roi_table_dock.isVisible()
        assert [row[1] for row in _cells(table)] == ["B1"]
        assert table.model.target_id(table.view.currentIndex().column()) == fat

        # Selecting a row selects the ROI in the browser and on the image.
        table.show_data_file(None)
        selected: list[str] = []
        window._project_browser.itemSelectionChanged.connect(
            lambda: selected.append(str(window._selected_project_browser_payload())))
        table.view.setCurrentIndex(table.model.index(3, 1))  # B1
        qapp.processEvents()
        b1 = next(r for r, ref in window.project_state.rois.items() if ref.name == "B1")
        assert window._canvas._selected_roi_id == b1
    finally:
        window.close()


def test_new_target_in_the_table_adds_its_column_and_the_hint_goes(qapp, tmp_path,
                                                                    monkeypatch):
    from enginir.viewer import open_viewer
    from enginir.viewer._modeling import NewTargetDialog

    path = tmp_path / "tray.h5"
    save_hdf5(str(path), np.full((8, 4, 6), 900, dtype=np.uint16),
              np.linspace(1000.0, 1700.0, 6))
    project = Project.create(tmp_path / "no_target.h5")
    project.add_dataset(path).add_roi("A1", frames=(0, 1), rows=(0, 1))

    def fake_exec(self):
        self._name_edit.setText("API")
        self._unit_combo.setCurrentText("% w/w")
        return 1

    monkeypatch.setattr(NewTargetDialog, "exec", fake_exec)
    window = open_viewer(path, project=project.path)
    qapp.processEvents()
    try:
        table = window._roi_table
        window.show_roi_table()
        assert table._no_target_hint.isVisible()
        assert not table._missing.isEnabled()
        columns = table.model.columnCount()

        table._new_target.click()
        qapp.processEvents()

        api = window._modeling_view.selected_target_id
        assert api is not None and window.project_state.targets[api].unit == "% w/w"
        assert table.model.columnCount() == columns + 1
        assert table.model.target_id(table.view.currentIndex().column()) == api
        header = table.model.headerData(table.view.currentIndex().column(),
                                        Qt.Orientation.Horizontal)
        assert header == "API (% w/w)"
        assert not table._no_target_hint.isVisible() and table._missing.isEnabled()
        assert Project.open(project.path).target("API").unit == "% w/w"
    finally:
        window.close()


def test_the_library_removes_values_and_checks_batches_first(project):
    from enginir.project import TargetAssignment

    project_obj, _paths = project
    project_obj.set_value("A1", "API", None)
    assert _stored(project_obj.path, "A1", "API") is None
    a2, api = project_obj.roi("A2").roi_id, project_obj.target("API").target_id
    with pytest.raises(ValueError, match="finite"):
        project_obj.save_assignments([
            TargetAssignment(roi_id=a2, target_id=api, value=1.0, assigned_at="2026-11-03T00:00:00+00:00"),
            TargetAssignment(roi_id=a2, target_id=api, value=float("nan"),
                             assigned_at="2026-11-03T00:00:00+00:00")])
    assert _stored(project_obj.path, "A2", "API") is None


def test_sample_labels_are_typed_pasted_and_removed(table, project):
    """The Sample column: text is stored without surrounding spaces; blank removes it."""
    model, view, path = table.model, table.view, project[0].path
    assert model.setData(model.index(0, 4), "  blend 1 ")
    assert Project.open(path).roi("A1").sample == "blend 1"
    assert _cells(table)[0][4] == "blend 1"
    view.setCurrentIndex(model.index(1, 4))
    assert table.paste_clipboard("blend 1\tignored\n\nblend 2\n")  # A2, A10 (blank), B1
    reopened = Project.open(path)
    assert [reopened.roi(name).sample for name in ("A1", "A2", "A10", "B1")] == [
        "blend 1", "blend 1", None, "blend 2"]
    assert model.setData(model.index(0, 4), " ")
    assert Project.open(path).roi("A1").sample is None
    assert _stored(path, "A1", "API") == 2.0, "labels never touch target values"


def test_the_set_column_switches_an_roi_between_calibration_and_prediction(qapp, project):
    from PyQt6.QtCore import Qt

    from enginir.viewer._roi_table import RoiTableModel, _SetDelegate
    from enginir.viewer._state import ProjectState

    project, _paths = project
    state = ProjectState()
    state.open_project(str(project.path))
    model = RoiTableModel(state)
    assert model.headerData(3, Qt.Orientation.Horizontal) == "Set"
    index = model.index(0, 3)
    assert model.flags(index) & Qt.ItemFlag.ItemIsEditable
    assert model.data(index) == "Calibration"
    # The drop-down editor of the Set column (terminology contract, Calibration and Prediction).
    delegate = _SetDelegate()
    editor = delegate.createEditor(None, None, index)
    assert [editor.itemText(i) for i in range(editor.count())] == ["Calibration", "Prediction"]
    delegate.setEditorData(editor, index)
    assert editor.currentText() == "Calibration"
    editor.setCurrentIndex(1)
    delegate.setModelData(editor, model, index)
    roi_id = model.roi_id(0)
    assert state.rois[roi_id].job == "prediction"
    state.wait_for_writes()  # written behind (I5)
    assert Project.open(project.path).workspace.rois[roi_id].job == "prediction", "stored"
    assert model.data(model.index(0, 3)) == "Prediction"
    failed: list[str] = []
    model.edit_failed.connect(failed.append)
    assert not model.setData(model.index(0, 3), "Test", Qt.ItemDataRole.EditRole)
    assert failed and state.rois[roi_id].job == "prediction", "an unknown set is refused"


def test_the_dataset_column_shows_the_file_name_and_rows_stay_grouped_by_file(tmp_path, qapp):
    """Camera exports repeat one file name in many folders: the cell shows the name only (the
    ROI name tells the sample), the tooltip the folder, and rows stay grouped by data file."""
    from PyQt6.QtCore import Qt

    from enginir.viewer._roi_table import RoiTableWidget
    from enginir.viewer._state import ProjectState

    rng = np.random.default_rng(7)
    project = Project.create(tmp_path / "runs.h5")
    for run, rois in (("run_1", ("b1", "d1")), ("run_2", ("a2", "c2"))):
        (tmp_path / run).mkdir()
        path = tmp_path / run / "stream_hsi.h5"
        save_hdf5(str(path), rng.integers(500, 3000, (8, 4, 6)).astype(np.uint16),
                  np.linspace(1000.0, 1700.0, 6))
        dataset = project.add_dataset(path)
        for i, name in enumerate(rois):
            dataset.add_roi(name, frames=(2 * i, 2 * i + 1), rows=(0, 1))
    state = ProjectState()
    state.open_project(project.path)
    table = RoiTableWidget(state)
    model = table.model

    assert [model.index(r, 0).data() for r in range(4)] == ["stream_hsi.h5"] * 4
    assert [model.index(r, 1).data() for r in range(4)] == ["b1", "d1", "a2", "c2"]
    assert "run_1" in model.index(0, 0).data(Qt.ItemDataRole.ToolTipRole)
    model.sort(0, Qt.SortOrder.DescendingOrder)
    assert [model.index(r, 1).data() for r in range(4)] == ["a2", "c2", "b1", "d1"]


def test_one_value_edit_reloads_the_table_once_and_labels_its_files_once(qapp, table,
                                                                          monkeypatch):
    """A value edit reloaded the table three times and worked out the file labels once
    per cell (plan network-speed, P5)."""
    from enginir.viewer import _state

    widget = table
    state = widget.project_state
    reloads: list[int] = []  # an unchanged layout reloads as one dataChanged over all cells
    widget.model.dataChanged.connect(lambda *_a: reloads.append(1))
    widget.model.modelReset.connect(lambda: reloads.append(1))
    labelled: list[int] = []
    real_labels = _state.data_file_labels
    monkeypatch.setattr(_state, "data_file_labels",
                        lambda *a, **k: labelled.append(1) or real_labels(*a, **k))
    target_id = next(iter(state.targets))
    roi_id = next(iter(state.rois))
    state.set_roi_values([(roi_id, target_id, 4.25)])
    qapp.processEvents()
    assert len(reloads) == 1, reloads
    assert len(labelled) <= 2, "the short and the full labels, once per mirror"
    assert "4.25" in [cell for row in _cells(widget) for cell in row]


def test_a_value_opened_and_left_with_enter_keeps_every_digit(qapp, table, project):
    """The editor held the six digits shown, and Enter stored them: 12.3456789 became 12.3457,
    and so did every value below it, because Enter opens the next row."""
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QLineEdit

    values = {"A1": 12.3456789, "A2": 0.1 + 0.2, "A10": 5.0}
    state = table.project_state
    api = next(t for t, ref in state.targets.items() if ref.name == "API")
    ids = {roi.name: roi_id for roi_id, roi in state.rois.items()}
    state.set_roi_values([(ids[name], api, value) for name, value in values.items()])
    model, view = table.model, table.view
    column = next(c for c in range(model.columnCount()) if model.target_id(c) == api)
    rows = [r for r in range(model.rowCount())
            if model.data(model.index(r, 1)) in values]
    assert "12.3457" in [model.data(model.index(r, column)) for r in rows], "shown short"

    view.setCurrentIndex(model.index(rows[0], column))
    view.edit(model.index(rows[0], column))
    texts = []
    for _row in rows:
        editor = view.focusWidget() if isinstance(view.focusWidget(), QLineEdit) \
            else view.findChild(QLineEdit)
        assert editor is not None
        texts.append(editor.text())
        QTest.keyClick(editor, Qt.Key.Key_Return)
        QTest.qWait(30)
    assert sorted(texts) == sorted(["12.3456789", "0.30000000000000004", "5"])
    for name, value in values.items():
        assert state.target_assignments[(ids[name], api)].value == value
        assert _stored(project[0].path, name, "API") == value


@pytest.mark.parametrize(("text", "limits"), [
    ("0,5; 1,2", (0.5, 1.2)), ("0.5; 1.2", (0.5, 1.2)), ("0.5, 1.2", (0.5, 1.2)),
    ("0,5 1,2", (0.5, 1.2)), ("0,5, 1,2", (0.5, 1.2)), ("1,2", (1.0, 2.0)),
    ("-1;2", (-1.0, 2.0)), ("  ", None), ("1, 2, 3", ValueError), ("0,5,1,2", ValueError),
    ("1", ValueError), ("1;", ValueError), ("a; b", ValueError), ("0; inf", ValueError)])
def test_colour_limits_are_two_numbers_with_a_point_or_a_comma(text, limits):
    from enginir.viewer._roi_table import parse_limits

    if limits is ValueError:
        with pytest.raises(ValueError):
            parse_limits(text)
    else:
        assert parse_limits(text) == limits


def test_enter_goes_on_when_the_stored_row_leaves_the_table(qapp, table, project):
    """"Only ROIs without a value" takes a row away as soon as it has its value."""
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QAbstractItemView

    from tests._qt import wait_until

    view, model, path = table.view, table.model, project[0].path
    editing = QAbstractItemView.State.EditingState
    table._missing.setChecked(True)  # no value for API: A2, A10, B1
    assert [row[1] for row in _cells(table)] == ["A2", "A10", "B1"]
    view.setCurrentIndex(model.index(0, 5))
    view.edit(view.currentIndex())
    for name, value in (("A2", "1.5"), ("A10", "2.5"), ("B1", "3.5")):
        wait_until(qapp, lambda: view.state() == editing, timeout=5)
        assert _cells(table)[view.currentIndex().row()][1] == name
        QTest.keyClicks(view.focusWidget(), value)
        QTest.keyClick(view.focusWidget(), Qt.Key.Key_Return)
        qapp.processEvents()
    assert model.rowCount() == 0 and view.state() != editing
    assert [_stored(path, name, "API") for name in ("A2", "A10", "B1")] == [1.5, 2.5, 3.5]


def test_a_long_table_stays_at_its_place_when_a_row_leaves_it(qapp, project):
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QAbstractItemView

    from enginir.viewer._roi_table import RoiTableWidget
    from enginir.viewer._state import ProjectState
    from tests._qt import wait_until

    tray = next(iter(project[0].datasets.values()))
    for i in range(45):
        tray.add_roi(f"G{i:02d}", frames=(i % 19, i % 19 + 1), rows=(i // 19, i // 19 + 1))
    state = ProjectState()
    state.open_project(project[0].path)
    widget = RoiTableWidget(state)
    widget.resize(600, 300)
    widget.show()
    view = widget.view
    editing = QAbstractItemView.State.EditingState
    widget._missing.setChecked(True)
    names = [row[1] for row in _cells(widget)]
    view.setCurrentIndex(widget.model.index(30, 5))
    view.edit(view.currentIndex())
    bar = view.verticalScrollBar()
    place, resets = bar.value(), []
    widget.model.modelReset.connect(lambda: resets.append(True))
    for name in names[30:33]:
        wait_until(qapp, lambda: view.state() == editing, timeout=5)
        assert _cells(widget)[view.currentIndex().row()][1] == name
        QTest.keyClicks(view.focusWidget(), "1.5")
        QTest.keyClick(view.focusWidget(), Qt.Key.Key_Return)
        qapp.processEvents()
    assert place > 0 and bar.value() == place
    assert resets == [], "a reset drops the selection and the place"


def test_enter_on_the_last_row_does_not_open_the_row_above(qapp, table):
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QAbstractItemView

    view = table.view
    table._missing.setChecked(True)
    view.setCurrentIndex(table.model.index(2, 5))
    view.edit(view.currentIndex())
    QTest.keyClicks(view.focusWidget(), "3.5")
    QTest.keyClick(view.focusWidget(), Qt.Key.Key_Return)
    for _ in range(5):
        qapp.processEvents()
    assert [row[1] for row in _cells(table)] == ["A2", "A10"]
    assert view.state() != QAbstractItemView.State.EditingState


def test_names_with_other_digits_are_sorted_and_not_an_error(qapp, project):
    """ "²" is a digit to Python and not a number: opening such a project failed."""
    from enginir.viewer import open_project
    from enginir.viewer._ui_helpers import natural_key

    assert sorted(["A10", "A1²", "A2", "A1"], key=natural_key) == ["A1", "A1²", "A2", "A10"]
    tray = project[0].datasets[next(iter(project[0].datasets))]
    for name, frame in (("10²", 6), ("A1²", 8)):
        tray.add_roi(name, frames=(frame, frame + 1), rows=(0, 1))
    window = open_project(project[0].path)
    try:
        names = {window._roi_table.model.data(window._roi_table.model.index(row, 1))
                 for row in range(window._roi_table.model.rowCount())}
        assert {"10²", "A1²"} <= names
    finally:
        window.close()


def test_find_roi_says_what_it_did_not_find_and_tells_equal_names_apart(
        qapp, project, boxes, monkeypatch):
    from PyQt6.QtWidgets import QInputDialog

    from enginir.viewer import open_project

    trays = project[0]
    second = next(tray for tray in trays.datasets.values()
                  if tray.record.source_path.endswith("tray_b.h5"))
    monkeypatch.setattr(trays, "_require_new_name", lambda *_args: None)  # as older files can
    twin = second.add_roi("A2", frames=(4, 5), rows=(0, 1))
    window = open_project(trays.path)
    offered: list[str] = []
    answer = ""

    def get_item(_parent, _title, _label, items, *_args):
        offered[:] = items
        return answer, True

    monkeypatch.setattr(QInputDialog, "getItem", get_item)
    selected: list[str] = []
    monkeypatch.setattr(window, "_on_canvas_roi_selected", selected.append)
    try:
        answer = "nowhere"
        window._find_roi()
        assert boxes.information == ["The project has no ROI 'nowhere'."] and not selected
        assert {"A1", "A10", "B1"} < set(offered) and "A2" not in offered
        answer = "a2"
        window._find_roi()
        assert "2 ROIs are named 'a2'" in boxes.information[1] and not selected
        answer = next(text for text in offered if text.startswith("A2") and "tray_b" in text)
        window._find_roi()
        answer = "a10 "
        window._find_roi()
        assert selected == [twin.roi_id, trays.roi("A10").roi_id]
    finally:
        window.close()

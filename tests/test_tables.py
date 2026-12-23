"""Tables of a laboratory: rows as ROIs, and target values from a file (ROI/target contract)."""

from __future__ import annotations

import numpy as np
import openpyxl
import pytest

from enginir import Project
from enginir.io import project_store as store
from enginir.io import save_hdf5

AXIS = np.linspace(1000, 1500, 11)
CONTENT = [1.25 + 0.5 * (index % 6) for index in range(12)]  # six tablets, measured twice


def _spectra():
    rng = np.random.default_rng(3)
    peak = np.exp(-((AXIS - 1250) / 90) ** 2)
    return 0.4 + 0.05 * np.outer(CONTENT, peak) + rng.normal(0, 1e-3, (12, len(AXIS)))


def _rows():
    """Name, batch, assay (one missing) and spectrum; the replicates are spread out."""
    return [[f"{index % 6 + 1:03d}", f"B{index % 6 // 3}", None if index == 7 else CONTENT[index],
             *spectrum.tolist()] for index, spectrum in enumerate(_spectra())]


HEADER = ["Tablet", "Batch", "Assay", *AXIS.tolist()]


def _write(path, rows, header=HEADER, separator=",", decimal="."):
    if path.suffix == ".xlsx":
        book = openpyxl.Workbook()
        for row in [header, *rows]:
            book.active.append(row)
        book.save(path)
        return path

    def text(cell):
        return "" if cell is None else str(cell).replace(".", decimal) \
            if isinstance(cell, float) else str(cell)

    path.write_text("\n".join(separator.join(map(text, row)) for row in [header, *rows]),
                    encoding="cp1252")
    return path


def _project(tmp_path, name="p.h5"):
    return Project.create(tmp_path / name)


@pytest.mark.parametrize(("name", "separator", "decimal"),
                         [("t.csv", ",", "."), ("t.csv", ";", ","), ("t.xlsx", "", "")])
def test_a_table_gives_the_same_model_as_its_rows_entered_by_hand(tmp_path, name, separator,
                                                                 decimal):
    table = _write(tmp_path / name, _rows(), separator=separator, decimal=decimal)
    project = _project(tmp_path)
    rois = project.add_dataset(table).add_rois_from_rows(values={"API": ("Assay", "%")})
    assert [roi.name for roi in rois] == [row[0] for row in _rows()], "001 stays 001"
    assert all(roi.sample == roi.name and roi.n_pixels == 1 for roi in rois)
    values = {roi_id: a.value for (roi_id, _t), a in
              project.workspace.target_assignments.items()}
    assert [values.get(roi.roi_id) for roi in rois] == [row[2] for row in _rows()]

    by_hand = _project(tmp_path, "hand.h5")
    by_hand.add_target("API", unit="%")
    scan = by_hand.add_dataset(table)
    for index, row in enumerate(_rows()):
        roi = scan.add_roi(f"row {index}", frames=(index, index), rows=(0, 0),
                           values=None if row[2] is None else {"API": row[2]})
        by_hand.set_sample(roi, row[0])
    folds = {"folds": {"group_by": "sample"}}
    ours, theirs = (p.fit("API", n_components=1, fit_spec=folds) for p in (project, by_hand))
    assert ours.metrics["rmsecv"] == theirs.metrics["rmsecv"]
    assert "model.validation.sample_split" not in {check.check_id for check in ours.checks()}
    assert len(Project.open(project.path).workspace.rois) == 12


def test_neighboring_rows_with_equal_values_are_the_pixels_of_one_roi(tmp_path):
    rows = _rows()[:5]
    for row, (tablet, assay) in zip(rows, [("a", 1.0), ("a", 1.0), ("a", 2.0), ("b", 2.0),
                                           ("a", 1.0)], strict=True):
        row[0], row[2] = tablet, assay
    project = _project(tmp_path)
    project.add_target("API", unit="%")
    table = project.add_dataset(_write(tmp_path / "t.csv", rows))
    rois = table.add_rois_from_rows(sample="Batch", values={"API": "Assay"})
    assert [(roi.name, roi.n_pixels, roi.sample) for roi in rois] == [
        ("a", 2, "B0"), ("a", 1, "B0"), ("b", 1, "B1"), ("a", 1, "B1")]
    with pytest.raises(ValueError, match="are ROIs already: a, b"):
        table.add_rois_from_rows(values={"API": "Assay"})


def test_text_among_the_values_is_refused_with_its_row_and_nothing_is_written(tmp_path):
    rows = _rows()
    rows[2][2], rows[9][2] = "< 0.1", "n.d."
    project = _project(tmp_path)
    table = project.add_dataset(_write(tmp_path / "t.csv", rows))
    with pytest.raises(ValueError, match="row 4: '< 0.1', row 11: 'n.d.'"):
        table.add_rois_from_rows(values={"API": ("Assay", "%")})
    assert not project.workspace.rois and not project.workspace.targets


def _labelled_project(tmp_path):
    """Four ROIs: t1, t2 with a value, and two replicates t3."""
    path = tmp_path / "scan.h5"
    save_hdf5(str(path), np.full((8, 2, len(AXIS)), 900, np.uint16), AXIS)
    project = _project(tmp_path)
    project.add_target("API", unit="%")
    scan = project.add_dataset(path)
    rois = [scan.add_roi(f"r{index}", frames=(2 * index, 2 * index + 1), rows=(0, 1),
                         values={"API": 1.0 + index} if index < 2 else None)
            for index in range(3)]
    from dataclasses import replace

    from enginir.project._ids import new_id
    roi, spectra = rois[2], project.workspace.rois[rois[2].roi_id].load_spectra(project.path)
    project.save_roi(replace(roi, roi_id=new_id(), spatial_bounds=(6, 7, 0, 1)), spectra)
    return project, [roi.roi_id for roi in project.workspace.rois.values()]


def _values(project, target="API"):
    target_id = project.target(target).target_id
    return {roi_id: a.value for (roi_id, t), a in project.workspace.target_assignments.items()
            if t == target_id}


def test_values_are_matched_shown_and_written_only_where_they_are_certain(tmp_path):
    project, ids = _labelled_project(tmp_path)
    lab = tmp_path / "lab.csv"
    lab.write_text("Results of the week\nTablet;API (%);Water (%);Remark\nr0;1,0;3,5;\n"
                   "r1;2,75;;x\nr2;4,5;3,1;\nr9;9,9;;\n", encoding="utf-8")
    found = project.import_values(lab, values={"API (%)": "API", "Water (%)": ("Water", "%")})
    assert [(c.roi_id, c.old, c.new, c.row) for c in found.changes] == [
        (ids[0], None, 3.5, 3), (ids[1], 2.0, 2.75, 4)]
    assert found.unchanged == 1 and found.unmatched == ("r9",)
    assert {name: len(changes) for name, changes in found.several.items()} == {"r2": 4}
    assert "Water" not in project.targets and _values(project)[ids[1]] == 2.0, "only a preview"

    assert found.apply() == 2
    stored = Project.open(project.path)
    assert _values(stored) == {ids[0]: 1.0, ids[1]: 2.75}, "a doubtful name is not guessed"
    assert _values(stored, "Water") == {ids[0]: 3.5}
    again = project.import_values(lab)
    assert not again.changes and again.apply(several=["r2"]) == 4
    assert _values(Project.open(project.path))[ids[3]] == 4.5

    lab.write_text("Tablet,API\nr0,5\nr0,6\nr1,7\n", encoding="utf-8")
    found = project.import_values(lab)
    assert found.contradicting == ("r0",) and [c.new for c in found.changes] == [7.0]
    lab.write_text("Sample,API\nS,8\n", encoding="utf-8")
    for roi_id in ids[2:]:
        project.save_roi_samples([(roi_id, "S")])
    assert {c.roi_id for c in project.import_values(lab, by="sample").changes} == set(ids[2:])


def test_a_failed_batch_leaves_the_project_as_it_was(tmp_path, monkeypatch):
    project, ids = _labelled_project(tmp_path)
    lab = tmp_path / "lab.csv"
    lab.write_text("roi_id,Sample,API,Water\n" + "".join(
        f"{roi_id},S,{9 + index},1\n" for index, roi_id in enumerate(ids)), encoding="utf-8")
    found = project.import_values(lab, values={"API": "API", "Water": ("Water", "%")})
    assert len(found.changes) == 12
    before = store.load_project_store(project.path)
    write, written = store.write_mapping, []

    def fails_late(group, payload, compression):
        if payload.get("value") == 1.0:
            written.append(payload)
            if len(written) == 2:
                raise OSError("the network drive went away")
        write(group, payload, compression)

    monkeypatch.setattr(store, "write_mapping", fails_late)
    with pytest.raises(OSError, match="network drive"):
        found.apply()
    monkeypatch.undo()
    after = store.load_project_store(project.path)
    for collection in ("targets", "rois"):
        assert after[collection].keys() == before[collection].keys()
    assert _values(Project.open(project.path)) == {ids[0]: 1.0, ids[1]: 2.0}
    assert {roi["sample"] for roi in after["rois"].values()} == {""}
    assert _values(project) == {ids[0]: 1.0, ids[1]: 2.0} and found.apply() == 12


def test_the_viewer_adds_a_table_with_its_rois_and_reads_the_edited_roi_table_back(
        qapp, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QDialog, QFileDialog

    from enginir.viewer import open_project
    from enginir.viewer._data_files import AddDataFileDialog
    from enginir.viewer._table_import import ImportValuesDialog
    from tests._qt import wait_for_writes

    def accept(dialog):
        dialog._accept()
        return QDialog.DialogCode(dialog.result())

    monkeypatch.setattr(AddDataFileDialog, "exec", accept)
    monkeypatch.setattr(ImportValuesDialog, "exec", lambda _self: QDialog.DialogCode.Accepted)
    project = _project(tmp_path)
    window = open_project(project.path)
    try:
        state = window.project_state
        window.add_data_file(str(_write(tmp_path / "t.xlsx", _rows(),
                                        ["Tablet", "Batch", "API (%)", *AXIS.tolist()])))
        wait_for_writes(qapp, state)
        assert len(state.rois) == 12 and [t.name for t in state.targets.values()] == ["API"]
        assert window._modeling_view.fit_form.group_by == "sample", "replicates stay together"

        exported = tmp_path / "rois.xlsx"
        window._roi_table.export_table(str(exported))
        book = openpyxl.load_workbook(exported)
        sheet = book["Data"]
        header = [cell.value for cell in sheet[1]]
        sheet.cell(row=3, column=header.index("API (%)") + 1).value = 7.5
        sheet.cell(row=5, column=header.index("Sample") + 1).value = "other"
        changed = [sheet.cell(row=row, column=1).value for row in (3, 5)]
        book.save(exported)
        before = {key: a.value for key, a in state.target_assignments.items()}
        monkeypatch.setattr(QFileDialog, "getOpenFileName",
                            lambda *_a, **_k: (str(exported), ""))
        window.import_values()
        wait_for_writes(qapp, state)
        after = {key: a.value for key, a in state.target_assignments.items()}
        assert {key[0]: value for key, value in after.items() if before.get(key) != value} == {
            changed[0]: 7.5}
        assert [roi_id for roi_id, roi in state.rois.items() if roi.sample == "other"] == [
            changed[1]]
    finally:
        window.close()

"""The audit trail, reasons and excluded ROIs (project-schema contract §8; roi-target)."""

from __future__ import annotations

import platform

import h5py
import numpy as np
import pytest

from enginir import Project
from tests._scans import labelled_project, warnings_during


@pytest.fixture()
def project(tmp_path):
    return labelled_project(tmp_path)[0]


def _last(project, count=1):
    return [(e.action, e.kind, e.name, e.field, e.old, e.new, e.reason)
            for e in project.audit_trail()[-count:]]


def test_every_change_is_recorded_with_its_old_and_new_value(project):
    entries = project.audit_trail()
    assert entries[0].action == "created" and entries[0].user and entries[0].at
    assert {entry.kind for entry in entries} == {"project", "dataset", "target", "ROI",
                                                 "target value"}
    value = project.workspace.target_assignments[(project.roi("s0").roi_id,
                                                  project.target("API").target_id)].value
    project.set_value("s0", "API", 9.25)
    project.set_value("s0", "API", 9.25)  # no change, no entry
    project.set_value("s0", "API", None)
    assert _last(project, 2) == [
        ("changed", "target value", "s0", "API", value, 9.25, ""),
        ("removed", "target value", "s0", "API", 9.25, None, "")]
    with project.because("two halves of one tablet"):
        project.set_sample("s1", "tablet 1")
    project.set_role("s2", "prediction")
    assert _last(project, 2) == [
        ("changed", "ROI", "s1", "sample label", "", "tablet 1", "two halves of one tablet"),
        ("changed", "ROI", "s2", "set", "calibration", "prediction", "")]
    model = project.fit("API", n_components=1)
    model.rename("final")
    model.retire("replaced by a better one")
    assert [entry[:3] for entry in _last(project, 3)] == [
        ("added", "model", "PLS 1 LV, raw"), ("changed", "model", "final"),
        ("retired", "model", "final")]
    assert project.audit_trail()[-1].reason == "replaced by a better one"
    numbers = [entry.number for entry in project.audit_trail()]
    assert numbers == list(range(1, len(numbers) + 1))
    assert Project.open(project.path).verify_audit_trail() == ""


def test_a_script_may_leave_out_the_reason_and_is_warned(project):
    project.set_value("s0", "API", 1.5)  # no model yet
    model = project.fit("API", n_components=1)
    _none, said = warnings_during(lambda: project.set_value("s1", "API", 2.4))
    assert any("without a reason" in text for text in said)
    assert _last(project)[0][-1] == ""
    _none, said = warnings_during(
        lambda: project.set_value("s0", "API", 2.5, reason="  assay\nrepeated "))
    assert not any("without a reason" in text for text in said)
    assert _last(project) == [("changed", "target value", "s0", "API", 1.5, 2.5,
                               "assay repeated")]
    project.set_role("s2", "excluded")
    model.retire()
    reopened = Project.open(project.path)
    assert reopened.roi("s2").role == "excluded" and reopened.roi("s2").excluded_reason == ""
    assert reopened.verify_audit_trail() == ""


def test_a_failed_write_leaves_no_entry(project, monkeypatch):
    from enginir.io import project_store

    before = project.audit_trail()

    def broken(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(project_store, "write_mapping", broken)
    with pytest.raises(OSError, match="disk full"):
        project.set_value("s0", "API", 5.5)
    assert project.audit_trail() == before


@pytest.mark.parametrize(("tamper", "problem"), [
    (lambda lines: lines[:4] + [lines[4].replace("ROI", "roi")] + lines[5:],
     "Entry 5 was changed"),
    (lambda lines: lines[:4] + lines[5:], "Entry 5 has the number 6"),
    (lambda lines: lines[:-1], "were removed")])
def test_a_changed_or_missing_entry_is_found(project, tamper, problem):
    with h5py.File(project.path, "r+") as f:
        group = f["audit_trail"]
        lines = tamper(list(group["entries"].asstr()[()]))
        last_hash = group.attrs["last_hash"]
        del group["entries"]
        group.create_dataset("entries", data=np.array(lines, dtype=h5py.string_dtype()))
        group.attrs["last_hash"] = last_hash
    assert problem in project.verify_audit_trail()


def test_an_entry_with_a_field_of_a_later_version_still_holds(project, monkeypatch):
    """engiNIR 2.0 called such an entry changed: it hashed only the fields it knew."""
    from enginir.io import _audit

    real = _audit.json.dumps
    with monkeypatch.context() as patched:
        patched.setattr(_audit.json, "dumps",
                        lambda entry, **options: real({**entry, "signed_by": "QA"}, **options))
        project.set_value("s0", "API", 5.5, reason="assay repeated")
    project.set_value("s0", "API", 5.6, reason="assay repeated")
    assert project.verify_audit_trail() == ""
    last = project.audit_trail()[-1]
    assert last.new == 5.6 and last.computer == platform.node()


def test_an_excluded_roi_is_in_no_fit_and_in_no_error(project):
    everything = project.fit("API", n_components=1)
    project.set_role("s1", "excluded", reason="broken tablet")
    model = project.fit("API", n_components=1)
    assert model.metrics["n_rois"] == everything.metrics["n_rois"] - 1
    reopened = Project.open(project.path)
    assert reopened.roi("s1").excluded_reason == "broken tablet"
    project.set_role("s2", "prediction")
    assert [r.roi_id for r in model.predict_rois().rois] == [project.roi("s2").roi_id]
    project.set_role("s1", "calibration")
    assert Project.open(project.path).roi("s1").excluded_reason is None
    everything.refit()  # its calibration set still has every ROI


def test_the_viewer_asks_why_and_shows_the_trail(qapp, project, monkeypatch, tmp_path):
    import openpyxl
    from PyQt6.QtWidgets import QInputDialog

    from enginir.viewer import open_project
    from enginir.viewer._audit_trail import AuditTrailDialog

    project.fit("API", n_components=1)
    window = open_project(project.path)
    try:
        state = window.project_state
        roi, target = project.roi("s0"), project.target("API")
        answers = [("", False), ("assay repeated", True), ("broken tablet", True)]
        monkeypatch.setattr(QInputDialog, "getText", lambda *_a, **_k: answers.pop(0))
        before = state.target_assignments[(roi.roi_id, target.target_id)].value
        state.set_roi_values([(roi.roi_id, target.target_id, 7.0)])
        assert state.target_assignments[(roi.roi_id, target.target_id)].value == before
        state.set_roi_values([(roi.roi_id, target.target_id, 7.0)])
        window._on_canvas_roi_selected(project.roi("s1").roi_id)
        window.exclude_selected_roi()
        state.wait_for_writes()
        assert state.rois[project.roi("s1").roi_id].role == "excluded" and not answers

        shown = []
        monkeypatch.setattr(AuditTrailDialog, "exec", lambda self: shown.append(self))
        window.show_audit_trail()
        table = shown[0].table
        rows = [[table.item(row, column).text() for column in range(table.columnCount())]
                for row in range(2)]
        assert rows[0][6:] == ["s1", "set", "Calibration", "Excluded", "broken tablet"]
        assert rows[1][6:] == ["s0", "API", f"{before:g}", "7", "assay repeated"]
        shown[0]._filter.setText("broken")
        assert [row for row in range(table.rowCount()) if not table.isRowHidden(row)] == [0]
        shown[0].export(str(tmp_path / "trail.xlsx"))
        sheet = openpyxl.load_workbook(tmp_path / "trail.xlsx")["Data"]
        assert sheet.max_row == len(project.audit_trail()) + 1
    finally:
        window.close()


def test_a_project_of_engine_1_is_converted_when_it_is_opened(qapp, tmp_path, monkeypatch):
    import shutil
    from pathlib import Path

    from PyQt6.QtWidgets import QMessageBox

    from enginir.viewer._convert import current_project

    source = tmp_path / "old" / "project.h5"
    shutil.copytree(Path(__file__).parent / "data" / "enginir_1_7", source.parent)
    answers = [QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes,
               QMessageBox.StandardButton.Yes]
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_k: answers.pop(0))
    assert current_project(None, str(source)) is None
    converted = current_project(None, str(source))
    assert converted is not None and len(Project.open(converted).models) == 3
    assert current_project(None, str(source)) == converted, "converted once"
    assert current_project(None, converted) == converted

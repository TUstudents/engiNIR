"""Exports of ROI spectra, the ROI table and plots to CSV and Excel."""

from __future__ import annotations

import numpy as np
import openpyxl
import pytest

from enginir import PreprocessingRecipe
from enginir.io import load_csv
from enginir.modeling import roi_spectrum_summaries
from tests._qt import wait_until
from tests._scans import labelled_project


@pytest.fixture()
def project(tmp_path):
    return labelled_project(tmp_path)[0]


def _means(project, recipe):
    ws = project.workspace
    summaries, _skipped = roi_spectrum_summaries(
        project.path, list(ws.rois.values()), datasets=ws.datasets,
        reference_corrections=ws.reference_corrections, signal_unit="Absorbance", recipe=recipe)
    return {ws.rois[roi_id].name: summary.mean for roi_id, summary in summaries.items()}


def test_roi_spectra_are_exported_as_stored_or_in_a_named_signal(project, tmp_path):
    from enginir.io.project_store import load_roi_spectra_batch

    project.export_roi_spectra(tmp_path / "raw.csv")
    raw = load_csv(tmp_path / "raw.csv")
    keys = [roi.spectra_storage_key for roi in project.workspace.rois.values()]
    np.testing.assert_array_equal(raw.X, np.concatenate(
        list(load_roi_spectra_batch(project.path, keys).values())))

    recipe = PreprocessingRecipe(filter="sg_d1", sg_window=5, snv=True)
    for name in ("means.xlsx", "means.csv"):
        project.export_roi_spectra(tmp_path / name, unit="Absorbance", recipe=recipe, means=True)
        table = load_csv(tmp_path / name)
        columns = table.meta["sample_columns"]
        assert set(columns["signal"]) == {"Absorbance"}
        assert set(columns["preprocessing"]) == {"SG 1st der. + SNV"}
        expected = _means(project, recipe)
        np.testing.assert_allclose(table.X, [expected[roi] for roi in columns["roi_name"]],
                                   rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="give unit="):
        project.export_roi_spectra(tmp_path / "x.csv", recipe=recipe)


def test_a_name_is_never_a_formula_in_excel(project, tmp_path):
    next(iter(project.datasets.values())).add_roi("=1+1", frames=(0, 1), rows=(0, 1))
    project.export_roi_spectra(tmp_path / "means.xlsx", unit="Absorbance", means=True)
    sheet = openpyxl.load_workbook(tmp_path / "means.xlsx")["Data"]
    cell = next(row[1] for row in sheet.iter_rows() if row[1].value == "=1+1")
    assert cell.data_type == "s"


def test_a_table_wider_than_an_excel_sheet_is_refused(tmp_path):
    from enginir.viewer._plot_panel import PlotTable

    table = PlotTable(matrix=np.zeros((2, 16_384), np.float32))
    with pytest.raises(ValueError, match="export it as CSV"):
        table.write_xlsx(tmp_path / "wide.xlsx", {})
    assert not (tmp_path / "wide.xlsx").exists()


def test_the_viewer_exports_the_chosen_spectra_and_the_roi_table(qapp, project, tmp_path,
                                                                 monkeypatch, boxes):
    from PyQt6.QtWidgets import QDialog, QFileDialog

    from enginir.viewer import open_project
    from enginir.viewer._roi_export import RoiSpectraExportDialog

    path = tmp_path / "out.xlsx"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(path), ""))
    monkeypatch.setattr(RoiSpectraExportDialog, "exec",
                        lambda _self: QDialog.DialogCode.Accepted)
    window = open_project(project.path)
    try:
        window.state.set_y_unit("Absorbance")
        window.state.set_preprocess_snv(True)
        window._eda_view.export_spectra_btn_clicked()  # the choices of Explore, ROI means
        wait_until(qapp, lambda: boxes.information)
        assert "Written to" in boxes.information[0] and "Left out" not in boxes.information[0]
        table, expected = load_csv(path), _means(project, PreprocessingRecipe(snv=True))
        np.testing.assert_allclose(
            table.X, [expected[roi] for roi in table.meta["sample_columns"]["roi_name"]],
            rtol=1e-5, atol=1e-6)

        window._roi_table._export.click()
        header, *rows = openpyxl.load_workbook(path)["Data"].iter_rows(values_only=True)
        name, value = header.index("ROI"), header.index("API (%)")
        stored = {project.workspace.rois[roi_id].name: assignment.value for (roi_id, _target),
                  assignment in project.workspace.target_assignments.items()}
        assert {row[name]: row[value] for row in rows} == stored
    finally:
        window.close()

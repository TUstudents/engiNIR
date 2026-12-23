"""PCA, O-PLS and PLS-DA, the tests of the Evidence page and the report in the viewer."""

from __future__ import annotations

import numpy as np
import pytest

from enginir import PreprocessingRecipe
from tests._qt import wait_for_jobs, wait_for_writes, wait_until
from tests._scans import supplier_project


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    return supplier_project(tmp_path_factory.mktemp("models"))


@pytest.fixture()
def window(qapp, project):
    from enginir.viewer import open_project

    window = open_project(project.path)
    window.resize(1500, 950)
    window.show()
    yield window
    wait_for_jobs(qapp)
    window.close()


def _fit(qapp, window, kind, target=None):
    """Fit a model of this type from the Fit settings; its run."""
    window.show_step("model")
    window._ensure_fit_settings()
    form = window._modeling_view.fit_form
    if target is not None:
        ids = {t.name: t.target_id for t in window.project_state.targets.values()}
        form._target_combo.setCurrentIndex(form._target_combo.findData(ids[target]))
    form._model_type_combo.setCurrentIndex(form._model_type_combo.findData(kind))
    known = set(window.project_state.model_runs)
    window._modeling_view.fit_model_btn_clicked()
    wait_until(qapp, lambda: set(window.project_state.model_runs) - known)
    wait_for_writes(qapp, window.project_state)
    (run_id,) = set(window.project_state.model_runs) - known
    window.select_model(run_id)
    window._refresh_model_workspace_content()
    return window.project_state.model_runs[run_id]


def test_the_model_types_follow_the_target(qapp, window):
    window._ensure_fit_settings()
    form = window._modeling_view.fit_form
    ids = {t.name: t.target_id for t in window.project_state.targets.values()}

    def offered():
        items = form._model_type_combo.model()
        return [form._model_type_combo.itemData(i) for i in range(form._model_type_combo.count())
                if items.item(i).isEnabled()]

    form._target_combo.setCurrentIndex(form._target_combo.findData(ids["Supplier"]))
    assert offered() == ["PCA", "PLS-DA"] and form.model_type == "PLS-DA"
    form._target_combo.setCurrentIndex(form._target_combo.findData(ids["API"]))
    assert offered() == ["PLS", "PCR", "OPLS", "PCA"] and form.model_type == "PLS"
    form._model_type_combo.setCurrentIndex(form._model_type_combo.findData("PCA"))
    assert not form._target_combo.isEnabled() and "18 calibration ROIs" in form.readiness_text


def test_a_pca_fitted_in_the_window_shows_scores_and_no_error(qapp, window):
    run = _fit(qapp, window, "PCA")
    grid = window._model_diagnostics_widget.grid
    panel = grid.panel("model.pred_vs_ref")
    assert run.model_type == "PCA" and panel.title == "R²X of the components, per pixel"
    np.testing.assert_allclose(np.cumsum(panel.table().columns[1].values)[-1],
                               run.artifact_refs.get("x", panel.payload["component_curve"][
                                   "r2x_cum"][-1]))
    scores = grid.panel("model.scores").table()
    assert len(scores.columns[0].values) == 18
    assert window._model_verdict_value.text() == "–"
    assert "R²X" in " ".join(window._model_metric_rows)
    window._explanations.explain_roi(run.model_run_id, next(iter(window.project_state.rois)), "",
                                     ("a", "b"), window._model_diagnostics_widget.
                                     show_contributions, pytest.fail)
    wait_for_jobs(qapp)
    assert window._model_diagnostics_widget._contributions is not None


def test_a_pls_da_fitted_in_the_window_shows_its_classes_on_the_map(qapp, window, project):
    run = _fit(qapp, window, "PLS-DA", "Supplier")
    grid = window._model_diagnostics_widget.grid
    table = grid.panel("model.pred_vs_ref").table()
    assert [column.name for column in table.columns] == ["true_class", "given A", "given B",
                                                         "given C"]
    assert "Balanced accuracy" in " ".join(window._model_metric_rows)
    dataset_id = next(iter(window.project_state.datasets))
    window.show_step("predict")
    window._prediction_view._start_map_job(run.model_run_id, dataset_id)
    wait_until(qapp, lambda: window.project_state.predictions)
    wait_for_jobs(qapp)
    window._refresh_prediction_workspace_content()
    shown = window._predict_map_widget
    assert shown.layer == "Class", "a class map opens on its classes"
    assert "Class A" in shown.describe_pixel(1, 1)
    assert "no class (outside the model)" in shown.describe_pixel(55, 1)
    assert shown._stats_label.text().startswith("Pixels: A ")


def test_the_evidence_page_tests_the_shown_model(qapp, window):
    _fit(qapp, window, "OPLS", "API")
    widget = window._model_diagnostics_widget
    widget.grid.set_current_page("Evidence")
    assert not widget.evidence_bar.isHidden() and widget._evidence is None
    widget.evidence_bar._count.setValue(20)
    widget.evidence_bar._button.click()
    assert not widget.evidence_bar._button.isEnabled()
    wait_for_jobs(qapp)
    assert widget._evidence.permutation.permuted_q2.size == 20
    assert len(widget.grid.panel("evidence.vip").table().columns) == 4
    assert widget.evidence_bar._button.isEnabled()


def test_a_class_is_chosen_from_its_list_in_the_roi_table(qapp, window, project):
    from PyQt6.QtWidgets import QComboBox

    model = window._roi_table.model
    supplier = project.target("Supplier").target_id
    row = model.row_of(project.roi("T1").roi_id)
    index = model.index(row, model.column_of(supplier))
    assert model.data(index) == "B"
    editor = window._roi_table.view.itemDelegate().createEditor(None, None, index)
    assert isinstance(editor, QComboBox)
    assert [editor.itemText(i) for i in range(editor.count())] == ["", "A", "B", "C"]
    failed: list[str] = []
    model.edit_failed.disconnect()
    model.edit_failed.connect(failed.append)
    assert not model.setData(index, "Z") and "no class of Supplier (A, B, C)" in failed[0]
    window._roi_table.view.setCurrentIndex(index)
    window.project_state.ask_reason = lambda _change: "label misread"
    assert window._roi_table.paste_clipboard("C")
    window.project_state.wait_for_writes()
    assert model.data(model.index(row, model.column_of(supplier))) == "C"
    assert window._roi_table.paste_clipboard("B")
    window.project_state.wait_for_writes()


def test_the_report_is_written_and_opened(qapp, window, project, tmp_path, monkeypatch):
    from PyQt6.QtGui import QDesktopServices
    from PyQt6.QtWidgets import QDialog, QFileDialog

    from enginir.viewer._report_dialog import ModelReportDialog

    model = project.fit("API", recipe=PreprocessingRecipe(snv=True), n_components=2)
    window.project_state.reload()
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url) or True)
    monkeypatch.setattr(ModelReportDialog, "exec", lambda self: (
        self._count.setValue(20), QDialog.DialogCode.Accepted)[1])
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *_a, **_k: (str(tmp_path / "report"), ""))
    assert window.report_model(model.id)
    wait_for_jobs(qapp)
    assert opened and "Permutation test" in (tmp_path / "report.html").read_text(encoding="utf-8")

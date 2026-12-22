"""Smoke tests for the split modeling view."""

from __future__ import annotations

from dataclasses import replace

from enginir.project import FitSpec

import types

import numpy as np
import pytest
from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QSpinBox

from enginir.project import (
    TargetAssignment,
)
from enginir.viewer._app import ensure_app
from tests._qt import wait_until
from tests import _project_payloads as build


@pytest.fixture()
def state_and_project(tmp_path):
    from enginir.viewer._state import ProjectState, ViewerState

    cube = np.random.randint(0, 1000, (6, 5, 8), dtype=np.uint16)
    wavelengths = np.linspace(1000.0, 1700.0, 8)
    state = ViewerState(cube, wavelengths, {"source_modality": "nir_hsi"})
    project = ProjectState()
    project.new_project(str(tmp_path / "modeling.h5"))
    project.register_dataset(
        build.dataset(
            wavelengths.astype('float32'),
            dataset_id="dataset_1",
            source_path=str(tmp_path / 'cube.eiff'),
            cube_shape=cube.shape,
            n_bands=cube.shape[-1],
        )
    )
    project.set_active_reference_correction(
        build.reference_correction(reference_correction_id="cal_1", dataset_id="dataset_1")
    )
    return state, project


def test_target_opens_new_target_while_the_project_has_none(qapp, state_and_project,
                                                             monkeypatch):
    from enginir.viewer._modeling import ModelingView, NewTargetDialog, TargetSelectionDialog

    state, project = state_and_project
    view = ModelingView(state, project)
    opened: list[str] = []

    def fake_new(self):
        opened.append("new")
        self._name_edit.setText(" protein ")
        self._unit_combo.setCurrentText("% w/w")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(NewTargetDialog, "exec", fake_new)
    monkeypatch.setattr(TargetSelectionDialog, "exec",
                        lambda self: pytest.fail("no target to select yet"))
    view.select_target_btn_clicked()

    selected = view.current_target()
    assert opened == ["new"]
    assert selected is not None and (selected.name, selected.unit) == ("protein", "% w/w")


def test_the_target_dialog_selects_clears_or_defines_a_new_target(qapp, state_and_project,
                                                                  monkeypatch):
    from enginir.viewer._modeling import ModelingView, NewTargetDialog, TargetSelectionDialog

    state, project = state_and_project
    project.define_target(build.target(target_id="target_2", name="fat", unit="%"))
    view = ModelingView(state, project)

    def pick(index):
        def fake_exec(self):
            self._target_combo.setCurrentIndex(index)
            return QDialog.DialogCode.Accepted
        return fake_exec

    monkeypatch.setattr(TargetSelectionDialog, "exec", pick(1))  # 0 is "(none)"
    view.select_target_btn_clicked()
    assert view.selected_target_id == "target_2"
    monkeypatch.setattr(TargetSelectionDialog, "exec", pick(0))
    view.select_target_btn_clicked()
    assert view.selected_target_id is None

    def fake_new(self):
        self._name_edit.setText("API")
        self._unit_combo.setCurrentText("% w/w")
        return QDialog.DialogCode.Accepted

    def press_new(self):
        self._new_button.click()
        return self.result()

    monkeypatch.setattr(NewTargetDialog, "exec", fake_new)
    monkeypatch.setattr(TargetSelectionDialog, "exec", press_new)
    view.select_target_btn_clicked()
    selected = view.current_target()
    assert selected is not None and (selected.name, selected.unit) == ("API", "% w/w")
    assert sorted(t.name for t in project.targets.values()) == ["API", "fat"]


@pytest.mark.parametrize(("name", "unit", "error"), [
    ("", "% w/w", "Enter a name"),
    ("API", " ", "Enter the unit"),
    ("API", "% w/w", None),
])
def test_new_target_needs_a_name_and_a_unit(qapp, boxes, name, unit, error):
    from enginir.viewer._modeling import NewTargetDialog

    dialog = NewTargetDialog(["fat"])
    dialog._name_edit.setText(name)
    dialog._unit_combo.setCurrentText(unit)
    dialog._on_accept()
    assert dialog.result() == (QDialog.DialogCode.Accepted if error is None else 0)
    assert (error is None) == (not boxes.warning)
    assert error is None or error in boxes.warning[0]


@pytest.mark.parametrize("answer", ["Yes", "No"])
def test_a_repeated_target_name_is_asked_not_refused(qapp, boxes, answer):
    from PyQt6.QtWidgets import QMessageBox

    from enginir.viewer._modeling import NewTargetDialog

    boxes.answer = getattr(QMessageBox.StandardButton, answer)
    dialog = NewTargetDialog(["fat"])
    dialog._name_edit.setText(" fat ")
    dialog._unit_combo.setCurrentText("%")
    dialog._on_accept()
    assert len(boxes.question) == 1 and "'fat' already exists" in boxes.question[0]
    assert (dialog.result() == QDialog.DialogCode.Accepted) == (answer == "Yes")


def test_new_roi_dialog_rejects_non_finite_target_value(qapp, state_and_project, boxes):
    from enginir.viewer._modeling import NewROIDialog

    state, _project = state_and_project
    target = build.target(target_id="target_1", name="moisture")
    warnings = boxes.warning

    dialog = NewROIDialog(0, 1, 0, 1, state, target)
    dialog._name_edit.setText("roi")
    assert dialog._target_value_edit is not None
    dialog._target_value_edit.setText("nan")

    dialog._on_accept()

    assert any("finite numeric value" in message for message in warnings)
    assert dialog.result() == 0


def _labelled_rois(state, project, values=(3.2, 3.8), *, unlabelled=0):
    """A Reflectance calibration, target ``moisture`` and one ROI per value (plus unlabelled)."""
    project.set_active_reference_correction(
        build.reference_correction(
            reference_correction_id="cal_reflectance",
            dataset_id="dataset_1",
            mode="dark_white_reference",
            black_level=128.0,
            white_level=3500.0,
            output_signal_unit="Reflectance",
        )
    )
    project.define_target(
        build.target(target_id="target_1", name="moisture")
    )
    for index in range(len(values) + unlabelled):
        roi_id = f"roi_{index + 1}"
        project.add_roi(
            build.roi(
                state.wavelengths.astype('float32'),
                roi_id=roi_id,
                dataset_id="dataset_1",
                reference_correction_id="cal_reflectance",
                name=roi_id,
                n_pixels=4,
                spatial_bounds=(index, index, 0, 3),
                source_file="/tmp/cube.eiff",
                provenance=build.roi_provenance(reference_correction_id="cal_reflectance"),
            ),
            np.arange(32 * index, 32 * (index + 1), dtype=np.uint16).reshape(4, 8),
        )
        if index < len(values):
            project.assign_target_to_roi(
                TargetAssignment(
                    roi_id=roi_id,
                    target_id="target_1",
                    value=values[index],
                    assigned_at="2026-04-02T10:02:00+00:00",
                )
            )


def _fake_fit(captured: list[dict[str, object]], *, fail: bool = False):
    def fit(**kwargs):
        captured.append(kwargs)
        if fail:
            raise RuntimeError("fit exploded")
        return types.SimpleNamespace(
            model_run=build.model_run(
                fit_spec=FitSpec(groups=tuple(range(len(kwargs['sample_set'].roi_ids)))).to_dict(),
                model_run_id=f'model_{len(captured)}',
                sample_set_id=kwargs['sample_set'].sample_set_id,
                signal_domain_id=kwargs['signal_domain_id'],
                hyperparameters={'n_components': 1},
                cv_spec={},
                metrics={'rmsecv': 1.23},
                artifact_refs={},
            ),
            predictor=object(),
        )

    return fit


def test_fit_dialog_starts_from_the_preview_and_explains_readiness(qapp, state_and_project):
    from enginir.viewer._modeling import FitModelRunDialog, ModelingView

    state, project = state_and_project
    _labelled_rois(state, project, unlabelled=1)
    project.define_target(build.target(target_id="target_2", name="fat", unit="%"))
    state.set_preprocess_snv(True)
    view = ModelingView(state, project)
    dialog = FitModelRunDialog([("target_1", "moisture"), ("target_2", "fat")],
                               default_target_id="target_1", recipe=state.recipe,
                               default_signal_unit="Reflectance",
                               readiness=view.fit_readiness)
    assert dialog.target_id == "target_1" and dialog.recipe == state.recipe
    assert dialog.readiness_text.splitlines() == [
        "cube.eiff: 2 of 3 ROIs have a value",
        "The model uses 2 ROIs from 1 dataset(s).",
    ]
    ok = dialog._buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert ok.isEnabled()

    dialog._target_combo.setCurrentIndex(1)  # fat: no values yet
    assert dialog.readiness_text.startswith("cube.eiff: 0 of 3 ROIs have a value\nCannot fit:")
    assert not ok.isEnabled()


def test_a_fit_stores_its_sample_set_and_a_refit_reuses_it(qapp, state_and_project, monkeypatch):
    from enginir import PreprocessingRecipe
    from enginir._workflow import recipe_id_for
    from enginir.viewer._modeling import FitModelRunDialog, ModelingView

    state, project = state_and_project
    _labelled_rois(state, project)
    chosen = {"recipe": state.recipe}

    def fake_exec(self):
        self._signal_unit_combo.setCurrentIndex(self._signal_unit_combo.findText("Reflectance"))
        self.set_recipe(chosen["recipe"])
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(FitModelRunDialog, "exec", fake_exec)
    captured: list[dict[str, object]] = []
    monkeypatch.setattr("enginir.modeling.fit_model_run", _fake_fit(captured))

    view = ModelingView(state, project)
    view._selected_target_id = "target_1"
    view.fit_model_btn_clicked()
    wait_until(qapp, lambda: "model_1" in project.model_runs)
    (sample_set,) = project.sample_sets.values()
    assert sample_set.roi_ids == ["roi_1", "roi_2"] and sample_set.target_id == "target_1"
    assert sample_set.preprocessing_recipe_id == recipe_id_for(state.recipe)
    assert captured[0]["cv"] == "auto" and captured[0]["fit_spec"] is None
    assert captured[0]["hyperparameters"] == {"n_components": 6, "x_scaling": "center",
                                              "y_scaling": "uv"}
    named = project.model_runs["model_1"].name or "PLS model"
    assert view._service_status.label.text() == f"Service: model {named}", "a name, not an id"

    wait_until(qapp, lambda: view._job_thread is None)
    view.fit_model_btn_clicked()  # the same choices: the same sample set
    wait_until(qapp, lambda: "model_2" in project.model_runs)
    assert list(project.sample_sets) == [sample_set.sample_set_id]
    assert project.model_runs["model_2"].sample_set_id == sample_set.sample_set_id
    assert len(project.signal_domains) == 1
    assert project.model_runs["model_2"].signal_domain_id \
        == project.model_runs["model_1"].signal_domain_id

    wait_until(qapp, lambda: view._job_thread is None)
    chosen["recipe"] = PreprocessingRecipe(snv=True)  # another preprocessing: a new sample set
    view.fit_model_btn_clicked()
    wait_until(qapp, lambda: "model_3" in project.model_runs)
    snv_id = recipe_id_for(PreprocessingRecipe(snv=True))
    assert len(project.sample_sets) == 2 and snv_id in project.recipes
    assert project.sample_sets[project.model_runs["model_3"].sample_set_id] \
        .preprocessing_recipe_id == snv_id
    assert snv_id in captured[2]["recipes"]  # the fit was trained with the chosen recipe


def test_holding_out_samples_together_reaches_the_fit_as_its_fold_groups(
        qapp, state_and_project, monkeypatch):
    """"Hold out together: Sample label" with "Leave one out" fits with group_by sample."""
    from enginir.viewer._modeling import FitModelRunDialog, ModelingView

    state, project = state_and_project
    _labelled_rois(state, project)

    def fake_exec(self):
        self._signal_unit_combo.setCurrentIndex(self._signal_unit_combo.findText("Reflectance"))
        self._cv_combo.setCurrentIndex(self._cv_combo.findData("logo"))
        self._group_by_combo.setCurrentIndex(self._group_by_combo.findData("sample"))
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(FitModelRunDialog, "exec", fake_exec)
    captured: list[dict[str, object]] = []
    monkeypatch.setattr("enginir.modeling.fit_model_run", _fake_fit(captured))
    view = ModelingView(state, project)
    view._selected_target_id = "target_1"
    view.fit_model_btn_clicked()
    wait_until(qapp, lambda: "model_1" in project.model_runs)
    spec = captured[0]["fit_spec"]
    assert captured[0]["cv"] is None
    assert (spec.group_by, spec.fold_rule) == ("sample", "leave_one_group_out")


def test_the_inspector_summarises_how_a_run_was_fitted(tmp_path):
    from enginir.io.project_store import load_model_run_artifact_refs
    from enginir.viewer._inspector import fit_summary
    from tests._scans import project_with_an_odd_pixel

    project = project_with_an_odd_pixel(tmp_path)
    model = project.fit("API", n_components=2, fit_spec={
        "pixels": {"per_roi": 10, "seed": 3},
        "exclusion": {"method": "dmodx", "formula": "dmodx-2", "level": 0.51,
                      "max_fraction": 0.1}})
    exclusion = load_model_run_artifact_refs(project.path, model.record.model_run_id,
                                             keys=("exclusion",))["exclusion"]
    names = {roi_id: roi.name for roi_id, roi in project.workspace.rois.items()}
    lines = fit_summary(model.record, names, exclusion)
    assert lines[0] == "Folds: round-robin, 7 folds; held out together: each ROI"
    assert lines[1] == "Pixels: 10 per ROI (seed 3)"
    assert lines[2] == "Scaling: X center, Y unit variance"
    assert lines[3] == "Algorithm: kernel PLS (from XᵀX)"
    assert lines[4].startswith("Software: enginir ") and "scikit-learn " in lines[4]
    assert lines[5].startswith("Pixel exclusion: DModX (weighted), level 0.51, 1 round(s), "
                               "at most 10% per ROI;")
    excluded = model.excluded_pixels
    assert lines[6] == "Excluded per ROI: " + ", ".join(
        f"{names[r]} {len(v)}" for r, v in excluded.items())
    assert any(line.startswith("Flagged ROIs") for line in lines)
    assert fit_summary(project.fit("API", n_components=2).record, names)[5] \
        == "Pixel exclusion: none"
    # A 1.5 model (no stored algorithm) was fitted by NIPALS (contract §7).
    old = replace(model.record, hyperparameters={
        k: v for k, v in model.record.hyperparameters.items() if k != "algorithm"})
    assert fit_summary(old, names, exclusion)[3] == "Algorithm: NIPALS"


def test_a_failed_fit_stores_nothing(qapp, state_and_project, monkeypatch, boxes):
    from enginir.viewer._modeling import FitModelRunDialog, ModelingView

    state, project = state_and_project
    _labelled_rois(state, project)
    warnings = boxes.warning
    state.set_y_unit("Reflectance")
    monkeypatch.setattr(FitModelRunDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
    captured: list[dict[str, object]] = []
    monkeypatch.setattr("enginir.modeling.fit_model_run", _fake_fit(captured, fail=True))
    recipes_before = set(project.recipes)

    view = ModelingView(state, project)
    view.fit_model_btn_clicked()
    wait_until(qapp, lambda: bool(warnings))

    assert captured and "fit exploded" in warnings[0]
    assert project.sample_sets == {} and set(project.recipes) == recipes_before
    assert project.model_runs == {}


def test_fit_model_group_validation_guard(qapp, state_and_project, monkeypatch, boxes):
    """Cross-validation needs 2 ROIs; 7 folds over fewer ROIs hold out one ROI each."""
    from enginir.viewer._modeling import FitModelRunDialog, ModelingView

    state, project = state_and_project
    _labelled_rois(state, project, values=(3.2,))
    warnings = boxes.warning

    def fake_exec(self):
        self._cv_combo.setCurrentIndex(self._cv_combo.findData(7))
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(FitModelRunDialog, "exec", fake_exec)
    monkeypatch.setattr(
        "enginir.modeling.fit_model_run",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("should not fit")),
    )

    view = ModelingView(state, project)
    view.fit_model_btn_clicked()

    assert warnings == [
        "Cross-validation requires at least 2 ROIs in the selected calibration set, it has 1."
    ]
    assert project.sample_sets == {}, "a refused fit writes nothing"


@pytest.mark.parametrize("model_type", ["PLS", "PCR"])
def test_reopened_model_run_renders_every_diagnostic_and_selects_rois(qapp, tmp_path,
                                                                      model_type):
    """G15: a saved PLS/PCR run reopens with all plots drawn and clickable ROI points."""
    from enginir.viewer._model_diagnostics import ModelDiagnosticsWidget
    from enginir.viewer._modeling import ModelingView
    from enginir.viewer._state import ProjectState, ViewerState

    from tests._project_payloads import write_model_project
    from tests._sessions import fit_stored_model

    path = str(tmp_path / "diagnostics.h5")
    write_model_project(path)
    fit_stored_model(path, model_type=model_type, n_components=2, model_run_id="run")

    reopened = ProjectState()
    reopened.open_project(path)
    wavelengths = np.array([1000.0, 1100.0, 1200.0])
    view = ModelingView(ViewerState(np.zeros((4, 4, 3), np.uint16), wavelengths, {}), reopened)
    payload = view.workspace_diagnostics_payload()
    assert payload is not None
    n_rois = len(reopened.rois)

    widget = ModelDiagnosticsWidget()
    widget.resize(900, 600)
    widget.show()
    widget.update_data(payload)
    widget.grid.set_current_page("Spectral")
    qapp.processEvents()

    def axes(plot_id):
        panel = widget.grid.panel(plot_id)
        assert panel is not None
        return panel.figure.axes[0]

    assert axes("model.pred_vs_ref").collections[0].get_offsets().shape[0] == n_rois
    assert axes("model.residuals").collections[0].get_offsets().shape[0] == n_rois
    distribution = axes("model.target_distribution")
    assert distribution.patches or distribution.collections, "drawn as bins or as levels"
    assert axes("model.scores").collections[0].get_offsets().shape[0] == n_rois
    assert "calibration" in axes("model.scores").get_xlabel()
    for plot_id, key in (("model.coefficients", "coefficients"), ("model.loadings", "loadings")):
        line = axes(plot_id).lines[0]
        np.testing.assert_allclose(line.get_xdata(), wavelengths)
        np.testing.assert_allclose(line.get_ydata(), payload[key])
    for plot_id in ("model.pred_vs_ref", "model.residuals", "model.target_distribution",
                    "model.scores", "model.coefficients", "model.loadings"):
        assert not [t for t in axes(plot_id).texts if "yet." in t.get_text()], plot_id

    selected: list[str] = []
    widget.roi_selected.connect(selected.append)
    scores_panel = widget.grid.panel("model.scores")
    assert scores_panel is not None
    scores_ax = axes("model.scores")
    scores_panel.figure.canvas.draw()
    x, y = scores_ax.collections[0].get_offsets()[1]
    px, py = scores_ax.transData.transform((x, y))
    scores_panel._on_canvas_click(types.SimpleNamespace(inaxes=scores_ax, x=px, y=py))
    assert selected == [str(payload["roi_ids"][1])]


def test_fit_again_presets_the_dialog_from_the_selected_model(tmp_path):
    """Every choice of a stored model comes back in the dialog, so OK refits it unchanged."""
    from enginir.viewer._modeling import FitModelRunDialog
    from tests._scans import project_with_an_odd_pixel

    ensure_app()
    project = project_with_an_odd_pixel(tmp_path)
    model = project.fit("API", n_components=3, x_scaling="pareto", cv="logo", fit_spec=None)
    dialog = FitModelRunDialog([("t", "API")], default_target_id="t",
                               recipe=__import__("enginir").PreprocessingRecipe(),
                               default_signal_unit="Absorbance",
                               readiness=lambda _t: ("", True))
    dialog.apply_model_run(model.record)
    assert dialog.n_components == 3 and dialog.model_type == "PLS"
    assert dialog.hyperparameters == {"n_components": 3, "x_scaling": "pareto",
                                      "y_scaling": "uv", "algorithm": "kernel"}
    assert dialog.cv == "logo"
    # A 1.5 model has no stored algorithm: it was fitted, and is fitted again, by NIPALS.
    old = replace(model.record, hyperparameters={
        k: v for k, v in model.record.hyperparameters.items() if k != "algorithm"})
    dialog.apply_model_run(old)
    assert dialog.hyperparameters["algorithm"] == "nipals"

    excluded = project.fit("API", n_components=2, fit_spec={
        "pixels": {"per_roi": 6, "seed": 4}, "exclusion": {"method": "dmodx", "rounds": 2}})
    dialog.apply_model_run(excluded.record)
    spec = dialog.fit_spec
    assert (spec.pixels_per_roi, spec.seed, spec.exclusion, spec.exclusion_rounds) == (
        6, 4, "dmodx", 2)


def test_the_summary_names_the_model_and_its_validation_and_the_check_logs_no_error(
        qapp, state_and_project, monkeypatch):
    """Names, not ids; the stored folds as text; asking whether the Explore signal can be
    modelled answers in the status line without an ERROR in the log (a refused signal
    domain used to be logged by its constructor)."""
    from loguru import logger

    from enginir.viewer._modeling import FitModelRunDialog, ModelingView, describe_cv

    state, project = state_and_project
    _labelled_rois(state, project)

    def fake_exec(self):
        self._signal_unit_combo.setCurrentIndex(self._signal_unit_combo.findText("Reflectance"))
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(FitModelRunDialog, "exec", fake_exec)
    captured: list[dict[str, object]] = []
    monkeypatch.setattr("enginir.modeling.fit_model_run", _fake_fit(captured))
    view = ModelingView(state, project)
    view._selected_target_id = "target_1"
    view.fit_model_btn_clicked()
    wait_until(qapp, lambda: "model_1" in project.model_runs)
    wait_until(qapp, lambda: view._job_thread is None)
    run = project.model_runs["model_1"]
    run.cv_spec = {"type": "RoundRobinGroups", "n_splits": 2, "n_groups": 2,
                   "grouping_unit": "roi"}
    view._invalidate_diagnostics_cache()
    summary = view.workspace_summary()
    assert summary["cv"] == "2 folds, round-robin over 2 samples"
    assert "model_1" not in summary["model"] + summary["readiness"]
    assert summary["sample_set"] == "2 ROIs"
    assert describe_cv({"cv": 5}) == "5" and describe_cv({}) == "-"

    errors: list[str] = []
    sink = logger.add(lambda m: errors.append(m), level="ERROR")
    try:
        # These ROIs have references: they cannot be modelled in raw counts.
        state.set_y_unit("DN")
        view._update_readiness_status()
    finally:
        logger.remove(sink)
    assert errors == []
    sample_set = next(iter(project.sample_sets.values()))
    assert "choose Reflectance or Absorbance" in (view._validate_signal_domain_preflight(
        sample_set=sample_set, required_signal_unit="DN") or "")


def test_few_reference_levels_get_one_bar_each_and_unit_1_is_not_printed():
    """Four levels (1, 4, 7, 10) in four equal bins over 1-10 made one flat block."""
    from matplotlib.figure import Figure

    from enginir.viewer._model_diagnostics import (
        _render_pred_vs_ref,
        _render_target_distribution,
        _table_target_distribution,
    )
    from enginir.viewer._theme import panel_colors

    y = np.repeat([1.0, 4.0, 7.0, 10.0], 5)
    payload = {"y_true_roi": y, "y_pred_roi": y + 0.3, "target_unit": "1"}
    fig = Figure()
    _render_target_distribution(fig, payload, panel_colors())
    bars = fig.axes[0].patches
    assert [bar.get_x() + bar.get_width() / 2 for bar in bars] == pytest.approx([1, 4, 7, 10])
    assert [bar.get_height() for bar in bars] == [5, 5, 5, 5], "one bar per level"
    table = _table_target_distribution(payload)
    assert [c.name for c in table.columns] == ["value", "roi_count"]

    for levels in ([0.01, 0.02, 0.03, 0.05], [1.0, 1.05, 10.0], [100.0, 300.0], [2.0]):
        fig = Figure()
        _render_target_distribution(fig, {"y_true_roi": np.repeat(levels, 3),
                                          "y_pred_roi": np.repeat(levels, 3)}, panel_colors())
        ax = fig.axes[0]
        edges = [(bar.get_x(), bar.get_x() + bar.get_width()) for bar in ax.patches]
        assert len(edges) == len(levels)
        assert all(right < left for (_l, right), (left, _r) in zip(edges, edges[1:])), "apart"
        low, high = ax.get_xlim()
        assert low < edges[0][0] and edges[-1][1] < high
        if len(levels) > 1:
            assert levels[-1] - levels[0] > 0.7 * (high - low), "the values fill the axis"

    continuous = {"y_true_roi": np.linspace(0, 10, 40), "y_pred_roi": np.linspace(0, 10, 40)}
    assert _table_target_distribution(continuous).columns[0].name == "bin_start"

    for unit, shown in (("1", False), ("%", True)):
        fig = Figure()
        _render_pred_vs_ref(fig, {**payload, "target_unit": unit}, panel_colors())
        stats = fig.axes[0].texts[0].get_text()
        assert (f" {unit}\n" in stats) is shown, (unit, stats)


def test_the_roi_ellipse_is_the_t2_limit_of_the_rois_and_both_are_in_the_legend():
    """ROI mean scores can be correlated: every ellipse point has the ROI-level T² limit
    under the ROIs' own covariance (an axis-aligned ellipse would not)."""
    from matplotlib.figure import Figure
    from scipy.stats import f

    from enginir.viewer._model_diagnostics import _render_scores, roi_t2_ellipse
    from enginir.viewer._theme import panel_colors

    rng = np.random.default_rng(4)
    lv1 = rng.normal(0, 1.0, 20)
    scores = np.column_stack([lv1, -0.4 * lv1 + rng.normal(0, 0.1, 20)])
    ellipse = roi_t2_ellipse(scores, 0.99)
    assert ellipse is not None
    centred = ellipse - scores.mean(axis=0)
    t2 = np.einsum("ij,jk,ik->i", centred, np.linalg.inv(np.cov(scores, rowvar=False)), centred)
    np.testing.assert_allclose(t2, 2 * 19 / 18 * f.ppf(0.99, 2, 18), rtol=1e-9)
    assert roi_t2_ellipse(scores[:3], 0.99) is None, "too few ROIs for a limit"

    y = np.linspace(1, 10, 20)
    payload = {"y_true_roi": y, "y_pred_roi": y, "scores_roi": scores,
               "score_variances": np.array([4.0, 1.0]), "t2_crit_2_095": 5.99,
               "t2_crit_2_099": 9.21}
    fig = Figure()
    _render_scores(fig, payload, panel_colors())
    labels = [text.get_text() for text in fig.axes[0].get_legend().get_texts()]
    assert labels == ["T² 95 % pixels", "T² 99 % pixels", "T² 95 % ROIs", "T² 99 % ROIs"]


def test_distance_histograms_show_the_tail_as_one_bar_and_rois_by_their_share():
    """One far pixel put every other pixel into the first of 40 bins; the per-ROI shares
    (stored by the fit) are sorted, clickable and exported."""
    from matplotlib.figure import Figure

    from enginir.viewer._model_diagnostics import (
        _distance_spec,
        _render_roi_distance,
        _table_roi_distance,
    )
    from enginir.viewer._theme import panel_colors

    rng = np.random.default_rng(1)
    pixels = np.concatenate([rng.gamma(4.0, 0.2, 5000), [35.0]])
    spec = _distance_spec("dmodx", "dcrit_095", "x", "x", "DModX")
    payload = {"dmodx_pixels": pixels, "dcrit_095": 1.5}
    fig = Figure()
    spec.render(fig, payload, panel_colors())
    main, overflow = fig.axes[0].patches
    edges = main.get_data().edges
    assert edges[-1] < 5.0, "the bins stop at the 99.5th percentile, not at the far pixel"
    assert overflow.get_data().values[0] == int(np.sum(pixels > edges[-1]))
    text = fig.axes[0].texts[0].get_text()
    assert "(5 % expected)" in text and "max 35" in text
    rows = spec.table(payload).columns[2].values
    assert int(np.sum(rows)) == pixels.size, "every pixel is in the CSV"

    ids = np.array(["a", "b", "c"], dtype=object)
    rois = {"y_true_roi": np.array([1.0, 4.0, 7.0]), "y_pred_roi": np.array([1.0, 4.0, 7.0]),
            "roi_ids": ids, "roi_names": ("API_L1_01", "API_L4_01", "API_L7_01"),
            "roi_share_above_dcrit": np.array([0.02, 0.9, 0.05]),
            "roi_share_above_t2crit": np.array([0.01, 0.3, 0.02])}
    fig = Figure()
    (points,) = _render_roi_distance(fig, rois, panel_colors())
    assert points.roi_ids == ("b", "c", "a") and list(points.y) == [90.0, 5.0, 2.0]
    labels = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert labels == ["L4_01", "L7_01", "L1_01"]
    table = _table_roi_distance(rois)
    assert [c.name for c in table.columns][:3] == ["roi_id", "rank", "dmodx_share_above_percent"]


def test_the_components_page_explains_each_rule_and_the_guard():
    from matplotlib.figure import Figure

    from enginir.viewer._model_diagnostics import _render_components, _render_per_component
    from enginir.viewer._theme import panel_colors
    from tests._scans import EVIDENCE

    curve = {**EVIDENCE, "suggested_one_se": 7, "suggested_min_rmsecv": 15,
             "suggested_q2_limit": 1, "suggested_f_test": 6, "suggested_q2_lookahead": 6}
    payload = {"component_curve": curve, "n_components": 6, "target_unit": "1",
               "components_choice": {"rule": "one_se", "noise_guard": "on", "rule_choice": 7,
                                     "n_groups": 20}}
    fig = Figure()
    _render_components(fig, payload, panel_colors())
    text = fig.axes[0].texts[0].get_text()
    assert "noise guard: one SE 7 → 6" in text
    assert "Q² limit: 1 (Q²₂ = -0.0" in text and "≤ 0.05)" in text, "the failing component"
    assert "F-test: 6 (PRESS ratio < 1.36)" in text
    fig = Figure()
    _render_per_component(fig, payload, panel_colors())
    q2_bars = fig.axes[0].collections[0]
    grey = [tuple(c) for c in q2_bars.get_colors()]
    assert grey[6] == grey[14] != grey[5], "components 7-15 are noise and drawn grey"


def test_the_fit_dialog_offers_the_guard_and_warns_about_the_folds(qapp):
    from enginir.viewer._modeling import FitModelRunDialog

    seen: list[tuple] = []

    def warner(target_id, spec, cv):
        seen.append((target_id, spec, cv))
        return ["the ROIs of one dataset share one value"]

    dlg = FitModelRunDialog([("t1", "Layer")], default_target_id="t1",
                            recipe=__import__("enginir").PreprocessingRecipe(),
                            default_signal_unit="Absorbance",
                            readiness=lambda _t: ("Ready.", True), fold_warner=warner)
    try:
        assert "Validation likely optimistic: the ROIs of one dataset" in dlg.readiness_text
        dlg._auto_check.setChecked(True)
        spec = dlg.fit_spec
        assert spec is not None and spec.components_noise_guard == "on"
        dlg._guard_check.setChecked(False)
        assert dlg.fit_spec.components_noise_guard == "off"
        dlg._rule_combo.setCurrentIndex(dlg._rule_combo.findData("f_test"))
        assert dlg.fit_spec.components_rule == "f_test"
        calls = len(seen)
        dlg._group_by_combo.setCurrentIndex(dlg._group_by_combo.findData("sample"))
        assert len(seen) > calls and seen[-1][1].group_by == "sample", "follows the grouping"
    finally:
        dlg.close()


def test_every_model_plot_has_help_that_the_user_guide_repeats(qapp):
    """The ? text and the user guide are one text (model-workspace-diagnostics contract)."""
    import re
    from pathlib import Path

    from enginir.viewer._model_diagnostics import ModelDiagnosticsWidget
    from enginir.viewer._plot_registry import PLOT_SPECS, WORKSPACE_PAGES

    guide = re.sub(r"\s+", " ", (Path(__file__).parents[1] / "docs" / "user_guide"
                                 / "model_plots.rst").read_text(encoding="utf-8"))
    model_ids = [slot.plot_id for page in WORKSPACE_PAGES["Model"] for slot in page.slots]
    for plot_id in model_ids:
        text = PLOT_SPECS[plot_id].help
        assert text, f"{plot_id} has no help text"
        assert re.sub(r"\s+", " ", text) in guide, f"the user guide lacks the help of {plot_id}"
    widget = ModelDiagnosticsWidget()
    try:
        panel = widget.grid.panel(model_ids[0])
        assert panel is not None and panel._help_button is not None
        panel.show_help()  # shows a tooltip; must not raise
    finally:
        widget.close()


def test_fit_again_presets_the_models_signal_unit_and_its_full_seed(
        qapp, state_and_project, monkeypatch):
    """Fit Again repeats the model's signal unit, not Explore's (B1), and keeps a seed above
    2**31 - 1 (B2): the dialog must not change what the refit draws."""
    from enginir.viewer._modeling import FitModelRunDialog, ModelingView

    state, project = state_and_project
    _labelled_rois(state, project)
    seen: dict[str, object] = {}

    def fit_on_reflectance(self):
        self._signal_unit_combo.setCurrentIndex(self._signal_unit_combo.findText("Reflectance"))
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(FitModelRunDialog, "exec", fit_on_reflectance)
    monkeypatch.setattr("enginir.modeling.fit_model_run", _fake_fit([]))
    view = ModelingView(state, project)
    view._selected_target_id = "target_1"
    view.fit_model_btn_clicked()
    wait_until(qapp, lambda: "model_1" in project.model_runs)
    wait_until(qapp, lambda: view._job_thread is None)
    assert state.y_unit != "Reflectance", "Explore shows another signal"

    def look(self):
        seen["signal_unit"] = self.signal_unit
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(FitModelRunDialog, "exec", look)
    monkeypatch.setattr(view, "_resolved_workspace_model_run",
                        lambda: project.model_runs["model_1"])
    view.fit_again_btn_clicked()
    assert seen["signal_unit"] == "Reflectance"

    dialog = FitModelRunDialog([("t", "API")], default_target_id="t",
                               recipe=__import__("enginir").PreprocessingRecipe(),
                               default_signal_unit="DN", readiness=lambda _t: ("", True))
    dialog._draw_check.setChecked(True)
    dialog._seed_spin.setValue(2**40)
    assert dialog.fit_spec.seed == 2**40


# -- Fit summary, numbers and the fit form ---------------------------------------------


def test_the_fit_form_takes_only_what_changed_in_the_explore_preview(qapp, edited_window):
    """Opening a dataset switches the preview's signal unit; that must not replace the
    shown model's preprocessing (SNV) by the preview's (none)."""
    from enginir.preprocessing import PreprocessingRecipe

    window = edited_window(lambda project: project.fit(
        "Layers", recipe=PreprocessingRecipe(snv=True), n_components=2, name="SNV model",
        fit_spec={"folds": {"group_by": "sample"}}))
    window.show_step("model")
    qapp.processEvents()
    view = window._modeling_view
    form = view.fit_form
    assert form._snv.isChecked() and not view.fit_settings_changed(), "the model's settings"
    assert not window.state.preprocess_snv

    window.show_step("data")
    window.show_dataset(sorted(window.project_state.datasets)[0])
    window.wait_for_data_file()
    qapp.processEvents()
    assert form._snv.isChecked() and not view.fit_settings_changed()

    window.state.set_preprocess_filter("sg_d1")  # an edit of the preview
    qapp.processEvents()
    assert form._filter_combo.currentData() == "sg_d1", "the changed setting follows"
    assert form._snv.isChecked(), "the others stay"
    assert view.fit_settings_changed()
    window.state.set_preprocess_filter("none")




def test_an_roi_edit_does_not_read_the_shown_models_results_again(qapp, edited_window,
                                                                    monkeypatch):
    """A stored model's results do not change with an ROI edit; reading them again cost
    1-2 s per edit on a network drive (plan network-speed, P2). A model change still
    reads them (retiring a model deletes its per-pixel diagnostics)."""
    from enginir.viewer import _modeling

    window = edited_window(lambda project: None)
    window.show_step("model")
    qapp.processEvents()
    view = window._modeling_view
    assert view.workspace_diagnostics_payload() is not None
    reads: list[str] = []
    real = _modeling.load_model_run_artifact_refs

    def counting(path, model_run_id, keys=None):
        reads.append(model_run_id)
        return real(path, model_run_id, keys)

    monkeypatch.setattr(_modeling, "load_model_run_artifact_refs", counting)
    state = window.project_state
    state.set_roi_samples([(sorted(state.rois)[0], "S1")])
    for step in ("values", "model"):
        window.show_step(step)
        qapp.processEvents()
    assert view.workspace_diagnostics_payload() is not None
    assert reads == [], "an ROI edit read the model's stored results again"

    run_id = next(iter(state.model_runs))
    state.rename_model(run_id, "Renamed model")  # while the edit's reads run (P7)
    qapp.processEvents()
    assert view.workspace_diagnostics_payload() is not None
    assert run_id in reads, "a model change reads the results again"


def test_asking_whether_a_fit_is_possible_logs_nothing(qapp, edited_window):
    """The Fit readiness is computed after every edit; it logged "ERROR No selected ROI
    has a value" and a warning naming every ROI without a value (plan network-speed, P6)."""
    from tests._scans import warnings_during

    window = edited_window(lambda project: project.add_target("Coating", unit="%"))
    state = window.project_state
    target_id = next(t.target_id for t in state.targets.values() if t.name == "Coating")
    view = window._modeling_view
    (text, ready), messages = warnings_during(lambda: view.fit_readiness(target_id))
    assert not ready and "Cannot fit: No selected ROI has a value for target 'Coating'" in text
    assert messages == []

    def edit():
        roi_id = next(r.roi_id for r in state.rois.values() if r.job == "calibration")
        state.set_roi_values([(roi_id, target_id, 2.5)])
        for _ in range(20):
            qapp.processEvents()
        return view.fit_readiness(target_id)

    (text, ready), messages = warnings_during(edit)
    assert "The model uses 1 ROIs" in text
    assert not [m for m in messages if "plan_sample_set" in m or "Skipping" in m], messages


def test_the_fit_follows_the_rule_of_project_fit_in_every_unit(qapp, tmp_path):
    """Review of 1.9.1: the viewer built the fit's signal domain from its first ROI with its
    own unit rule. ROIs of a reflectance and an absorbance reference correction: the viewer
    fitted them in the unit chosen, Project.fit (no unit then) refused them. One rule now,
    and Project.fit takes the unit too."""
    from enginir._workflow import recipe_id_for, resolve_sample_set
    from enginir._workflow import training_signal_domain_problem
    from enginir.preprocessing import PreprocessingRecipe
    from enginir.viewer._modeling import ModelingView
    from enginir.viewer._state import ProjectState, ViewerState
    from tests._scans import HEIGHT, N_BANDS, labelled_project, scan_file

    project, _absorbance = labelled_project(tmp_path)
    reflectance = project.add_dataset(scan_file(tmp_path / "other.h5", offset=5.0),
                                      unit="Reflectance")
    reflectance.add_roi("reflectance", frames=(3, 5), rows=(0, HEIGHT - 1),
                        values={"API": 2.0})
    with pytest.raises(ValueError, match="different signal"):
        project.fit("API", n_components=1)  # each ROI in its own unit
    assert project.fit("API", n_components=1, unit="Reflectance").record is not None
    state = ProjectState()
    state.open_project(str(project.path))
    cube = np.zeros((3, HEIGHT, N_BANDS), np.uint16)
    view = ModelingView(ViewerState(cube, np.linspace(1000, 1600, N_BANDS), {}), state)
    sample_set, _new = resolve_sample_set(
        rois=state.rois, target_assignments=state.target_assignments,
        target_id=next(iter(state.targets)), recipe_id=recipe_id_for(PreprocessingRecipe()),
        sample_sets=state.sample_sets)
    for unit in ("Absorbance", "Reflectance", "DN"):
        library = training_signal_domain_problem(sample_set, state.rois, state.datasets,
                                                 state.reference_corrections, unit)
        assert view._validate_signal_domain_preflight(
            sample_set=sample_set, required_signal_unit=unit) == library
        assert (library is None) == (unit != "DN")


def test_the_settings_of_a_scripted_model_are_shown_and_fitted_unchanged(tmp_path):
    """The form's own limits changed them without a word: level 0.8 to 0.9, a share of 70 %
    to 50 %, Detrend order 5 to 3; Fit Model then fitted another model."""
    from enginir import PreprocessingRecipe
    from enginir.viewer._modeling import FitModelRunDialog
    from tests._scans import project_with_an_odd_pixel

    ensure_app()
    project = project_with_an_odd_pixel(tmp_path)
    record = project.fit("API", n_components=2).record
    dialog = FitModelRunDialog([("t", "API")], default_target_id="t",
                               recipe=PreprocessingRecipe(),
                               default_signal_unit="Absorbance",
                               readiness=lambda _t: ("", True), smallest_roi=lambda _t: 50)
    specs = [FitSpec(exclusion="dmodx", exclusion_level=level, exclusion_max_fraction=share,
                     pixels_per_roi=pixels)
             for level, share, pixels in ((0.8, 0.7, None), (0.9999, 0.155, 80),
                                          (0.95, 0.07, 40), (0.501, 0.995, None))]
    for spec in specs:
        dialog.apply_model_run(replace(record, fit_spec=spec.to_dict(), hyperparameters={
            **record.hyperparameters, "n_components": 150}))
        assert dialog.fit_spec == spec
        assert dialog.n_components == 150
    for recipe in (PreprocessingRecipe(detrend=True, detrend_order=5),
                   PreprocessingRecipe(detrend=True, detrend_order=0),
                   PreprocessingRecipe(filter="sg_d1", sg_window=151, sg_polyorder=12)):
        dialog.apply_recipe(recipe)
        assert dialog.recipe == recipe

    # The wide ranges leave the fields as wide as their usual values need.
    for spin, low, high in ((dialog._share_spin, 1, 50), (dialog._window_spin, 3, 101),
                            (dialog._components_spin, 1, 128)):
        plain = QSpinBox()
        plain.setRange(low, high)
        plain.setSuffix(spin.suffix())
        assert abs(spin.sizeHint().width() - plain.sizeHint().width()) <= 8, (low, high)

    # The arrows stay inside the useful values; the text shows no needless zeros.
    level = dialog._level_spin
    level.setValue(0.995)
    level.stepBy(1)
    assert (level.value(), level.text()) == (0.999, level.locale().toString(0.999, "f", 3))
    level.setValue(0.905)
    level.stepBy(-3)
    assert level.value() == 0.9


def test_auto_says_which_folds_it_makes_for_the_calibration_set(qapp):
    from enginir import PreprocessingRecipe
    from enginir.viewer._modeling import FitModelRunDialog

    groups = {"roi": 12, "sample": 7, "target": 4}
    dlg = FitModelRunDialog([("t1", "Layer")], default_target_id="t1",
                            recipe=PreprocessingRecipe(), default_signal_unit="Absorbance",
                            readiness=lambda _t: ("Ready.", True),
                            fold_counter=lambda _t, group_by: groups[group_by])
    try:
        shown = {}
        for group_by in groups:
            dlg._group_by_combo.setCurrentIndex(dlg._group_by_combo.findData(group_by))
            shown[group_by] = dlg._cv_combo.currentText()
        assert shown == {"roi": "Auto (7 folds)", "sample": "Auto (7 folds)",
                         "target": "Auto (leave one out, 4 folds)"}
        assert dlg.cv == "auto"
    finally:
        dlg.close()


def test_explore_and_fit_name_the_preprocessing_alike(qapp, window):
    from PyQt6.QtWidgets import QCheckBox, QRadioButton

    window.show_step("model")
    form = window._modeling_view.fit_form
    explore = window._eda_view
    combo = form._filter_combo
    radio = [button.text() for button in explore._filt_bg.buttons()]
    assert all(isinstance(button, QRadioButton) for button in explore._filt_bg.buttons())
    assert radio == [combo.itemText(i) for i in range(combo.count())]
    assert explore._cb_det.parentWidget().title() == "Baseline"
    assert {box.text() for box in explore._cb_snv.parentWidget().findChildren(QCheckBox)} == {
        "SNV", "MSC", "EMSC"}

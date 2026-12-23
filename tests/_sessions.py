"""A Qt-free session for tests of the fit and prediction services on a stored project.

It opens a project with :class:`enginir.Project`, fits models and predicts files
through the library's services (``enginir.modeling``, ``enginir.prediction``),
with explicit ids, like the viewer's jobs do; it needs no ``QApplication``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from enginir import PreprocessingRecipe, Project
from enginir._checks import log_and_raise
from enginir._workflow import resolve_dataset, resolve_prediction_reference_correction
from enginir.io import file_format, load_spectra
from enginir.io.project_store import load_model_artifact_refs
from enginir.modeling import build_calibration_set
from enginir.modeling import fit_model
from enginir.prediction import PredictionResult, predict_with_model
from enginir.project import (
    DatasetRecord,
    ModelRecord,
    ReferenceCorrection,
    InputContract,
)



@dataclass(slots=True)
class PredictionContext:
    """What a prediction of one stored model needs."""

    project_path: str
    model_record: ModelRecord
    input_contract: InputContract
    preprocessing_recipe_id: str
    recipe: PreprocessingRecipe
    datasets: dict[str, DatasetRecord]
    reference_corrections: dict[str, ReferenceCorrection]
    active_reference_correction_ids: dict[str, str]
    model_registry: dict[str, Any]


class CoreSession:
    """An open project, its fitted predictors and the predictions of this session."""

    def __init__(self) -> None:
        self.project: Project | None = None
        self.model_registry: dict[str, Any] = {}
        self.predictions: dict[str, PredictionResult] = {}
        self.active_model_name: str | None = None

    # -- the stored objects, read live from the project -----------------------------

    def open_project(self, path: str) -> None:
        self.project = Project(path)
        self.model_registry.clear()
        self.predictions.clear()
        self.active_model_name = None

    @property
    def workspace(self):
        return self._project().workspace

    def _project(self) -> Project:
        if self.project is None:
            log_and_raise("No project is open", error=RuntimeError)
        return self.project

    datasets = property(lambda self: self.workspace.datasets)
    reference_corrections = property(lambda self: self.workspace.reference_corrections)
    active_reference_correction_ids = property(
        lambda self: self.workspace.active_reference_correction_ids)
    rois = property(lambda self: self.workspace.rois)
    targets = property(lambda self: self.workspace.targets)
    target_assignments = property(lambda self: self.workspace.target_assignments)
    recipes = property(lambda self: self.workspace.recipes)
    input_contracts = property(lambda self: self.workspace.input_contracts)
    calibration_sets = property(lambda self: self.workspace.calibration_sets)
    models = property(lambda self: self.workspace.models)

    def register_dataset(self, dataset: DatasetRecord) -> None:
        self._project().save_dataset(dataset)

    def set_active_reference_correction(self, reference_correction: ReferenceCorrection) -> None:
        self._project().save_reference_correction(reference_correction)

    def ensure_model_artifact_refs(self, model_id: str) -> dict[str, Any]:
        """The model's artifact references, read from the project file."""
        return load_model_artifact_refs(self._project().path, model_id)

    # -- fitting ------------------------------------------------------------------------

    def build_calibration_set(self, *, target_id: str, preprocessing_recipe_id: str,
                         roi_ids: list[str] | None = None, calibration_set_id: str | None = None,
                         created_at: str | None = None) -> Any:
        """Build one calibration set from the stored ROIs and store it."""
        project = self._project()
        data = build_calibration_set(
            project_path=project.path, rois=self.rois, target_assignments=self.target_assignments,
            target_id=target_id, preprocessing_recipe_id=preprocessing_recipe_id, roi_ids=roi_ids,
            calibration_set_id=calibration_set_id, created_at=created_at)
        project.save_calibration_set(data.calibration_set)
        return data

    def fit_model(self, *, calibration_set_id: str, input_contract_id: str,
                      input_contract: InputContract | None = None, model_type: str,
                      hyperparameters: dict[str, Any] | None = None, cv: int | str = "auto",
                      model_id: str | None = None, created_at: str | None = None) -> Any:
        """Fit a model on a stored calibration set, store it and keep its predictor."""
        project = self._project()
        if calibration_set_id not in self.calibration_sets:
            log_and_raise("Unknown calibration_set_id '{}'", calibration_set_id)
        project.require_current_calibration_set(calibration_set_id, action="fit model")
        calibration_set = self.calibration_sets[calibration_set_id]
        target = self.targets.get(calibration_set.target_id)
        input_contracts = dict(self.input_contracts)
        if input_contract is not None:
            input_contracts[input_contract.input_contract_id] = input_contract
        if input_contract_id not in input_contracts:
            log_and_raise("Unknown input_contract_id '{}'", input_contract_id)
        result = fit_model(
            project_path=project.path, calibration_set=calibration_set, datasets=self.datasets,
            reference_corrections=self.reference_corrections, rois=self.rois,
            target_assignments=self.target_assignments, recipes=self.recipes,
            input_contracts=input_contracts, input_contract_id=input_contract_id,
            model_type=model_type, hyperparameters=hyperparameters, cv=cv,
            model_id=model_id, created_at=created_at,
            target_name=None if target is None else target.name)
        if input_contract is not None and input_contract.input_contract_id not in self.input_contracts:
            project.save_input_contract(input_contract)
        run = result.model_record
        if run.name is None:
            run = replace(run, name=project.default_model_name(run))
        project.save_model(run)
        self.model_registry[run.model_id] = result.predictor
        self.active_model_name = run.model_id
        return result

    # -- predicting ---------------------------------------------------------------------

    def build_prediction_job_context(self, *, model_id: str) -> PredictionContext:
        project = self._project()
        if model_id not in self.models:
            log_and_raise("Unknown model_id '{}'", model_id)
        model_record = self.models[model_id]
        calibration_set = self.calibration_sets[model_record.calibration_set_id]
        recipe_id = calibration_set.preprocessing_recipe_id
        return PredictionContext(
            project_path=project.path, model_record=model_record,
            input_contract=self.input_contracts[model_record.input_contract_id],
            preprocessing_recipe_id=recipe_id,
            recipe=PreprocessingRecipe.from_dict(self.recipes[recipe_id]),
            datasets=dict(self.datasets), reference_corrections=dict(self.reference_corrections),
            active_reference_correction_ids=dict(self.active_reference_correction_ids),
            model_registry=dict(self.model_registry))

    def predict_dataset(self, *, model_id: str, data_path: str,
                        reference_correction: ReferenceCorrection | None = None,
                        dataset_id: str | None = None, prediction_run_id: str | None = None,
                        created_at: str | None = None,
                        loader_kwargs: dict[str, Any] | None = None) -> PredictionResult:
        """Predict a file in memory (nothing is written) and keep the result."""
        context = self.build_prediction_job_context(model_id=model_id)
        kwargs = dict(loader_kwargs or {})
        if file_format(data_path) in ("eiff", "hdf5"):
            kwargs["header_only"] = True
        spectral_data = load_spectra(data_path, **kwargs)
        dataset, _ = resolve_dataset(context.datasets, data_path, spectral_data,
                                     dataset_id=dataset_id, created_at=created_at,
                                     project_path=context.project_path)
        resolved, _ = resolve_prediction_reference_correction(
            dataset, context.reference_corrections, context.active_reference_correction_ids,
            reference_correction)
        result = predict_with_model(
            project_path=context.project_path, model_record=context.model_record,
            input_contract=context.input_contract, recipe=context.recipe, dataset=dataset,
            reference_correction=resolved, model_registry=context.model_registry,
            data_path=data_path, spectral_data=spectral_data,
            preprocessing_recipe_id=context.preprocessing_recipe_id,
            prediction_run_id=prediction_run_id, created_at=created_at,
            loader_kwargs=loader_kwargs, prefer_saved_model=True)
        self.predictions[result.prediction_run.prediction_run_id] = result
        return result


def fit_stored_model(path: str, *, model_type: str = "PLS", n_components: int = 1,
                     model_id: str = "model_1") -> CoreSession:
    """Fit and store one model on the ROIs of ``write_model_project`` (``"logo"`` folds)."""
    session = CoreSession()
    session.open_project(path)
    session.build_calibration_set(target_id="target_moisture", preprocessing_recipe_id="recipe_none",
                             calibration_set_id="calibration_set_1")
    session.fit_model(calibration_set_id="calibration_set_1", input_contract_id="input_contract_1",
                          model_type=model_type, hyperparameters={"n_components": n_components},
                          cv="logo", model_id=model_id)
    return session

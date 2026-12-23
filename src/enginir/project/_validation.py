"""Checks of the id references between project objects."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from typing import Any, NoReturn

from enginir._checks import log_and_raise
from enginir._logging import get_logger

from ._fit_spec import FitSpec, fold_groups_problem
from ._models import (
    ReferenceCorrection,
    DatasetRecord,
    ModelRun,
    PredictionRun,
    SampleSet,
    SignalDomainContract,
    TargetAssignment,
    TargetDefinition,
    TrainingROI,
)

logger = get_logger(__name__)


class ProjectRelationshipError(ValueError):
    """An object references a missing object, or one belonging to another dataset."""


def validate_project_relationships(
    *,
    datasets: Mapping[str, DatasetRecord],
    reference_corrections: Mapping[str, ReferenceCorrection],
    rois: Mapping[str, TrainingROI],
    targets: Mapping[str, TargetDefinition],
    target_assignments: Iterable[TargetAssignment],
    active_reference_correction_ids: Mapping[str, str] | None = None,
    recipes: Collection[str],
    signal_domains: Mapping[str, SignalDomainContract],
    sample_sets: Mapping[str, SampleSet],
    model_runs: Mapping[str, ModelRun],
    predictions: Mapping[str, PredictionRun],
    allow_stale_sample_set_rois: bool = False,
) -> None:
    """Check that every id referenced by an object exists and fits together.

    Parameters
    ----------
    datasets, reference_corrections, rois, targets, signal_domains, sample_sets, model_runs, predictions:
        Objects keyed by their id. Pass only the objects to check together
        with everything they reference (e.g. one new sample set and empty
        ``model_runs``).
    target_assignments:
        Target assignments.
    active_reference_correction_ids:
        Optional ``{dataset_id: reference_correction_id}``.
    recipes:
        Ids of the stored preprocessing recipes (a mapping keyed by id works).
    allow_stale_sample_set_rois:
        If ``True``, sample sets may reference deleted ROIs (logged as a
        warning); their model runs remain usable for prediction. Default
        ``False`` (strict, for new or changed objects);
        :func:`hydrate_project_store` uses ``True`` so that projects with
        deleted ROIs still open.

    Raises
    ------
    ProjectRelationshipError
        On the first broken reference: a missing object, a reference correction of
        another dataset, a dictionary key differing from the object's id, two
        assignments of one target to one ROI, or a sample set whose ROIs come
        from datasets it does not list.
    """
    for label, objects, id_field in (
        ("dataset", datasets, "dataset_id"),
        ("reference correction", reference_corrections, "reference_correction_id"),
        ("roi", rois, "roi_id"),
        ("target", targets, "target_id"),
        ("signal domain", signal_domains, "signal_domain_id"),
        ("calibration set", sample_sets, "sample_set_id"),
        ("model", model_runs, "model_run_id"),
        ("prediction", predictions, "prediction_run_id"),
    ):
        for key, item in objects.items():
            if getattr(item, id_field) != key:
                _fail("{} key '{}' differs from its {} '{}'", label, key, id_field,
                      getattr(item, id_field))

    for reference_correction in reference_corrections.values():
        _require(reference_correction.dataset_id, datasets, "Reference correction", reference_correction.reference_correction_id,
                 "dataset_id")
    for dataset_id, reference_correction_id in (active_reference_correction_ids or {}).items():
        _require(dataset_id, datasets, "Active reference correction entry", dataset_id, "dataset_id")
        _require_owned_reference_correction("Dataset", dataset_id, dataset_id, reference_correction_id,
                                   reference_corrections)
    for roi in rois.values():
        _require(roi.dataset_id, datasets, "ROI", roi.roi_id, "dataset_id")
        _require_owned_reference_correction("ROI", roi.roi_id, roi.dataset_id, roi.reference_correction_id,
                                   reference_corrections)
    assigned: set[tuple[str, str]] = set()
    for assignment in target_assignments:
        _require(assignment.roi_id, rois, "Target assignment", assignment.target_id, "roi_id")
        _require(assignment.target_id, targets, "Target assignment", assignment.roi_id,
                 "target_id")
        target = targets[assignment.target_id]
        if target.is_class and not (float(assignment.value).is_integer()
                                    and 0 <= assignment.value < len(target.classes or ())):
            _fail("The value {} of ROI '{}' is no class of target '{}'", assignment.value,
                  assignment.roi_id, target.name)
        key = (assignment.roi_id, assignment.target_id)
        if key in assigned:
            _fail("Duplicate target assignment for roi_id '{}' and target_id '{}'", *key)
        assigned.add(key)
    for sample_set in sample_sets.values():
        _check_sample_set(sample_set, datasets=datasets, rois=rois, targets=targets,
                          recipes=recipes, allow_stale_rois=allow_stale_sample_set_rois)
    for model_run in model_runs.values():
        _require(model_run.sample_set_id, sample_sets, "Model", model_run.model_run_id,
                 "sample_set_id")
        _require(model_run.signal_domain_id, signal_domains, "Model", model_run.model_run_id,
                 "signal_domain_id")
        if model_run.fit_spec is not None:
            spec = FitSpec.from_dict(model_run.fit_spec)
            sample_set = sample_sets[model_run.sample_set_id]
            problem = fold_groups_problem(spec.groups, spec.group_by, len(sample_set.roi_ids))
            if problem is not None:
                _fail("Model '{}': fit_spec/folds/groups is not well-formed: {}",
                      model_run.model_run_id, problem)
            stored_n = model_run.hyperparameters.get("n_components")
            if spec.components_selected and spec.components_selected != stored_n:
                _fail("Model '{}': fit_spec/components/selected {} differs from "
                      "hyperparameters/n_components {}", model_run.model_run_id,
                      spec.components_selected, stored_n)
    for prediction in predictions.values():
        owner = prediction.prediction_run_id
        _require(prediction.dataset_id, datasets, "Prediction", owner, "dataset_id")
        _require_owned_reference_correction("Prediction", owner, prediction.dataset_id,
                                   prediction.reference_correction_id, reference_corrections)
        _require(prediction.model_run_id, model_runs, "Prediction", owner, "model_run_id")
        _require(prediction.signal_domain_id, signal_domains, "Prediction", owner,
                 "signal_domain_id")
        _require(prediction.preprocessing_recipe_id, recipes, "Prediction", owner,
                 "preprocessing_recipe_id")
        # a prediction records the chain its model ran with, never another one
        model_run = model_runs[prediction.model_run_id]
        if prediction.signal_domain_id != model_run.signal_domain_id:
            _fail("Prediction '{}': signal_domain_id '{}' differs from '{}' of its "
                  "model '{}'", owner, prediction.signal_domain_id, model_run.signal_domain_id,
                  model_run.model_run_id)
        recipe_id = sample_sets[model_run.sample_set_id].preprocessing_recipe_id
        if prediction.preprocessing_recipe_id != recipe_id:
            _fail("Prediction '{}': preprocessing_recipe_id '{}' differs from '{}' of its "
                  "model '{}'", owner, prediction.preprocessing_recipe_id, recipe_id,
                  model_run.model_run_id)


def _check_sample_set(
    sample_set: SampleSet,
    *,
    datasets: Mapping[str, DatasetRecord],
    rois: Mapping[str, TrainingROI],
    targets: Mapping[str, TargetDefinition],
    recipes: Collection[str],
    allow_stale_rois: bool,
) -> None:
    owner = sample_set.sample_set_id
    if sample_set.target_id:  # a PCA has no target
        _require(sample_set.target_id, targets, "Calibration set", owner, "target_id")
    _require(sample_set.preprocessing_recipe_id, recipes, "Calibration set", owner,
             "preprocessing_recipe_id")
    for dataset_id in sample_set.dataset_ids:
        _require(dataset_id, datasets, "Calibration set", owner, "dataset_id")
    deleted = [roi_id for roi_id in sample_set.roi_ids if roi_id not in rois]
    if deleted:
        if not allow_stale_rois:
            _fail("Calibration set '{}' references missing roi_id(s) {}", owner, deleted)
        logger.warning(
            "Calibration set '{}' references {} deleted ROI(s) {}; its models remain usable for "
            "prediction, but it cannot be changed or refitted until it is recreated",
            owner, len(deleted), deleted,
        )
    for roi_id in sample_set.roi_ids:
        if roi_id not in rois:
            continue
        if rois[roi_id].dataset_id not in sample_set.dataset_ids:
            _fail("Calibration set '{}' does not list dataset_id '{}' of ROI '{}'", owner,
                  rois[roi_id].dataset_id, roi_id)


def _require(value: str, existing: Collection[str], owner_kind: str, owner_id: str,
             field: str) -> None:
    if value not in existing:
        _fail("{} '{}' references missing {} '{}'", owner_kind, owner_id, field, value)


def _require_owned_reference_correction(owner_kind: str, owner_id: str, dataset_id: str,
                               reference_correction_id: str,
                               reference_corrections: Mapping[str, ReferenceCorrection]) -> None:
    _require(reference_correction_id, reference_corrections, owner_kind, owner_id, "reference_correction_id")
    owner_dataset = reference_corrections[reference_correction_id].dataset_id
    if owner_dataset != dataset_id:
        _fail("{} '{}' uses reference correction '{}' of dataset '{}' instead of dataset '{}'",
              owner_kind, owner_id, reference_correction_id, owner_dataset, dataset_id)


def _fail(message: str, *args: Any) -> NoReturn:
    log_and_raise(message, *args, error=ProjectRelationshipError, depth=3)


__all__ = ["ProjectRelationshipError", "validate_project_relationships"]

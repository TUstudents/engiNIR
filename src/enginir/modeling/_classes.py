"""PLS-DA: which class an ROI or a pixel belongs to (calibration-set-model contract §9).

One 0/1 column per class, scaled to unit variance, in one PLS model, as SIMCA. The class with the
largest prediction wins. Cross-validated and reported per ROI, like every model.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .._checks import check_integer, log_and_raise
from .._logging import get_logger
from ..models import PLSRegression
from ..preprocessing import PreprocessingRecipe
from ..preprocessing._pipeline import make_model_pipeline
from ..project import ModelRecord, CalibrationSet, TrainingROI
from ..project._fit_spec import FitSpec
from ..project._ids import new_id, now_iso
from ..project._models import CALIBRATION_SET_SEMANTICS, software_versions
from . import _gram_fit, _service
from ..errors import CancelledError
from ._cancel import cancellable
from ._components import default_max, rank_limit, training_diagnostics
from ._folds import fold_sums, held_out

logger = get_logger(__name__)


@dataclass(frozen=True)
class ClassReport:
    """How well a model tells the classes apart, per ROI.

    Attributes
    ----------
    names:
        The classes, in the order of the rows and columns of ``table``.
    table:
        ``table[i, j]``: how many ROIs of class ``i`` were given class ``j``.
    """

    names: tuple[str, ...]
    table: np.ndarray

    @property
    def accuracy(self) -> float:
        """The share of the ROIs with the right class."""
        return float(np.trace(self.table) / max(self.table.sum(), 1))

    @property
    def sensitivity(self) -> np.ndarray:
        """Per class, the share of its ROIs that were given it (NaN without ROIs)."""
        return _share(np.diag(self.table), self.table.sum(axis=1))

    @property
    def specificity(self) -> np.ndarray:
        """Per class, the share of the other classes' ROIs that were not given it."""
        others = self.table.sum() - self.table.sum(axis=1)
        wrong = self.table.sum(axis=0) - np.diag(self.table)
        return _share(others - wrong, others)

    @property
    def balanced_accuracy(self) -> float:
        """The mean sensitivity, in which every class counts the same, however many ROIs it has."""
        return float(np.nanmean(self.sensitivity))


def _share(part: np.ndarray, whole: np.ndarray) -> np.ndarray:
    return np.divide(part, whole, out=np.full(len(whole), np.nan), where=whole > 0)


def class_report(names: Sequence[str], true: np.ndarray, given: np.ndarray) -> ClassReport:
    """The confusion table of class positions ``true`` and ``given``."""
    table = np.zeros((len(names), len(names)), dtype=np.int64)
    np.add.at(table, (np.asarray(true, dtype=np.int64), np.asarray(given, dtype=np.int64)), 1)
    return ClassReport(tuple(names), table)


def fit_class_run(
    *,
    project_path: str,
    calibration_set: CalibrationSet,
    classes: Sequence[str],
    datasets: dict[str, Any],
    reference_corrections: dict[str, Any],
    rois: dict[str, TrainingROI],
    target_assignments: dict[tuple[str, str], Any],
    recipes: dict[str, dict[str, Any]],
    input_contracts: dict[str, Any],
    input_contract_id: str,
    hyperparameters: Mapping[str, Any] | None = None,
    cv: int | str | None = None,
    fit_spec: FitSpec | Mapping[str, Any] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> ModelRecord:
    """Cross-validate and fit a PLS-DA model.

    ``classes`` are the class names of the target; its values are positions in them. The
    settings are those of :func:`~enginir.modeling.fit_model`, without the DModX pixel
    exclusion. ``n_components="auto"`` takes the smallest number with the fewest ROIs
    given a wrong class in cross-validation.
    """
    plan = _service._plan_training(
        calibration_set=calibration_set, datasets=datasets, reference_corrections=reference_corrections,
        rois=rois, target_assignments=target_assignments, recipes=recipes,
        input_contracts=input_contracts, input_contract_id=input_contract_id, cv=cv,
        fit_spec=fit_spec)
    spec, recipe, input_contract = plan.spec, plan.recipe, plan.input_contract
    if spec.exclusion != "none":
        log_and_raise("PLS-DA is fitted without the DModX pixel exclusion")
    if spec.group_by == "target":
        log_and_raise("Holding out a whole class cannot test a class model; hold out ROIs or "
                      "samples")
    params = {"x_scaling": "center", "y_scaling": "uv", "algorithm": "kernel",
              "n_components": "auto", **(hyperparameters or {})}
    signal_unit = input_contract.required_signal_unit
    axis = recipe.output_wavelengths(plan.wavelengths)
    value_of = np.array([int(target_assignments[(roi_id, calibration_set.target_id)].value)
                         for roi_id in plan.calibration_set.roi_ids])
    present = np.unique(value_of)
    names = [str(classes[index]) for index in present]
    y_roi = np.searchsorted(present, value_of)
    groups = np.asarray(spec.groups)
    for index, name in enumerate(names):
        if np.unique(groups[y_roi == index]).size < 2:
            log_and_raise("Class '{}' has one sample (fold group); cross-validation needs at "
                          "least 2 of every class", name)
    folds_of = _gram_fit.folds(plan.splitter, plan.cv_groups,
                               lay := _gram_fit.layout(plan.roi_index, plan.cv_groups))[0]
    counts = np.asarray(plan.sizes)
    smallest = [int(counts.sum() - counts[fold.test_rois].sum()) for fold in folds_of]
    limit = rank_limit(smallest, axis.size)
    requested = params["n_components"]
    given = 0 if requested == "auto" else check_integer(requested, "n_components", minimum=1)
    a_max = max(spec.components_max or default_max(given, plan.n_fold_groups, limit), given)
    if a_max > limit:
        log_and_raise("Cannot fit {} components: the calibration parts allow at most {}", a_max,
                      limit)

    with cancellable(cancel):
        data, X, checksum = _service._input_contract_matrix(
            project_path, plan, target_assignments, datasets, reference_corrections,
            retain_raw=recipe.requires_fitting)
        if cancel is not None and cancel():
            raise CancelledError("The fit was canceled after reading the spectra")
        Y_roi = np.eye(len(names))[y_roi]
        Y = Y_roi[plan.roi_index]

        def make(n: int = a_max) -> PLSRegression:
            return PLSRegression(n_components=n, x_scaling=str(params["x_scaling"]),
                                 y_scaling=str(params["y_scaling"]))

        folds, scheme = fold_sums(X, Y, recipe=recipe, wavelengths=data.wavelengths,
                                  signal_unit=signal_unit, splitter=plan.splitter,
                                  cv_groups=plan.cv_groups, lay=lay)
        predicted, _models = held_out(folds, make, len(value_of))
        reports = [class_report(names, y_roi, predicted[:, :, a].argmax(axis=1))
                   for a in range(a_max)]
        wrong = np.array([int(report.table.sum() - np.trace(report.table)) for report in reports])
        suggested = int(np.argmin(wrong)) + 1
        n_components = given or spec.components_selected or suggested
        spread = ((Y_roi - Y_roi.mean(axis=0)) ** 2).sum()
        q2 = 1 - ((predicted - Y_roi[:, :, None]) ** 2).sum(axis=(0, 1)) / spread

        if recipe.requires_fitting:
            predictor = make_model_pipeline(recipe=recipe, wavelengths=data.wavelengths,
                                            estimator=make(n_components),
                                            signal_unit=signal_unit).fit(X, Y)
            estimator: Any = predictor[-1]
        else:
            stats = folds[0].stats
            predictor = estimator = make(n_components).fit_stats(stats, single_target=False)
        kept = np.ones(X.shape[0], dtype=bool)
        _none, training, projection, scores = training_diagnostics(
            predictor, X, data.y, kept, plan.roi_index, y_divisor=1.0, with_scores=True,
            regression=False)
    warnings = _service.fold_warnings(
        roi_ids=plan.calibration_set.roi_ids, roi_index=np.arange(len(value_of)),
        splitter=plan.splitter, X=np.zeros((len(value_of), 1)), cv_groups=groups,
        dataset_of={r: rois[r].dataset_id for r in plan.calibration_set.roi_ids},
        value_of={r: float(v) for r, v in zip(plan.calibration_set.roi_ids, value_of, strict=True)},
        sample_of={r: rois[r].sample for r in plan.calibration_set.roi_ids},
        n_groups=plan.n_fold_groups)
    if warnings:
        logger.warning("Cross-validation of calibration set '{}' is likely optimistic: {}",
                       calibration_set.calibration_set_id, "; ".join(_service.fold_warning_text(warnings)))
    report = reports[n_components - 1]
    space_ss = np.asarray(estimator.x_score_ss_) * np.sum(estimator.x_loadings_ ** 2, axis=0)
    r2x = np.cumsum(space_ss) / _total_ss(projection, X, predictor, recipe)
    spec = replace(spec.with_checksum(checksum), components_max=a_max,
                   components_rule="fixed", components_selected=n_components,
                   components_rule_choice=n_components, components_noise_guard="off")
    coef = np.asarray(estimator.coef_, dtype=np.float64)
    wavelengths = axis.astype(np.float32)
    run = ModelRecord(
        model_id=new_id(), calibration_set_id=calibration_set.calibration_set_id,
        input_contract_id=input_contract_id, model_type="PLS-DA",
        hyperparameters={**params, "n_components": n_components},
        cv_spec={**scheme, "requested": plan.requested, "n_groups": plan.n_fold_groups,
                 "warnings": ",".join(warnings),
                 **{key: CALIBRATION_SET_SEMANTICS[key] for key in
                    ("grouping_unit", "validation_unit", "reporting_level", "roi_aggregation")}},
        metrics={"accuracy": report.accuracy, "balanced_accuracy": report.balanced_accuracy,
                 "n_wrong_rois": int(wrong[n_components - 1]), "n_classes": len(names),
                 "q2": float(q2[n_components - 1]), "r2x": float(r2x[-1]),
                 "n_rois": len(value_of), "n_pixels": int(X.shape[0]), "n_excluded_pixels": 0},
        artifact_refs={
            "prediction_model": {
                "model_type": "PLS-DA", "wavelengths": wavelengths,
                "wavelength_unit": input_contract.wavelength_unit, "target_names": names,
                "coef_": coef.astype(np.float32),
                "intercept_": np.asarray(estimator.intercept_, dtype=np.float32),
                "class_positions": present.astype(np.int64),
                **_service._preprocessing_state_entry(predictor, recipe), **projection},
            "diagnostics": {
                **_service._diagnostics_artifact(
                    _with_scores(estimator, scores), axis, input_contract.wavelength_unit),
                "coef_cs": (coef * np.asarray(estimator.x_std_)[:, None]
                            / np.asarray(estimator.y_std_)).astype(np.float32),
                "vip": np.asarray(estimator.vip_scores(), dtype=np.float32), **training},
            "component_curve": {
                "n_components": np.arange(1, a_max + 1, dtype=np.int64),
                "n_wrong_rois": wrong.astype(np.int64),
                "balanced_accuracy": np.array([r.balanced_accuracy for r in reports]),
                "q2_cum": q2, "suggested_fewest_wrong": suggested},
            "cv_outputs": {"roi_ids": np.asarray(plan.calibration_set.roi_ids, dtype=object),
                           "y_true_roi": value_of.astype(np.int64),
                           "y_pred_roi": present[
                               predicted[:, :, n_components - 1].argmax(axis=1)],
                           "class_values": predicted[:, :, n_components - 1].astype(np.float32)},
            "exclusion": _service._NO_EXCLUSION,
        },
        created_at=now_iso(), fit_spec=spec.to_dict(), software=software_versions())
    logger.info("Fitted PLS-DA '{}' on calibration set '{}': {} classes, {} ROIs, {} wrong in "
                "cross-validation", run.model_id, calibration_set.calibration_set_id, len(names),
                len(value_of), run.metrics["n_wrong_rois"])
    return run


def _with_scores(estimator: Any, scores: np.ndarray) -> Any:
    estimator.x_scores_ = scores
    return estimator


def _total_ss(projection: Mapping[str, Any], X: np.ndarray, predictor: Any,
              recipe: PreprocessingRecipe) -> float:
    """The sum of squares of the scaled, centered spectra."""
    rows = X if not recipe.requires_fitting else predictor[:-1].transform(X)
    total = 0.0
    for start in range(0, len(rows), 4096):
        z = np.subtract(rows[start:start + 4096], projection["x_mean"], dtype=np.float64)
        z /= projection["x_std"]
        total += float(np.einsum("ij,ij->", z, z))
    return max(total, 1e-300)


__all__ = ["ClassReport", "class_report", "fit_class_run"]

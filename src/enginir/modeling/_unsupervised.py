"""PCA models of calibration ROIs: no target, no cross-validation (calibration-set-model contract §8)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np

from .._checks import check_integer, log_and_raise
from .._logging import get_logger
from ..models import PCR
from ..models._gram import GramStats, supported_components
from ..preprocessing import PreprocessingRecipe
from ..preprocessing._pipeline import apply_preprocessing_recipe, make_model_pipeline
from ..project import (
    DatasetRecord,
    ModelRecord,
    ReferenceCorrection,
    CalibrationSet,
    InputContract,
    TrainingROI,
    check_input_contract_compatibility,
)
from ..project._fit_spec import FitSpec
from ..project._ids import new_id, now_iso
from ..project._models import CALIBRATION_SET_SEMANTICS, software_versions
from ..validation.components import NOISE_R2X
from . import _service
from ..errors import CancelledError
from ._cancel import cancellable
from ._components import CURVE_COMPONENTS, projection_data, training_diagnostics

logger = get_logger(__name__)


def plan_pca_set(*, rois: Mapping[str, TrainingROI], preprocessing_recipe_id: str,
                 roi_ids: list[str] | None = None) -> CalibrationSet:
    """The calibration set of a PCA: every calibration ROI (or ``roi_ids``), no target."""
    selected = ([roi for roi in rois.values() if roi.role == "calibration"] if roi_ids is None
                else [rois[roi_id] for roi_id in roi_ids])
    if not selected:
        log_and_raise("A PCA needs calibration ROIs")
    for roi in selected[1:]:
        if not roi.axis.same_as(selected[0].axis):
            log_and_raise("ROI '{}' has a different wavelength axis than ROI '{}'", roi.name,
                          selected[0].name)
    return CalibrationSet(
        calibration_set_id=new_id(), roi_ids=[roi.roi_id for roi in selected], target_id="",
        preprocessing_recipe_id=preprocessing_recipe_id,
        dataset_ids=list(dict.fromkeys(roi.dataset_id for roi in selected)),
        created_at=now_iso(), **CALIBRATION_SET_SEMANTICS)


def fit_pca_run(
    *,
    project_path: str,
    calibration_set: CalibrationSet,
    datasets: Mapping[str, DatasetRecord],
    reference_corrections: Mapping[str, ReferenceCorrection],
    rois: Mapping[str, TrainingROI],
    recipes: Mapping[str, Mapping[str, Any]],
    input_contracts: Mapping[str, InputContract],
    input_contract_id: str,
    hyperparameters: Mapping[str, Any] | None = None,
    fit_spec: FitSpec | Mapping[str, Any] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> ModelRecord:
    """Principal components of the calibration spectra, stored like every model.

    ``hyperparameters``: ``n_components``, a number or ``"auto"`` (the leading components that
    each explain at least 1 % of the spectra), and ``x_scaling``. Of a ``fit_spec`` only the
    pixel subsample counts. The model "predicts" the scores: ``coef_`` has a column per
    component.
    """
    if input_contract_id not in input_contracts:
        log_and_raise("Unknown input contract '{}'", input_contract_id)
    domain = input_contracts[input_contract_id]
    recipe = PreprocessingRecipe.from_dict(dict(recipes[calibration_set.preprocessing_recipe_id]))
    selected = [rois[roi_id] for roi_id in calibration_set.roi_ids]
    for roi in selected:
        check_input_contract_compatibility(
            dataset=datasets[roi.dataset_id],
            reference_correction=reference_corrections[roi.reference_correction_id],
            input_contract=domain)
    spec = FitSpec.coerce(fit_spec) if fit_spec is not None else FitSpec.from_cv(None)
    if spec.exclusion != "none":
        log_and_raise("A PCA is fitted without the DModX pixel exclusion")
    spec = spec.with_groups(np.arange(len(selected)))
    sizes = [spec.pixels_per_roi or roi.n_pixels for roi in selected]
    roi_index = np.repeat(np.arange(len(selected)), sizes)
    params = {"n_components": "auto", "x_scaling": "center", **(hyperparameters or {})}
    unknown = set(params) - {"n_components", "x_scaling", "algorithm"}
    if unknown:
        log_and_raise("A PCA has no setting {}", sorted(unknown))
    requested = params["n_components"]
    limit = min(int(roi_index.size) - 1, recipe.output_wavelengths(domain.wavelengths).size)
    given = None if requested == "auto" else check_integer(requested, "n_components", minimum=1)
    if given is not None and given > limit:
        log_and_raise("The calibration spectra allow at most {} components, not {}", limit, given)
    a_max = max(min(CURVE_COMPONENTS, limit), given or 1)

    plan: Any = SimpleNamespace(spec=spec, selected=selected, sizes=sizes, recipe=recipe,
                                wavelengths=domain.wavelengths, input_contract=domain,
                                calibration_set=calibration_set)
    zero: Any = SimpleNamespace(value=0.0)
    with cancellable(cancel):
        data, X, checksum = _service._input_contract_matrix(
            project_path, plan, {(roi.roi_id, ""): zero for roi in selected},
            dict(datasets), dict(reference_corrections), retain_raw=recipe.requires_fitting)
        if cancel is not None and cancel():
            raise CancelledError("The fit was canceled after reading the spectra")
        whole = X if not recipe.requires_fitting else apply_preprocessing_recipe(
            X, recipe=recipe, wavelengths=data.wavelengths,
            signal_unit=domain.required_signal_unit)
        stats = GramStats.from_rows(whole, data.y)
        a_max = max(1, supported_components(stats.moments(), a_max, str(params["x_scaling"])))
        if given is not None and given > a_max:
            log_and_raise("The spectra support {} principal component(s), not {}", a_max, given)
        full = PCR(n_components=a_max, x_scaling=str(params["x_scaling"])).fit_stats(stats)
        del whole
    r2x = np.asarray(full.explained_variance_ratio_, dtype=np.float64)
    leading = np.concatenate([r2x >= NOISE_R2X, [False]])
    suggested = max(1, int(np.argmin(leading)))
    n_components = given or suggested
    estimator: Any = PCR(n_components=n_components, x_scaling=str(params["x_scaling"]))
    if recipe.requires_fitting:
        predictor = make_model_pipeline(recipe=recipe, wavelengths=data.wavelengths,
                                        estimator=estimator,
                                        signal_unit=domain.required_signal_unit).fit(X, data.y)
        estimator = predictor[-1]
    else:
        predictor = estimator.fit_stats(stats)
    kept = np.ones(X.shape[0], dtype=bool)
    _metrics, training, projection, scores = training_diagnostics(
        predictor, X, data.y, kept, roi_index, y_divisor=1.0, with_scores=True, regression=False)
    space = projection_data(estimator)
    coef = space["loadings"] / space["x_std"][:, None]
    axis, data_unit = recipe.output_wavelengths(data.wavelengths).astype(np.float32), \
        domain.wavelength_unit
    spec = replace(spec.with_checksum(checksum), components_max=a_max,
                   components_selected=n_components, components_rule_choice=n_components)
    run = ModelRecord(
        model_id=new_id(), calibration_set_id=calibration_set.calibration_set_id,
        input_contract_id=input_contract_id, model_type="PCA",
        hyperparameters={"n_components": n_components, "x_scaling": str(params["x_scaling"]),
                         "algorithm": "gram"},
        cv_spec={"type": "none", "n_splits": 0, "requested": "none", "n_groups": len(selected),
                 "warnings": ""},
        metrics={"n_rois": len(selected), "n_pixels": int(X.shape[0]), "n_excluded_pixels": 0,
                 "r2x": float(r2x[:n_components].sum())},
        artifact_refs={
            "prediction_model": {
                "model_type": "PCA", "wavelengths": axis,
                "wavelength_unit": data_unit,
                "target_names": [f"PC{a + 1}" for a in range(n_components)],
                "coef_": coef.astype(np.float32),
                "intercept_": (-(space["x_mean"] @ coef)).astype(np.float32),
                **_service._preprocessing_state_entry(predictor, recipe), **projection},
            "diagnostics": {"loadings_": np.asarray(estimator.loadings_, dtype=np.float32),
                            "scores_": np.asarray(scores, dtype=np.float32), "wavelengths": axis,
                            "wavelength_unit": data_unit,
                            **training},
            "component_curve": {"n_components": np.arange(1, a_max + 1, dtype=np.int64),
                                "r2x_cum": np.cumsum(r2x), "suggested_delta_r2x": suggested},
            "cv_outputs": {"roi_ids": np.asarray(calibration_set.roi_ids, dtype=object)},
            "exclusion": _service._NO_EXCLUSION,
        },
        created_at=now_iso(), fit_spec=spec.to_dict(), software=software_versions())
    logger.info("Fitted PCA '{}' on calibration set '{}': {} ROIs, {} pixels, {} components "
                "explain {:.1%} of the spectra", run.model_id, calibration_set.calibration_set_id,
                len(selected), X.shape[0], n_components, run.metrics["r2x"])
    return run


__all__ = ["fit_pca_run", "plan_pca_set"]

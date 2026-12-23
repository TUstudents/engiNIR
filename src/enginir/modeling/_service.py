"""Building calibration sets and fitting models from project ROIs.

Modeling follows the fixed v3 semantics of :class:`~enginir.project.CalibrationSet`:
every ROI pixel is one observation and carries the ROI's target value,
cross-validation keeps all pixels of an ROI in the same fold (ROI groups), and
figures of merit are reported per ROI from the mean prediction of its pixels.
Pixel-level metrics are kept as secondary diagnostics.
"""

from __future__ import annotations

import functools
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

from enginir._axis import SpectralAxis
from enginir._checks import check_integer, log_and_raise
from enginir._logging import get_logger

from ..io.project_store import (
    _roi_batches,
    iter_roi_reference_spectra,
    load_roi_spectra_batch,
    load_roi_spectra_dtypes,
    load_roi_spectra_matrix,
)
from ..io._no_data import check_calibration_pixels, ignore_value, pixels_without_data
from ..models import OPLSRegression, PCR, PLSRegression
from ..models._gram import GramStats, Moments, supported_components
from ..prediction._uncertainty import interval_coverage, interval_inputs
from ..preprocessing import PreprocessingRecipe
from ..preprocessing._pipeline import (
    apply_preprocessing_recipe,
    fitted_preprocessing_state,
    make_model_pipeline,
    transform_preprocessing_steps,
)
from ..project import (
    ReferenceCorrection,
    ReferenceCorrectionStats,
    DatasetRecord,
    ModelRecord,
    CalibrationSet,
    InputContract,
    TargetAssignment,
    TrainingROI,
    check_input_contract_compatibility,
    transform_spectra_to_input_contract,
)
from ..project._fit_spec import FitSpec, fold_groups_problem
from . import _gram_fit
from ..errors import CancelledError, InvalidInputError
from ._cancel import cancellable, stop_if_cancelled
from ._components import component_curve, default_max, rank_limit, training_diagnostics
from ._exclusion import DModXExclusion
from ..project._ids import new_id, now_iso
from ..project._models import CALIBRATION_SET_SEMANTICS, software_versions
from ._pixels import draw_pixels, roi_digest, sample_checksum
from ..validation import (
    RoundRobinGroups,
    aggregate_regression_predictions,
    bias,
    cross_validate,
    guarded_choice,
    r2_score,
    rmsecv,
    rpd,
    rpiq,
)

logger = get_logger(__name__)

_WORKING_DTYPE = np.float32
_ESTIMATORS = {"PLS": PLSRegression, "PCR": PCR, "OPLS": OPLSRegression}
#: What gives the component curve and the folds: O-PLS predicts as PLS with the same number of
#: components, and only PLS has predictions for every number.
_CURVE_ESTIMATORS = {**_ESTIMATORS, "OPLS": PLSRegression}


def _stop_if_cancelled(cancel: Callable[[], bool] | None, after: str) -> None:
    if cancel is not None and cancel():
        logger.info("Fit canceled after {}", after)
        raise CancelledError(f"The fit was canceled after {after}")


def _cancellable_fit(fit: Callable[..., Any]) -> Callable[..., Any]:
    """Poll ``cancel`` in the fold loops of ``fit`` too, not only between its steps."""
    @functools.wraps(fit)
    def wrapper(*args: Any, cancel: Callable[[], bool] | None = None, **kwargs: Any) -> Any:
        with cancellable(cancel):
            return fit(*args, cancel=cancel, **kwargs)
    return wrapper


@dataclass(slots=True)
class CalibrationSetData:
    """A calibration set with its modeling arrays.

    Attributes
    ----------
    calibration_set : CalibrationSet
        The sample-set description (to be stored in the project).
    X : numpy.ndarray
        Raw ROI pixel spectra as stored (uint16 counts or float32), one row
        per pixel.
    y : numpy.ndarray
        Target value of each pixel's ROI (float32 working dtype).
    groups : numpy.ndarray
        ROI id of each pixel (cross-validation groups).
    wavelengths : numpy.ndarray
        Common wavelength axis of the ROIs (float32).
    roi_slices : dict
        ``{roi_id: slice}`` with the rows of every ROI.
    pixel_indices : dict or None
        For a pixel subsample, ``{roi_id: indices}`` of the drawn pixels in each
        ROI's stored spectra (and reference snapshot); ``None`` for all pixels.
    """

    calibration_set: CalibrationSet
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    wavelengths: np.ndarray
    roi_slices: dict[str, slice]
    pixel_indices: dict[str, np.ndarray] | None = None


@dataclass(slots=True)
class ModelResult:
    """Outcome of :func:`fit_model`.

    Attributes
    ----------
    model_record : ModelRecord
        Run description with ROI-level ``metrics`` (``rmsecv``, ``r2``,
        ``bias``, ``rpd``, ``rpiq``) and pixel-level ``pixel_*`` metrics, the
        ``cv_spec`` and the saved ``artifact_refs``.
    estimator : object
        The final PLS or PCR model fitted on all pixels.
    predictor : object
        ``estimator`` combined with the fitted preprocessing; predicts
        input contract spectra.
    calibration_set_data : CalibrationSetData
        Calibration data. For stateless recipes, ``X`` has zero columns because the
        fit converts raw spectra in batches. Use :func:`build_calibration_set`
        to load the raw spectra separately.
    pixel_y_true, pixel_y_pred : numpy.ndarray
        Reference values and cross-validated predictions per pixel (float32).
    roi_ids : numpy.ndarray
        ROI ids in order of first appearance.
    roi_y_true, roi_y_pred : numpy.ndarray
        Reference value and mean cross-validated prediction per ROI (float32).
    """

    model_record: ModelRecord
    estimator: Any
    predictor: Any
    calibration_set_data: CalibrationSetData
    pixel_y_true: np.ndarray
    pixel_y_pred: np.ndarray
    roi_ids: np.ndarray
    roi_y_true: np.ndarray
    roi_y_pred: np.ndarray


@dataclass(slots=True)
class _StatelessRecipePredictor:
    """Estimator preceded by already-built stateless preprocessing steps (no refitting)."""

    recipe_aware = True

    steps: list[tuple[str, Any]]
    estimator: Any

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict from raw spectra: the preprocessing steps, then the estimator."""
        return self.estimator.predict(transform_preprocessing_steps(X, self.steps))


def plan_calibration_set(
    *,
    rois: Mapping[str, TrainingROI],
    target_assignments: Mapping[tuple[str, str], TargetAssignment],
    target_id: str,
    preprocessing_recipe_id: str,
    roi_ids: list[str] | None = None,
    calibration_set_id: str | None = None,
    created_at: str | None = None,
    target_name: str | None = None,
) -> CalibrationSet:
    """The calibration set of the labelled ROIs of a target, without reading any spectra.

    Applies the same selection rules as :func:`build_calibration_set`: ROIs
    without a value for the target are left out, and all ROIs must share
    one wavelength axis.

    Raises
    ------
    ValueError
        If an ROI id is unknown or repeated, no selected ROI has a target
        value, or the ROIs have different wavelength axes. Messages name the
        target by ``target_name`` when it is given, else by its id.

    Parameters
    ----------
    rois, target_assignments:
        ROIs by id, and target values by ``(roi_id, target_id)``.
    target_id, target_name:
        The target.
    preprocessing_recipe_id:
        The recipe the set is built with.
    roi_ids:
        The ROIs to use; default every calibration ROI.
    calibration_set_id, created_at:
        Id and time of the set; new ones by default.
    """
    planned = _plan_calibration_set(rois=rois, target_assignments=target_assignments,
                               target_id=target_id,
                               preprocessing_recipe_id=preprocessing_recipe_id, roi_ids=roi_ids,
                               calibration_set_id=calibration_set_id, created_at=created_at,
                               target_name=target_name)
    if isinstance(planned, str):
        log_and_raise("{}", planned)
    calibration_set, unlabelled, switched = planned
    if switched:  # a stored calibration set keeps its ROIs (sample-set contract §1)
        logger.warning("ROI(s) of the stored selection are no calibration ROIs now and are used "
                       "as stored: {}", switched)
    if unlabelled:
        logger.warning("Skipping {} ROI(s) without a value for target '{}': {}",
                       len(unlabelled), target_id, unlabelled)
    return calibration_set


def _plan_calibration_set(
    *,
    rois: Mapping[str, TrainingROI],
    target_assignments: Mapping[tuple[str, str], TargetAssignment],
    target_id: str,
    preprocessing_recipe_id: str,
    roi_ids: list[str] | None,
    calibration_set_id: str | None,
    created_at: str | None,
    target_name: str | None,
) -> tuple[CalibrationSet, list[str], list[str]] | str:
    """The selection rules of :func:`plan_calibration_set`, without logging.

    Returns the calibration set with the ids of the ROIs left out for lack of a value
    and the names of stored-selection ROIs that are prediction ROIs now, or the
    reason there is no calibration set. The caller logs: a fit refuses and logs the
    reason; a readiness display only shows it.
    """
    target_label = target_name or target_id
    explicit = roi_ids is not None
    selected = ([roi_id for roi_id, roi in rois.items() if roi.role == "calibration"]
                if roi_ids is None else [str(roi_id) for roi_id in roi_ids])
    left_out = 0 if explicit else sum(
        1 for roi_id, roi in rois.items()
        if roi.role != "calibration" and (roi_id, target_id) in target_assignments)
    no_value = ("No calibration ROI has a value for target '{}' ({} other ROI(s) with a "
                "value left out)".format(target_label, left_out) if left_out else None)
    if not selected:
        if no_value:
            return no_value
        if not explicit and rois:
            return "No ROI is a calibration ROI; a model needs some"
        return "No ROIs selected for the calibration set"
    repeated = sorted(roi_id for roi_id, count in Counter(selected).items() if count > 1)
    if repeated:
        return "ROI(s) selected more than once for the calibration set: {}".format(repeated)
    labelled: list[TrainingROI] = []
    unlabelled: list[str] = []
    for roi_id in selected:
        if roi_id not in rois:
            return "Unknown ROI '{}' selected for the calibration set".format(roi_id)
        if (roi_id, target_id) in target_assignments:
            labelled.append(rois[roi_id])
        else:
            unlabelled.append(roi_id)
    if not labelled:
        return no_value or "No selected ROI has a value for target '{}'".format(target_label)
    switched = [roi.name for roi in labelled if roi.role != "calibration"] if explicit else []
    for roi in labelled[1:]:
        if not roi.axis.same_as(labelled[0].axis):
            return "ROI '{}' has a different wavelength axis than ROI '{}'".format(
                roi.name, labelled[0].name)
    calibration_set = CalibrationSet(
        calibration_set_id=calibration_set_id or new_id(),
        roi_ids=[roi.roi_id for roi in labelled],
        target_id=target_id,
        preprocessing_recipe_id=preprocessing_recipe_id,
        dataset_ids=list(dict.fromkeys(roi.dataset_id for roi in labelled)),
        created_at=created_at or now_iso(),
        **CALIBRATION_SET_SEMANTICS,
    )
    return calibration_set, unlabelled, switched


def build_calibration_set(
    *,
    project_path: str,
    rois: dict[str, TrainingROI],
    target_assignments: dict[tuple[str, str], TargetAssignment],
    target_id: str,
    preprocessing_recipe_id: str,
    roi_ids: list[str] | None = None,
    calibration_set_id: str | None = None,
    created_at: str | None = None,
) -> CalibrationSetData:
    """Collect the labelled ROIs of a target into a calibration set and read their spectra.

    Parameters
    ----------
    project_path:
        Project file with the ROI spectra.
    rois:
        ROIs by id.
    target_assignments:
        ``{(roi_id, target_id): TargetAssignment}``.
    target_id, preprocessing_recipe_id:
        Target to model and recipe to apply.
    roi_ids:
        ROIs to consider (default: all), each at most once; ROIs without a
        value for the target are skipped with a warning.
    calibration_set_id, created_at:
        Id and timestamp of the new calibration set (generated by default).

    Returns
    -------
    CalibrationSetData

    Raises
    ------
    ValueError
        If an ROI id is unknown or repeated, no selected ROI has a target
        value, or the ROIs have different wavelength axes.
    """
    calibration_set = plan_calibration_set(rois=rois, target_assignments=target_assignments,
                                 target_id=target_id,
                                 preprocessing_recipe_id=preprocessing_recipe_id,
                                 roi_ids=roi_ids, calibration_set_id=calibration_set_id,
                                 created_at=created_at)
    selected = [rois[key] for key in calibration_set.roi_ids]
    wavelengths = selected[0].wavelengths.copy()
    X, rows = load_roi_spectra_matrix(
        project_path, [roi.spectra_storage_key for roi in selected], n_bands=wavelengths.size
    )
    slices = {roi.roi_id: rows[roi.spectra_storage_key] for roi in selected}
    return _sample_arrays(calibration_set, X, wavelengths, slices, target_assignments)


def _sample_arrays(calibration_set: CalibrationSet, X: np.ndarray, wavelengths: np.ndarray,
                   roi_slices: dict[str, slice],
                   target_assignments: dict[tuple[str, str], TargetAssignment],
                   pixel_indices: dict[str, np.ndarray] | None = None) -> CalibrationSetData:
    """Repeat each ROI's assignment and id over its rows, in calibration-set order."""
    y = np.empty(X.shape[0], dtype=_WORKING_DTYPE)
    groups = np.empty(X.shape[0], dtype=object)
    target_id = calibration_set.target_id
    for roi_id, rows in roi_slices.items():
        y[rows] = target_assignments[roi_id, target_id].value
        groups[rows] = roi_id
    logger.info("Built calibration set '{}' for target '{}': {} ROIs, {} pixels",
                calibration_set.calibration_set_id, target_id, len(roi_slices), X.shape[0])
    return CalibrationSetData(calibration_set, X, y, groups, wavelengths, roi_slices, pixel_indices)


@dataclass(frozen=True)
class _TrainingPlan:
    """Calibration rows, recipe and folds, resolved without reading the spectra."""

    spec: FitSpec
    requested: Any
    input_contract: InputContract
    calibration_set: CalibrationSet
    selected: list[TrainingROI]
    sizes: list[int]
    wavelengths: np.ndarray
    recipe: PreprocessingRecipe
    n_fold_groups: int
    roi_index: np.ndarray
    cv_groups: np.ndarray
    splitter: Any


def _plan_training(
    *,
    calibration_set: CalibrationSet,
    datasets: dict[str, DatasetRecord],
    reference_corrections: dict[str, ReferenceCorrection],
    rois: dict[str, TrainingROI],
    target_assignments: dict[tuple[str, str], TargetAssignment],
    recipes: dict[str, dict[str, Any]],
    input_contracts: dict[str, InputContract],
    input_contract_id: str,
    cv: int | str | None,
    fit_spec: FitSpec | Mapping[str, Any] | None,
) -> _TrainingPlan:
    """Give model fitting and band proposal the same pixels, input contract and fold groups."""
    spec, requested = resolve_fit_spec(cv, fit_spec)
    if calibration_set.preprocessing_recipe_id not in recipes:
        log_and_raise("Calibration set '{}' references the unknown recipe '{}'",
                      calibration_set.calibration_set_id, calibration_set.preprocessing_recipe_id)
    if input_contract_id not in input_contracts:
        log_and_raise("Unknown input contract '{}'", input_contract_id)
    input_contract = input_contracts[input_contract_id]
    _check_fit_spec_feasible(spec, calibration_set, rois)
    groups = _resolved_groups(spec, calibration_set, rois, target_assignments)
    n_fold_groups = int(np.unique(groups).size)
    if n_fold_groups < 2:
        log_and_raise("Cross-validation needs at least 2 fold groups; grouping the {} ROIs of "
                      "calibration set '{}' by {} gives {}", len(calibration_set.roi_ids),
                      calibration_set.calibration_set_id, spec.group_by, n_fold_groups)
    spec = spec.with_groups(groups)

    planned = plan_calibration_set(
        rois=rois, target_assignments=target_assignments, target_id=calibration_set.target_id,
        preprocessing_recipe_id=calibration_set.preprocessing_recipe_id, roi_ids=calibration_set.roi_ids,
        calibration_set_id=calibration_set.calibration_set_id, created_at=calibration_set.created_at)
    if len(planned.roi_ids) != len(calibration_set.roi_ids):
        included = set(planned.roi_ids)
        unlabelled = [roi_id for roi_id in calibration_set.roi_ids if roi_id not in included]
        log_and_raise("Calibration set '{}' includes ROI(s) without a value for target '{}': {}; "
                      "build a new calibration set", calibration_set.calibration_set_id, calibration_set.target_id,
                      unlabelled)
    values = {float(target_assignments[(roi_id, planned.target_id)].value)
              for roi_id in planned.roi_ids}
    if len(values) == 1:
        log_and_raise("All {} calibration ROIs have the same target value ({:g}); a model needs "
                      "ROIs with different values", len(planned.roi_ids), values.pop())
    axis = rois[planned.roi_ids[0]].axis
    if not input_contract.axis.same_as(axis):
        if not _relabelled_by_a_table(input_contract, axis, calibration_set, datasets):
            log_and_raise("Input contract '{}' has a different wavelength axis than calibration "
                          "set '{}'", input_contract_id, calibration_set.calibration_set_id)
        logger.warning("The datasets of calibration set '{}' got wavelengths from a table after "
                       "input contract '{}' was made; fitting on its band numbers",
                       calibration_set.calibration_set_id, input_contract_id)
    wavelengths = input_contract.wavelengths

    # Build the row layout from metadata. The splitter sees fold groups in
    # calibration-set order, independent of the random ROI ids (contract §4.1).
    selected = [rois[key] for key in planned.roi_ids]
    sizes = [spec.pixels_per_roi or roi.n_pixels for roi in selected]
    pairs = dict.fromkeys((roi.dataset_id, roi.reference_correction_id) for roi in selected)
    for dataset_id, correction_id in pairs:
        if dataset_id not in datasets or correction_id not in reference_corrections:
            log_and_raise("Unknown dataset '{}' or reference correction '{}' in calibration set '{}'",
                          dataset_id, correction_id, planned.calibration_set_id)
        check_input_contract_compatibility(dataset=datasets[dataset_id],
                                          reference_correction=reference_corrections[correction_id],
                                          input_contract=input_contract)
    recipe = PreprocessingRecipe.from_dict(recipes[planned.preprocessing_recipe_id])
    roi_index = np.repeat(np.arange(len(selected)), sizes)
    cv_groups = roi_index if spec.group_by == "roi" else np.repeat(groups, sizes)
    return _TrainingPlan(spec, requested, input_contract, planned, selected, sizes,
                         wavelengths.copy(), recipe, n_fold_groups, roi_index, cv_groups,
                         _splitter(spec, n_fold_groups))


def _relabelled_by_a_table(input_contract: InputContract, axis: SpectralAxis,
                           calibration_set: CalibrationSet, datasets: Mapping[str, DatasetRecord]) -> bool:
    """Whether ``axis`` differs from the contract's axis only by Set Wavelengths: the
    contract has band numbers of the same count and every dataset of the set has a table."""
    return (input_contract.wavelengths.shape == axis.values.shape
            and input_contract.wavelength_unit == "band_index"
            and all(dataset_id in datasets and bool(datasets[dataset_id].wavelength_table)
                    for dataset_id in calibration_set.dataset_ids))


@_cancellable_fit
def fit_model(
    *,
    project_path: str,
    calibration_set: CalibrationSet,
    datasets: dict[str, DatasetRecord],
    reference_corrections: dict[str, ReferenceCorrection],
    rois: dict[str, TrainingROI],
    target_assignments: dict[tuple[str, str], TargetAssignment],
    recipes: dict[str, dict[str, Any]],
    input_contracts: dict[str, InputContract],
    input_contract_id: str,
    model_type: str,
    hyperparameters: dict[str, Any] | None = None,
    cv: int | str | None = None,
    fit_spec: FitSpec | Mapping[str, Any] | None = None,
    model_id: str | None = None,
    created_at: str | None = None,
    target_name: str | None = None,
    cancel: Callable[[], bool] | None = None,
) -> ModelResult:
    """Cross-validate and fit a PLS or PCR model on a calibration set.

    The ROI spectra (all pixels, or the pixels drawn by the fit
    specification) are converted to the input contract (with each ROI's
    calibration), cross-validated with ROI groups, and a final model is
    fitted on all of them. A recipe without MSC/EMSC works spectrum by spectrum
    and is applied once beforehand. A recipe with MSC or EMSC runs completely
    inside every calibration fold, so that their references are fitted on
    calibration pixels only.

    Parameters
    ----------
    project_path:
        Project file with the ROI spectra and reference snapshots.
    calibration_set:
        Calibration set to fit.
    datasets, reference_corrections, rois, target_assignments, recipes, input_contracts:
        Project objects by id (as in :class:`~enginir.project.ProjectWorkspace`).
    input_contract_id:
        Input contract of the calibration spectra; its wavelengths must match
        the calibration set.
    model_type:
        ``"PLS"``, ``"PCR"`` or ``"OPLS"``.
    hyperparameters:
        Estimator parameters, e.g. ``{"n_components": 5}``.
    cv:
        Short form of the fold rule: ``"auto"`` or ``None`` (round-robin over
        7 folds, :class:`~enginir.validation.RoundRobinGroups`), an integer
        number of round-robin folds, or ``"logo"`` (leave one ROI out).
        Refused together with a ``fit_spec`` that sets the folds.
    fit_spec:
        The fit specification (:class:`~enginir.project.FitSpec` or its
        mapping): fold rule, pixel subsample and exclusion
        (``calibration-set-model-contract_v3.md`` §7). The stored run gets the
        complete specification with the checksum of its pixel subsample.
        Folds follow the order of the ROIs in the calibration set and the pixel
        sample depends only on the seed and the ROI spectra, so repeating
        the analysis gives the same folds and metrics.
    model_id, created_at:
        Id and timestamp of the new model (generated by default).
    target_name:
        Name stored with the model output (default: the target id).
    cancel:
        Polled between the steps of the fit (the spectra read, the component
        curve, the cross-validation, the final fit); returning ``True`` stops
        it with :class:`CancelledError`. Nothing is written either way.

    Returns
    -------
    ModelResult

    Raises
    ------
    ValueError
        If the inputs are inconsistent, ``cv`` is not ROI-grouped, or the
        model type is unknown.
    CancelledError
        If ``cancel`` returned ``True``.
    """
    model_type = _model_type(model_type)
    plan = _plan_training(
        calibration_set=calibration_set, datasets=datasets, reference_corrections=reference_corrections,
        rois=rois, target_assignments=target_assignments, recipes=recipes,
        input_contracts=input_contracts, input_contract_id=input_contract_id, cv=cv, fit_spec=fit_spec)
    requested, input_contract, recipe = plan.requested, plan.input_contract, plan.recipe
    n_fold_groups, roi_index = plan.n_fold_groups, plan.roi_index
    roi_ids = np.asarray(plan.calibration_set.roi_ids, dtype=object)
    cv_groups, splitter = plan.cv_groups, plan.splitter
    signal_unit = input_contract.required_signal_unit  # AsLS direction (schema contract §4)
    model_wavelengths = recipe.output_wavelengths(plan.wavelengths)
    hyperparameters = _with_default_scaling(model_type, dict(hyperparameters or {}))
    spec, hyperparameters, a_max = _components_request(
        plan, hyperparameters, model_type, n_variables=model_wavelengths.size)
    # Stateless recipes run once on read. MSC/EMSC are fitted inside each fold.
    data, X_cv, checksum = _input_contract_matrix(
        project_path, plan, target_assignments, datasets, reference_corrections,
        retain_raw=recipe.requires_fitting)
    spec = spec.with_checksum(checksum)
    del plan
    _stop_if_cancelled(cancel, "reading the spectra")

    def model_with(params: dict[str, Any]) -> Any:
        estimator = _CURVE_ESTIMATORS[model_type](**params)
        if recipe.requires_fitting:
            return make_model_pipeline(recipe=recipe, wavelengths=data.wavelengths,
                                       estimator=estimator, signal_unit=signal_unit)
        return estimator

    # The component curve (contract §7.4): A_max components per fold, once.
    lay = _gram_fit.layout(roi_index, cv_groups)
    stats: GramStats | None = None
    if model_type == "PCR":
        # Decided once for the run, on the whole calibration set (contract §7).
        if recipe.requires_fitting:
            whole = apply_preprocessing_recipe(X_cv, recipe=recipe, wavelengths=data.wavelengths,
                                               signal_unit=signal_unit)
            moments = GramStats.from_rows(whole, data.y).moments()
            del whole
        else:
            stats = _gram_fit.build_stats(X_cv, data.y, lay)
            moments = stats.moments()
        spec, hyperparameters, a_max = _pcr_supported(spec, hyperparameters, moments, a_max)
        del moments
    on_statistics = _gram_fit.fits_on_statistics(recipe)
    lowest = int(hyperparameters["n_components"]) if spec.components_rule == "fixed" else 1
    base_params: dict[str, Any] = dict(hyperparameters)
    curve_result: _gram_fit.CurveResult | None = None
    fold_list: list[_gram_fit.Fold] = []
    curve_predictions = np.empty((0, 0))
    if on_statistics:
        if stats is None:
            stats = _gram_fit.build_stats(X_cv, data.y, lay)
        fold_list, curve_scheme = _gram_fit.folds(splitter, cv_groups, lay)
        curve_result = _gram_fit.component_curve(
            lambda n: _CURVE_ESTIMATORS[model_type](**{**base_params, "n_components": n}), stats,
            fold_list, a_max=a_max, n_samples=n_fold_groups)
        curve, reached = curve_result.curve, a_max
    else:
        curve, curve_predictions, curve_scheme, reached = _curve_up_to(
            lambda n: model_with({**base_params, "n_components": n}), X_cv, data.y,
            a_max=a_max, lowest=lowest, splitter=splitter, cv_groups=cv_groups,
            roi_index=roi_index, n_samples=n_fold_groups)
    if reached != a_max:
        spec = replace(spec, components_max=reached)
    hyperparameters, spec = _chosen_components(spec, hyperparameters, curve,
                                               n_samples=n_fold_groups)
    _stop_if_cancelled(cancel, "the component curve")
    cv_warnings = fold_warnings(
        roi_ids=roi_ids, roi_index=roi_index, splitter=splitter, X=X_cv,
        cv_groups=cv_groups,
        dataset_of={str(r): rois[str(r)].dataset_id for r in np.asarray(roi_ids)},
        value_of={str(r): float(target_assignments[(str(r), calibration_set.target_id)].value)
                  for r in np.asarray(roi_ids)},
        sample_of={str(r): rois[str(r)].sample for r in np.asarray(roi_ids)},
        n_groups=n_fold_groups)
    if cv_warnings:
        logger.warning("Cross-validation of calibration set '{}' is likely optimistic: {}",
                       calibration_set.calibration_set_id, "; ".join(fold_warning_text(cv_warnings)))
    n_chosen = int(hyperparameters["n_components"])
    chosen_params = dict(hyperparameters)

    def make_chosen(n: int) -> Any:
        return _ESTIMATORS[model_type](**{**chosen_params, "n_components": n})

    exclude = functools.partial(
        _gram_fit.exclude, make_chosen, n_chosen,
        level=spec.exclusion_level, rounds=spec.exclusion_rounds,
        max_fraction=spec.exclusion_max_fraction, formula=spec.exclusion_formula)
    if curve_result is not None and stats is not None:
        if spec.exclusion == "dmodx":
            # Inside every fold, on that fold's calibration pixels only (contract §7.2).
            coefficients = []
            for fold in fold_list:
                stop_if_cancelled("the cross-validation")
                coefficients.append(_gram_fit.model_coefficients(
                    exclude(stats, X_cv, data.y, lay, fold.train_blocks).estimator_))
        else:  # without exclusion the fold models of the curve, cut to A components
            coefficients = [_gram_fit.model_coefficients(model, n_chosen)
                            for model in curve_result.fold_models]
        cv_result = {"y_pred": _gram_fit.held_out_predictions(X_cv, lay, fold_list,
                                                              coefficients),
                     "cv_scheme": curve_scheme}
    elif spec.exclusion == "dmodx":
        # Inside every fold, on that fold's calibration pixels only (contract §7.2).
        cv_result = cross_validate(_excluding(model_with(hyperparameters), spec, roi_index),
                                   X_cv, data.y, cv=splitter, groups=cv_groups)
    else:  # without exclusion the curve's column A is the run's cross-validation
        cv_result = {"y_pred": curve_predictions[:, n_chosen - 1], "cv_scheme": curve_scheme}
    pixel_y_pred = np.asarray(cv_result["y_pred"], dtype=_WORKING_DTYPE)
    cv_scheme = cv_result["cv_scheme"]
    del cv_result, curve_predictions, curve_result, fold_list, cv_groups
    # ROI positions already follow first appearance. Avoid sorting object
    # labels once per pixel, and keep diagnostics in this same order.
    _positions, roi_y_true, roi_y_pred = aggregate_regression_predictions(
        data.y, pixel_y_pred, roi_index, aggregation=calibration_set.roi_aggregation
    )
    roi_y_true = roi_y_true.astype(_WORKING_DTYPE)
    roi_y_pred = roi_y_pred.astype(_WORKING_DTYPE)
    _stop_if_cancelled(cancel, "the cross-validation")

    estimator = _ESTIMATORS[model_type](**hyperparameters)
    exclusion: Any = None
    if on_statistics and stats is not None:
        if spec.exclusion == "dmodx":
            exclusion = exclude(stats, X_cv, data.y, lay, None)
            estimator = exclusion.estimator_
        else:  # from the sums: no pass over the pixels
            estimator = make_chosen(n_chosen).fit_stats(stats, single_target=True)
        predictor: Any = _StatelessRecipePredictor(
            recipe.build_steps(data.wavelengths, signal_unit=signal_unit), estimator)
    elif recipe.requires_fitting:
        predictor = make_model_pipeline(recipe=recipe, wavelengths=data.wavelengths,
                                        estimator=estimator, signal_unit=signal_unit)
        if spec.exclusion == "dmodx":
            exclusion = _excluding(predictor, spec, roi_index).fit(X_cv, data.y)
            predictor = exclusion.estimator_
            estimator = predictor[-1]
        else:
            predictor.fit(X_cv, data.y)  # X_cv is X_signal: MSC/EMSC are refitted here
    else:
        if spec.exclusion == "dmodx":
            exclusion = _excluding(estimator, spec, roi_index).fit(X_cv, data.y)
            estimator = exclusion.estimator_
        else:
            estimator.fit(X_cv, data.y)
        predictor = _StatelessRecipePredictor(
            recipe.build_steps(data.wavelengths, signal_unit=signal_unit), estimator)
    _stop_if_cancelled(cancel, "the final fit")
    del stats, lay
    n_excluded = 0 if exclusion is None else int(exclusion.excluded_.sum())
    kept = (np.ones(X_cv.shape[0], dtype=bool) if exclusion is None
            else ~np.asarray(exclusion.excluded_))
    y_divisor = (float(np.asarray(estimator.y_std_).reshape(-1)[0])
                 if isinstance(estimator, PLSRegression)
                 else float(np.std(np.asarray(data.y)[kept], ddof=1)) or 1.0)
    fit_metrics, training, projection, scores = training_diagnostics(
        predictor if recipe.requires_fitting else estimator, X_cv, data.y, kept, roi_index,
        y_divisor=y_divisor, with_scores=True)
    del X_cv, roi_index
    if on_statistics:  # the stored calibration scores: the pass computed them
        setattr(estimator, "x_scores_" if isinstance(estimator, PLSRegression) else "scores_",
                scores[kept] if n_excluded else scores)
    del scores, kept
    # How often the held-out predictions fall inside their 0.95 intervals (§5).
    intervals = interval_inputs({**fit_metrics, "n_rois": int(roi_ids.size)}, projection,
                                training.get("roi_scores"))
    coverage = (_NO_COVERAGE if intervals is None else interval_coverage(
        intervals, pixel_y_true=data.y, pixel_y_cv=pixel_y_pred,
        pixel_t2=training.get("t2"), pixel_dmodx=training.get("dmodx"),
        roi_y_true=roi_y_true, roi_y_cv=roi_y_pred, roi_scores=training.get("roi_scores")))

    model_record = ModelRecord(
        model_id=model_id or new_id(),
        calibration_set_id=calibration_set.calibration_set_id,
        input_contract_id=input_contract_id,
        model_type=model_type,
        hyperparameters=hyperparameters,
        cv_spec={
            **cv_scheme,
            "requested": requested,
            "n_groups": n_fold_groups,
            "warnings": ",".join(cv_warnings),
            **{key: CALIBRATION_SET_SEMANTICS[key] for key in
               ("grouping_unit", "validation_unit", "reporting_level", "roi_aggregation")},
        },
        metrics={
            "rmsecv": rmsecv(roi_y_true, roi_y_pred),
            "r2": r2_score(roi_y_true, roi_y_pred),
            "bias": bias(roi_y_true, roi_y_pred),
            "rpd": rpd(roi_y_true, roi_y_pred),
            "rpiq": rpiq(roi_y_true, roi_y_pred),
            "primary_reporting_level": calibration_set.reporting_level,
            "primary_roi_aggregation": calibration_set.roi_aggregation,
            "n_rois": int(roi_ids.size),
            "n_pixels": int(data.X.shape[0]),
            "n_excluded_pixels": n_excluded,
            **fit_metrics,
            **coverage,
            "pixel_rmsecv": rmsecv(data.y, pixel_y_pred),
            "pixel_r2": r2_score(data.y, pixel_y_pred),
            "pixel_bias": bias(data.y, pixel_y_pred),
            "pixel_rpd": rpd(data.y, pixel_y_pred),
            "pixel_rpiq": rpiq(data.y, pixel_y_pred),
        },
        artifact_refs={
            "prediction_model": {
                "model_type": type(estimator).__name__,
                "wavelengths": model_wavelengths.astype(_WORKING_DTYPE),
                "wavelength_unit": input_contract.wavelength_unit,
                "target_names": [target_name or calibration_set.target_id],
                "coef_": np.asarray(estimator.coef_, dtype=_WORKING_DTYPE),
                "intercept_": np.atleast_1d(np.asarray(estimator.intercept_, _WORKING_DTYPE)),
                **_preprocessing_state_entry(predictor, recipe),
                **projection,
            },
            "diagnostics": {**_diagnostics_artifact(
                estimator, model_wavelengths, input_contract.wavelength_unit), **training},
            "component_curve": curve,
            "cv_outputs": {"roi_ids": roi_ids, "y_true_roi": roi_y_true,
                           "y_pred_roi": roi_y_pred},
            "exclusion": (_NO_EXCLUSION if exclusion is None
                          else _exclusion_artifact(exclusion, data, roi_ids)),
        },
        created_at=created_at or now_iso(),
        fit_spec=spec.to_dict(),
        software=software_versions(),
    )
    logger.info("Fitted model '{}' ({}) on calibration set '{}': {} ROIs, {} pixels, RMSECV (per ROI) {:.4g}",
                model_record.model_id, model_type, calibration_set.calibration_set_id, roi_ids.size,
                data.X.shape[0], model_record.metrics["rmsecv"])
    return ModelResult(
        model_record=model_record,
        estimator=estimator,
        predictor=predictor,
        calibration_set_data=data,
        pixel_y_true=data.y,
        pixel_y_pred=pixel_y_pred,
        roi_ids=roi_ids,
        roi_y_true=roi_y_true,
        roi_y_pred=roi_y_pred,
    )


def _pcr_supported(spec: FitSpec, hyperparameters: dict[str, Any], moments: Moments, a_max: int
                   ) -> tuple[FitSpec, dict[str, Any], int]:
    """The component curve of PCR ends where XᵀX gives no exact components any more (§7);
    a given number beyond that is refused."""
    supported = supported_components(moments, a_max, str(hyperparameters["x_scaling"]))
    if supported >= a_max:
        return spec, hyperparameters, a_max
    given = int(hyperparameters["n_components"]) if spec.components_rule == "fixed" else 1
    if supported < given:
        log_and_raise("The spectra support {} principal component(s), not {}: fit PCR with at "
                      "most {}", supported, given, supported)
    logger.info("PCR: the spectra support {} principal components; the component curve ends "
                "there instead of at {}", supported, a_max)
    params = {**hyperparameters,
              "n_components": min(int(hyperparameters["n_components"]), supported)}
    return replace(spec, components_max=supported), params, supported


def resolve_fit_spec(cv: int | str | None,
                     fit_spec: FitSpec | Mapping[str, Any] | None) -> tuple[FitSpec, Any]:
    """The fit specification of ``cv`` and ``fit_spec``, and the ``cv_spec/requested`` value.

    ``cv`` is the short form of the fold rule (contract §7); combined with a
    ``fit_spec`` it may only be given when that specification keeps the
    default folds, and then sets them.
    """
    if fit_spec is None:
        spec = FitSpec.from_cv(cv)
        return spec, "auto" if cv is None else cv
    spec = FitSpec.coerce(fit_spec)
    if cv is None:
        return spec, "fit_spec"
    if spec.sets_folds:
        log_and_raise("Give the folds either as cv={!r} or in fit_spec (rule {!r}, {} folds), "
                      "not both", cv, spec.fold_rule, spec.n_folds)
    folds = FitSpec.from_cv(cv)
    return replace(spec, fold_rule=folds.fold_rule, n_folds=folds.n_folds), cv


def _check_fit_spec_feasible(spec: FitSpec, calibration_set: CalibrationSet,
                             rois: dict[str, TrainingROI]) -> None:
    """Block a fit whose specification cannot be met, before any spectra are read."""
    if len(calibration_set.roi_ids) < 2:
        log_and_raise("A model needs at least 2 ROIs for cross-validation, calibration set '{}' has {}",
                      calibration_set.calibration_set_id, len(calibration_set.roi_ids))
    if spec.pixels_per_roi is not None:
        known = [rois[roi_id] for roi_id in calibration_set.roi_ids if roi_id in rois]
        smallest = min(known, key=lambda roi: roi.n_pixels, default=None)
        if smallest is not None and spec.pixels_per_roi > smallest.n_pixels:
            log_and_raise("Cannot draw {} pixels per ROI: ROI '{}' has only {}; choose at most {}",
                          spec.pixels_per_roi, smallest.name, smallest.n_pixels,
                          smallest.n_pixels)


def _curve_up_to(make: Any, X: np.ndarray, y: np.ndarray, *, a_max: int, lowest: int,
                 splitter: Any, cv_groups: np.ndarray, roi_index: np.ndarray,
                 n_samples: int) -> tuple[dict[str, Any], np.ndarray, dict[str, Any], int]:
    """The component curve up to ``a_max``, or as far as the data allow (at least ``lowest``).

    More components than the data support (e.g. y fitted exactly) make the
    fit fail; the curve is then shortened step by step, with a warning.
    """
    for attempt in range(a_max, lowest - 1, -1):
        try:
            curve, predictions, scheme = component_curve(
                make(attempt), X, y, splitter=splitter, cv_groups=cv_groups,
                roi_index=roi_index, n_samples=n_samples)
            return curve, predictions, scheme, attempt
        except (ValueError, np.linalg.LinAlgError) as exc:
            if attempt == lowest:
                raise
            logger.warning("The component curve cannot reach {} components ({}); trying {}",
                           attempt, exc, attempt - 1)
    log_and_raise("No component curve could be computed (lowest {})", lowest)


def _components_request(plan: _TrainingPlan, hyperparameters: dict[str, Any], model_type: str,
                        *, n_variables: int) -> tuple[FitSpec, dict[str, Any], int]:
    """Resolve the component rule and rank limit before loading spectra (contract §7.4)."""
    spec, n_groups = plan.spec, plan.n_fold_groups
    requested = hyperparameters.get("n_components",
                                    _ESTIMATORS[model_type]().get_params()["n_components"])
    auto = isinstance(requested, str)
    if auto and requested != "auto":
        log_and_raise("n_components must be a number or 'auto', got {!r}", requested)
    # Only GroupKFold balances by pixel count. For the other splitters,
    # use one row per ROI and sum the sizes of the calibration ROIs.
    folds = LeaveOneGroupOut() if isinstance(plan.splitter, str) else plan.splitter
    if isinstance(folds, GroupKFold):
        labels = plan.cv_groups
        sizes = [len(train) for train, _ in folds.split(labels, None, labels)]
    else:
        labels = np.asarray(spec.groups)
        counts = np.asarray(plan.sizes)
        sizes = [int(counts[train].sum()) for train, _ in folds.split(labels, None, labels)]
    limit = rank_limit(sizes, n_variables)
    if requested is None:  # PCR: as many components as the data allow
        requested = limit
    rule = spec.components_rule
    guard = spec.components_noise_guard
    if guard == "default":
        guard = "on" if auto else "off"
    if auto:
        rule = "one_se" if rule == "fixed" else rule
        given = 0
    else:
        given = check_integer(requested, "n_components", minimum=1)
        if rule != "fixed" and given != spec.components_selected:
            log_and_raise("n_components={} is a given number; choose it by rule {!r} with "
                          "n_components='auto'", given, rule)
    a_max = max(spec.components_max or default_max(given, n_groups, limit), given)
    if a_max > limit:
        log_and_raise("Cannot fit {} components: the smallest calibration part of a fold and the "
                      "{} bands of the recipe's output allow at most {}", a_max, n_variables,
                      limit)
    if spec.exclusion == "dmodx":
        # Auto-selection may still pick any supported count, down to one.
        minimum = given or 1
        if n_variables <= minimum or min(sizes) <= minimum + 1:
            log_and_raise("DModX needs N - A - A0 >= 1 and K - A >= 1, got N={}, K={}, A={}, "
                          "A0=1", min(sizes), n_variables, minimum)
    params = {**hyperparameters, "n_components": given if given else a_max}
    return (replace(spec, components_rule=rule, components_max=a_max,
                    components_noise_guard=guard), params, a_max)


def _chosen_components(spec: FitSpec, hyperparameters: dict[str, Any],
                       curve: dict[str, Any], *, n_samples: int
                       ) -> tuple[dict[str, Any], FitSpec]:
    """The run's number of components: given, or chosen from the curve (contract §7.4).

    The rule's number, then, with the noise guard on, without trailing noise
    components and at most the structure ceiling.
    """
    given = int(hyperparameters["n_components"])
    if spec.components_rule == "fixed":
        chosen = rule_choice = given
    else:
        chosen = rule_choice = int(curve[f"suggested_{spec.components_rule}"])
        if spec.components_noise_guard == "on":
            chosen = guarded_choice(curve, rule_choice, n_samples=n_samples)
            if chosen != rule_choice:
                logger.info("Noise guard: rule {!r} chose {} components, the run uses {} "
                            "(trailing noise components or the structure ceiling {})",
                            spec.components_rule, rule_choice, chosen,
                            curve.get("structure_ceiling"))
        if spec.components_selected and chosen != spec.components_selected:
            logger.warning("Rule {!r} would now choose {} components; the refit keeps the "
                           "stored {}", spec.components_rule, chosen, spec.components_selected)
            chosen = spec.components_selected
    return ({**hyperparameters, "n_components": chosen},
            replace(spec, components_selected=chosen, components_rule_choice=rule_choice))


#: Plain words of the fold warnings (contract §7.4).
_FOLD_WARNING_TEXT = {
    "few_groups": "fewer than 7 independent samples (fold groups)",
    "one_level_per_file": "the ROIs of one dataset share one value but are held out in "
                          "different folds, so the model can learn the dataset; give "
                          "them one sample label",
    "sample_split": "ROIs of one sample are held out in different folds, so the model has "
                    "seen the samples it is tested with; hold out samples together",
}


def fold_warnings(*, roi_ids: Any, roi_index: np.ndarray, splitter: Any, X: np.ndarray,
                  cv_groups: np.ndarray, dataset_of: Mapping[str, str],
                  value_of: Mapping[str, float], n_groups: int,
                  sample_of: Mapping[str, str | None] | None = None) -> list[str]:
    """Conditions that make the cross-validation optimistic (contract §7.4, fold warnings).

    ``few_groups``: fewer than 7 fold groups. ``one_level_per_file``: some
    data file has at least 2 ROIs that share one target value and are held
    out in more than one fold, so held-out ROIs have ROIs of their own data
    file in the calibration part. ``sample_split``: ROIs with one sample label
    (``sample_of``) are held out in more than one fold.

    Parameters
    ----------
    roi_ids:
        The ROIs of the calibration set; ``dataset_of``, ``value_of`` and ``sample_of`` give the
        dataset, target value and sample label of each.
    roi_index:
        Per row of ``X``, the position of its ROI in ``roi_ids``.
    splitter, X, cv_groups, n_groups:
        The folds: a scikit-learn splitter (or ``"logo"``), what it splits, the fold group of
        every row and the number of groups.
    """
    warnings: list[str] = []
    if n_groups < 7:
        warnings.append("few_groups")
    ids = [str(roi_id) for roi_id in np.asarray(roi_ids)]
    fold_of = _fold_of(ids, roi_index, splitter, X, cv_groups)
    by_file: dict[str, list[str]] = {}
    for roi_id in ids:
        by_file.setdefault(dataset_of[roi_id], []).append(roi_id)
    for members in by_file.values():
        values = {float(value_of[roi_id]) for roi_id in members}
        if len(members) >= 2 and len(values) == 1 \
                and len({fold_of.get(roi_id) for roi_id in members}) > 1:
            warnings.append("one_level_per_file")
            break
    if sample_of is not None and _split_samples(fold_of, sample_of):
        warnings.append("sample_split")
    return warnings


def _fold_of(ids: Sequence[str], roi_index: np.ndarray, splitter: Any, X: np.ndarray,
             cv_groups: np.ndarray) -> dict[str, int]:
    """The fold that holds out each ROI."""
    folds = LeaveOneGroupOut() if isinstance(splitter, str) else splitter
    return {ids[int(position)]: fold
            for fold, (_train, test) in enumerate(folds.split(X, None, cv_groups))
            for position in np.unique(roi_index[test])}


def _split_samples(fold_of: Mapping[str, int], sample_of: Mapping[str, str | None]) -> list[str]:
    """The sample labels whose ROIs are held out in more than one fold."""
    folds: dict[str, set[int]] = {}
    for roi_id, fold in fold_of.items():
        label = sample_of.get(roi_id)
        if label:
            folds.setdefault(label, set()).add(fold)
    return [label for label, used in folds.items() if len(used) > 1]


def samples_split_by_folds(spec: FitSpec, roi_ids: Sequence[str],
                           rois: Mapping[str, TrainingROI]) -> list[str]:
    """The samples a stored fit held out in more than one fold, by the labels of today.

    From the stored folds, so it holds for models of every version and follows labels
    given or corrected after the fit (contract §7.4, ``sample_split``).
    """
    groups = np.asarray(spec.groups, dtype=np.int64)
    n_groups = int(np.unique(groups).size)
    if len(groups) != len(roi_ids) or n_groups < 2:
        return []
    ids = [str(roi_id) for roi_id in roi_ids]
    fold_of = _fold_of(ids, np.arange(len(ids)), _splitter(spec, n_groups),
                       np.zeros((len(ids), 1)), groups)
    return _split_samples(fold_of, {roi_id: rois[roi_id].sample for roi_id in ids
                                    if roi_id in rois})


def predicted_fold_warnings(*, roi_ids: Sequence[str], target_id: str,
                            rois: Mapping[str, TrainingROI],
                            target_assignments: Mapping[tuple[str, str], TargetAssignment],
                            fit_spec: FitSpec | Mapping[str, Any] | None = None,
                            cv: int | str | None = None) -> list[str]:
    """The fold warnings a fit of these ROIs would record, without fitting (§7.4).

    For the fit dialog and the readiness line: the same fold groups and folds
    as :func:`fit_model`, over ROIs instead of pixels. ROIs without a value
    for ``target_id`` are left out, as the fit leaves them out.

    Parameters
    ----------
    roi_ids, target_id:
        The ROIs and the target of the fit.
    rois, target_assignments:
        ROIs by id, and target values by ``(roi_id, target_id)``.
    fit_spec, cv:
        As for :meth:`enginir.Project.fit`.
    """
    from types import SimpleNamespace

    spec, _requested = resolve_fit_spec(cv, fit_spec)
    roi_ids = [roi_id for roi_id in roi_ids
               if (roi_id, target_id) in target_assignments and roi_id in rois
               and rois[roi_id].role == "calibration"]
    if len(roi_ids) < 2:
        return []
    subset: Any = SimpleNamespace(roi_ids=roi_ids, target_id=target_id,
                                  calibration_set_id="(not fitted)")
    try:
        groups = _resolved_groups(replace(spec, groups=()), subset, dict(rois),
                                  dict(target_assignments))
    except ValueError:
        return []
    n_groups = int(np.unique(groups).size)
    if n_groups < 2:
        return ["few_groups"]
    index = np.arange(len(roi_ids))
    return fold_warnings(
        roi_ids=np.asarray(roi_ids), roi_index=index, splitter=_splitter(spec, n_groups),
        X=np.zeros((len(roi_ids), 1)), cv_groups=np.asarray(groups),
        dataset_of={r: rois[r].dataset_id for r in roi_ids},
        value_of={r: float(target_assignments[(r, target_id)].value) for r in roi_ids},
        sample_of={r: rois[r].sample for r in roi_ids}, n_groups=n_groups)


def fold_warning_text(codes: Any) -> list[str]:
    """Plain words for stored or predicted fold warning codes (unknown codes as they are)."""
    if isinstance(codes, bytes):
        codes = codes.decode()
    if isinstance(codes, str):
        codes = [code for code in codes.split(",") if code]
    return [_FOLD_WARNING_TEXT.get(str(code), str(code)) for code in codes]


def _excluding(model: Any, spec: FitSpec, roi_index: np.ndarray) -> DModXExclusion:
    """``model`` with the DModX pixel exclusion of ``spec`` (contract §7.2)."""
    return DModXExclusion(model, roi_index=roi_index, level=spec.exclusion_level,
                          rounds=spec.exclusion_rounds,
                          max_fraction=spec.exclusion_max_fraction,
                          formula=spec.exclusion_formula)


#: The coverage metrics of a run without interval inputs: not defined (contract §5).
_NO_COVERAGE: dict[str, Any] = {"interval_coverage_pixel": float("nan"),
                                "interval_coverage_pixel_n": 0,
                                "interval_coverage_roi": float("nan"),
                                "interval_coverage_roi_n": 0}
#: ``artifact_refs/exclusion`` without DModX exclusion: empty, always written.
_NO_EXCLUSION: dict[str, Any] = {"roi_ids": np.array([], dtype=object),
                                 "counts": np.array([], dtype=np.int32),
                                 "pixel_indices": np.empty(0, dtype=np.uint32),
                                 "flagged_roi_ids": np.array([], dtype=object),
                                 "dcrit": float("nan")}


def _exclusion_artifact(exclusion: DModXExclusion, data: CalibrationSetData,
                        roi_ids: np.ndarray) -> dict[str, Any]:
    """The excluded pixels of the final model per ROI, as indices into its stored spectra."""
    listed: list[str] = []
    counts: list[int] = []
    indices: list[np.ndarray] = []
    for roi_id in data.calibration_set.roi_ids:
        rows = data.roi_slices.get(roi_id)
        if rows is None:
            continue
        local = np.flatnonzero(exclusion.excluded_[rows])
        if local.size == 0:
            continue
        drawn = None if data.pixel_indices is None else data.pixel_indices.get(roi_id)
        stored = local if drawn is None else np.asarray(drawn)[local]
        listed.append(roi_id)
        counts.append(int(local.size))
        indices.append(stored.astype(np.uint32))
    return {
        "roi_ids": np.array(listed, dtype=object),
        "counts": np.array(counts, dtype=np.int32),
        "pixel_indices": (np.concatenate(indices) if indices
                          else np.empty(0, dtype=np.uint32)),
        "flagged_roi_ids": np.array([str(roi_ids[r]) for r in exclusion.flagged_rois_],
                                    dtype=object),
        "dcrit": float(exclusion.dcrit_),
    }


def _with_default_scaling(model_type: str, hyperparameters: dict[str, Any]) -> dict[str, Any]:
    """Every run stores its scaling and algorithm (contract §7): defaults fill what is not given.

    Centered X, and for PLS unit-variance Y, the usual setting for spectra;
    kernel PLS, and for PCR the eigendecomposition of XᵀX.
    """
    if "scale" in hyperparameters:
        log_and_raise("The scale switch was removed; give x_scaling (and y_scaling for PLS)")
    defaults = ({"x_scaling": "center", "y_scaling": "uv", "algorithm": "kernel"}
                if model_type != "PCR" else {"x_scaling": "center", "algorithm": "gram"})
    return {**defaults, **hyperparameters}


#: The algorithms of engiNIR 1 that 2.0 no longer has, and what fits instead (contract §7).
REMOVED_ALGORITHMS = {"nipals": "kernel", "svd": "gram"}


def stored_hyperparameters(model_type: str, hyperparameters: Mapping[str, Any]) -> dict[str, Any]:
    """A stored model's hyperparameters as a refit uses them.

    An algorithm that engiNIR 2.0 no longer has (or none, a 1.5 model) becomes the current one,
    which gives the same model to floating-point precision (contract §7); options of
    NIPALS are left out.
    """
    values = {key: value for key, value in hyperparameters.items()
              if key not in ("max_iter", "tol")}
    algorithm = str(values.get("algorithm", ""))
    values["algorithm"] = REMOVED_ALGORITHMS.get(
        algorithm, algorithm or ("gram" if _model_type(model_type) == "PCR" else "kernel"))
    return values


def fold_groups(group_by: str, calibration_set: CalibrationSet, rois: dict[str, TrainingROI],
                target_assignments: dict[tuple[str, str], TargetAssignment]) -> np.ndarray:
    """Fold-group index of every ROI of ``calibration_set``, in ``roi_ids`` order (contract §4.1).

    ``"roi"``: every ROI is its own group, in sample-set order. ``"sample"``:
    ROIs with the same sample label form one group (an ROI without a label is
    its own group), ordered by the position of the group's first ROI.
    ``"target"``: ROIs with the same stored value of the calibration set's target
    form one group, ordered by value. Only equality of labels and the
    positions or values decide the groups, never the label text.
    """
    roi_ids = list(calibration_set.roi_ids)
    if group_by == "roi":
        return np.arange(len(roi_ids), dtype=np.int64)
    if group_by == "sample":
        keys: list[Any] = []
        for roi_id in roi_ids:
            roi = rois.get(roi_id)
            label = roi.sample if roi is not None else None
            keys.append(("sample", label) if label is not None else ("roi", roi_id))
        first: dict[Any, int] = {}
        for key in keys:
            first.setdefault(key, len(first))
        return np.array([first[key] for key in keys], dtype=np.int64)
    if group_by == "target":
        values = []
        for roi_id in roi_ids:
            assignment = target_assignments.get((roi_id, calibration_set.target_id))
            if assignment is None:
                log_and_raise("ROI '{}' has no value for target '{}'; it cannot be grouped by "
                              "target", roi_id, calibration_set.target_id)
            values.append(float(assignment.value))
        levels = sorted(set(values))
        index = {value: j for j, value in enumerate(levels)}
        return np.array([index[value] for value in values], dtype=np.int64)
    log_and_raise("Unknown fold grouping {!r}", group_by)


def _resolved_groups(spec: FitSpec, calibration_set: CalibrationSet, rois: dict[str, TrainingROI],
                     target_assignments: dict[tuple[str, str], TargetAssignment]) -> np.ndarray:
    """The groups the fit uses: those of ``spec`` (a refit), or computed from ``group_by``."""
    n_rois = len(calibration_set.roi_ids)
    if spec.groups:
        problem = fold_groups_problem(spec.groups, spec.group_by, n_rois)
        if problem is not None:
            log_and_raise("folds/groups of the fit specification cannot be used for calibration set "
                          "'{}': {}", calibration_set.calibration_set_id, problem)
        return np.asarray(spec.groups, dtype=np.int64)
    if spec.group_by == "sample":
        labels = [rois[roi_id].sample for roi_id in calibration_set.roi_ids if roi_id in rois]
        present = sorted({label for label in labels if label is not None})
        if not present:
            logger.warning("Folds grouped by sample, but no ROI of calibration set '{}' has a sample "
                           "label: every ROI is its own group", calibration_set.calibration_set_id)
        folded: dict[str, list[str]] = {}
        for label in present:
            folded.setdefault(label.casefold(), []).append(label)
        alike = [names for names in folded.values() if len(names) > 1]
        if alike:
            logger.warning("Sample labels that differ only in case form separate groups: {}; "
                           "if they are one sample, give them the same label", alike)
    return fold_groups(spec.group_by, calibration_set, rois, target_assignments)


def _splitter(spec: FitSpec, n_groups: int) -> Any:
    """The cross-validation splitter of the fold rule over fold groups (contract §4, §7.3)."""
    if spec.fold_rule == "round_robin":
        return RoundRobinGroups(spec.n_folds)
    if spec.fold_rule == "leave_one_group_out" or n_groups < spec.n_folds:
        return "logo"
    return GroupKFold(n_splits=spec.n_folds)  # the optional group_kfold rule (contract §4)


def aggregate_calibration_set_predictions(
    *,
    calibration_set_data: CalibrationSetData,
    y_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average pixel predictions per ROI.

    Parameters
    ----------
    calibration_set_data:
        The calibration set the predictions are of (:func:`build_calibration_set`).
    y_pred:
        A prediction per pixel, in its row order.

    Returns
    -------
    roi_ids, roi_y_true, roi_y_pred : numpy.ndarray
        See :func:`enginir.validation.aggregate_regression_predictions`.
    """
    return aggregate_regression_predictions(
        calibration_set_data.y, y_pred, calibration_set_data.groups,
        aggregation=calibration_set_data.calibration_set.roi_aggregation,
    )


def _model_type(model_type: str) -> str:
    normalized = str(model_type).strip().upper().replace("O-PLS", "OPLS")
    if normalized not in _ESTIMATORS:
        log_and_raise("Unsupported model type {!r}; use 'PLS', 'PCR' or 'O-PLS'", model_type,
                      depth=2)
    return normalized


def _preprocessing_state_entry(predictor: Any, recipe: PreprocessingRecipe) -> dict[str, Any]:
    state = fitted_preprocessing_state(predictor, recipe=recipe)
    return {"preprocessing_state": state} if state else {}


def _diagnostics_artifact(model: Any, wavelengths: np.ndarray, unit: str) -> dict[str, Any]:
    """Arrays for the diagnostics of a saved run (model-workspace diagnostics contract).

    Coefficients, loadings and calibration scores for every model; PLS adds the X
    weights and Y loadings, from which VIP can be computed without a refit.
    """
    names = (("coef_", "x_loadings_", "x_weights_", "y_loadings_", "x_scores_")
             if isinstance(model, PLSRegression) else ("coef_", "loadings_", "scores_"))
    artifact = {name: np.asarray(getattr(model, name), dtype=_WORKING_DTYPE) for name in names}
    return {**artifact, "wavelengths": np.asarray(wavelengths, dtype=_WORKING_DTYPE),
            "wavelength_unit": unit}


def roi_to_input_contract(
    raw_spectra: np.ndarray,
    *,
    roi: TrainingROI,
    dataset: DatasetRecord,
    reference_correction: ReferenceCorrection,
    snapshot: tuple[np.ndarray, np.ndarray] | None,
    input_contract: InputContract,
    stats: ReferenceCorrectionStats | None = None,
    pixels: np.ndarray | None = None,
) -> np.ndarray:
    """Convert one ROI's stored spectra to ``input_contract``, exactly as model fitting does.

    The dataset and correction ids must match the ROI's recorded ids.
    Reference corrections with reference spectra use ``snapshot``, the ROI's stored
    ``(dark, white)`` spectra per sensor row. ``pixels`` are the positions of
    ``raw_spectra`` among the ROI's pixels when they are not all of them. The fit and the
    viewer's ROI spectra both call this function.

    Parameters
    ----------
    raw_spectra:
        The ROI's stored spectra, or some of them (``pixels``).
    roi, dataset, reference_correction:
        The ROI with its own dataset and correction.
    input_contract:
        What the spectra are converted to.
    stats:
        Counts clipped values when given.
    """
    if roi.dataset_id != dataset.dataset_id:
        log_and_raise("ROI '{}' belongs to dataset '{}', received '{}'",
                      roi.roi_id, roi.dataset_id, dataset.dataset_id)
    if roi.reference_correction_id != reference_correction.reference_correction_id:
        log_and_raise("ROI '{}' was recorded with reference correction '{}', received '{}'",
                      roi.roi_id, roi.reference_correction_id,
                      reference_correction.reference_correction_id)
    check_input_contract_compatibility(dataset=dataset, reference_correction=reference_correction,
                                      input_contract=input_contract)
    layout: tuple[int, int] | None = None
    if reference_correction.dark_ref_data is not None:
        if snapshot is None:
            log_and_raise("ROI '{}' has no reference snapshot for reference correction '{}'", roi.roi_id,
                          reference_correction.reference_correction_id)
        dark, white = snapshot
        f0, f1, r0, r1 = roi.spatial_bounds
        n_frames, n_rows = f1 - f0 + 1, r1 - r0 + 1
        if dark.shape != (n_rows, raw_spectra.shape[1]) or white.shape != dark.shape:
            log_and_raise("ROI '{}' has references of shape {}, not one per sensor row, {}",
                          roi.roi_id, dark.shape, (n_rows, raw_spectra.shape[1]))
        if pixels is None:
            layout = (n_frames, n_rows)
        else:
            layout, rows = None, np.asarray(pixels) % n_rows
            dark, white = dark[rows], white[rows]
        reference_correction = replace(reference_correction, dark_ref_data=dark, white_ref_data=white)
    return transform_spectra_to_input_contract(
        raw_spectra, dataset=dataset, reference_correction=reference_correction, input_contract=input_contract,
        stats=stats, check_compatibility=False, spatial_shape=layout,
        per_spectrum_references=pixels is not None
        and reference_correction.dark_ref_data is not None)


@dataclass(frozen=True)
class RoiSpectrumSummary:
    """Pixel spectra of one ROI in a signal unit and preprocessing, summarized per band."""

    roi_id: str
    mean: np.ndarray
    p05: np.ndarray
    median: np.ndarray
    p95: np.ndarray


def roi_spectrum_summaries(
    project_path: str,
    rois: Sequence[TrainingROI],
    *,
    datasets: Mapping[str, DatasetRecord],
    reference_corrections: Mapping[str, ReferenceCorrection],
    signal_unit: str,
    recipe: PreprocessingRecipe | None = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> tuple[dict[str, RoiSpectrumSummary], dict[str, str]]:
    """Mean, median and 5–95 % spectra of each ROI as model fitting would see its pixels.

    Each ROI is converted with :func:`roi_to_input_contract` (its own
    reference correction and stored references) and preprocessed pixel by pixel with
    ``recipe``; pixels without data are left out. ``signal_unit="DN"`` shows the stored raw counts of every ROI
    that has them. Every ROI is preprocessed on its own wavelength axis. MSC and EMSC
    learn their reference here from the mean spectra of the ROIs with the same axis, as
    a calibration set has one axis (model fitting learns it from the calibration pixels).
    ROIs are read in small batches. For MSC and EMSC, a second pass reads
    the pixels that did not fit in the 64 MiB cache.

    Returns
    -------
    summaries : dict
        ``{roi_id: RoiSpectrumSummary}``.
    skipped : dict
        ``{roi_id: reason}`` for ROIs that cannot give ``signal_unit`` (for
        example raw-count ROIs asked for absorbance), or whose axis does not fit
        ``recipe`` while that of other ROIs does.

    Parameters
    ----------
    project_path, rois:
        The project file and the ROIs to read from it.
    datasets, reference_corrections:
        The project's objects by id.
    signal_unit:
        ``"Absorbance"``, ``"Reflectance"`` or ``"DN"``.
    recipe:
        Preprocessing; none by default.
    cancelled:
        Asked between the ROIs; ``True`` returns what there is.
    """
    summaries: dict[str, RoiSpectrumSummary] = {}
    skipped: dict[str, str] = {}
    for roi_id, pixels in roi_pixel_spectra(
            project_path, rois, skipped, datasets=datasets,
            reference_corrections=reference_corrections, signal_unit=signal_unit, recipe=recipe,
            cancelled=cancelled):
        p05, median, p95 = np.percentile(pixels, [5, 50, 95], axis=0)
        summaries[roi_id] = RoiSpectrumSummary(
            roi_id, pixels.mean(axis=0, dtype=np.float64).astype(_WORKING_DTYPE),
            p05.astype(_WORKING_DTYPE),
            median.astype(_WORKING_DTYPE), p95.astype(_WORKING_DTYPE))
        del pixels
    return summaries, skipped


def roi_pixel_spectra(
    project_path: str,
    rois: Sequence[TrainingROI],
    skipped: dict[str, str],
    *,
    datasets: Mapping[str, DatasetRecord],
    reference_corrections: Mapping[str, ReferenceCorrection],
    signal_unit: str,
    recipe: PreprocessingRecipe | None = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> Iterator[tuple[str, np.ndarray]]:
    """The corrected and preprocessed pixels ``(n_pixels, n_bands)`` of each ROI, one after
    the other, as :func:`roi_spectrum_summaries` describes; ``skipped`` receives the
    ROIs left out with the reason."""
    recipe = recipe or PreprocessingRecipe()
    by_id = {roi.roi_id: roi for roi in rois}
    domains: dict[str, InputContract | None] = {}
    for roi_id, roi in by_id.items():
        dataset, reference_correction = datasets[roi.dataset_id], reference_corrections[roi.reference_correction_id]
        reason = _signal_unit_unavailable(reference_correction, signal_unit)
        if reason:
            skipped[roi_id] = reason
            continue
        if signal_unit == "DN":  # raw counts as stored; no conversion
            domains[roi_id] = None
            continue
        try:
            domains[roi_id] = InputContract.for_training_data(
                dataset=dataset, reference_correction=reference_correction,
                required_signal_unit=signal_unit)
        except ValueError as exc:
            skipped[roi_id] = str(exc)
    if not domains:
        return

    def signals(replay: dict[str, np.ndarray] | None = None) -> Iterator[tuple[str, np.ndarray]]:
        # A window edit waits for the read in progress, so a batch stays short.
        readable = [by_id[key] for key in domains if key not in skipped
                    and (replay is None or key not in replay)]
        if replay:
            yield from replay.items()
            replay.clear()
        for batch in _roi_batches(readable):
            if cancelled():
                return
            raw = load_roi_spectra_batch(project_path, [roi.spectra_storage_key for roi in batch])
            with_refs = [
                roi.roi_id for roi in batch if signal_unit != "DN"
                and reference_corrections[roi.reference_correction_id].dark_ref_data is not None
            ]
            snapshots = dict(iter_roi_reference_spectra(project_path, with_refs)) if with_refs else {}
            for roi in batch:
                roi_id = roi.roi_id
                domain = domains[roi_id]
                values = raw.pop(roi.spectra_storage_key)
                snapshot = snapshots.pop(roi_id, None)
                kept = None
                empty = pixels_without_data(
                    values, ignore_value(datasets[roi.dataset_id].loader_metadata))
                if empty is not None:  # left out, as a prediction leaves them out
                    if empty.all():
                        skipped[roi_id] = "no pixel of the ROI has data"
                        continue
                    kept = np.flatnonzero(~empty)
                    values = values[kept]
                if domain is None:
                    yield roi_id, np.asarray(values, dtype=_WORKING_DTYPE)
                    continue
                try:
                    yield roi_id, roi_to_input_contract(
                        values, roi=roi, dataset=datasets[roi.dataset_id],
                        reference_correction=reference_corrections[roi.reference_correction_id],
                        snapshot=snapshot, input_contract=domain, pixels=kept)
                except ValueError as exc:
                    skipped[roi_id] = str(exc)

    cached: dict[str, np.ndarray] = {}
    axis_of = _axis_groups([by_id[roi_id] for roi_id in domains])
    steps: dict[int, list[Any]] = {}
    problems: dict[int, str] = {}
    for roi_id, axis in axis_of.items():
        if axis in steps or axis in problems:
            continue
        try:
            steps[axis] = recipe.in_unit(by_id[roi_id].wavelength_unit).build_steps(
                by_id[roi_id].wavelengths, signal_unit=signal_unit)
        except ValueError as exc:
            problems[axis] = str(exc)
    if not steps:
        raise InvalidInputError(next(iter(problems.values())))  # logged where it arose
    skipped.update({roi_id: problems[axis] for roi_id, axis in axis_of.items()
                    if axis in problems})
    if recipe.requires_fitting:
        # Learn one reference per axis across all readable ROIs. Cache a prefix in input order
        # so a typical selection needs only one read, even on a network drive.
        means: dict[int, list[np.ndarray]] = {}
        remaining = _SCATTER_CACHE_BYTES
        for roi_id, values in signals():
            means.setdefault(axis_of[roi_id], []).append(
                values.mean(axis=0, dtype=np.float64).astype(_WORKING_DTYPE))
            remaining -= values.nbytes
            if remaining >= 0:
                cached[roi_id] = values
            del values
        if not means or cancelled():
            return
        for axis, spectra in means.items():
            fitted = np.stack(spectra)
            for _name, step in steps[axis]:
                fitted = np.asarray(step.fit_transform(fitted), dtype=_WORKING_DTYPE)

    for roi_id, values in signals(cached):
        if cancelled():
            return
        yield roi_id, transform_preprocessing_steps(values, steps[axis_of[roi_id]])


def _axis_groups(rois: Sequence[TrainingROI]) -> dict[str, int]:
    """``{roi_id: number}``: equal numbers for ROIs that one calibration set can hold together,
    by the rule of its wavelength axis."""
    axes: list[SpectralAxis] = []
    groups: dict[str, int] = {}
    for roi in rois:
        axis = roi.axis
        group = next((number for number, known in enumerate(axes) if axis.same_as(known)), None)
        if group is None:
            group = len(axes)
            axes.append(axis)
        groups[roi.roi_id] = group
    return groups


#: Converted spectra retained while MSC and EMSC learn from the ROI means.
_SCATTER_CACHE_BYTES = 64 << 20


def _signal_unit_unavailable(reference_correction: ReferenceCorrection, unit: str) -> str:
    """Why ROIs with ``reference_correction`` cannot be shown in ``unit`` ("" if they can)."""
    if reference_correction.mode == "already_corrected":
        return "" if unit != "DN" else "already corrected data has no raw counts"
    if reference_correction.mode == "raw_dn" and unit != "DN":
        return f"raw counts without references cannot give {unit}"
    return ""


def _input_contract_matrix(
    project_path: str,
    plan: _TrainingPlan,
    target_assignments: dict[tuple[str, str], TargetAssignment],
    datasets: dict[str, DatasetRecord],
    reference_corrections: dict[str, ReferenceCorrection],
    *,
    retain_raw: bool = False,
) -> tuple[CalibrationSetData, np.ndarray, str]:
    """Draw and convert each ROI directly into its rows of the calibration matrix.

    The SHA-256 draw needs every stored pixel, but only the chosen ones need
    converting. The low-level stateful
    fit also returns those raw rows in its CalibrationSetData.
    """
    spec, selected, wavelengths = plan.spec, plan.selected, plan.wavelengths
    input_contract, calibration_set = plan.input_contract, plan.calibration_set
    preprocess = None if plan.recipe.requires_fitting else plan.recipe
    n_out = (wavelengths.size if preprocess is None
             else preprocess.output_wavelengths(wavelengths).size)
    n_rows = sum(plan.sizes)
    X_signal = np.empty((n_rows, n_out), dtype=_WORKING_DTYPE)
    slices: dict[str, slice] = {}
    start = 0
    for roi, size in zip(selected, plan.sizes, strict=True):
        slices[roi.roi_id] = slice(start, start + size)
        start += size

    retained = None
    if retain_raw:
        dtypes = load_roi_spectra_dtypes(project_path, (r.spectra_storage_key for r in selected))
        dtype = np.float32 if any(d.kind == "f" for d in dtypes.values()) else np.uint16
        retained = np.empty((n_rows, wavelengths.size), dtype=dtype)
    drawn: list[tuple[bytes, np.ndarray]] = []
    pixel_indices: dict[str, np.ndarray] = {}
    stats = ReferenceCorrectionStats()
    floating = False
    for i, batch in enumerate(_roi_batches(selected)):
        if i:
            stop_if_cancelled("the calibration spectra read")
        stored = load_roi_spectra_batch(project_path, (r.spectra_storage_key for r in batch))
        snapshots = iter_roi_reference_spectra(project_path, (r.roi_id for r in batch))
        for roi, (roi_id, snapshot) in zip(batch, snapshots, strict=True):
            rows = slices[roi_id]
            raw = stored.pop(roi.spectra_storage_key)
            if raw.shape != (roi.n_pixels, wavelengths.size):
                log_and_raise("ROI '{}' spectra have shape {}, expected ({}, {})", roi_id,
                              raw.shape, roi.n_pixels, wavelengths.size)
            floating |= raw.dtype.kind == "f"
            picked = None
            if spec.pixels_per_roi is not None:
                digest = roi_digest(raw)
                picked = draw_pixels(raw, spec.pixels_per_roi, spec.seed, digest=digest)
                drawn.append((digest, picked))
                pixel_indices[roi_id] = picked
                raw = raw[picked]
            check_calibration_pixels(roi.name or roi_id, raw,
                                     ignore_value(datasets[roi.dataset_id].loader_metadata))
            if retained is not None:
                retained[rows] = raw
            converted = roi_to_input_contract(
                raw, roi=roi, dataset=datasets[roi.dataset_id],
                reference_correction=reference_corrections[roi.reference_correction_id],
                snapshot=snapshot, input_contract=input_contract, stats=stats, pixels=picked)
            X_signal[rows] = (converted if preprocess is None else apply_preprocessing_recipe(
                converted, recipe=preprocess, wavelengths=wavelengths,
                signal_unit=input_contract.required_signal_unit))
            del raw, snapshot, converted
    if stats.clip_low_count or stats.clip_high_count or stats.near_zero_denominator_count:
        logger.warning("Conversion of calibration set '{}' clipped reflectance "
                       "values (clip_low={}, clip_high={}, near_zero_denominators={})",
                       calibration_set.calibration_set_id, stats.clip_low_count,
                       stats.clip_high_count, stats.near_zero_denominator_count)
    if drawn:
        logger.info("Drew {} pixels from each of {} ROIs (seed {})", spec.pixels_per_roi,
                    len(selected), spec.seed)
    if retained is None:
        retained = np.empty((n_rows, 0), dtype=np.float32 if floating else np.uint16)
    data = _sample_arrays(calibration_set, retained, wavelengths, slices, target_assignments,
                          pixel_indices or None)
    return data, X_signal, sample_checksum(drawn) if drawn else ""


__all__ = [
    "ModelResult",
    "CalibrationSetData",
    "RoiSpectrumSummary",
    "aggregate_calibration_set_predictions",
    "build_calibration_set",
    "fit_model",
    "plan_calibration_set",
    "roi_spectrum_summaries",
    "roi_to_input_contract",
    "stored_hyperparameters",
]

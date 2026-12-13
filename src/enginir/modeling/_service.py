"""Building sample sets and fitting model runs from project ROIs.

Modeling follows the fixed v3 semantics of :class:`~enginir.project.SampleSet`:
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

from enginir._checks import check_integer, log_and_raise
from enginir._logging import get_logger

from ..io.project_store import (
    iter_roi_reference_spectra,
    load_roi_spectra_batch,
    load_roi_spectra_dtypes,
    load_roi_spectra_matrix,
)
from ..models import PCR, PLSRegression
from ..models._gram import GRAM_CONDITION_LIMIT, GramStats, Moments, gram_condition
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
    ModelRun,
    SampleSet,
    SignalDomainContract,
    TargetAssignment,
    TrainingROI,
    check_signal_domain_compatibility,
    transform_spectra_to_signal_domain,
)
from ..project._fit_spec import FitSpec, fold_groups_problem
from . import _gram_fit
from ._cancel import FitCancelledError, cancellable, stop_if_cancelled
from ._components import component_curve, default_max, rank_limit, training_diagnostics
from ._exclusion import DModXExclusion
from ..project._ids import new_id, now_iso
from ..project._models import SAMPLE_SET_SEMANTICS, software_versions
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
_ESTIMATORS = {"PLS": PLSRegression, "PCR": PCR}


def _stop_if_cancelled(cancel: Callable[[], bool] | None, after: str) -> None:
    if cancel is not None and cancel():
        logger.info("Fit canceled after {}", after)
        raise FitCancelledError(f"The fit was canceled after {after}")


def _cancellable_fit(fit: Callable[..., Any]) -> Callable[..., Any]:
    """Poll ``cancel`` in the fold loops of ``fit`` too, not only between its steps."""
    @functools.wraps(fit)
    def wrapper(*args: Any, cancel: Callable[[], bool] | None = None, **kwargs: Any) -> Any:
        with cancellable(cancel):
            return fit(*args, cancel=cancel, **kwargs)
    return wrapper


@dataclass(slots=True)
class SampleSetData:
    """A sample set with its modeling arrays.

    Attributes
    ----------
    sample_set : SampleSet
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

    sample_set: SampleSet
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    wavelengths: np.ndarray
    roi_slices: dict[str, slice]
    pixel_indices: dict[str, np.ndarray] | None = None


@dataclass(slots=True)
class ModelRunResult:
    """Outcome of :func:`fit_model_run`.

    Attributes
    ----------
    model_run : ModelRun
        Run description with ROI-level ``metrics`` (``rmsecv``, ``r2``,
        ``bias``, ``rpd``, ``rpiq``) and pixel-level ``pixel_*`` metrics, the
        ``cv_spec`` and the saved ``artifact_refs``.
    estimator : object
        The final PLS or PCR model fitted on all pixels.
    predictor : object
        ``estimator`` combined with the fitted preprocessing; predicts
        signal-domain spectra.
    sample_set_data : SampleSetData
        Training data.
    pixel_y_true, pixel_y_pred : numpy.ndarray
        Reference values and cross-validated predictions per pixel (float32).
    roi_ids : numpy.ndarray
        ROI ids in order of first appearance.
    roi_y_true, roi_y_pred : numpy.ndarray
        Reference value and mean cross-validated prediction per ROI (float32).
    """

    model_run: ModelRun
    estimator: Any
    predictor: Any
    sample_set_data: SampleSetData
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


def plan_sample_set(
    *,
    rois: Mapping[str, TrainingROI],
    target_assignments: Mapping[tuple[str, str], TargetAssignment],
    target_id: str,
    preprocessing_recipe_id: str,
    roi_ids: list[str] | None = None,
    sample_set_id: str | None = None,
    created_at: str | None = None,
    target_name: str | None = None,
) -> SampleSet:
    """The sample set of the labelled ROIs of a target, without reading any spectra.

    Applies the same selection rules as :func:`build_sample_set`: ROIs
    without a value for the target are left out, and all ROIs must share
    one wavelength axis.

    Raises
    ------
    ValueError
        If an ROI id is unknown or repeated, no selected ROI has a target
        value, or the ROIs have different wavelength axes. Messages name the
        target by ``target_name`` when it is given, else by its id.
    """
    planned = _plan_sample_set(rois=rois, target_assignments=target_assignments,
                               target_id=target_id,
                               preprocessing_recipe_id=preprocessing_recipe_id, roi_ids=roi_ids,
                               sample_set_id=sample_set_id, created_at=created_at,
                               target_name=target_name)
    if isinstance(planned, str):
        log_and_raise("{}", planned)
    sample_set, unlabelled, switched = planned
    if switched:  # a stored sample set keeps its ROIs (sample-set contract §1)
        logger.warning("ROI(s) of the stored selection are now prediction ROIs and are used "
                       "as stored: {}", switched)
    if unlabelled:
        logger.warning("Skipping {} ROI(s) without a value for target '{}': {}",
                       len(unlabelled), target_id, unlabelled)
    return sample_set


def _plan_sample_set(
    *,
    rois: Mapping[str, TrainingROI],
    target_assignments: Mapping[tuple[str, str], TargetAssignment],
    target_id: str,
    preprocessing_recipe_id: str,
    roi_ids: list[str] | None,
    sample_set_id: str | None,
    created_at: str | None,
    target_name: str | None,
) -> tuple[SampleSet, list[str], list[str]] | str:
    """The selection rules of :func:`plan_sample_set`, without logging.

    Returns the sample set with the ids of the ROIs left out for lack of a value
    and the names of stored-selection ROIs that are prediction ROIs now, or the
    reason there is no sample set. The caller logs: a fit refuses and logs the
    reason; a readiness display only shows it (plan network-speed, P6).
    """
    target_label = target_name or target_id
    explicit = roi_ids is not None
    selected = ([roi_id for roi_id, roi in rois.items() if roi.job != "prediction"]
                if roi_ids is None else [str(roi_id) for roi_id in roi_ids])
    left_out = 0 if explicit else sum(
        1 for roi_id, roi in rois.items()
        if roi.job == "prediction" and (roi_id, target_id) in target_assignments)
    no_value = ("No calibration ROI has a value for target '{}' ({} prediction ROI(s) with a "
                "value left out)".format(target_label, left_out) if left_out else None)
    if not selected:
        if no_value:
            return no_value
        if not explicit and rois:
            return "Every ROI is a prediction ROI; a model needs calibration ROIs"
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
    switched = [roi.name for roi in labelled if roi.job == "prediction"] if explicit else []
    wavelengths = labelled[0].wavelengths
    for roi in labelled[1:]:
        if roi.wavelengths.shape != wavelengths.shape or not np.allclose(
            roi.wavelengths, wavelengths, atol=1e-6, rtol=0.0
        ):
            return "ROI '{}' has a different wavelength axis than ROI '{}'".format(
                roi.name, labelled[0].name)
    sample_set = SampleSet(
        sample_set_id=sample_set_id or new_id(),
        roi_ids=[roi.roi_id for roi in labelled],
        target_id=target_id,
        preprocessing_recipe_id=preprocessing_recipe_id,
        dataset_ids=list(dict.fromkeys(roi.dataset_id for roi in labelled)),
        created_at=created_at or now_iso(),
        **SAMPLE_SET_SEMANTICS,
    )
    return sample_set, unlabelled, switched


def build_sample_set(
    *,
    project_path: str,
    rois: dict[str, TrainingROI],
    target_assignments: dict[tuple[str, str], TargetAssignment],
    target_id: str,
    preprocessing_recipe_id: str,
    roi_ids: list[str] | None = None,
    sample_set_id: str | None = None,
    created_at: str | None = None,
) -> SampleSetData:
    """Collect the labelled ROIs of a target into a sample set and read their spectra.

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
    sample_set_id, created_at:
        Id and timestamp of the new sample set (generated by default).

    Returns
    -------
    SampleSetData

    Raises
    ------
    ValueError
        If an ROI id is unknown or repeated, no selected ROI has a target
        value, or the ROIs have different wavelength axes.
    """
    sample_set = plan_sample_set(rois=rois, target_assignments=target_assignments,
                                 target_id=target_id,
                                 preprocessing_recipe_id=preprocessing_recipe_id,
                                 roi_ids=roi_ids, sample_set_id=sample_set_id,
                                 created_at=created_at)
    labelled = [(rois[roi_id], target_assignments[(roi_id, target_id)])
                for roi_id in sample_set.roi_ids]
    wavelengths = labelled[0][0].wavelengths.astype(np.float32)

    X, rows = load_roi_spectra_matrix(
        project_path, [roi.spectra_storage_key for roi, _ in labelled], n_bands=wavelengths.size
    )
    y = np.empty(X.shape[0], dtype=_WORKING_DTYPE)
    groups = np.empty(X.shape[0], dtype=object)
    roi_slices: dict[str, slice] = {}
    for roi, assignment in labelled:
        roi_rows = rows[roi.spectra_storage_key]
        y[roi_rows] = assignment.value
        groups[roi_rows] = roi.roi_id
        roi_slices[roi.roi_id] = roi_rows

    logger.info("Built calibration set '{}' for target '{}': {} ROIs, {} pixels",
                sample_set.sample_set_id, target_id, len(labelled), X.shape[0])
    return SampleSetData(sample_set, X, y, groups, wavelengths, roi_slices)


@dataclass(frozen=True)
class _TrainingData:
    """The training matrix and fold scheme of a sample set, as a fit prepares them."""

    spec: FitSpec
    requested: Any
    signal_domain: SignalDomainContract
    data: SampleSetData
    X_signal: np.ndarray
    n_fold_groups: int
    roi_ids_present: np.ndarray
    roi_index: np.ndarray
    cv_groups: np.ndarray
    splitter: Any


def _training_data(
    *,
    project_path: str,
    sample_set: SampleSet,
    datasets: dict[str, DatasetRecord],
    reference_corrections: dict[str, ReferenceCorrection],
    rois: dict[str, TrainingROI],
    target_assignments: dict[tuple[str, str], TargetAssignment],
    recipes: dict[str, dict[str, Any]],
    signal_domains: dict[str, SignalDomainContract],
    signal_domain_id: str,
    cv: int | str | None,
    fit_spec: FitSpec | Mapping[str, Any] | None,
    recipe: PreprocessingRecipe | None = None,
) -> _TrainingData:
    """Resolve the fit specification and build the signal-domain matrix and folds.

    Shared by :func:`fit_model_run` and the band proposal, so both see the same
    pixels, signal domain and fold groups. With a stateless ``recipe``, every
    ROI is converted and preprocessed in turn into one float32 matrix
    (``X_signal`` then holds the preprocessed spectra), and the raw matrix is
    released afterwards: ``data.X`` keeps its rows but no columns.
    """
    spec, requested = resolve_fit_spec(cv, fit_spec)
    if sample_set.preprocessing_recipe_id not in recipes:
        log_and_raise("Calibration set '{}' references the unknown recipe '{}'",
                      sample_set.sample_set_id, sample_set.preprocessing_recipe_id)
    if signal_domain_id not in signal_domains:
        log_and_raise("Unknown input contract '{}'", signal_domain_id)
    signal_domain = signal_domains[signal_domain_id]
    _check_fit_spec_feasible(spec, sample_set, rois)
    groups = _resolved_groups(spec, sample_set, rois, target_assignments)
    n_fold_groups = int(np.unique(groups).size)
    if n_fold_groups < 2:
        log_and_raise("Cross-validation needs at least 2 fold groups; grouping the {} ROIs of "
                      "calibration set '{}' by {} gives {}", len(sample_set.roi_ids),
                      sample_set.sample_set_id, spec.group_by, n_fold_groups)
    spec = spec.with_groups(groups)

    data = build_sample_set(
        project_path=project_path,
        rois=rois,
        target_assignments=target_assignments,
        target_id=sample_set.target_id,
        preprocessing_recipe_id=sample_set.preprocessing_recipe_id,
        roi_ids=sample_set.roi_ids,
        sample_set_id=sample_set.sample_set_id,
        created_at=sample_set.created_at,
    )
    unlabelled = [roi_id for roi_id in sample_set.roi_ids if roi_id not in data.roi_slices]
    if unlabelled:
        log_and_raise("Calibration set '{}' includes ROI(s) without a value for target '{}': {}; "
                      "build a new calibration set", sample_set.sample_set_id, sample_set.target_id,
                      unlabelled)
    if signal_domain.wavelengths.shape != data.wavelengths.shape or not np.allclose(
        signal_domain.wavelengths, data.wavelengths, atol=1e-6, rtol=0.0
    ):
        if not _relabelled_by_a_table(signal_domain, data.wavelengths, sample_set, datasets):
            log_and_raise("Input contract '{}' has a different wavelength axis than calibration "
                          "set '{}'", signal_domain_id, sample_set.sample_set_id)
        # Set Wavelengths gave the datasets nm after the fit; the pixels are the same, so the
        # model is fitted on its own band-number axis again (and its band ranges keep holding).
        logger.warning("The datasets of calibration set '{}' got wavelengths from a table after "
                       "input contract '{}' was made; fitting on its band numbers",
                       sample_set.sample_set_id, signal_domain_id)
        data = replace(data, wavelengths=np.asarray(signal_domain.wavelengths,
                                                    dtype=data.wavelengths.dtype))
    data, checksum = _pixel_sample(data, spec, project_path, rois)
    spec = spec.with_checksum(checksum)
    preprocess = None
    if recipe is not None and not recipe.requires_fitting:
        wavelengths, unit = data.wavelengths, signal_domain.required_signal_unit
        preprocess = (recipe.output_wavelengths(wavelengths).size,
                      lambda rows: apply_preprocessing_recipe(rows, recipe=recipe,
                                                              wavelengths=wavelengths,
                                                              signal_unit=unit))
    X_signal = _signal_domain_matrix(project_path, data, datasets, reference_corrections, rois,
                                     signal_domain, preprocess=preprocess)
    if preprocess is not None:  # the raw spectra stay in the project file
        data = replace(data, X=np.empty((data.X.shape[0], 0), dtype=data.X.dtype))

    # ROI ids are random, so the splitter gets each ROI's fold-group index
    # (its position in the sample set with group_by "roi") instead: folds
    # follow the recorded ROI order or target values and are the same
    # whenever the analysis is repeated (contract §4.1).
    roi_ids_present, roi_index = np.unique(data.groups, return_inverse=True)
    group_of = {roi_id: int(groups[i]) for i, roi_id in enumerate(sample_set.roi_ids)}
    cv_groups = np.array([group_of[roi_id] for roi_id in roi_ids_present])[roi_index]
    splitter = _splitter(spec, n_fold_groups)
    return _TrainingData(spec=spec, requested=requested, signal_domain=signal_domain,
                         data=data, X_signal=X_signal, n_fold_groups=n_fold_groups,
                         roi_ids_present=roi_ids_present, roi_index=roi_index,
                         cv_groups=cv_groups, splitter=splitter)


def _relabelled_by_a_table(signal_domain: SignalDomainContract, wavelengths: np.ndarray,
                           sample_set: SampleSet, datasets: Mapping[str, DatasetRecord]) -> bool:
    """Whether ``wavelengths`` differ from the contract's axis only by Set Wavelengths: the
    contract has band numbers of the same count and every dataset of the set has a table."""
    from ..io.wavelength_tables import is_band_numbers

    return (signal_domain.wavelengths.shape == wavelengths.shape
            and is_band_numbers(signal_domain.wavelengths)
            and all(dataset_id in datasets and bool(datasets[dataset_id].wavelength_table)
                    for dataset_id in sample_set.dataset_ids))


@_cancellable_fit
def fit_model_run(
    *,
    project_path: str,
    sample_set: SampleSet,
    datasets: dict[str, DatasetRecord],
    reference_corrections: dict[str, ReferenceCorrection],
    rois: dict[str, TrainingROI],
    target_assignments: dict[tuple[str, str], TargetAssignment],
    recipes: dict[str, dict[str, Any]],
    signal_domains: dict[str, SignalDomainContract],
    signal_domain_id: str,
    model_type: str,
    hyperparameters: dict[str, Any] | None = None,
    cv: int | str | None = None,
    fit_spec: FitSpec | Mapping[str, Any] | None = None,
    model_run_id: str | None = None,
    created_at: str | None = None,
    target_name: str | None = None,
    cancel: Callable[[], bool] | None = None,
) -> ModelRunResult:
    """Cross-validate and fit a PLS or PCR model on a sample set.

    The ROI spectra (all pixels, or the pixels drawn by the fit
    specification) are converted to the signal domain (with each ROI's
    calibration), cross-validated with ROI groups, and a final model is
    fitted on all of them. A recipe without MSC/EMSC works spectrum by spectrum
    and is applied once beforehand. A recipe with MSC or EMSC runs completely
    inside every training fold, so that their references are fitted on
    training pixels only.

    Parameters
    ----------
    project_path:
        Project file with the ROI spectra and reference snapshots.
    sample_set:
        Sample set to fit.
    datasets, reference_corrections, rois, target_assignments, recipes, signal_domains:
        Project objects by id (as in :class:`~enginir.project.ProjectWorkspace`).
    signal_domain_id:
        Signal domain of the training spectra; its wavelengths must match
        the sample set.
    model_type:
        ``"PLS"`` or ``"PCR"``.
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
        (``sample-set-model-run-contract_v3.md`` §7). The stored run gets the
        complete specification with the checksum of its pixel subsample.
        Folds follow the order of the ROIs in the sample set and the pixel
        sample depends only on the seed and the ROI spectra, so repeating
        the analysis gives the same folds and metrics.
    model_run_id, created_at:
        Id and timestamp of the new model run (generated by default).
    target_name:
        Name stored with the model output (default: the target id).
    cancel:
        Polled between the steps of the fit (the spectra read, the component
        curve, the cross-validation, the final fit); returning ``True`` stops
        it with :class:`FitCancelledError`. Nothing is written either way.

    Returns
    -------
    ModelRunResult

    Raises
    ------
    ValueError
        If the inputs are inconsistent, ``cv`` is not ROI-grouped, or the
        model type is unknown.
    FitCancelledError
        If ``cancel`` returned ``True``.
    """
    model_type = _model_type(model_type)
    resolve_fit_spec(cv, fit_spec)  # refuse an unusable cv before reading anything
    stored_recipe = recipes.get(sample_set.preprocessing_recipe_id)
    prepared = _training_data(
        project_path=project_path, sample_set=sample_set, datasets=datasets,
        reference_corrections=reference_corrections, rois=rois, target_assignments=target_assignments,
        recipes=recipes, signal_domains=signal_domains, signal_domain_id=signal_domain_id,
        cv=cv, fit_spec=fit_spec,
        recipe=None if stored_recipe is None else PreprocessingRecipe.from_dict(stored_recipe))
    _stop_if_cancelled(cancel, "reading the spectra")
    spec, requested, signal_domain = prepared.spec, prepared.requested, prepared.signal_domain
    data, n_fold_groups = prepared.data, prepared.n_fold_groups
    roi_ids_present, roi_index = prepared.roi_ids_present, prepared.roi_index
    cv_groups, splitter = prepared.cv_groups, prepared.splitter
    recipe = PreprocessingRecipe.from_dict(recipes[sample_set.preprocessing_recipe_id])
    signal_unit = signal_domain.required_signal_unit  # AsLS direction (schema contract §4)
    model_wavelengths = recipe.output_wavelengths(data.wavelengths)
    hyperparameters = _with_default_scaling(model_type, dict(hyperparameters or {}))
    # Stateless recipes were applied ROI by ROI (X_signal holds the preprocessed spectra);
    # MSC/EMSC must be fitted inside each fold, so X_cv is the signal-domain matrix then.
    X_cv = prepared.X_signal
    del prepared

    def model_with(params: dict[str, Any]) -> Any:
        estimator = _ESTIMATORS[model_type](**params)
        if recipe.requires_fitting:
            return make_model_pipeline(recipe=recipe, wavelengths=data.wavelengths,
                                       estimator=estimator, signal_unit=signal_unit)
        return estimator

    # The component curve (contract §7.4): A_max components per fold, once.
    spec, hyperparameters, a_max = _components_request(spec, hyperparameters, model_type,
                                                       X_cv, cv_groups, splitter, n_fold_groups,
                                                       n_variables=model_wavelengths.size)
    lay = _gram_fit.layout(roi_index, cv_groups)
    stats: GramStats | None = None
    if model_type == "PCR" and hyperparameters.get("algorithm") == "auto":
        # The guard is decided once for the run, on the whole calibration set (contract §7).
        if recipe.requires_fitting:
            whole = apply_preprocessing_recipe(X_cv, recipe=recipe, wavelengths=data.wavelengths,
                                               signal_unit=signal_unit)
            moments = GramStats.from_rows(whole, data.y).moments()
            del whole
        else:
            stats = _gram_fit.build_stats(X_cv, data.y, lay)
            moments = stats.moments()
        hyperparameters["algorithm"] = _pcr_algorithm(moments, a_max,
                                                      str(hyperparameters["x_scaling"]))
    # Fits on statistics: a recipe fitted per pixel and a kernel or gram model;
    # MSC/EMSC and NIPALS/SVD take the pipeline path.
    on_statistics = (not recipe.requires_fitting
                     and hyperparameters.get("algorithm") in ("kernel", "gram"))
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
            lambda n: _ESTIMATORS[model_type](**{**base_params, "n_components": n}), stats,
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
        roi_ids=roi_ids_present, roi_index=roi_index, splitter=splitter, X=X_cv,
        cv_groups=cv_groups,
        dataset_of={str(r): rois[str(r)].dataset_id for r in np.asarray(roi_ids_present)},
        value_of={str(r): float(target_assignments[(str(r), sample_set.target_id)].value)
                  for r in np.asarray(roi_ids_present)},
        n_groups=n_fold_groups)
    if cv_warnings:
        logger.warning("Cross-validation of calibration set '{}' is likely optimistic: {}",
                       sample_set.sample_set_id, "; ".join(fold_warning_text(cv_warnings)))
    n_chosen = int(hyperparameters["n_components"])
    chosen_params = dict(hyperparameters)

    def make_chosen(n: int) -> Any:
        return _ESTIMATORS[model_type](**{**chosen_params, "n_components": n})

    def excluding_on_statistics(blocks: np.ndarray | None) -> _gram_fit.GramExclusion:
        sums = stats if stats is not None else _gram_fit.build_stats(X_cv, data.y, lay)
        return _gram_fit.exclude(make_chosen, n_chosen, sums, X_cv, data.y, lay, blocks,
                                 level=spec.exclusion_level, rounds=spec.exclusion_rounds,
                                 max_fraction=spec.exclusion_max_fraction,
                                 formula=spec.exclusion_formula)

    if on_statistics and curve_result is not None:
        if spec.exclusion == "dmodx":
            # Inside every fold, on that fold's training pixels only (contract §7.2).
            coefficients = []
            for fold in fold_list:
                stop_if_cancelled("the cross-validation")
                coefficients.append(_gram_fit.model_coefficients(
                    excluding_on_statistics(fold.train_blocks).estimator_))
        else:  # without exclusion the fold models of the curve, cut to A components
            coefficients = [_gram_fit.model_coefficients(model, n_chosen)
                            for model in curve_result.fold_models]
        cv_result = {"y_pred": _gram_fit.held_out_predictions(X_cv, lay, fold_list,
                                                              coefficients),
                     "cv_scheme": curve_scheme}
    elif spec.exclusion == "dmodx":
        # Inside every fold, on that fold's training pixels only (contract §7.2).
        cv_result = cross_validate(_excluding(model_with(hyperparameters), spec, roi_index),
                                   X_cv, data.y, cv=splitter, groups=cv_groups)
    else:  # without exclusion the curve's column A is the run's cross-validation
        cv_result = {"y_pred": curve_predictions[:, n_chosen - 1], "cv_scheme": curve_scheme}
    pixel_y_pred = np.asarray(cv_result["y_pred"], dtype=_WORKING_DTYPE)
    roi_ids, roi_y_true, roi_y_pred = aggregate_regression_predictions(
        data.y, pixel_y_pred, data.groups, aggregation=sample_set.roi_aggregation
    )
    roi_y_true = roi_y_true.astype(_WORKING_DTYPE)
    roi_y_pred = roi_y_pred.astype(_WORKING_DTYPE)
    _stop_if_cancelled(cancel, "the cross-validation")

    estimator = _ESTIMATORS[model_type](**hyperparameters)
    exclusion: Any = None
    if on_statistics and stats is not None:
        if spec.exclusion == "dmodx":
            exclusion = excluding_on_statistics(None)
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
    n_excluded = 0 if exclusion is None else int(exclusion.excluded_.sum())
    kept = (np.ones(X_cv.shape[0], dtype=bool) if exclusion is None
            else ~np.asarray(exclusion.excluded_))
    y_divisor = (float(np.asarray(estimator.y_std_).reshape(-1)[0])
                 if isinstance(estimator, PLSRegression)
                 else float(np.std(np.asarray(data.y)[kept], ddof=1)) or 1.0)
    fit_metrics, training, projection, scores = training_diagnostics(
        predictor if recipe.requires_fitting else estimator, X_cv, data.y, kept, roi_index,
        y_divisor=y_divisor, with_scores=True)
    if on_statistics:  # the stored training scores: the pass computed them
        setattr(estimator, "x_scores_" if isinstance(estimator, PLSRegression) else "scores_",
                scores[kept])
    # Per-ROI shares follow cv_outputs/roi_ids (they are computed in roi_ids_present order).
    position = {str(roi_id): i for i, roi_id in enumerate(np.asarray(roi_ids_present))}
    order = [position[str(roi_id)] for roi_id in np.asarray(roi_ids)]
    for key in ("roi_share_above_dcrit", "roi_share_above_t2crit", "roi_scores",
                "roi_score_pixels"):
        if key in training:
            training[key] = np.asarray(training[key])[order]
    # How often the held-out predictions fall inside their 0.95 intervals (§5).
    intervals = interval_inputs({**fit_metrics, "n_rois": int(roi_ids.size)}, projection,
                                training.get("roi_scores"))
    coverage = (_NO_COVERAGE if intervals is None else interval_coverage(
        intervals, pixel_y_true=data.y, pixel_y_cv=pixel_y_pred,
        pixel_t2=training.get("t2"), pixel_dmodx=training.get("dmodx"),
        roi_y_true=roi_y_true, roi_y_cv=roi_y_pred, roi_scores=training.get("roi_scores")))

    model_run = ModelRun(
        model_run_id=model_run_id or new_id(),
        sample_set_id=sample_set.sample_set_id,
        signal_domain_id=signal_domain_id,
        model_type=model_type,
        hyperparameters=hyperparameters,
        cv_spec={
            **cv_result["cv_scheme"],
            "requested": requested,
            "n_groups": n_fold_groups,
            "warnings": ",".join(cv_warnings),
            **{key: SAMPLE_SET_SEMANTICS[key] for key in
               ("grouping_unit", "validation_unit", "reporting_level", "roi_aggregation")},
        },
        metrics={
            "rmsecv": rmsecv(roi_y_true, roi_y_pred),
            "r2": r2_score(roi_y_true, roi_y_pred),
            "bias": bias(roi_y_true, roi_y_pred),
            "rpd": rpd(roi_y_true, roi_y_pred),
            "rpiq": rpiq(roi_y_true, roi_y_pred),
            "primary_reporting_level": sample_set.reporting_level,
            "primary_roi_aggregation": sample_set.roi_aggregation,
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
                "target_names": [target_name or sample_set.target_id],
                "coef_": np.asarray(estimator.coef_, dtype=_WORKING_DTYPE),
                "intercept_": np.atleast_1d(np.asarray(estimator.intercept_, _WORKING_DTYPE)),
                **_preprocessing_state_entry(predictor, recipe),
                **projection,
            },
            "diagnostics": {**_diagnostics_artifact(estimator, model_wavelengths), **training},
            "component_curve": curve,
            "cv_outputs": {"roi_ids": roi_ids, "y_true_roi": roi_y_true,
                           "y_pred_roi": roi_y_pred},
            "exclusion": (_NO_EXCLUSION if exclusion is None
                          else _exclusion_artifact(exclusion, data, roi_ids_present)),
        },
        created_at=created_at or now_iso(),
        fit_spec=spec.to_dict(),
        software=software_versions(),
    )
    logger.info("Fitted model '{}' ({}) on calibration set '{}': {} ROIs, {} pixels, RMSECV (per ROI) {:.4g}",
                model_run.model_run_id, model_type, sample_set.sample_set_id, roi_ids.size,
                data.X.shape[0], model_run.metrics["rmsecv"])
    return ModelRunResult(
        model_run=model_run,
        estimator=estimator,
        predictor=predictor,
        sample_set_data=data,
        pixel_y_true=data.y,
        pixel_y_pred=pixel_y_pred,
        roi_ids=roi_ids,
        roi_y_true=roi_y_true,
        roi_y_pred=roi_y_pred,
    )


def _pcr_algorithm(moments: Moments, a_max: int, x_scaling: str) -> str:
    """PCR's ``auto``: ``gram`` when σ_Amax / σ₁ ≥ 10⁻⁶ on the whole calibration set (§7)."""
    condition = gram_condition(moments, a_max, x_scaling)
    if condition >= GRAM_CONDITION_LIMIT:
        return "gram"
    logger.info("PCR uses the full SVD: σ_{}/σ₁ = {:.2g} is below {:g}", a_max, condition,
                GRAM_CONDITION_LIMIT)
    return "svd"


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


def _check_fit_spec_feasible(spec: FitSpec, sample_set: SampleSet,
                             rois: dict[str, TrainingROI]) -> None:
    """Block a fit whose specification cannot be met, before any spectra are read."""
    if len(sample_set.roi_ids) < 2:
        log_and_raise("A model needs at least 2 ROIs for cross-validation, calibration set '{}' has {}",
                      sample_set.sample_set_id, len(sample_set.roi_ids))
    if spec.pixels_per_roi is not None:
        known = [rois[roi_id] for roi_id in sample_set.roi_ids if roi_id in rois]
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


def _components_request(spec: FitSpec, hyperparameters: dict[str, Any], model_type: str,
                        X: np.ndarray, cv_groups: np.ndarray, splitter: Any,
                        n_groups: int, *, n_variables: int) -> tuple[FitSpec, dict[str, Any], int]:
    """Resolve ``n_components`` ("auto" or a number), the rule and A_max (contract §7, §7.4).

    ``n_variables`` is the model's band count (the recipe's output axis; ``X``
    still has every band when MSC or EMSC is fitted inside the folds).
    """
    requested = hyperparameters.get("n_components",
                                    _ESTIMATORS[model_type]().get_params()["n_components"])
    auto = isinstance(requested, str)
    if auto and requested != "auto":
        log_and_raise("n_components must be a number or 'auto', got {!r}", requested)
    folds = (LeaveOneGroupOut() if isinstance(splitter, str) else splitter)
    sizes = [len(train) for train, _test in folds.split(X, None, cv_groups)] + [X.shape[0]]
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
}


def fold_warnings(*, roi_ids: Any, roi_index: np.ndarray, splitter: Any, X: np.ndarray,
                  cv_groups: np.ndarray, dataset_of: Mapping[str, str],
                  value_of: Mapping[str, float], n_groups: int) -> list[str]:
    """Conditions that make the cross-validation optimistic (contract §7.4, fold warnings).

    ``few_groups``: fewer than 7 fold groups. ``one_level_per_file``: some
    data file has at least 2 ROIs that share one target value and are held
    out in more than one fold, so held-out ROIs have ROIs of their own data
    file in training.
    """
    warnings: list[str] = []
    if n_groups < 7:
        warnings.append("few_groups")
    folds = LeaveOneGroupOut() if isinstance(splitter, str) else splitter
    fold_of: dict[str, int] = {}
    ids = [str(roi_id) for roi_id in np.asarray(roi_ids)]
    for fold, (_train, test) in enumerate(folds.split(X, None, cv_groups)):
        for position in np.unique(roi_index[test]):
            fold_of[ids[int(position)]] = fold
    by_file: dict[str, list[str]] = {}
    for roi_id in ids:
        by_file.setdefault(dataset_of[roi_id], []).append(roi_id)
    for members in by_file.values():
        values = {float(value_of[roi_id]) for roi_id in members}
        if len(members) >= 2 and len(values) == 1 \
                and len({fold_of.get(roi_id) for roi_id in members}) > 1:
            warnings.append("one_level_per_file")
            break
    return warnings


def predicted_fold_warnings(*, roi_ids: Sequence[str], target_id: str,
                            rois: Mapping[str, TrainingROI],
                            target_assignments: Mapping[tuple[str, str], TargetAssignment],
                            fit_spec: FitSpec | Mapping[str, Any] | None = None,
                            cv: int | str | None = None) -> list[str]:
    """The fold warnings a fit of these ROIs would record, without fitting (§7.4).

    For the fit dialog and the readiness line: the same fold groups and folds
    as :func:`fit_model_run`, over ROIs instead of pixels. ROIs without a value
    for ``target_id`` are left out, as the fit leaves them out.
    """
    from types import SimpleNamespace

    spec, _requested = resolve_fit_spec(cv, fit_spec)
    roi_ids = [roi_id for roi_id in roi_ids
               if (roi_id, target_id) in target_assignments and roi_id in rois
               and rois[roi_id].job != "prediction"]
    if len(roi_ids) < 2:
        return []
    subset: Any = SimpleNamespace(roi_ids=roi_ids, target_id=target_id,
                                  sample_set_id="(not fitted)")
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
        n_groups=n_groups)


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


def _exclusion_artifact(exclusion: DModXExclusion, data: SampleSetData,
                        roi_ids_present: np.ndarray) -> dict[str, Any]:
    """The excluded pixels of the final model per ROI, as indices into its stored spectra."""
    listed: list[str] = []
    counts: list[int] = []
    indices: list[np.ndarray] = []
    for roi_id in data.sample_set.roi_ids:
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
        "flagged_roi_ids": np.array([str(roi_ids_present[r]) for r in exclusion.flagged_rois_],
                                    dtype=object),
        "dcrit": float(exclusion.dcrit_),
    }


def _with_default_scaling(model_type: str, hyperparameters: dict[str, Any]) -> dict[str, Any]:
    """Every run stores its scaling and algorithm (contract §7): defaults fill what is not given.

    Centered X, and for PLS unit-variance Y, the usual setting for spectra;
    kernel PLS, and for PCR ``auto`` (resolved to ``gram`` or ``svd`` by the fit).
    """
    if "scale" in hyperparameters:
        log_and_raise("The scale switch was removed; give x_scaling (and y_scaling for PLS)")
    defaults = ({"x_scaling": "center", "y_scaling": "uv", "algorithm": "kernel"}
                if model_type == "PLS" else {"x_scaling": "center", "algorithm": "auto"})
    return {**defaults, **hyperparameters}


#: What a stored model without ``algorithm`` (a 1.5 model) was fitted with (contract §7).
STORED_ALGORITHM_DEFAULTS = {"PLS": "nipals", "PCR": "svd"}


def stored_hyperparameters(model_type: str, hyperparameters: Mapping[str, Any]) -> dict[str, Any]:
    """A stored model's hyperparameters with its algorithm (missing reads nipals or svd).

    A refit and "Fit Again" use them, so they run the algorithm the model was
    fitted with (sample-set-model-run contract §7).
    """
    values = dict(hyperparameters)
    default = STORED_ALGORITHM_DEFAULTS.get(_model_type(model_type))
    if default is not None:
        values.setdefault("algorithm", default)
    return values


def fold_groups(group_by: str, sample_set: SampleSet, rois: dict[str, TrainingROI],
                target_assignments: dict[tuple[str, str], TargetAssignment]) -> np.ndarray:
    """Fold-group index of every ROI of ``sample_set``, in ``roi_ids`` order (contract §4.1).

    ``"roi"``: every ROI is its own group, in sample-set order. ``"sample"``:
    ROIs with the same sample label form one group (an ROI without a label is
    its own group), ordered by the position of the group's first ROI.
    ``"target"``: ROIs with the same stored value of the sample set's target
    form one group, ordered by value. Only equality of labels and the
    positions or values decide the groups, never the label text.
    """
    roi_ids = list(sample_set.roi_ids)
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
            assignment = target_assignments.get((roi_id, sample_set.target_id))
            if assignment is None:
                log_and_raise("ROI '{}' has no value for target '{}'; it cannot be grouped by "
                              "target", roi_id, sample_set.target_id)
            values.append(float(assignment.value))
        levels = sorted(set(values))
        index = {value: j for j, value in enumerate(levels)}
        return np.array([index[value] for value in values], dtype=np.int64)
    log_and_raise("Unknown fold grouping {!r}", group_by)


def _resolved_groups(spec: FitSpec, sample_set: SampleSet, rois: dict[str, TrainingROI],
                     target_assignments: dict[tuple[str, str], TargetAssignment]) -> np.ndarray:
    """The groups the fit uses: those of ``spec`` (a refit), or computed from ``group_by``."""
    n_rois = len(sample_set.roi_ids)
    if spec.groups:
        problem = fold_groups_problem(spec.groups, spec.group_by, n_rois)
        if problem is not None:
            log_and_raise("folds/groups of the fit specification cannot be used for calibration set "
                          "'{}': {}", sample_set.sample_set_id, problem)
        return np.asarray(spec.groups, dtype=np.int64)
    if spec.group_by == "sample":
        labels = [rois[roi_id].sample for roi_id in sample_set.roi_ids if roi_id in rois]
        present = sorted({label for label in labels if label is not None})
        if not present:
            logger.warning("Folds grouped by sample, but no ROI of calibration set '{}' has a sample "
                           "label: every ROI is its own group", sample_set.sample_set_id)
        folded: dict[str, list[str]] = {}
        for label in present:
            folded.setdefault(label.casefold(), []).append(label)
        alike = [names for names in folded.values() if len(names) > 1]
        if alike:
            logger.warning("Sample labels that differ only in case form separate groups: {}; "
                           "if they are one sample, give them the same label", alike)
    return fold_groups(spec.group_by, sample_set, rois, target_assignments)


def _splitter(spec: FitSpec, n_groups: int) -> Any:
    """The cross-validation splitter of the fold rule over fold groups (contract §4, §7.3)."""
    if spec.fold_rule == "round_robin":
        return RoundRobinGroups(spec.n_folds)
    if spec.fold_rule == "leave_one_group_out" or n_groups < spec.n_folds:
        return "logo"
    return GroupKFold(n_splits=spec.n_folds)  # the optional group_kfold rule (contract §4)


def _pixel_sample(data: SampleSetData, spec: FitSpec, project_path: str,
                  rois: dict[str, TrainingROI]) -> tuple[SampleSetData, str]:
    """Keep the pixels drawn by ``spec`` (contract §7.1); all pixels give an empty checksum."""
    if spec.pixels_per_roi is None:
        return data, ""
    roi_ids = list(data.sample_set.roi_ids)
    keys = {roi_id: rois[roi_id].spectra_storage_key for roi_id in roi_ids}
    stored_dtypes = load_roi_spectra_dtypes(project_path, keys.values())
    drawn: list[tuple[bytes, np.ndarray]] = []
    rows: list[np.ndarray] = []
    pixel_indices: dict[str, np.ndarray] = {}
    for roi_id in roi_ids:
        roi_rows = data.roi_slices[roi_id]
        stored = data.X[roi_rows].astype(stored_dtypes[keys[roi_id]], copy=False)
        digest = roi_digest(stored)
        indices = draw_pixels(stored, spec.pixels_per_roi, spec.seed, digest=digest)
        drawn.append((digest, indices))
        rows.append(roi_rows.start + indices)
        pixel_indices[roi_id] = indices
    take = np.concatenate(rows)
    n = spec.pixels_per_roi
    slices = {roi_id: slice(i * n, (i + 1) * n) for i, roi_id in enumerate(roi_ids)}
    sampled = SampleSetData(data.sample_set, data.X[take], data.y[take], data.groups[take],
                            data.wavelengths, slices, pixel_indices)
    logger.info("Drew {} pixels from each of {} ROIs (seed {})", n, len(roi_ids), spec.seed)
    return sampled, sample_checksum(drawn)


def aggregate_sample_set_predictions(
    *,
    sample_set_data: SampleSetData,
    y_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average pixel predictions per ROI.

    Returns
    -------
    roi_ids, roi_y_true, roi_y_pred : numpy.ndarray
        See :func:`enginir.validation.aggregate_regression_predictions`.
    """
    return aggregate_regression_predictions(
        sample_set_data.y, y_pred, sample_set_data.groups,
        aggregation=sample_set_data.sample_set.roi_aggregation,
    )


def _model_type(model_type: str) -> str:
    normalized = str(model_type).strip().upper()
    if normalized not in _ESTIMATORS:
        log_and_raise("Unsupported model type {!r}; use 'PLS' or 'PCR'", model_type, depth=2)
    return normalized


def _preprocessing_state_entry(predictor: Any, recipe: PreprocessingRecipe) -> dict[str, Any]:
    state = fitted_preprocessing_state(predictor, recipe=recipe)
    return {"preprocessing_state": state} if state else {}


def _diagnostics_artifact(model: Any, wavelengths: np.ndarray) -> dict[str, Any]:
    """Arrays for the diagnostics of a saved run (model-workspace diagnostics contract).

    Coefficients, loadings and training scores for every model; PLS adds the X
    weights and Y loadings, from which VIP can be computed without a refit.
    """
    names = (("coef_", "x_loadings_", "x_weights_", "y_loadings_", "x_scores_")
             if isinstance(model, PLSRegression) else ("coef_", "loadings_", "scores_"))
    artifact = {name: np.asarray(getattr(model, name), dtype=_WORKING_DTYPE) for name in names}
    artifact["wavelengths"] = np.asarray(wavelengths, dtype=_WORKING_DTYPE)
    return artifact


def roi_to_signal_domain(
    raw_spectra: np.ndarray,
    *,
    roi: TrainingROI,
    dataset: DatasetRecord,
    reference_correction: ReferenceCorrection,
    snapshot: tuple[np.ndarray, np.ndarray] | None,
    signal_domain: SignalDomainContract,
    stats: ReferenceCorrectionStats | None = None,
) -> np.ndarray:
    """Convert one ROI's stored spectra to ``signal_domain``, exactly as model fitting does.

    Reference corrections with per-pixel references use ``snapshot``, the ROI's stored
    ``(dark, white)`` reference spectra (one per ROI pixel). The fit and the
    viewer's ROI spectra both call this function.
    """
    check_signal_domain_compatibility(dataset=dataset, reference_correction=reference_correction,
                                      signal_domain=signal_domain)
    if reference_correction.dark_ref_data is not None:
        if snapshot is None:
            log_and_raise("ROI '{}' has no reference snapshot for reference correction '{}'", roi.roi_id,
                          reference_correction.reference_correction_id)
        dark, white = snapshot
        if dark.shape != raw_spectra.shape or white.shape != raw_spectra.shape:
            log_and_raise("ROI '{}' reference snapshot shape {} does not match its spectra {}",
                          roi.roi_id, dark.shape, raw_spectra.shape)
        reference_correction = replace(reference_correction, dark_ref_data=dark, white_ref_data=white)
    return transform_spectra_to_signal_domain(
        raw_spectra, dataset=dataset, reference_correction=reference_correction, signal_domain=signal_domain,
        stats=stats, check_compatibility=False,
        per_spectrum_references=reference_correction.dark_ref_data is not None)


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

    Each ROI is converted with :func:`roi_to_signal_domain` (its own
    reference correction and stored references) and preprocessed pixel by pixel with
    ``recipe``. ``signal_unit="DN"`` shows the stored raw counts of every ROI
    that has them. MSC and EMSC need a reference: here it is learned from the
    mean spectra of ``rois`` (model fitting learns it from the training
    pixels). ROIs are read one at a time, so memory stays bounded.

    Returns
    -------
    summaries : dict
        ``{roi_id: RoiSpectrumSummary}``.
    skipped : dict
        ``{roi_id: reason}`` for ROIs that cannot give ``signal_unit`` (for
        example raw-count ROIs asked for absorbance).
    """
    recipe = recipe or PreprocessingRecipe()
    signal: dict[str, np.ndarray] = {}
    skipped: dict[str, str] = {}
    by_id = {roi.roi_id: roi for roi in rois}
    readable: list[tuple[TrainingROI, SignalDomainContract | None]] = []
    for roi_id, roi in by_id.items():
        dataset, reference_correction = datasets[roi.dataset_id], reference_corrections[roi.reference_correction_id]
        reason = _signal_unit_unavailable(reference_correction, signal_unit)
        if reason:
            skipped[roi_id] = reason
            continue
        if signal_unit == "DN":  # raw counts as stored; no conversion
            readable.append((roi, None))
            continue
        try:
            readable.append((roi, SignalDomainContract.for_training_data(
                dataset=dataset, reference_correction=reference_correction,
                required_signal_unit=signal_unit)))
        except ValueError as exc:
            skipped[roi_id] = str(exc)
    # A few ROIs per file open: an edit of the window waits for the read in progress
    # (enginir.io._file_access), so a batch stays short (plan network-speed, P3).
    for batch in _read_batches(readable):
        if cancelled():
            break
        keys = {roi.roi_id: f"/rois/{roi.roi_id}/spectra" for roi, _domain in batch}
        raw = load_roi_spectra_batch(project_path, keys.values())
        snapshots = (dict(iter_roi_reference_spectra(project_path, keys))
                     if signal_unit != "DN" else {})
        for roi, domain in batch:
            values = raw[keys[roi.roi_id]]
            if domain is None:
                signal[roi.roi_id] = np.asarray(values, dtype=_WORKING_DTYPE)
                continue
            try:
                signal[roi.roi_id] = roi_to_signal_domain(
                    values, roi=roi, dataset=datasets[roi.dataset_id],
                    reference_correction=reference_corrections[roi.reference_correction_id],
                    snapshot=snapshots.get(roi.roi_id), signal_domain=domain)
            except ValueError as exc:
                skipped[roi.roi_id] = str(exc)
    summaries: dict[str, RoiSpectrumSummary] = {}
    if not signal:
        return summaries, skipped
    wavelengths = np.asarray(next(iter(by_id.values())).wavelengths)
    steps = recipe.build_steps(wavelengths, signal_unit=signal_unit)
    # Fit the steps in order on the ROI means: stateless steps ignore it, MSC/EMSC
    # learn their reference from it.
    fitted = np.stack([values.mean(axis=0) for values in signal.values()]).astype(_WORKING_DTYPE)
    for _name, step in steps:
        fitted = np.asarray(step.fit_transform(fitted), dtype=_WORKING_DTYPE)
    for roi_id, values in signal.items():
        pixels = transform_preprocessing_steps(values, steps)
        p05, median, p95 = np.percentile(pixels, [5, 50, 95], axis=0)
        summaries[roi_id] = RoiSpectrumSummary(
            roi_id, pixels.mean(axis=0), p05.astype(_WORKING_DTYPE),
            median.astype(_WORKING_DTYPE), p95.astype(_WORKING_DTYPE))
    return summaries, skipped


#: Bytes of stored ROI spectra (uint16 estimated) read per file open by
#: :func:`roi_spectrum_summaries`: a 7 MB ROI is read alone, small ROIs together.
_READ_BATCH_BYTES = 4 << 20


def _read_batches(rois: Sequence[tuple[TrainingROI, Any]]) -> Iterator[list[tuple[TrainingROI, Any]]]:
    """``rois`` in order, in batches of about :data:`_READ_BATCH_BYTES` (at least one ROI)."""
    batch: list[tuple[TrainingROI, Any]] = []
    size = 0
    for item in rois:
        roi = item[0]
        roi_bytes = int(roi.n_pixels) * len(roi.wavelengths) * 2
        if batch and size + roi_bytes > _READ_BATCH_BYTES:
            yield batch
            batch, size = [], 0
        batch.append(item)
        size += roi_bytes
    if batch:
        yield batch


def _signal_unit_unavailable(reference_correction: ReferenceCorrection, unit: str) -> str:
    """Why ROIs with ``reference_correction`` cannot be shown in ``unit`` ("" if they can)."""
    if reference_correction.mode == "already_corrected":
        return "" if unit != "DN" else "already corrected data has no raw counts"
    if reference_correction.mode == "raw_dn" and unit != "DN":
        return f"raw counts without references cannot give {unit}"
    return ""


def _signal_domain_matrix(
    project_path: str,
    data: SampleSetData,
    datasets: dict[str, DatasetRecord],
    reference_corrections: dict[str, ReferenceCorrection],
    rois: dict[str, TrainingROI],
    signal_domain: SignalDomainContract,
    preprocess: tuple[int, Callable[[np.ndarray], np.ndarray]] | None = None,
) -> np.ndarray:
    """Convert the ROI spectra to the signal domain, each ROI with its own reference correction.

    Reference corrections with per-pixel references use the reference snapshot stored
    with each ROI (one reference spectrum per ROI pixel). ``preprocess``,
    ``(output band count, function)``, is applied to every ROI right after its
    conversion, so only one full float32 matrix exists.
    """
    n_out = data.X.shape[1] if preprocess is None else preprocess[0]
    X_signal = np.empty((data.X.shape[0], n_out), dtype=_WORKING_DTYPE)
    stats = ReferenceCorrectionStats()
    for roi_id, snapshot in iter_roi_reference_spectra(project_path, data.sample_set.roi_ids):
        roi = rois[roi_id]
        if roi.dataset_id not in datasets or roi.reference_correction_id not in reference_corrections:
            log_and_raise("ROI '{}' references an unknown dataset or reference correction", roi_id)
        rows = data.roi_slices[roi_id]
        if snapshot is not None and data.pixel_indices is not None:
            picked = data.pixel_indices[roi_id]  # one reference spectrum per drawn pixel
            snapshot = (snapshot[0][picked], snapshot[1][picked])
        converted = roi_to_signal_domain(
            data.X[rows], roi=roi, dataset=datasets[roi.dataset_id],
            reference_correction=reference_corrections[roi.reference_correction_id], snapshot=snapshot,
            signal_domain=signal_domain, stats=stats)
        X_signal[rows] = converted if preprocess is None else preprocess[1](converted)
    if stats.clip_low_count or stats.clip_high_count or stats.near_zero_denominator_count:
        logger.warning("Conversion of calibration set '{}' clipped reflectance "
                       "values (clip_low={}, clip_high={}, near_zero_denominators={})",
                       data.sample_set.sample_set_id, stats.clip_low_count,
                       stats.clip_high_count, stats.near_zero_denominator_count)
    return X_signal


__all__ = [
    "ModelRunResult",
    "SampleSetData",
    "RoiSpectrumSummary",
    "aggregate_sample_set_predictions",
    "build_sample_set",
    "fit_model_run",
    "plan_sample_set",
    "roi_spectrum_summaries",
    "roi_to_signal_domain",
    "stored_hyperparameters",
]

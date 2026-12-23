"""Predicting prediction ROIs from the project file (prediction-runtime contract, Prediction ROIs).

:func:`predict_rois` predicts the stored pixels of ROIs with one model:
each ROI is converted with its own reference correction and stored references as model
fitting does (:func:`enginir.modeling.roi_to_input_contract`), checked and
preprocessed by the same preflight and recipe steps as a scan
(:func:`~enginir.prediction.preflight_prediction`), and predicted with
DModXPS and T²PS per pixel. :func:`roi_prediction_statistics` summarises the
pixels per ROI, with an optional DModX pixel exclusion, and gives RMSEP and
bias over the ROIs that have a value. No data file is read and nothing is
written to the project.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .._checks import log_and_raise
from .._logging import get_logger
from ..io._no_data import ignore_value
from ..io.project_store import (
    _roi_batches,
    iter_roi_reference_spectra,
    load_model_artifact_refs,
    load_model_diagnostics,
    load_roi_spectra_batch,
)
from ..preprocessing import PreprocessingRecipe
from ..project import (
    ReferenceCorrection,
    DatasetRecord,
    ModelRecord,
    CalibrationSet,
    InputContractCompatibilityError,
    InputContract,
    TargetAssignment,
    TrainingROI,
)
from ..validation.outliers import dmodx_limit
from ._diagnostics import chunk_diagnostics, projection_of
from ._service import (
    PredictionPreflight,
    _predict_chunk,
    _preprocess_chunk,
    preflight_prediction,
    valid_rows,
)
from ._uncertainty import DEFAULT_LEVEL, IntervalInputs, interval_inputs, mean_half_width

logger = get_logger(__name__)


@dataclass(frozen=True)
class RoiPixels:
    """The pixel predictions of one ROI by one model, with DModXPS and T²PS (NaN without).

    ``scores`` are the pixels' scores ``(n, A)`` for the mean interval (``None``
    without projection data). ``outputs`` are all predictions ``(n, C)`` of a model with
    several, a value per class (PLS-DA) or the scores (PCA); ``y`` is the first of them.
    """

    y: np.ndarray
    dmodx: np.ndarray
    t2: np.ndarray
    scores: np.ndarray | None = None
    outputs: np.ndarray | None = None


@dataclass
class RoiPrediction:
    """One model's prediction of a set of ROIs, in memory (not stored).

    ``pixels`` holds the predicted ROIs; ``refused`` the ROIs that could not
    be predicted, with the reason; ``incompatible`` those of them refused by the
    model's input contract (format, modality, correction, unit), which depends only
    on objects that never change under their ids. ``limit_args`` is ``(n_train, K, A)`` for
    :func:`~enginir.validation.dmodx_limit` (``None`` without projection
    data); ``default_exclusion`` the DModX level of the run's own fit
    specification (``None``: no exclusion); ``training_share_range`` the
    10th, 50th and 90th percentile of the calibration ROIs' shares of pixels
    above DCrit (0.95): their typical range and median (the extremes are
    single unusual ROIs); ``intervals`` the run's prediction-interval inputs
    (``None`` without them).
    """

    model_id: str
    model_name: str
    target_id: str
    pixels: dict[str, RoiPixels] = field(default_factory=dict)
    refused: dict[str, str] = field(default_factory=dict)
    incompatible: set[str] = field(default_factory=set)
    limit_args: tuple[int, int, int] | None = None
    dcrit_095: float | None = None
    t2_crit_095: float | None = None
    default_exclusion: float | None = None
    training_share_range: tuple[float, float, float] | None = None
    intervals: IntervalInputs | None = None
    #: The classes of a PLS-DA model, in the order of its predictions, and their positions
    #: in the target's list; empty for other models.
    classes: tuple[str, ...] = ()
    class_positions: tuple[int, ...] = ()
    wavelength_warnings: dict[str, str] = field(default_factory=dict)

    def dmodx_limit_at(self, level: float) -> float | None:
        """DCrit at ``level`` for this model (the stored one at 0.95), or ``None``."""
        if self.limit_args is None:
            return None
        if abs(level - 0.95) < 1e-12 and self.dcrit_095 is not None:
            return self.dcrit_095
        n_train, n_bands, n_components = self.limit_args
        return dmodx_limit(n_train, n_bands, n_components, level, centred=True)


@dataclass(frozen=True)
class RoiStatistics:
    """Statistics of one ROI's pixels predicted by one model (contract, Prediction ROIs)."""

    roi_id: str
    model_id: str
    n_pixels: int
    n_removed: int
    mean: float
    median: float
    sd: float
    p05: float
    p95: float
    mean_dmodx: float
    mean_t2: float
    share_above_dcrit: float
    share_above_t2crit: float
    reference: float | None
    residual: float | None
    #: Half-width of the mean's 0.95 prediction interval; NaN without one (outside the
    #: model at the ROI level, no kept pixel, or no interval inputs).
    interval: float = float("nan")
    #: PLS-DA: the class given (``None``: none, most of its pixels are outside the model) and
    #: the known one (``None`` without). ``mean`` is then the predicted value of the class.
    assigned_class: str | None = None
    reference_class: str | None = None
    #: The share of the pixels outside the model, above DCrit or T²Crit at 0.95.
    share_outside: float = float("nan")
    #: PLS-DA: per class of the model, the share of the pixels given it; the rest has none.
    class_shares: tuple[float, ...] = ()


@dataclass(frozen=True)
class RoiPredictionSummary:
    """Per-ROI statistics of one model, and RMSEP and bias over the ROIs with a value."""

    model_id: str
    model_name: str
    exclusion: float | None
    rois: tuple[RoiStatistics, ...]
    rmsep: float | None
    bias: float | None
    n_reference: int


def _roi_inputs(project_path: str, rois: Sequence[TrainingROI], cancelled: Callable[[], bool]
                ) -> Iterator[tuple[TrainingROI, np.ndarray | None,
                                    tuple[np.ndarray, np.ndarray] | None]]:
    """Read the next batch only as needed. A failed batch is retried per ROI by the caller."""
    for batch in _roi_batches(rois):
        if cancelled():
            return
        try:
            stored = load_roi_spectra_batch(project_path, (r.spectra_storage_key for r in batch))
            snapshots = dict(iter_roi_reference_spectra(project_path, (r.roi_id for r in batch)))
        except (ValueError, KeyError):
            stored, snapshots = {}, {}
        for roi in batch:
            if cancelled():
                return
            yield roi, stored.get(roi.spectra_storage_key), snapshots.get(roi.roi_id)
        del stored, snapshots


@dataclass(frozen=True)
class ModelPixels:
    """The pixels of one ROI as the model takes them: in its signal, with its recipe."""

    roi: TrainingROI
    #: Preprocessed spectra ``(n_pixels, n_model_bands)``.
    X: np.ndarray
    #: Pixels without data (their rows in ``X`` mean nothing); ``None``: all are valid.
    invalid: np.ndarray | None
    preflight: PredictionPreflight


def model_pixels(
    *,
    project_path: str,
    model_record: ModelRecord,
    model_name: str,
    rois: Sequence[TrainingROI],
    datasets: Mapping[str, DatasetRecord],
    reference_corrections: Mapping[str, ReferenceCorrection],
    input_contracts: Mapping[str, InputContract],
    recipes: Mapping[str, dict[str, Any]],
    calibration_sets: Mapping[str, CalibrationSet],
    refused: dict[str, str],
    incompatible: set[str],
    wavelength_warnings: dict[str, str],
    cancelled: Callable[[], bool] = lambda: False,
) -> Iterator[ModelPixels]:
    """The stored pixels of ``rois``, one ROI after the other, ready for ``model_record``.

    Each ROI uses its own reference correction and stored references. ``refused``
    receives the ROIs that do not fit the model with the reason (``incompatible`` those
    whose signal or bands do not), ``wavelength_warnings`` a warning per dataset.
    """
    from ..modeling import roi_to_input_contract  # modeling imports prediction

    if model_record.input_contract_id not in input_contracts:
        log_and_raise("Model '{}' has an unknown input contract '{}'",
                      model_record.model_id, model_record.input_contract_id)
    domain = input_contracts[model_record.input_contract_id]
    calibration_set = calibration_sets[model_record.calibration_set_id]
    recipe = PreprocessingRecipe.from_dict(recipes[calibration_set.preprocessing_recipe_id])
    preflights: dict[tuple[str, str], Any] = {}
    for roi, raw, snapshot in _roi_inputs(project_path, rois, cancelled):
        key = (roi.dataset_id, roi.reference_correction_id)
        try:
            if key not in preflights:
                preflights[key] = preflight_prediction(
                    project_path=project_path, model_record=model_record, input_contract=domain,
                    recipe=recipe, dataset=datasets[roi.dataset_id],
                    reference_correction=reference_corrections[roi.reference_correction_id], model_registry={})
                warning = preflights[key].wavelength_warning
                if warning and roi.dataset_id not in wavelength_warnings:
                    wavelength_warnings[roi.dataset_id] = str(warning)
            preflight = preflights[key]
            if raw is None:  # isolate an unreadable ROI from the rest of its batch
                spectra_key = roi.spectra_storage_key
                raw = load_roi_spectra_batch(project_path, [spectra_key])[spectra_key]
                snapshot = next(iter_roi_reference_spectra(project_path, [roi.roi_id]))[1]
            # Pixels without data are not valid: NaN results, left out.
            raw, invalid = valid_rows(raw, ignore_value(datasets[roi.dataset_id].loader_metadata))
            if invalid is not None and invalid.all():
                log_and_raise("ROI '{}' has no valid pixel: every one holds a value that is "
                              "not finite or the file's data ignore value", roi.name)
            signal = roi_to_input_contract(
                raw, roi=roi, dataset=datasets[roi.dataset_id],
                reference_correction=reference_corrections[roi.reference_correction_id], snapshot=snapshot,
                input_contract=domain)
        except (ValueError, KeyError) as exc:
            refused[roi.roi_id] = str(exc)
            if isinstance(exc, InputContractCompatibilityError):
                incompatible.add(roi.roi_id)
            logger.warning("ROI '{}' not predicted with model '{}': {}", roi.name, model_name,
                           exc)
            continue
        del raw, snapshot
        X = _preprocess_chunk(signal, preflight)
        del signal
        yield ModelPixels(roi, X, invalid, preflight)
        del X


def predict_rois(
    *,
    project_path: str,
    model_record: ModelRecord,
    model_name: str,
    rois: Sequence[TrainingROI],
    datasets: Mapping[str, DatasetRecord],
    reference_corrections: Mapping[str, ReferenceCorrection],
    input_contracts: Mapping[str, InputContract],
    recipes: Mapping[str, dict[str, Any]],
    calibration_sets: Mapping[str, CalibrationSet],
    cancelled: Callable[[], bool] = lambda: False,
) -> RoiPrediction:
    """Predict the stored pixels of ``rois`` with ``model_record`` (contract, Prediction ROIs).

    Each ROI uses its own reference correction and stored references; an ROI that does
    not fit the model is refused with the reason, the others are predicted.
    The saved model is used (with its projection data, so the pixels get
    DModXPS and T²PS). Nothing is written to the project.
    """
    calibration_set = calibration_sets[model_record.calibration_set_id]
    training = _training_diagnostics(project_path, model_record)
    result = _empty_prediction(model_record, model_name, calibration_set.target_id, training)
    for pixels in model_pixels(
            project_path=project_path, model_record=model_record, model_name=model_name, rois=rois,
            datasets=datasets, reference_corrections=reference_corrections,
            input_contracts=input_contracts, recipes=recipes, calibration_sets=calibration_sets,
            refused=result.refused, incompatible=result.incompatible,
            wavelength_warnings=result.wavelength_warnings, cancelled=cancelled):
        roi, X, invalid, preflight = pixels.roi, pixels.X, pixels.invalid, pixels.preflight
        del pixels
        y = np.asarray(_predict_chunk(X, preflight), dtype=np.float32)
        outputs = None
        if y.ndim == 2:  # the classes of a PLS-DA, the scores of a PCA
            outputs, y = y.copy(), y[:, 0].copy()
        if preflight.projection is not None:
            projection = preflight.projection
            scores = np.empty((X.shape[0], projection.n_components), dtype=np.float32)
            t2, dmodx = chunk_diagnostics(X, projection, scores_out=scores)
            result.limit_args = (int((preflight.model_blob or {}).get("n_train", 0)) or 1,
                                 int(projection.x_mean.size), projection.n_components)
            result.dcrit_095, result.t2_crit_095 = projection.dcrit, projection.t2_crit
            _set_classes(result, model_record, preflight.model_blob)
        else:
            t2 = dmodx = np.full(y.shape, np.nan, dtype=np.float32)
            scores = None
        del X
        if invalid is not None:
            y[invalid] = np.nan
            if outputs is not None:
                outputs[invalid] = np.nan
            t2[invalid] = np.nan
            dmodx[invalid] = np.nan
            if scores is not None:
                scores[invalid] = np.nan
        if preflight.projection is not None and result.intervals is None:
            result.intervals = interval_inputs(model_record.metrics, preflight.model_blob,
                                               training.get("roi_scores"))
        result.pixels[roi.roi_id] = RoiPixels(y=y, dmodx=np.asarray(dmodx, np.float32),
                                              t2=np.asarray(t2, np.float32), scores=scores,
                                              outputs=outputs)
    for dataset_id, warning in result.wavelength_warnings.items():
        logger.warning("Dataset '{}': {}", dataset_id, warning)
    return result


def layout_roi_prediction(
    *,
    project_path: str,
    model_record: ModelRecord,
    model_name: str,
    target_id: str,
    layout: Sequence[Any],
    prediction_map: np.ndarray,
    dmodx_map: np.ndarray | None,
    t2_map: np.ndarray | None,
    intervals: IntervalInputs | None,
) -> RoiPrediction:
    """The pixels of a predicted scan inside each cell of ``layout`` (contract, Prediction ROIs).

    ``layout`` holds cells with a ``name`` and inclusive ``frames`` and ``rows``
    ranges in the scan's pixels (:class:`enginir.GridCell`, as made by
    :func:`enginir.roi_grid`); the maps are a scan prediction's ``(frames,
    height)`` images. The result is the same :class:`RoiPrediction` as for
    stored prediction ROIs, keyed by cell name, so
    :func:`roi_prediction_statistics` and :func:`unusual_rois` apply unchanged.
    Pixel scores are not kept by a scan prediction, so the interval of a
    cell's mean is NaN. Nothing is predicted again or written.
    """
    values = np.asarray(prediction_map)
    if values.ndim not in (2, 3):
        log_and_raise("Statistics per cell need a map, got values of shape {}", values.shape)
    cells = list(layout)
    if not cells:
        log_and_raise("The layout has no cells")
    names = [str(cell.name) for cell in cells]
    repeated = sorted(name for name, count in Counter(names).items() if count > 1)
    if repeated:
        log_and_raise("Cell names must be unique in a layout; repeated: {}", repeated)
    n_frames, height = values.shape[:2]
    missing = np.broadcast_to(np.float32(np.nan), (n_frames, height))
    dmodx = missing if dmodx_map is None else np.asarray(dmodx_map, dtype=np.float32)
    t2 = missing if t2_map is None else np.asarray(t2_map, dtype=np.float32)
    result = scan_roi_prediction(project_path=project_path, model_record=model_record,
                                 model_name=model_name, target_id=target_id, intervals=intervals)
    for cell, name in zip(cells, names):
        f0, f1 = (int(v) for v in cell.frames)
        r0, r1 = (int(v) for v in cell.rows)
        if not (0 <= f0 <= f1 < n_frames and 0 <= r0 <= r1 < height):
            log_and_raise("Cell '{}' (frames {}-{}, rows {}-{}) is outside the scan of {} frames "
                          "x {} rows", name, f0, f1, r0, r1, n_frames, height)
        window = (slice(f0, f1 + 1), slice(r0, r1 + 1))
        found = np.asarray(values[window], dtype=np.float32)
        outputs = found.reshape(-1, values.shape[2]) if values.ndim == 3 else None
        result.pixels[name] = RoiPixels(
            y=found.reshape(-1) if outputs is None else outputs[:, 0],
            dmodx=dmodx[window].reshape(-1), t2=t2[window].reshape(-1), outputs=outputs)
    return result


def scan_roi_prediction(*, project_path: str, model_record: ModelRecord, model_name: str,
                        target_id: str, intervals: IntervalInputs | None) -> RoiPrediction:
    """A scan prediction's :class:`RoiPrediction` without pixels yet: the model's exclusion
    setting, its DModX limits and interval inputs (read from the project, not the scan)."""
    blob = load_model_artifact_refs(project_path, model_record.model_id,
                                        keys=("prediction_model",)).get("prediction_model")
    projection = projection_of(blob if isinstance(blob, dict) else None)
    result = _empty_prediction(model_record, model_name, target_id,
                               _training_diagnostics(project_path, model_record))
    if projection is not None:
        result.limit_args = (int((blob or {}).get("n_train", 0)) or 1,
                             int(projection.x_mean.size), projection.n_components)
        result.dcrit_095, result.t2_crit_095 = projection.dcrit, projection.t2_crit
        result.intervals = intervals
    _set_classes(result, model_record, blob if isinstance(blob, dict) else None)
    return result


def _set_classes(result: RoiPrediction, model_record: ModelRecord,
                 blob: Mapping[str, Any] | None) -> None:
    if model_record.model_type == "PLS-DA" and blob is not None and not result.classes:
        result.classes = tuple(str(n) for n in np.asarray(blob["target_names"]).reshape(-1))
        result.class_positions = tuple(int(p) for p in
                                       np.asarray(blob["class_positions"]).reshape(-1))


def outside_model(dmodx: np.ndarray | None, t2: np.ndarray | None, dcrit: float | None,
                  t2_crit: float | None, shape: tuple[int, ...]) -> np.ndarray:
    """Which pixels lie outside the model: above DCrit or T²Crit. A limit that is not
    defined excludes none."""
    outside = np.zeros(shape, dtype=bool)
    for values, limit in ((dmodx, dcrit), (t2, t2_crit)):
        if values is not None and limit is not None and np.isfinite(limit):
            outside |= np.nan_to_num(values, nan=-np.inf) > limit
    return outside


def pixel_classes(outputs: np.ndarray, outside: np.ndarray) -> np.ndarray:
    """The class of each pixel, the position of its largest output; -1 outside the model or
    without data. ``outputs`` has the classes on its last axis, ``outside`` has no such axis."""
    values = np.asarray(outputs)
    valid = np.isfinite(values).all(axis=-1) & ~outside
    return np.where(valid, np.nan_to_num(values, nan=-np.inf).argmax(axis=-1), -1)


def _training_diagnostics(project_path: str, model_record: ModelRecord) -> dict[str, Any]:
    """The per-ROI calibration diagnostics an ROI prediction uses (empty when the model has
    none); not the per-pixel arrays of the group, which grow with the calibration pixels."""
    return load_model_diagnostics(project_path, model_record.model_id,
                                      ("roi_share_above_dcrit", "roi_scores"))


def _empty_prediction(model_record: ModelRecord, model_name: str, target_id: str,
                      training: Mapping[str, Any]) -> RoiPrediction:
    """A :class:`RoiPrediction` with the model's exclusion and calibration shares, no pixels yet."""
    spec = model_record.fit_specification
    return RoiPrediction(
        model_id=model_record.model_id, model_name=model_name, target_id=target_id,
        default_exclusion=(float(spec.exclusion_level) if spec.exclusion == "dmodx" else None),
        training_share_range=_share_percentiles(training.get("roi_share_above_dcrit")))


def exclusion_level(prediction: RoiPrediction,
                    exclude_dmodx: float | bool | None) -> float | None:
    """The DModX level an ``exclude_dmodx`` argument stands for: ``None`` the model's own
    setting (its fit specification), ``False`` no exclusion, a number that level."""
    if exclude_dmodx is None:
        return prediction.default_exclusion
    return None if exclude_dmodx is False else float(exclude_dmodx)


def exclusion_limit(prediction: RoiPrediction, level: float | None) -> float | None:
    """The DModXPS above which pixels are excluded at ``level`` (in (0, 1)), or ``None``
    when nothing is excluded (no level, or a model without projection data: warned)."""
    if level is None:
        return None
    if not 0.0 < float(level) < 1.0:
        log_and_raise("exclude_dmodx must be a level between 0 and 1, got {}", level)
    limit = prediction.dmodx_limit_at(float(level))
    if limit is None:
        logger.warning("Model '{}' has no projection data: pixels cannot be excluded by "
                       "DModX", prediction.model_name)
    return limit


def excluded_mask(y: np.ndarray, dmodx: np.ndarray, limit: float | None) -> np.ndarray:
    """The exclusion rule (contract, Prediction ROIs): True where a pixel is left out of the
    statistics, its prediction finite and its DModXPS strictly above ``limit``. ``y`` may
    have an output axis more than ``dmodx`` (all outputs finite); ``None``: none left out."""
    values = np.asarray(y)
    dmodx = np.asarray(dmodx)
    if limit is None:
        return np.zeros(dmodx.shape, dtype=bool)
    valid = np.isfinite(values)
    if valid.ndim > dmodx.ndim:
        valid = valid.all(axis=-1)
    # NaN distances compare false, so pixels without DModXPS stay in the ROI.
    valid &= dmodx > limit
    return valid


def roi_prediction_statistics(
    prediction: RoiPrediction,
    *,
    target_assignments: Mapping[tuple[str, str], TargetAssignment],
    exclude_dmodx: float | None = None,
) -> RoiPredictionSummary:
    """Per-ROI statistics of ``prediction`` (contract, Prediction ROIs); no prediction is redone.

    ``exclude_dmodx``: a level in (0, 1); pixels whose DModXPS is strictly
    above the DCrit at that level are removed from every statistic except the
    shares above the limits. ``None``: keep every pixel.
    """
    limit = exclusion_limit(prediction, exclude_dmodx)
    rows: list[RoiStatistics] = []
    for roi_id, pixels in prediction.pixels.items():
        valid = np.isfinite(pixels.y)
        removed = excluded_mask(pixels.y, pixels.dmodx, limit)
        kept = valid & ~removed
        values = pixels.y[kept].astype(np.float64)
        n_valid = int(valid.sum())

        assignment = target_assignments.get((roi_id, prediction.target_id))
        reference = None if assignment is None else float(assignment.value)
        outside = outside_model(pixels.dmodx, pixels.t2, prediction.dcrit_095,
                                prediction.t2_crit_095, pixels.y.shape)
        share_outside = _share_outside(prediction, pixels)
        given = known = None
        shares: tuple[float, ...] = ()
        if prediction.classes and pixels.outputs is not None:
            if reference is not None and int(reference) in prediction.class_positions:
                known = prediction.classes[prediction.class_positions.index(int(reference))]
            reference = None  # a class is no number: no residual, no RMSEP
            inside = kept & ~outside
            of_pixels = pixel_classes(pixels.outputs, outside)[valid]
            shares = tuple(float(np.count_nonzero(of_pixels == index) / max(n_valid, 1))
                           for index in range(len(prediction.classes)))
            if share_outside <= 0.5 and inside.any():
                best = int(pixels.outputs[inside].mean(axis=0).argmax())
                given = prediction.classes[best]
                values = pixels.outputs[kept][:, best].astype(np.float64)
        mean = float(values.mean()) if values.size else float("nan")
        rows.append(RoiStatistics(
            assigned_class=given, reference_class=known, share_outside=share_outside,
            class_shares=shares,
            roi_id=roi_id, model_id=prediction.model_id, n_pixels=n_valid,
            n_removed=int(removed.sum()), mean=mean,
            median=float(np.median(values)) if values.size else float("nan"),
            sd=float(values.std(ddof=1)) if values.size > 1 else float("nan"),
            p05=float(np.percentile(values, 5)) if values.size else float("nan"),
            p95=float(np.percentile(values, 95)) if values.size else float("nan"),
            mean_dmodx=_nanmean(pixels.dmodx[kept]), mean_t2=_nanmean(pixels.t2[kept]),
            share_above_dcrit=_share_above(pixels.dmodx, valid, prediction.dcrit_095),
            share_above_t2crit=_share_above(pixels.t2, valid, prediction.t2_crit_095),
            reference=reference,
            residual=None if reference is None or not values.size else mean - reference,
            interval=mean_half_width(
                None if pixels.scores is None or not kept.any()
                else pixels.scores[kept].astype(np.float64).mean(axis=0),
                prediction.intervals, level=DEFAULT_LEVEL)))
    residuals = np.array([row.residual for row in rows if row.residual is not None])
    return RoiPredictionSummary(
        model_id=prediction.model_id, model_name=prediction.model_name,
        exclusion=exclude_dmodx if limit is not None else None, rois=tuple(rows),
        rmsep=float(np.sqrt(np.mean(residuals ** 2))) if residuals.size else None,
        bias=float(np.mean(residuals)) if residuals.size else None,
        n_reference=int(residuals.size))


def unusual_rois(prediction: RoiPrediction) -> tuple[str, ...]:
    """The predicted ROIs outside the model: their spectra are unusual for it.

    An ROI is outside when its share of pixels above DCrit (0.95) exceeds the
    90th percentile of the same share over the model's calibration ROIs
    (``training_share_range``; contract, Prediction ROIs). This is the one rule:
    the guidance check ``predict.rois_outside`` and the viewer's ring use it. With a PLS-DA
    model an ROI without a class (most of its pixels outside the model) is outside too.
    Empty when the model stores no calibration shares at 0.95 (a converted
    model before its refit) or no projection data.
    """
    if prediction.training_share_range is None or prediction.dcrit_095 is None:
        return ()
    high = prediction.training_share_range[2]
    outside = []
    for roi_id, pixels in prediction.pixels.items():
        share = _share_above(pixels.dmodx, np.isfinite(pixels.y), prediction.dcrit_095)
        no_class = bool(prediction.classes) and _share_outside(prediction, pixels) > 0.5
        if no_class or (np.isfinite(share) and share > high):
            outside.append(roi_id)
    return tuple(outside)


def _share_outside(prediction: RoiPrediction, pixels: RoiPixels) -> float:
    """The share of the predicted pixels outside the model (NaN without one)."""
    valid = np.isfinite(pixels.y)
    outside = outside_model(pixels.dmodx, pixels.t2, prediction.dcrit_095,
                            prediction.t2_crit_095, pixels.y.shape)
    return float(outside[valid].mean()) if valid.any() else float("nan")


def _share_above(values: np.ndarray, valid: np.ndarray, crit: float | None) -> float:
    """The share of the ``valid`` pixels whose ``values`` exceed ``crit``; NaN when undefined."""
    if crit is None or not valid.any() or not np.isfinite(values[valid]).any():
        return float("nan")
    return float(np.mean(values[valid] > crit))


def _nanmean(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return float(finite.mean()) if finite.size else float("nan")


def _share_percentiles(shares: Any) -> tuple[float, float, float] | None:
    """10th, 50th and 90th percentile of the calibration ROIs' share above DCrit (0.95)."""
    if shares is None or not np.size(shares):
        return None
    values = np.asarray(shares, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return None
    low, median, high = np.percentile(values, [10, 50, 90])
    return float(low), float(median), float(high)


__all__ = ["RoiPixels", "RoiPrediction", "RoiPredictionSummary", "RoiStatistics",
           "predict_rois", "roi_prediction_statistics", "unusual_rois"]

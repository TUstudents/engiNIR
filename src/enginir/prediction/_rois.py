"""Predicting prediction ROIs from the project file (prediction-runtime contract, Prediction ROIs).

:func:`predict_rois` predicts the stored pixels of ROIs with one model:
each ROI is converted with its own reference correction and stored references as model
fitting does (:func:`enginir.modeling.roi_to_input_contract`), checked and
preprocessed by the same preflight and recipe steps as a scan
(:func:`~enginir.prediction.preflight_prediction`), and predicted with
DModXPS and T²PS per pixel. :meth:`RoiPrediction.from_maps` cuts the cells of a
layout out of the maps of a predicted scan. :meth:`RoiPrediction.statistics`
summarises the pixels per ROI, with an optional DModX pixel exclusion, and gives
RMSEP and bias over the ROIs that have a value. No data file is read and nothing
is written to the project.
"""

from __future__ import annotations

import csv
import os
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any

import numpy as np

from .._checks import log_and_raise
from .._logging import get_logger
from ..io._no_data import ignore_value
from ..io.project_store import (
    _roi_batches,
    iter_roi_reference_spectra,
    load_roi_spectra_batch,
)
from ..preprocessing import PreprocessingRecipe
from ..errors import CancelledError, IncompatibleInputError
from ..project import (
    ReferenceCorrection, DatasetRecord, ModelRecord, CalibrationSet, InputContract,
    TargetAssignment, TrainingROI,
)
from ._diagnostics import chunk_diagnostics
from ._limits import ModelLimits, excluded_mask
from ._service import (
    PredictionPreflight,
    _predict_chunk,
    _preprocess_chunk,
    preflight_prediction,
    valid_rows,
)
from ._uncertainty import DEFAULT_LEVEL, mean_half_width

if TYPE_CHECKING:
    from .._grid import GridCell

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
    """One model's predictions of the pixels of a set of ROIs, in memory (not stored).

    Attributes
    ----------
    limits : ModelLimits
        The model and what its predictions are judged by.
    pixels : dict
        The predicted ROIs: their pixels by ROI id, or by name for the cells of a layout.
    names : dict
        The name of each ROI by id; empty for the cells of a layout.
    reference_values : dict
        The known value of each ROI by id, for RMSEP and bias (for a PLS-DA model the
        position of its class).
    refused : dict
        The ROIs that could not be predicted, with the reason.
    incompatible : set
        Those of them the model's input contract refuses (format, modality, correction,
        unit), which depends only on objects that never change under their ids.
    wavelength_warnings : dict
        A warning per dataset whose wavelengths are not the model's.
    """

    limits: ModelLimits
    pixels: dict[str, RoiPixels] = field(default_factory=dict)
    names: dict[str, str] = field(default_factory=dict)
    reference_values: dict[str, float] = field(default_factory=dict)
    refused: dict[str, str] = field(default_factory=dict)
    incompatible: set[str] = field(default_factory=set)
    wavelength_warnings: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_maps(cls, limits: ModelLimits, layout: Sequence[GridCell], prediction: np.ndarray, *,
                  dmodx: np.ndarray | None = None, t2: np.ndarray | None = None) -> RoiPrediction:
        """The pixels of a predicted scan inside each cell of ``layout``.

        Everything needed can be kept by the program that predicted: the maps of a
        :class:`enginir.Prediction` and :attr:`enginir.Model.limits`. The result is that of
        stored prediction ROIs, keyed by cell name, so a sample has the same statistics
        either way. A scan prediction keeps no pixel scores, so the interval of a cell's
        mean is NaN.

        Parameters
        ----------
        limits:
            The model's limits.
        layout:
            Cells with a unique ``name`` and inclusive ``frames`` and ``rows`` ranges in the
            map's pixels, e.g. from :func:`enginir.roi_grid`. A cell outside is refused.
        prediction:
            The predictions as an image ``(frames, rows)``, with a last axis for several
            outputs (:attr:`enginir.Prediction.map`).
        dmodx, t2:
            DModXPS and T²PS as images ``(frames, rows)``; without them nothing is excluded
            or outside the model.
        """
        values = np.asarray(prediction)
        if values.ndim not in (2, 3):
            log_and_raise("Statistics per cell need a map, got values of shape {}", values.shape)
        cells = list(layout)
        if not cells:
            log_and_raise("The layout has no cells")
        repeated = sorted(name for name, count in Counter(str(c.name) for c in cells).items()
                          if count > 1)
        if repeated:
            log_and_raise("Cell names must be unique in a layout; repeated: {}", repeated)
        n_frames, height = values.shape[:2]
        missing = np.broadcast_to(np.float32(np.nan), (n_frames, height))
        maps = []
        for label, image in (("DModXPS", dmodx), ("T²PS", t2)):
            image = missing if image is None else np.asarray(image, dtype=np.float32)
            if image.shape != (n_frames, height):
                log_and_raise("The {} map has shape {}, the prediction {}", label, image.shape,
                              (n_frames, height))
            maps.append(image)
        result = cls(limits)
        for cell in cells:
            f0, f1 = (int(v) for v in cell.frames)
            r0, r1 = (int(v) for v in cell.rows)
            if not (0 <= f0 <= f1 < n_frames and 0 <= r0 <= r1 < height):
                log_and_raise("Cell '{}' (frames {}-{}, rows {}-{}) is outside the scan of {} "
                              "frames x {} rows", cell.name, f0, f1, r0, r1, n_frames, height)
            window = (slice(f0, f1 + 1), slice(r0, r1 + 1))
            found = np.asarray(values[window], dtype=np.float32)
            outputs = found.reshape(-1, values.shape[2]) if values.ndim == 3 else None
            result.pixels[str(cell.name)] = RoiPixels(
                y=found.reshape(-1) if outputs is None else outputs[:, 0],
                dmodx=maps[0][window].reshape(-1), t2=maps[1][window].reshape(-1),
                outputs=outputs)
        return result

    def statistics(self, *, exclude_dmodx: float | bool | None = None) -> RoiPredictionSummary:
        """The statistics per ROI (contract, Prediction ROIs); nothing is predicted again.

        Parameters
        ----------
        exclude_dmodx:
            A DModX level between 0 and 1: pixels whose DModXPS is above DCrit at that level
            are left out of every statistic except the shares above the limits. ``False``
            keeps every pixel; ``None`` (default) takes the model's own setting.
        """
        limits = self.limits
        level = limits.exclusion_level(exclude_dmodx)
        limit = limits.exclusion_limit(level)
        rows = tuple(self._statistics_of(key, pixels, limit)
                     for key, pixels in self.pixels.items())
        residuals = np.array([row.residual for row in rows if row.residual is not None])
        return RoiPredictionSummary(
            model_id=limits.model_id, model_name=limits.model_name,
            target_name=limits.target_name, unit=limits.unit, classes=limits.classes,
            exclusion=level if limit is not None else None, rois=rows,
            rmsep=float(np.sqrt(np.mean(residuals ** 2))) if residuals.size else None,
            bias=float(np.mean(residuals)) if residuals.size else None,
            n_reference=int(residuals.size))

    def _statistics_of(self, key: str, pixels: RoiPixels, limit: float | None) -> RoiStatistics:
        limits = self.limits
        valid = np.isfinite(pixels.y)
        removed = excluded_mask(pixels.y, pixels.dmodx, limit)
        kept = valid & ~removed
        values = pixels.y[kept].astype(np.float64)
        n_valid = int(valid.sum())
        reference = self.reference_values.get(key)
        outside = outside_model(pixels.dmodx, pixels.t2, limits.dcrit_095, limits.t2_crit_095,
                                pixels.y.shape)
        share_outside = float(outside[valid].mean()) if n_valid else float("nan")
        share_above_dcrit = _share_above(pixels.dmodx, valid, limits.dcrit_095)
        given = known = None
        shares: tuple[float, ...] = ()
        if limits.classes and pixels.outputs is not None:
            if reference is not None and int(reference) in limits.class_positions:
                known = limits.classes[limits.class_positions.index(int(reference))]
            reference = None  # a class is no number: no residual, no RMSEP
            inside = kept & ~outside
            of_pixels = pixel_classes(pixels.outputs, outside)[valid]
            shares = tuple(float(np.count_nonzero(of_pixels == index) / max(n_valid, 1))
                           for index in range(len(limits.classes)))
            if share_outside <= 0.5 and inside.any():
                best = int(pixels.outputs[inside].mean(axis=0).argmax())
                given = limits.classes[best]
                values = pixels.outputs[kept][:, best].astype(np.float64)
        mean = float(values.mean()) if values.size else float("nan")
        return RoiStatistics(
            name=self.names.get(key, key), roi_id=key if key in self.names else "",
            n_pixels=n_valid, n_removed=int(removed.sum()), mean=mean,
            median=float(np.median(values)) if values.size else float("nan"),
            sd=float(values.std(ddof=1)) if values.size > 1 else float("nan"),
            p05=float(np.percentile(values, 5)) if values.size else float("nan"),
            p95=float(np.percentile(values, 95)) if values.size else float("nan"),
            mean_dmodx=_nanmean(pixels.dmodx[kept]), mean_t2=_nanmean(pixels.t2[kept]),
            share_above_dcrit=share_above_dcrit,
            share_above_t2crit=_share_above(pixels.t2, valid, limits.t2_crit_095),
            share_outside=share_outside,
            outside_model=_roi_outside(limits, share_above_dcrit, share_outside),
            reference=reference,
            residual=None if reference is None or not values.size else mean - reference,
            interval=mean_half_width(
                None if pixels.scores is None or not kept.any()
                else pixels.scores[kept].astype(np.float64).mean(axis=0),
                limits.intervals, level=DEFAULT_LEVEL),
            assigned_class=given, reference_class=known, class_shares=shares)


@dataclass(frozen=True)
class RoiStatistics:
    """Statistics of one ROI's pixels predicted by one model (contract, Prediction ROIs).

    Attributes
    ----------
    name : str
        The ROI's name, or that of the layout's cell.
    roi_id : str
        The ROI's id; empty for a cell of a layout, which is not stored.
    n_pixels, n_removed : int
        Predicted pixels, and those of them left out by the DModX exclusion.
    mean, median, sd, p05, p95 : float
        Of the pixels kept; for a PLS-DA model of the values of the class given.
    mean_dmodx, mean_t2 : float
        Mean DModXPS and T²PS of the pixels kept.
    share_above_dcrit, share_above_t2crit, share_outside : float
        The share of the predicted pixels above DCrit, above T²Crit and above either, at
        0.95: ``share_outside`` is the part of the ROI that lies outside the model.
    outside_model : bool or None
        Whether the ROI as a whole is outside the model: its share above DCrit exceeds the
        90th percentile of the calibration ROIs' shares, or a PLS-DA model gives it no
        class. ``None``: the model has no such rule.
    reference, residual : float or None
        The known value, and mean minus known value.
    interval : float
        Half-width of the mean's 0.95 prediction interval; NaN without one.
    assigned_class, reference_class : str or None
        PLS-DA: the class given (``None``: most of its pixels are outside the model) and the
        known one.
    class_shares : tuple of float
        PLS-DA: per class of the model, the share of the pixels given it.
    """

    name: str
    roi_id: str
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
    share_outside: float
    outside_model: bool | None
    reference: float | None = None
    residual: float | None = None
    interval: float = float("nan")
    assigned_class: str | None = None
    reference_class: str | None = None
    class_shares: tuple[float, ...] = ()


@dataclass(frozen=True)
class RoiPredictionSummary:
    """The statistics per ROI of one model, and RMSEP and bias over the ROIs with a value.

    Attributes
    ----------
    model_id, model_name, target_name, unit : str
        The model, what it predicts and the unit of the predictions.
    classes : tuple of str
        The classes of a PLS-DA model, in the order of ``RoiStatistics.class_shares``.
    exclusion : float or None
        The DModX level above which pixels were left out; ``None``: none were.
    rois : tuple of RoiStatistics
        One per ROI or cell.
    rmsep, bias : float or None
        Over the ``n_reference`` ROIs with a known value.
    """

    model_id: str
    model_name: str
    target_name: str
    unit: str
    classes: tuple[str, ...]
    exclusion: float | None
    rois: tuple[RoiStatistics, ...]
    rmsep: float | None
    bias: float | None
    n_reference: int

    def rows(self) -> list[dict[str, Any]]:
        """The table, a dict per ROI: ``pandas.DataFrame(summary.rows())``. The fields of
        :class:`RoiStatistics`, with a column ``share <class>`` per class."""
        table = []
        for roi in self.rois:
            row = {f.name: getattr(roi, f.name) for f in fields(roi) if f.name != "class_shares"}
            row.update({f"share {name}": share
                        for name, share in zip(self.classes, roi.class_shares)})
            table.append(row)
        return table

    def save_csv(self, path: str | os.PathLike[str]) -> None:
        """Write the table as CSV (UTF-8), with the model, the target and its unit in every row,
        so that tables of several scans can be joined. A missing value is an empty cell."""
        said = {"model": self.model_name, "target": self.target_name, "unit": self.unit}
        table = [{**row, **said} for row in self.rows()]
        header = list(table[0]) if table else [f.name for f in fields(RoiStatistics)
                                               if f.name != "class_shares"] + list(said)
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, header)
            writer.writeheader()
            writer.writerows({key: "" if isinstance(value, float) and not np.isfinite(value)
                              else value for key, value in row.items()} for row in table)
        logger.info("Saved the statistics of {} ROI(s) to {}", len(table), path)


def _roi_inputs(project_path: str, rois: Sequence[TrainingROI], cancel: Callable[[], bool]
                ) -> Iterator[tuple[TrainingROI, np.ndarray | None,
                                    tuple[np.ndarray, np.ndarray] | None]]:
    """Read the next batch only as needed. A failed batch is retried per ROI by the caller."""
    for batch in _roi_batches(rois):
        _stop_if(cancel)
        try:
            stored = load_roi_spectra_batch(project_path, (r.spectra_storage_key for r in batch))
            snapshots = dict(iter_roi_reference_spectra(project_path, (r.roi_id for r in batch)))
        except (ValueError, KeyError):
            stored, snapshots = {}, {}
        for roi in batch:
            _stop_if(cancel)
            yield roi, stored.get(roi.spectra_storage_key), snapshots.get(roi.roi_id)
        del stored, snapshots


def _stop_if(cancel: Callable[[], bool]) -> None:
    if cancel():
        logger.info("Prediction of the ROIs canceled")
        raise CancelledError("The prediction of the ROIs was canceled")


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
    cancel: Callable[[], bool] = lambda: False,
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
    for roi, raw, snapshot in _roi_inputs(project_path, rois, cancel):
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
            if isinstance(exc, IncompatibleInputError):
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
    limits: ModelLimits,
    rois: Sequence[TrainingROI],
    datasets: Mapping[str, DatasetRecord],
    reference_corrections: Mapping[str, ReferenceCorrection],
    input_contracts: Mapping[str, InputContract],
    recipes: Mapping[str, dict[str, Any]],
    calibration_sets: Mapping[str, CalibrationSet],
    cancel: Callable[[], bool] = lambda: False,
) -> RoiPrediction:
    """Predict the stored pixels of ``rois`` with ``model_record`` (contract, Prediction ROIs).

    Each ROI uses its own reference correction and stored references; an ROI that does
    not fit the model is refused with the reason, the others are predicted.
    The saved model is used (with its projection data, so the pixels get
    DModXPS and T²PS). ``limits`` are the model's (:attr:`enginir.Model.limits`). Nothing is
    written to the project. ``cancel`` is asked before each ROI; when it returns ``True``
    the prediction stops with a :class:`~enginir.errors.CancelledError`.

    Parameters
    ----------
    project_path, model_record, limits:
        The project file, the model in it and its limits.
    rois:
        The ROIs to predict.
    datasets, reference_corrections, input_contracts, recipes, calibration_sets:
        The project's objects by id.
    cancel:
        See above.
    """
    result = RoiPrediction(limits, names={roi.roi_id: roi.name for roi in rois})
    for pixels in model_pixels(
            project_path=project_path, model_record=model_record, model_name=limits.model_name,
            rois=rois, datasets=datasets, reference_corrections=reference_corrections,
            input_contracts=input_contracts, recipes=recipes, calibration_sets=calibration_sets,
            refused=result.refused, incompatible=result.incompatible,
            wavelength_warnings=result.wavelength_warnings, cancel=cancel):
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
        result.pixels[roi.roi_id] = RoiPixels(y=y, dmodx=np.asarray(dmodx, np.float32),
                                              t2=np.asarray(t2, np.float32), scores=scores,
                                              outputs=outputs)
    for dataset_id, warning in result.wavelength_warnings.items():
        logger.warning("Dataset '{}': {}", dataset_id, warning)
    return result


def reference_values(assignments: Mapping[tuple[str, str], TargetAssignment],
                     target_id: str) -> dict[str, float]:
    """The known values of one target by ROI id (``RoiPrediction.reference_values``)."""
    return {roi_id: float(assignment.value) for (roi_id, of), assignment in assignments.items()
            if of == target_id}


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


def _roi_outside(limits: ModelLimits, share_above_dcrit: float, share_outside: float
                 ) -> bool | None:
    """The one rule for an ROI outside the model (contract, Prediction ROIs), used by the
    guidance check ``predict.rois_outside`` and the viewer's ring; ``None`` when the model
    stores no calibration shares at 0.95 (converted, before its refit) or no DCrit."""
    if limits.training_share_range is None or limits.dcrit_095 is None:
        return None
    if limits.classes and share_outside > 0.5:
        return True  # no class: most of its pixels are outside the model
    return bool(np.isfinite(share_above_dcrit)
                and share_above_dcrit > limits.training_share_range[2])


def _share_above(values: np.ndarray, valid: np.ndarray, crit: float | None) -> float:
    """The share of the ``valid`` pixels whose ``values`` exceed ``crit``; NaN when undefined."""
    if crit is None or not valid.any() or not np.isfinite(values[valid]).any():
        return float("nan")
    return float(np.mean(values[valid] > crit))


def _nanmean(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return float(finite.mean()) if finite.size else float("nan")


__all__ = ["RoiPixels", "RoiPrediction", "RoiPredictionSummary", "RoiStatistics", "predict_rois",
           "reference_values"]

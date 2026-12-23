"""What judges a model's predictions, apart from the model itself.

:class:`ModelLimits` holds the few numbers the statistics per ROI, the applicability limits
and the prediction intervals need. They are data: a program that keeps predictions stores
them beside its maps (:meth:`ModelLimits.to_dict`) and computes the statistics again later,
at another exclusion, without the project (:meth:`enginir.prediction.RoiPrediction.from_maps`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from .._checks import log_and_raise
from .._logging import get_logger
from ..io.project_store import load_model_artifact_refs, load_model_diagnostics
from ..project import ModelRecord, TargetDefinition
from ..validation.outliers import LIMIT_LEVEL, dmodx_level, dmodx_limit
from ._diagnostics import projection_of
from ._uncertainty import IntervalInputs, RoiScoreStatistics, interval_inputs

logger = get_logger(__name__)


@dataclass(frozen=True, eq=False)
class ModelLimits:
    """The limits and settings of one model that its predictions are judged by.

    From :attr:`enginir.Model.limits`. A limit is ``None`` where the model has none.

    Attributes
    ----------
    model_id, model_name : str
        The model.
    target_id, target_name, unit : str
        What it predicts; ``unit`` is that of the predictions (empty without one).
    limit_args : tuple of int or None
        *N*, *K* and *A* of the model (calibration pixels, bands, components), the arguments
        of :func:`~enginir.validation.dmodx_limit`; see :meth:`dmodx_limit`.
    dcrit_095, t2_crit_095 : float or None
        DCrit and T²Crit at 0.95: a pixel above one of them is outside the model.
    default_exclusion : float or None
        The DModX level above which the model's own fit leaves pixels out; ``None``: it
        leaves none out. The statistics use it unless told otherwise.
    training_share_range : tuple of float or None
        The 10th, 50th and 90th percentile of the share of pixels above DCrit over the
        calibration ROIs: an ROI above the last is outside the model.
    intervals : IntervalInputs or None
        What the prediction intervals need.
    classes : tuple of str
        The classes of a PLS-DA model, in the order of its predictions; empty for others.
    class_positions : tuple of int
        Their positions in the target's list of classes.
    """

    model_id: str
    model_name: str
    target_id: str
    target_name: str = ""
    unit: str = ""
    limit_args: tuple[int, int, int] | None = None
    dcrit_095: float | None = None
    t2_crit_095: float | None = None
    default_exclusion: float | None = None
    training_share_range: tuple[float, float, float] | None = None
    intervals: IntervalInputs | None = None
    classes: tuple[str, ...] = ()
    class_positions: tuple[int, ...] = ()

    @property
    def has_dmodx_limit(self) -> bool:
        """Whether N - 1 - A and K - A are at least 1, so that a DModX limit is defined."""
        if self.limit_args is None:
            return False
        n, k, a = self.limit_args
        return n - 1 - a >= 1 and k - a >= 1

    def dmodx_limit(self, level: float = LIMIT_LEVEL) -> float | None:
        """DCrit at ``level``, a probability between 0 and 1; ``None`` without one."""
        if not 0.0 < float(level) < 1.0:
            log_and_raise("A DModX level lies between 0 and 1, got {}", level)
        if level == LIMIT_LEVEL and self.dcrit_095 is not None:
            return self.dcrit_095  # the stored one
        if self.limit_args is None or not self.has_dmodx_limit:
            return None
        return dmodx_limit(*self.limit_args, level)

    def dmodx_level(self, value: float) -> float | None:
        """The level whose DCrit a DModXPS of ``value`` reaches, the inverse of
        :meth:`dmodx_limit`; ``None`` without a limit."""
        if self.limit_args is None or not self.has_dmodx_limit:
            return None
        return dmodx_level(value, *self.limit_args)

    def exclusion_level(self, exclude_dmodx: float | bool | None) -> float | None:
        """The DModX level an ``exclude_dmodx`` argument stands for: ``None`` the model's own
        setting, ``False`` no exclusion (``None``), a number that level."""
        if exclude_dmodx is None:
            return self.default_exclusion
        if exclude_dmodx is False:
            return None
        if exclude_dmodx is True or not 0.0 < float(exclude_dmodx) < 1.0:
            log_and_raise("exclude_dmodx must be a level between 0 and 1, False or None, got {}",
                          exclude_dmodx)
        return float(exclude_dmodx)

    def exclusion_limit(self, level: float | None) -> float | None:
        """The DModXPS above which pixels are left out at ``level``; ``None`` when none are (no
        level, or a model without a DModX limit: warned)."""
        if level is None:
            return None
        limit = self.dmodx_limit(level)
        if limit is None:
            logger.warning("Model '{}' has no DModX limit: pixels cannot be excluded by DModX",
                           self.model_name)
        return limit

    def excluded_pixels(self, prediction: np.ndarray, dmodx: np.ndarray | None,
                        exclude_dmodx: float | bool | None = None) -> np.ndarray:
        """The pixels the statistics leave out at an exclusion setting, as booleans in the shape
        of the map: :meth:`enginir.Prediction.excluded_pixels` for kept maps.

        Parameters
        ----------
        prediction, dmodx:
            The predictions and their DModXPS (without it nothing is left out).
        exclude_dmodx:
            A level between 0 and 1; ``False`` leaves nothing out; ``None`` (default) the
            model's own setting.
        """
        values = np.asarray(prediction)
        limit = self.exclusion_limit(self.exclusion_level(exclude_dmodx))
        if dmodx is None:
            return np.zeros(values.shape[:2], dtype=bool)
        return excluded_mask(values, dmodx, limit)

    def __eq__(self, other: object) -> bool:
        """By value, the arrays of the interval inputs included."""
        return self.to_dict() == other.to_dict() if isinstance(other, ModelLimits) \
            else NotImplemented

    def __hash__(self) -> int:
        return hash((self.model_id, self.model_name, self.default_exclusion))

    def to_dict(self) -> dict[str, Any]:
        """The limits as JSON data; :meth:`from_dict` gives them back."""
        return _plain(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelLimits:
        """The limits stored with :meth:`to_dict`.

        Data with a field this version does not know are refused: a later version judges by
        it, and leaving it out would give other results.
        """
        values = dict(data)
        unknown = sorted(set(values) - {field.name for field in fields(cls)})
        missing = sorted({"model_id", "model_name", "target_id"} - set(values))
        if unknown or missing:
            log_and_raise("These are not the limits of a model as this engiNIR stores them "
                          "(unknown: {}; missing: {})", unknown, missing)
        if values.get("intervals") is not None:
            inputs = dict(values["intervals"])
            if inputs.get("roi_scores") is not None:
                scores = dict(inputs["roi_scores"])
                for name in ("mean", "cov_inv"):
                    scores[name] = np.asarray(scores[name], dtype=np.float64)
                inputs["roi_scores"] = RoiScoreStatistics(**scores)
            values["intervals"] = IntervalInputs(**inputs)
        for name in ("limit_args", "training_share_range", "classes", "class_positions"):
            if values.get(name) is not None:
                values[name] = tuple(values[name])
        return cls(**values)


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


def _plain(value: Any) -> Any:
    """Dataclasses, tuples and arrays as dicts and lists."""
    if hasattr(value, "__dataclass_fields__"):
        return {field.name: _plain(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, np.ndarray):
        return value.tolist()
    return list(value) if isinstance(value, tuple) else value


def model_limits(*, project_path: str, model_record: ModelRecord, model_name: str,
                 target: TargetDefinition | None) -> ModelLimits:
    """The :class:`ModelLimits` of a stored model, read from the project: the predictive core
    and two arrays per calibration ROI, not the per-pixel diagnostics. ``target`` is ``None``
    for a model without one (PCA)."""
    blob = load_model_artifact_refs(project_path, model_record.model_id,
                                    keys=("prediction_model",)).get("prediction_model") or {}
    training = load_model_diagnostics(project_path, model_record.model_id,
                                      ("roi_share_above_dcrit", "roi_scores"))
    spec = model_record.fit_specification
    limits: dict[str, Any] = {}
    projection = projection_of(blob)
    if projection is not None:
        limits.update(
            limit_args=(int(blob.get("n_train", 0)) or 1, int(projection.x_mean.size),
                        int(projection.n_components)),
            dcrit_095=_finite(projection.dcrit), t2_crit_095=_finite(projection.t2_crit),
            intervals=interval_inputs(model_record.metrics, blob, training.get("roi_scores")))
    if model_record.model_type == "PLS-DA":
        limits.update(
            classes=tuple(str(name) for name in np.asarray(blob["target_names"]).reshape(-1)),
            class_positions=tuple(int(p) for p in np.asarray(blob["class_positions"]).reshape(-1)))
    return ModelLimits(
        model_id=model_record.model_id, model_name=model_name,
        target_id="" if target is None else target.target_id,
        target_name="" if target is None else target.name,
        unit="" if target is None else target.unit or "",
        default_exclusion=float(spec.exclusion_level) if spec.exclusion == "dmodx" else None,
        training_share_range=_percentiles(training.get("roi_share_above_dcrit")), **limits)


def _finite(value: float | None) -> float | None:
    return None if value is None or not np.isfinite(value) else float(value)


def _percentiles(shares: Any) -> tuple[float, float, float] | None:
    """10th, 50th and 90th percentile of the calibration ROIs' share above DCrit (0.95)."""
    values = np.asarray([] if shares is None else shares, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return None
    low, median, high = np.percentile(values, [10, 50, 90])
    return float(low), float(median), float(high)


__all__ = ["ModelLimits", "excluded_mask", "model_limits"]

"""Contributions: which bands make an ROI or a pixel different (diagnostics contract).

Follows SIMCA 18 (help, Contribution plots): the difference between two spectra in the
model's scaled units, band by band, times a weight. A spectrum is an ROI's mean, a pixel,
or the average of the calibration.

============  =============================================================================
Score         \\|w*\\| of the component (PCR: the loading), divided by its length
T²            \\|the combination of all w* that makes the difference in T²\\|, divided by its
              length; SIMCA's help does not say how its W*Range combines them
DModX         the residual (not the difference) times the square root of the share of the
              band the model explains, R²VX(cum)
Prediction    the scaled coefficient with its sign, divided by its length
============  =============================================================================
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._axis import SpectralAxis
from ._checks import log_and_raise
from ._logging import get_logger
from .prediction._diagnostics import Projection

logger = get_logger(__name__)

_EPS = 1e-10
#: What a contribution can explain.
KINDS = ("score", "t2", "dmodx", "prediction")


@dataclass(frozen=True)
class Contribution:
    """The contribution of every band to one figure of a spectrum.

    Attributes
    ----------
    of:
        ``"score"``, ``"t2"``, ``"dmodx"`` or ``"prediction"``.
    component:
        The component of a score, else ``None``.
    wavelengths, values:
        One value per band of the model; ``wavelength_unit`` names the axis. The sign of a score, T² or DModX contribution is
        that of the deviation: above or below what the spectrum is compared with.
    difference, weights:
        ``values = difference * weights``; ``difference`` in the model's scaled units (for
        DModX the residual).
    amount, compared_amount:
        The figure itself for the spectrum and for what it is compared with (DModX
        normalized; ``nan`` when the model has none).
    """

    of: str
    component: int | None
    wavelengths: np.ndarray
    values: np.ndarray
    difference: np.ndarray
    weights: np.ndarray
    amount: float
    compared_amount: float
    wavelength_unit: str = "nm"


@dataclass(frozen=True)
class Explanation:
    """A spectrum and what it is compared with, ready for every kind of contribution."""

    projection: Projection
    #: Coefficients in scaled units (``coef · x_std``), and the prediction at the mean;
    #: ``None`` for a PCA or a PLS-DA, which predict no single number.
    coefficients: np.ndarray | None
    offset: float
    axis: SpectralAxis
    #: The spectra in scaled units, centered on the calibration mean (the average is zeros).
    spectrum: np.ndarray
    compared: np.ndarray
    #: The share of each band that the model explains; ``None`` when it cannot be told.
    explained: np.ndarray | None

    def contribution(self, of: str = "score", component: int = 1) -> Contribution:
        """The contribution of every band to ``of``."""
        if of not in KINDS:
            log_and_raise("of must be one of {}, got {!r}", KINDS, of)
        rotations, variances = self.projection.rotations, self.projection.score_variances
        n = self.projection.n_components
        if of == "score" and not 1 <= component <= n:
            log_and_raise("The model has {} component(s); there is no component {}", n, component)
        difference = self.spectrum - self.compared
        if of == "score":
            axis = rotations[:, component - 1]
            weights, amounts = np.abs(_unit(axis)), (self.spectrum @ axis, self.compared @ axis)
        elif of == "t2":
            combined = rotations @ ((difference @ rotations) / variances)
            weights = np.abs(_unit(combined))
            amounts = tuple(float(np.sum((z @ rotations) ** 2 / variances))
                            for z in (self.spectrum, self.compared))
        elif of == "prediction":
            coefficients = self.coefficients
            if coefficients is None:
                log_and_raise("Contributions to the predicted value exist for models that "
                              "predict one number")
            weights = _unit(coefficients)
            amounts = tuple(float(z @ coefficients) + self.offset
                            for z in (self.spectrum, self.compared))
        else:
            if self.explained is None:
                log_and_raise("The contributions to DModX need the spectra of all "
                              "calibration ROIs of the model, and one was deleted")
            difference = self._residual(self.spectrum)
            weights = np.sqrt(self.explained)
            amounts = tuple(self._dmodx(z) for z in (self.spectrum, self.compared))
        return Contribution(of, component if of == "score" else None, self.axis.values,
                            difference * weights, difference, weights, float(amounts[0]),
                            float(amounts[1]), self.axis.unit)

    def _residual(self, z: np.ndarray) -> np.ndarray:
        return z - (z @ self.projection.rotations) @ self.projection.loadings.T

    def _dmodx(self, z: np.ndarray) -> float:
        s0 = self.projection.s0
        if s0 is None or not s0 > _EPS:
            return float("nan")
        dof = max(z.size - self.projection.n_components, 1)
        return float(np.sqrt(np.sum(self._residual(z) ** 2) / dof) / s0)


def _unit(vector: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    if length < _EPS:
        logger.warning("A weight vector of length {:g} gives no contributions", length)
        return np.zeros_like(vector)
    return vector / length


def explain(blob: dict[str, Any], projection: Projection, axis: SpectralAxis,
            spectrum: np.ndarray, compared: np.ndarray | None,
            explained: np.ndarray | None) -> Explanation:
    """Two preprocessed spectra in the scaled units of a saved model; ``compared`` ``None``
    is the average of the calibration."""
    def scaled(x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - projection.x_mean) / projection.x_std

    columns = np.asarray(blob["coef_"], dtype=np.float64).reshape(projection.x_mean.size, -1)
    single = np.ndim(blob["coef_"]) == 1
    offset = float(np.asarray(blob["intercept_"], dtype=np.float64).reshape(-1)[0]
                   + projection.x_mean @ columns[:, 0]) if single else 0.0
    return Explanation(projection, columns[:, 0] * projection.x_std if single else None, offset,
                       axis, scaled(spectrum),
                       np.zeros(projection.x_mean.size) if compared is None else scaled(compared),
                       explained)


def explained_share(projection: Projection, pixels: Iterable[np.ndarray]) -> np.ndarray:
    """R²VX(cum): the share of the variance of each band that all components explain.

    The scores of the calibration are uncorrelated, so the explained part follows from the
    stored loadings and score variances; ``pixels`` (the preprocessed calibration spectra)
    give the whole.
    """
    count, squares = 0, np.zeros(projection.x_mean.size)
    for X in pixels:
        z = np.subtract(X, projection.x_mean, dtype=np.float64)
        squares += np.einsum("ij,ij->j", z, z)
        count += len(z)
    if count < 2:
        log_and_raise("The calibration has {} pixel(s); no share can be told", count)
    variance = squares / (count - 1) / projection.x_std ** 2
    explained = projection.loadings ** 2 @ projection.score_variances
    return np.clip(explained / np.maximum(variance, _EPS * max(float(variance.max()), _EPS)),
                   0.0, 1.0)


__all__ = ["KINDS", "Contribution", "Explanation", "explain", "explained_share"]

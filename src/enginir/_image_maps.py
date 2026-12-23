"""Images of a scan with one value per pixel: a band, the area of a band, the similarity
to a spectrum, or a PCA score.

Without Qt: :meth:`enginir.Dataset.image` gives them to scripts, and the viewer's
Spatial Image shows them. Both hand in a function that reads corrected frames.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from ._checks import log_and_raise
from ._logging import get_logger
from .models._gram import Moments, gram_pca

if TYPE_CHECKING:
    from .preprocessing import PreprocessingRecipe

logger = get_logger(__name__)

#: Frames corrected at a time, so a scan is never in memory a second time.
_BLOCK_FRAMES = 128
#: Pixels, spread evenly, from which the preprocessing and a PCA learn what they need.
_LEARNING_PIXELS = 20_000
_EPS = 1e-10

#: ``reader(first, stop, bands)``: the corrected spectra ``(frames, rows, bands)`` of the
#: frames ``first`` to ``stop - 1``, float32, not finite for pixels without data;
#: ``bands=None`` for all of them.
SignalReader = Callable[[int, int, np.ndarray | None], np.ndarray]


class ImageCancelledError(RuntimeError):
    """The calculation of an image was stopped by its caller."""


def area_weights(wavelengths: np.ndarray, first: float, last: float
                 ) -> tuple[np.ndarray, np.ndarray]:
    """The bands from ``first`` to ``last`` of the axis and the weights whose sum is their area.

    The area between the spectrum and the straight line from its first to its last band,
    by the trapezoidal rule: positive for a band that rises above the line.
    """
    axis = np.asarray(wavelengths, dtype=np.float64)
    low, high = sorted((float(first), float(last)))
    bands = np.flatnonzero((axis >= low) & (axis <= high))
    if bands.size < 3:
        log_and_raise("A band area needs at least 3 bands; {:g} to {:g} holds {}", low, high,
                      bands.size)
    bands = bands[np.argsort(axis[bands])]
    steps = np.diff(axis[bands])
    weights = np.zeros(bands.size)
    weights[:-1] += steps / 2
    weights[1:] += steps / 2
    weights[[0, -1]] -= steps.sum() / 2  # the area below the line between the two ends
    return bands, weights.astype(np.float32)


@dataclass(frozen=True)
class Band:
    """The preprocessed signal of one band (its index)."""

    band: int


@dataclass(frozen=True)
class BandArea:
    """The area of the signal between two wavelengths (:func:`area_weights`), without
    preprocessing, since a derivative or a normalized spectrum has no meaningful area."""

    first: float
    last: float


@dataclass(frozen=True)
class Similarity:
    """The correlation, -1 to 1, of each pixel's spectrum with ``spectrum`` (every band, in the
    image's signal unit), both after the preprocessing."""

    spectrum: np.ndarray


@dataclass(frozen=True)
class PcaScore:
    """The score of one component (from 1) of a PCA of centered, preprocessed spectra: of the
    pixels in ``regions`` (first and last frame, first and last row), or of the whole scan."""

    component: int
    regions: tuple[tuple[int, int, int, int], ...] = ()


@dataclass(frozen=True)
class ScanImage:
    """An image ``(rows, frames)``, NaN without data, and what it was made with."""

    values: np.ndarray
    #: The spectrum compared with, or the loading, one value per band (NaN where the
    #: preprocessing leaves a band out); ``None`` for a band and a band area.
    curve: np.ndarray | None = None
    #: The share of the spectral variance a PCA component explains.
    r2x: float | None = None


#: Gives one value per spectrum (row) of the preprocessed spectra.
_Score = Callable[[np.ndarray], np.ndarray]


def scan_image(reader: SignalReader, n_frames: int, height: int, wavelengths: np.ndarray,
               what: Band | BandArea | Similarity | PcaScore, *,
               recipe: PreprocessingRecipe | None = None, signal_unit: str | None = None,
               cancelled: Callable[[], bool] = lambda: False) -> ScanImage:
    """One value per pixel of a scan. MSC and EMSC learn one reference from pixels spread
    over the whole scan."""
    steps: list[Any] = []
    kept = np.arange(len(wavelengths))
    if recipe is not None and not isinstance(what, BandArea):
        steps = [step for _name, step in recipe.build_steps(wavelengths, signal_unit=signal_unit)]
        kept = np.asarray(recipe.output_band_indices(wavelengths)) if steps else kept
    bands: np.ndarray | None = None  # those to read; all of them for a whole spectrum
    curve = r2x = None
    if steps:
        spectra = _learning_pixels(reader, n_frames, height)
        for step in steps:
            spectra = step.fit(spectra).transform(spectra)
    if isinstance(what, Similarity):
        reference = _apply(steps, np.asarray(what.spectrum, dtype=np.float32)[np.newaxis])[0]
        score, curve = _correlation(reference), reference
    elif isinstance(what, PcaScore):
        spectra = _apply(steps, _learning_pixels(reader, n_frames, height, what.regions))
        score, curve, r2x = _component(spectra, what.component)
    elif isinstance(what, BandArea):
        bands, weights = area_weights(wavelengths, what.first, what.last)
        score = _weighted(weights)
    else:
        column = np.flatnonzero(kept == what.band)
        if not column.size:
            log_and_raise("The preprocessing leaves out the band at {:g}; choose another one",
                          float(wavelengths[what.band]))
        if not steps:
            bands, column = column, np.array([0])
        score = _column(int(column[0]))
    image = np.empty((height, n_frames), dtype=np.float32)
    for start in range(0, n_frames, _BLOCK_FRAMES):
        if cancelled():
            raise ImageCancelledError("The image was canceled")
        stop = min(start + _BLOCK_FRAMES, n_frames)
        spectra = reader(start, stop, bands)
        spectra = spectra.reshape(-1, spectra.shape[-1])
        valid = np.isfinite(spectra).all(axis=1)
        values = np.full(len(spectra), np.nan, dtype=np.float32)
        if valid.any():
            values[valid] = score(_apply(steps, spectra if valid.all() else spectra[valid]))
        image[:, start:stop] = values.reshape(stop - start, height).T
    if curve is not None:
        full = np.full(len(wavelengths), np.nan)
        full[kept] = curve
        curve = full
    return ScanImage(image, curve, r2x)


def _apply(steps: list[Any], spectra: np.ndarray) -> np.ndarray:
    for step in steps:
        spectra = step.transform(spectra)
    return spectra


def _column(index: int) -> _Score:
    return lambda spectra: spectra[:, index]


def _weighted(weights: np.ndarray) -> _Score:
    return lambda spectra: spectra @ weights


def _correlation(reference: np.ndarray) -> _Score:
    centered = reference - reference.mean()
    norm = float(np.linalg.norm(centered))
    if norm < _EPS:
        log_and_raise("The spectrum to compare with is flat; it has no shape to look for")

    def score(spectra: np.ndarray) -> np.ndarray:
        deviations = spectra - spectra.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(deviations, axis=1)
        flat = norms < _EPS  # no shape: similar to nothing
        return np.where(flat, np.nan, deviations @ (centered / norm) / np.where(flat, 1.0, norms))

    return score


def _component(spectra: np.ndarray, component: int) -> tuple[_Score, np.ndarray, float]:
    if not 1 <= component < min(spectra.shape):
        log_and_raise("Component {} needs more than {} pixels and bands, there are {} and {}",
                      component, component, *spectra.shape)
    mean = spectra.mean(axis=0, dtype=np.float64)
    centered = spectra - mean
    none = np.zeros((spectra.shape[1], 0))
    factors = gram_pca(Moments(n=float(len(spectra)), x_mean=mean, y_mean=np.zeros(0),
                               cxx=centered.T @ centered, cxy=none, cyy=np.zeros((0, 0))),
                       component, x_scaling="center")
    if factors.total_ss < _EPS:
        log_and_raise("The spectra are all equal; a PCA finds nothing in them")
    loading = factors.components[-1]
    centre, weights = mean.astype(np.float32), loading.astype(np.float32)
    return (lambda pixels: (pixels - centre) @ weights, loading,
            float(factors.eigenvalues[component - 1] / factors.total_ss))


def roi_values(image: np.ndarray, bounds: tuple[int, int, int, int]) -> dict[str, float]:
    """Mean, SD, smallest and largest value of ``image`` inside an ROI (first and last frame,
    first and last row), without the pixels that have no data; empty when none has."""
    f0, f1, r0, r1 = bounds
    values = image[r0:r1 + 1, f0:f1 + 1]
    values = values[np.isfinite(values)].astype(np.float64)
    if not values.size:
        return {}
    return {"mean": float(values.mean()),
            "sd": float(values.std(ddof=1)) if values.size > 1 else float("nan"),
            "min": float(values.min()), "max": float(values.max())}


def _learning_pixels(reader: SignalReader, n_frames: int, height: int,
                     regions: tuple[tuple[int, int, int, int], ...] = ()) -> np.ndarray:
    """At most :data:`_LEARNING_PIXELS` corrected spectra with data, spread evenly over
    ``regions``, or over the scan without any."""
    regions = regions or ((0, n_frames - 1, 0, height - 1),)
    n_pixels = sum((f1 - f0 + 1) * (r1 - r0 + 1) for f0, f1, r0, r1 in regions)
    share = min(1.0, _LEARNING_PIXELS / n_pixels)
    found = []
    for f0, f1, r0, r1 in regions:
        n_read = max(1, round((f1 - f0 + 1) * share))
        for frame in np.unique(np.linspace(f0, f1, n_read).astype(int)):
            spectra = reader(int(frame), int(frame) + 1, None)[0, r0:r1 + 1]
            found.append(spectra[np.isfinite(spectra).all(axis=1)])
    spectra = np.concatenate(found)
    if not spectra.size:
        log_and_raise("The scan has no pixel with data")
    return spectra

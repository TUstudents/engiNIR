"""Images of a scan with one value per pixel: a band, or the area of a band.

Without Qt: :meth:`enginir.Dataset.image` gives them to scripts, and the viewer's
Spatial Image shows them. Both hand in a function that reads corrected frames.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from ._checks import log_and_raise
from ._logging import get_logger

if TYPE_CHECKING:
    from .preprocessing import PreprocessingRecipe

logger = get_logger(__name__)

#: Frames corrected at a time, so a scan is never in memory a second time.
_BLOCK_FRAMES = 128
#: Pixels, spread over the scan, from which MSC and EMSC learn the image's one reference.
_REFERENCE_PIXELS = 20_000

#: ``reader(first, stop, bands)``: the corrected spectra ``(frames, rows, bands)`` of the
#: frames ``first`` to ``stop - 1``, float32, not finite for pixels without data;
#: ``bands=None`` for all of them.
SignalReader = Callable[[int, int, np.ndarray | None], np.ndarray]


class ImageCancelledError(RuntimeError):
    """The calculation of an image was stopped by its caller."""


def area_weights(wavelengths: np.ndarray, first: float, last: float
                 ) -> tuple[np.ndarray, np.ndarray]:
    """The bands from ``first`` to ``last`` (nm) and the weights whose sum is their area.

    The area between the spectrum and the straight line from its first to its last band,
    by the trapezoidal rule: positive for a band that rises above the line.
    """
    axis = np.asarray(wavelengths, dtype=np.float64)
    low, high = sorted((float(first), float(last)))
    bands = np.flatnonzero((axis >= low) & (axis <= high))
    if bands.size < 3:
        log_and_raise("A band area needs at least 3 bands; {:g} to {:g} nm holds {}", low, high,
                      bands.size)
    bands = bands[np.argsort(axis[bands])]
    steps = np.diff(axis[bands])
    weights = np.zeros(bands.size)
    weights[:-1] += steps / 2
    weights[1:] += steps / 2
    weights[[0, -1]] -= steps.sum() / 2  # the area below the line between the two ends
    return bands, weights.astype(np.float32)


def scan_image(reader: SignalReader, n_frames: int, height: int, wavelengths: np.ndarray, *,
               band: int | None = None, area: tuple[float, float] | None = None,
               recipe: PreprocessingRecipe | None = None, signal_unit: str | None = None,
               cancelled: Callable[[], bool] = lambda: False) -> np.ndarray:
    """One value per pixel of a scan, ``(rows, frames)`` float32; NaN without data.

    Either the preprocessed signal of ``band`` (an index), or the ``area`` between two
    wavelengths (:func:`area_weights`) of the signal without preprocessing, since a
    derivative or a normalized spectrum has no meaningful area. MSC and EMSC learn one
    reference from pixels spread over the whole scan.
    """
    steps: list[Any] = []
    column = 0
    if area is not None and band is None:
        bands, weights = area_weights(wavelengths, *area)
    elif band is not None and area is None:
        bands, weights = np.array([band]), np.ones(1, dtype=np.float32)
        if recipe is not None:
            steps = [step for _name, step in recipe.build_steps(wavelengths,
                                                                signal_unit=signal_unit)]
        if recipe is not None and steps:
            kept = np.flatnonzero(np.asarray(recipe.output_band_indices(wavelengths)) == band)
            if not kept.size:
                log_and_raise("The preprocessing leaves out the band at {:g}; choose another one",
                              float(wavelengths[band]))
            column = int(kept[0])
            _fit_steps(steps, reader, n_frames, height)
    else:
        log_and_raise("Give either the band or the band area of the image")
    image = np.empty((height, n_frames), dtype=np.float32)
    for start in range(0, n_frames, _BLOCK_FRAMES):
        if cancelled():
            raise ImageCancelledError("The image was canceled")
        stop = min(start + _BLOCK_FRAMES, n_frames)
        if steps:
            values = _preprocessed(reader(start, stop, None), steps)[..., column]
        else:
            values = reader(start, stop, bands) @ weights
        image[:, start:stop] = values.T
    return image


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


def _fit_steps(steps: list[Any], reader: SignalReader, n_frames: int, height: int) -> None:
    """Fit the preprocessing on pixels of frames spread evenly over the scan."""
    n_sampled = min(n_frames, max(1, _REFERENCE_PIXELS // height))
    frames = np.unique(np.linspace(0, n_frames - 1, n_sampled).astype(int))
    spectra = np.concatenate([reader(int(frame), int(frame) + 1, None) for frame in frames])
    spectra = spectra.reshape(-1, spectra.shape[-1])
    spectra = spectra[np.isfinite(spectra).all(axis=1)]
    if not spectra.size:
        log_and_raise("The scan has no pixel with data")
    for step in steps:
        spectra = step.fit(spectra).transform(spectra)


def _preprocessed(spectra: np.ndarray, steps: list[Any]) -> np.ndarray:
    """``(frames, rows, bands)`` after the fitted steps; pixels without data stay NaN."""
    shape = spectra.shape[:2]
    spectra = spectra.reshape(-1, spectra.shape[-1])
    valid = np.isfinite(spectra).all(axis=1)
    values = spectra[valid]
    if values.size:
        for step in steps:
            values = step.transform(values)
    result = np.full((spectra.shape[0], values.shape[1]), np.nan, dtype=np.float32)
    result[valid] = values
    return result.reshape(*shape, -1)

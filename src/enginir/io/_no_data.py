"""Pixels without data: one rule for predictions, ROIs, fits, binning and images.

A pixel has no data when one of its values is not finite (masked pixels of an
already corrected file), or when every band holds the ENVI header's ``data ignore
value``. Every band, because an ignore value such as 0 is also a possible value of
a single band. The stored pixels stay as recorded; the callers leave these pixels
out or refuse them (prediction-runtime contract).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from enginir._checks import log_and_raise

#: ENVI header field with the value of pixels without data.
IGNORE_VALUE_KEY = "data ignore value"


def ignore_value(meta: Mapping[str, Any]) -> float | None:
    """The file's ``data ignore value``, or ``None`` when it has none (or it is not finite:
    such pixels have no data anyway)."""
    try:
        value = float(meta[IGNORE_VALUE_KEY])
    except (KeyError, TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def ignored_pixels(spectra: np.ndarray, ignore: float | None) -> np.ndarray | None:
    """Mask (the shape without bands) of the pixels whose every band is ``ignore``; or ``None``."""
    if ignore is None or spectra.shape[-1] == 0:
        return None
    if spectra.dtype.kind == "f":
        with np.errstate(over="ignore"):
            value: Any = spectra.dtype.type(ignore)  # as the file holds it, e.g. in float32
    else:
        value = ignore
    mask = spectra[..., 0] == value  # one band rules out nearly every pixel with data
    if not mask.any():
        return None
    mask[mask] = (spectra[mask] == value).all(axis=-1)
    return mask if mask.any() else None


def pixels_without_data(spectra: np.ndarray, ignore: float | None) -> np.ndarray | None:
    """Mask of the rows of ``(n_pixels, n_bands)`` spectra that have no data; ``None`` if all do."""
    mask = ignored_pixels(spectra, ignore)
    if spectra.dtype.kind == "f":
        not_finite = ~np.isfinite(spectra).all(axis=1)
        if not_finite.any():
            mask = not_finite if mask is None else mask | not_finite
    return mask


def check_calibration_pixels(name: str, spectra: np.ndarray, ignore: float | None) -> None:
    """Refuse the spectra of a calibration ROI when pixels of it have no data."""
    mask = pixels_without_data(spectra, ignore)
    if mask is not None:
        log_and_raise("ROI '{}' has {} of {} pixels without data (values that are not finite, or "
                      "the file's data ignore value). A calibration ROI needs data in every "
                      "pixel: draw it smaller, or make it a prediction ROI", name,
                      int(mask.sum()), mask.size, depth=2)


__all__ = ["IGNORE_VALUE_KEY", "check_calibration_pixels", "ignore_value", "ignored_pixels",
           "pixels_without_data"]

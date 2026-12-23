"""The spectral axis of a dataset, an ROI or a model: its values and their unit.

A project stores an axis in the unit of its file: wavelengths in nm, wavenumbers in cm⁻¹,
a Raman shift, or the band numbers of a file without either (project-schema contract,
Spectral axes). Two axes are compared here and nowhere else, so a file in cm⁻¹ and one in
nm with the same bands are the same axis. A light module: it imports only NumPy.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np

from ._logging import get_logger

logger = get_logger(__name__)

#: The units of a stored axis. ``raman_shift`` is in cm⁻¹ from the laser line, not a
#: wavenumber; ``unknown`` keeps the numbers of a file in any other unit.
AXIS_UNITS = ("nm", "cm-1", "raman_shift", "band_index", "unknown")
_NAMES = {"nm": ("Wavelength", "nm"), "cm-1": ("Wavenumber", "cm⁻¹"),
          "raman_shift": ("Raman shift", "cm⁻¹"), "band_index": ("Band", ""),
          "unknown": ("Spectral axis", "")}
#: What readers and users call the units, in lower case; lengths with their factor to nm.
_ALIASES = {"nanometers": "nm", "1/cm": "cm-1", "cm⁻¹": "cm-1", "wavenumber": "cm-1",
            "wavenumbers": "cm-1"}
_LENGTHS = {"um": 1e3, "µm": 1e3, "micrometers": 1e3}
#: Two axes of one unit are equal within this (nm or cm⁻¹) ...
_ATOL = 1e-6
#: ... and those of two units within the rounding of two float32 axes, relative.
_RTOL_CONVERTED = 3e-7


class SpectralAxis(NamedTuple):
    """The values of an axis, one per band, and their unit (one of :data:`AXIS_UNITS`)."""

    values: np.ndarray
    unit: str = "nm"

    @property
    def name(self) -> str:
        """``"Wavelength"``, ``"Wavenumber"``, ``"Raman shift"``, ``"Band"``, ..."""
        return _NAMES[self.unit][0]

    @property
    def symbol(self) -> str:
        """``"nm"`` or ``"cm⁻¹"``; ``""`` for band numbers and an unknown unit."""
        return _NAMES[self.unit][1]

    @property
    def label(self) -> str:
        """The axis label of a plot, e.g. ``"Wavenumber (cm⁻¹)"``."""
        return f"{self.name} ({self.symbol})" if self.symbol else self.name

    @property
    def table_unit(self) -> str:
        """The unit as the head of an exported table has it, ``"nm"``, ``"cm-1"`` or ``""``."""
        return self.symbol.replace("⁻¹", "-1")

    def in_nm(self) -> np.ndarray | None:
        """The values as wavelengths in nm, or ``None`` when they are none."""
        values = np.asarray(self.values, dtype=np.float64).reshape(-1)
        if self.unit == "nm":
            return values
        if self.unit == "cm-1" and values.size and bool(np.all(values > 0)):
            return 1e7 / values
        return None

    def nearest(self, nm: float) -> int:
        """The band nearest a wavelength in nm; of an axis without wavelengths, the band
        whose number is nearest."""
        values = self.in_nm()
        return int(np.argmin(np.abs((self.values if values is None else values) - nm)))

    def same_as(self, other: SpectralAxis) -> bool:
        """Whether both axes have the same bands, in the same or another unit."""
        difference = self._compared_with(other)
        return difference is not None and bool(np.all(difference[0] <= difference[1]))

    def _compared_with(self, other: SpectralAxis) -> tuple[np.ndarray, np.ndarray] | None:
        """The difference per band and the one that counts as equal; ``None`` for axes that
        cannot be compared."""
        # At the precision a project stores: a file's float64 axis is its stored copy.
        mine, theirs = (np.asarray(axis.values, dtype=np.float32).reshape(-1).astype(np.float64)
                        for axis in (self, other))
        if mine.shape != theirs.shape:
            return None
        if self.unit == other.unit or "unknown" in (self.unit, other.unit):
            return np.abs(mine - theirs), np.full(mine.shape, _ATOL)
        first, second = self.in_nm(), other.in_nm()
        if first is None or second is None:
            return None
        return np.abs(first - second), np.maximum(_ATOL, _RTOL_CONVERTED * first)

    def mismatch(self, model: SpectralAxis, tolerance: float = 0.0) -> str | None:
        """How this axis of a scan differs from a model's, in words, or ``None``.

        Band numbers and axes of another length are not compared. A difference above
        ``tolerance`` is named with the band where it is largest.
        """
        if "band_index" in (self.unit, model.unit) or np.size(self.values) != np.size(model.values):
            return None
        compared = self._compared_with(model)
        if compared is None:
            return (f"the scan's axis is a {self.name.lower()}, the model's a "
                    f"{model.name.lower()}")
        difference, allowed = compared
        if np.all(difference <= np.maximum(allowed, tolerance)):
            return None
        worst = int(np.argmax(difference))
        scan, reference = (self, model) if self.unit == model.unit else (
            axis if (nm := axis.in_nm()) is None else SpectralAxis(nm)
            for axis in (self, model))
        unit = f" {scan.symbol}" if scan.symbol else ""
        return (f"wavelengths differ from the model's by up to {difference[worst]:.4g}{unit} "
                f"(band {worst}: {scan.values[worst]:.6g}{unit}, model "
                f"{reference.values[worst]:.6g}{unit})")


def convert_range(limits: tuple[float, float], unit: str, to: str) -> tuple[float, float] | None:
    """``(low, high)`` in another unit; ``None`` between units that do not convert."""
    if unit == to:
        return limits
    if {unit, to} != {"nm", "cm-1"} or min(limits) <= 0:
        return None
    low, high = sorted(1e7 / float(limit) for limit in limits)
    return low, high


def is_band_numbers(values: object) -> bool:
    """Whether an axis is the band numbers 0, 1, ..., n - 1 of a file without wavelengths."""
    axis = np.asarray(values, dtype=np.float64).reshape(-1)
    return axis.size > 1 and bool(np.allclose(axis, np.arange(axis.size), atol=1e-6, rtol=0.0))


def project_axis(values: Any, meta: Mapping[str, Any] | None = None) -> SpectralAxis:
    """The axis of loaded data as a project stores it.

    Wavelengths and wavenumbers keep the file's numbers; micrometers are multiplied by
    1000. ``meta["x_units"]`` names the unit (nm without it); a name that is none of
    :data:`AXIS_UNITS` gives ``"unknown"``. The band order is kept.
    """
    axis = np.asarray(values, dtype=np.float64).reshape(-1)
    named = str((meta or {}).get("x_units") or "nm").strip().lower()
    if named == "band_index" or is_band_numbers(axis):
        return SpectralAxis(axis, "band_index")
    if named in _LENGTHS:
        return SpectralAxis(axis * _LENGTHS[named], "nm")
    unit = _ALIASES.get(named, named)
    if unit not in AXIS_UNITS:
        logger.warning("The spectral axis is in {!r}, not in nm or cm⁻¹; its numbers are kept",
                       named)
        unit = "unknown"
    return SpectralAxis(axis, unit)


def unit_in_file(meta: Mapping[str, Any] | None) -> str:
    """What the file itself calls the unit of its axis; ``""`` when it says nothing."""
    meta = meta or {}
    return str(meta.get("wavelength units") or meta.get("x_units") or "").strip()


__all__ = ["AXIS_UNITS", "SpectralAxis", "convert_range", "is_band_numbers", "project_axis",
           "unit_in_file"]

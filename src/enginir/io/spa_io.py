"""Reader for Thermo Scientific OMNIC ``.spa`` single-spectrum files.

The layout is the one the open OMNIC readers document (SpectroChemPy's
``read_omnic``, among others): a directory of 16-byte entries from offset 304
whose first byte is a key; key 2 points to the spectrum header, key 3 to the
intensities, key 0 or 1 ends the directory. Checked against OMNIC files of
SpectroChemPy's test data (absorbance spectra 6000–650 cm⁻¹, a single-beam
spectrum and an interferogram; 2018 and 2020), which the earlier fixed-offset
reader refused; the tests use files written in the same layout. A file it cannot
read is refused with a message that says what is missing.

Byte offsets (little endian):

==============  ===========================================================
``30``          title, null-terminated ASCII (up to 256 bytes)
``296``         acquisition time, uint32 seconds since 1899-12-31 00:00
``304 + 16 i``  directory entry ``i``: key (uint8) at ``+0``; for key 2 the
                header offset (uint32) at ``+2``; for key 3 the data offset
                (uint32) at ``+2`` and its size in bytes (uint32) at ``+6``
header ``+4``   number of points (uint32)
header ``+8``   X unit (uint8): 1 cm-1, 2 data points, 3 nm, 4 µm, 32 Raman shift
header ``+12``  Y unit (uint8), e.g. 17 absorbance, 16 transmittance, 15 single beam
header ``+16``  first X (float32)
header ``+20``  last X (float32)
==============  ===========================================================
"""

from __future__ import annotations

import os
import struct
from datetime import datetime, timedelta, timezone

import numpy as np

from enginir._checks import log_and_raise
from enginir._logging import get_logger

from ..errors import DataFileError
from ._common import base_meta, require_file
from ._types import SpectralData

logger = get_logger(__name__)

_TITLE, _TITLE_LENGTH, _TIME, _DIRECTORY, _ENTRY = 30, 256, 296, 304, 16
_HEADER_KEY, _DATA_KEY, _END_KEYS = 2, 3, (0, 1)
_MAX_ENTRIES = 64  # a directory that does not end within this is not an SPA directory
#: X unit codes: the project's axis units (``raman_shift`` is relative to the laser line
#: and is never converted to nm).
_X_UNITS = {1: "cm-1", 2: "data_points", 3: "nm", 4: "um", 32: "raman_shift"}
_Y_UNITS = {
    11: "reflectance",
    12: "log(1/R)",
    15: "single_beam",
    16: "transmittance",
    17: "absorbance",
    20: "kubelka_munk",
    22: "volts",
    26: "photoacoustic",
    31: "raman_intensity",
}
_EPOCH = datetime(1899, 12, 31, tzinfo=timezone.utc)


class SPAError(DataFileError):
    """Raised for invalid or unreadable SPA files."""


def load_spa(path: str | os.PathLike[str]) -> SpectralData:
    """Load the spectrum of a Thermo OMNIC ``.spa`` file.

    Parameters
    ----------
    path:
        ``.spa`` file.

    Returns
    -------
    SpectralData
        ``X`` of shape ``(1, n_points)``, the X axis as ``wavelengths`` in the
        file's unit (``meta["x_units"]``: ``"cm-1"``, ``"nm"``, ``"um"`` or
        ``"raman_shift"``), and ``meta`` with the common keys plus ``"title"``,
        ``"date"`` (ISO 8601, UTC) and ``"data_type"``.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    SPAError
        If the file has no SPA directory, header or data, or is truncated.
    """
    path = require_file(path)
    with open(path, "rb") as fh:
        content = fh.read()  # one spectrum: a few kilobytes
    if len(content) < _DIRECTORY + _ENTRY:
        log_and_raise("{} has {} bytes; an SPA file has at least {}", path, len(content),
                      _DIRECTORY + _ENTRY, error=SPAError)
    header_at, data_at, data_size = _directory(content, path)
    if header_at + 24 > len(content):
        log_and_raise("{} is truncated: its spectrum header at offset {} ends after the file",
                      path, header_at, error=SPAError)
    n_points = struct.unpack_from("<I", content, header_at + 4)[0]
    x_code, y_code = content[header_at + 8], content[header_at + 12]
    x_first, x_last = struct.unpack_from("<ff", content, header_at + 16)
    if n_points == 0:
        log_and_raise("{} declares zero data points", path, error=SPAError)
    if data_size < 4 * n_points or data_at + 4 * n_points > len(content):
        log_and_raise("{} is truncated: {} points need {} bytes at offset {}, the file has {}",
                      path, n_points, 4 * n_points, data_at, max(0, len(content) - data_at),
                      error=SPAError)
    x_units = _X_UNITS.get(x_code)
    if x_units is None:
        logger.warning("{}: X unit code {} is not known; the axis is kept as it is", path,
                       x_code)
        x_units = "unknown"

    meta = base_meta(path, "spa", x_units)
    meta.update(title=_text(content, _TITLE, _TITLE_LENGTH), date=_date(content),
                data_type=_Y_UNITS.get(y_code, "unknown"))
    X = np.frombuffer(content, dtype="<f4", count=n_points, offset=data_at)
    X = X.astype(np.float64).reshape(1, -1)
    axis = np.linspace(float(x_first), float(x_last), n_points)
    logger.info("Loaded SPA: shape {} from {}", X.shape, path)
    return SpectralData(X, axis, meta)


def _directory(content: bytes, path: os.PathLike[str] | str) -> tuple[int, int, int]:
    """``(header offset, data offset, data size)`` from the key directory."""
    header_at = data_at = data_size = None
    for index in range(_MAX_ENTRIES):
        entry = _DIRECTORY + index * _ENTRY
        if entry + 10 > len(content):
            break
        key = content[entry]
        if key in _END_KEYS:
            break
        if key == _HEADER_KEY:
            header_at = struct.unpack_from("<I", content, entry + 2)[0]
        elif key == _DATA_KEY:
            data_at, data_size = struct.unpack_from("<II", content, entry + 2)
    if header_at is None or data_at is None or data_size is None:
        missing = [name for name, value in (("spectrum header (key 2)", header_at),
                                            ("intensities (key 3)", data_at))
                   if value is None]
        log_and_raise("{} is not an SPA file this reader knows: its directory at offset {} "
                      "has no {}", path, _DIRECTORY, " and no ".join(missing), error=SPAError,
                      depth=2)
    return header_at, data_at, data_size


def _text(content: bytes, start: int, length: int) -> str:
    raw = content[start:start + length].split(b"\x00", 1)[0]
    return raw.decode("latin-1").strip()


def _date(content: bytes) -> str:
    seconds = struct.unpack_from("<I", content, _TIME)[0]
    return "" if seconds == 0 else (_EPOCH + timedelta(seconds=int(seconds))).isoformat()


__all__ = ["SPAError", "load_spa"]

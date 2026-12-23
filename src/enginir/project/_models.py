"""Typed objects of the engiNIR project workspace.

Every class validates its fields on construction and raises :class:`ValueError`
(after logging it) for missing, mistyped or contradictory values. Values are
checked, not converted: a float where an integer is required, or ``None``
where text is required, is an error. Relationships *between* objects (ids
that must exist) are checked by
:func:`enginir.project.validate_project_relationships`.

The objects are mutable dataclasses, but validation runs only on
construction; create a new object (e.g. with :func:`dataclasses.replace`)
instead of assigning fields. Classes holding NumPy arrays compare by identity.
The field semantics are specified in the ``contracts/*_v3.md`` documents.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from datetime import datetime
from typing import Any

import numpy as np

from enginir._axis import AXIS_UNITS, SpectralAxis, is_band_numbers
from enginir._checks import check_choice, check_integer, check_real, log_and_raise
from enginir._levels import BINNING_FACTORS
from enginir._logging import get_logger

from ._fit_spec import FitSpec

logger = get_logger(__name__)

SIGNAL_UNITS = ("DN", "Reflectance", "Absorbance")
CORRECTION_MODES = ("raw_dn", "dark_white_reference", "already_corrected")
MODEL_TYPES = ("PLS", "PCR", "OPLS", "PCA", "PLS-DA")
#: The model types as people read them (terminology contract).
MODEL_TYPE_NAMES = {"PLS": "PLS", "PCR": "PCR", "OPLS": "O-PLS", "PCA": "PCA",
                    "PLS-DA": "PLS-DA"}
#: The only allowed value of each modeling-semantics field of a :class:`CalibrationSet`.
CALIBRATION_SET_SEMANTICS = {
    "observation_unit": "pixel",
    "target_level": "roi",
    "grouping_unit": "roi",
    "validation_unit": "roi",
    "weighting_policy": "per_pixel_unweighted",
    "reporting_level": "roi",
    "roi_aggregation": "mean",
}


# ---------------------------------------------------------------------------
# Field checks
# ---------------------------------------------------------------------------


def _binning(value: Any) -> int:
    """A binning factor (:data:`enginir.io.BINNING_FACTORS`); ``None`` (not stored) is 1."""
    binning = check_integer(1 if value is None else value, "binning", minimum=1)
    if binning not in BINNING_FACTORS:
        log_and_raise("binning must be one of {}, got {}", BINNING_FACTORS, binning, depth=2)
    return binning


def _text(value: Any, name: str, *, required: bool = True) -> str:
    """Return ``value`` stripped; it must be a ``str`` (non-empty if ``required``)."""
    if not isinstance(value, str):
        log_and_raise("{} must be a string, got {!r}", name, value, depth=2)
    text = value.strip()
    if required and not text:
        log_and_raise("{} must not be empty", name, depth=2)
    return text


def _timestamp(value: Any, name: str) -> str:
    """Return an ISO 8601 timestamp with a UTC offset as given.

    A timestamp that does not parse or has no offset is an error (project-schema
    contract, Object identity rules §1).
    """
    text = _text(value, name)
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        log_and_raise("{} must be an ISO 8601 timestamp, got {!r}", name, text, depth=2)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        log_and_raise("{} must state its UTC offset (e.g. +00:00), got {!r}", name, text,
                      depth=2)
    return text


def validate_project_meta(meta: Any, *, file_schema_version: str) -> dict[str, str]:
    """Return validated project metadata: id, file format, creator, writer and timestamps."""
    meta = _mapping(meta, "project_meta")
    if meta.get("FileSchemaVersion") != file_schema_version:
        log_and_raise("project_meta FileSchemaVersion must be {!r}, got {!r}",
                      file_schema_version, meta.get("FileSchemaVersion"))
    return {
        "project_id": _text(meta.get("project_id"), "project_id"),
        "FileSchemaVersion": file_schema_version,
        "FileCreator": _text(meta.get("FileCreator"), "FileCreator"),
        "FileWriter": _text(meta.get("FileWriter"), "FileWriter"),
        "created_at": _timestamp(meta.get("created_at"), "project created_at"),
        "updated_at": _timestamp(meta.get("updated_at"), "project updated_at"),
    }


def _optional_text(value: Any, name: str) -> str | None:
    """Return ``None`` for ``None`` or blank text, else the stripped text."""
    return None if value is None else (_text(value, name, required=False) or None)


def _text_list(value: Any, name: str) -> list[str]:
    if isinstance(value, str) or not isinstance(value, (list, tuple, np.ndarray)):
        log_and_raise("{} must be a list of strings, got {!r}", name, value, depth=2)
    return [_text(item, f"{name} entry") for item in value]


def pixel_size(frame_mm: Any, row_mm: Any) -> tuple[float, float]:
    """A pixel size in mm along and across the scan: both above 0, or both 0 (not known)."""
    size = (float(frame_mm or 0.0), float(row_mm or 0.0))
    if size != (0.0, 0.0) and not (all(np.isfinite(size)) and min(size) > 0):
        log_and_raise("A pixel size needs two lengths above 0 mm, got {} and {}", frame_mm, row_mm,
                      depth=2)
    return size


def _flag(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        log_and_raise("{} must be a bool, got {!r}", name, value, depth=2)
    return bool(value)


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        log_and_raise("{} must be a mapping, got {!r}", name, type(value).__name__, depth=2)
    return dict(value)


def _float_vector(value: Any, name: str, *, size: int | None = None) -> np.ndarray:
    """Return a finite, non-empty, 1-D float32 array (optionally of length ``size``)."""
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        log_and_raise("{} must be numeric, got dtype {}", name, array.dtype, depth=2)
    if array.ndim != 1 or array.size == 0:
        log_and_raise("{} must be a non-empty 1-D array, got shape {}", name, array.shape,
                      depth=2)
    if size is not None and array.size != size:
        log_and_raise("{} has {} values, expected {}", name, array.size, size, depth=2)
    if not np.all(np.isfinite(array)):
        log_and_raise("{} must contain only finite values", name, depth=2)
    return array.astype(np.float32)


def _wavelengths(value: Any, name: str, *, size: int | None = None) -> np.ndarray:
    """Return a wavelength axis: a strictly monotonic float32 vector of ``size`` values."""
    axis = _float_vector(value, name, size=size)
    steps = np.diff(axis)
    if axis.size > 1 and not (np.all(steps > 0) or np.all(steps < 0)):
        log_and_raise("{} must be strictly increasing or decreasing", name, depth=2)
    return axis


def _axis_unit(value: Any, wavelengths: np.ndarray) -> str:
    """The unit of a stored axis; the numbers 0, 1, ... are always band numbers."""
    unit = check_choice(_text(value, "wavelength_unit"), "wavelength_unit", AXIS_UNITS)
    return "band_index" if is_band_numbers(wavelengths) else unit


def _float_array(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "iuf" or array.size == 0 or not np.all(np.isfinite(array)):
        log_and_raise("{} must be a non-empty array of finite numbers", name, depth=2)
    return array.astype(np.float32)


def _int_tuple(value: Any, name: str, length: int, *, minimum: int) -> tuple[int, ...]:
    items = list(value) if isinstance(value, (list, tuple, np.ndarray)) else None
    if items is None or len(items) != length:
        log_and_raise("{} must hold {} integers, got {!r}", name, length, value, depth=2)
    return tuple(check_integer(item, name, minimum=minimum) for item in items)


def _choice(value: Any, name: str, choices: tuple[str, ...]) -> str:
    """Return the canonical spelling of an enum value, ignoring case and outer whitespace."""
    text = _text(value, name)
    canonical = {choice.lower(): choice for choice in choices}.get(text.lower(), text)
    return check_choice(canonical, name, choices)


def _signal_unit(value: Any, name: str) -> str:
    return _choice(value, name, SIGNAL_UNITS)


@dataclass(slots=True, eq=False)
class SerializableModel:
    """Base class providing :meth:`to_dict`."""

    def to_dict(self) -> dict[str, Any]:
        """Return the fields as a dict; top-level arrays, dicts and lists are shallow copies."""
        payload: dict[str, Any] = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, (np.ndarray, dict, list)):
                value = value.copy()
            payload[field.name] = value
        return payload


# ---------------------------------------------------------------------------
# Datasets and reference corrections
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FileLink:
    """The file a reference was read from, and which part of it.

    Attributes
    ----------
    path, relative_path : str
        Its path, and its path from the project file's folder (``""``: not known).
    first_frame, last_frame : int or None
        The frames that were averaged, both included; ``None`` for the whole file.
    note : str
        What of the file, when it is neither, e.g. ``"references"`` of a data file whose
        own references were given as arrays.
    size_bytes, modified_at : int, str or None
        Size and modification time (UTC, ISO 8601) when it was read; ``None`` when not known.
    """

    path: str
    relative_path: str = ""
    first_frame: int | None = None
    last_frame: int | None = None
    note: str = ""
    size_bytes: int | None = None
    modified_at: str | None = None

    def __post_init__(self) -> None:
        _text(self.path, "path")
        if (self.first_frame is None) != (self.last_frame is None):
            log_and_raise("The frames of {} need a first and a last one", self.path)
        if self.first_frame is not None and self.last_frame is not None and not (
                0 <= check_integer(self.first_frame, "first_frame")
                <= check_integer(self.last_frame, "last_frame")):
            log_and_raise("{} has no frames {}-{}", self.path, self.first_frame, self.last_frame)
        if self.modified_at is not None:
            _timestamp(self.modified_at, "modified_at")

    @property
    def frames(self) -> tuple[int, int] | None:
        """``(first, last)``, or ``None`` for the whole file."""
        return (None if self.first_frame is None or self.last_frame is None
                else (int(self.first_frame), int(self.last_frame)))

    def __str__(self) -> str:
        part = f"{self.note} of {self.path}" if self.note else self.path
        return part if self.frames is None else f"{part} frames {self.first_frame}-{self.last_frame}"

    def to_dict(self) -> dict[str, Any]:
        """The fields that are known."""
        return {field.name: value for field in fields(self)
                if (value := getattr(self, field.name)) not in (None, "")}


def _file_link(value: Any, name: str) -> FileLink | None:
    """A stored or given source: a :class:`FileLink`, its fields, or a path."""
    if value is None or isinstance(value, FileLink):
        return value
    if isinstance(value, str):
        return FileLink(value.strip()) if value.strip() else None
    names = {field.name for field in fields(FileLink)}
    return FileLink(**{key: item for key, item in _mapping(value, name).items() if key in names})


@dataclass(slots=True, eq=False)
class DatasetRecord(SerializableModel):
    """Reference to a hyperspectral data file used in the project.

    The data stay in their source file; the project stores where to find them
    and what they look like.

    Attributes
    ----------
    dataset_id : str
        Stable id.
    source_path : str
        Path of the data file.
    source_format : str
        Loader name, e.g. ``"eiff"`` or ``"hdf5"``.
    source_modality : str
        Measurement modality, e.g. ``"NIR"``.
    cube_shape : tuple of int
        ``(n_frames, height, n_bands)`` of the full cube, after ``binning``.
    n_bands : int
        Number of spectral bands, equal to ``cube_shape[2]``.
    wavelengths : numpy.ndarray of float32, shape (n_bands,)
        Strictly monotonic spectral axis, in ``wavelength_unit``.
    loader_metadata : dict
        Metadata reported by the loader.
    import_timestamp : str
        ISO 8601 time of import.
    relative_path : str
        Path of the data file relative to the project file's folder, with
        ``/`` separators; ``""`` when it cannot be computed (display data,
        used to find a moved data file).
    label : str
        A short name the user gives the dataset ("Layer 7"); ``""`` shows the
        file name (display data, a mutable label like every name).
    wavelength_table, wavelength_table_id : str
        Name and content id of the wavelength table that gave ``wavelengths``
        to a file that stores none (:mod:`enginir.io.wavelength_tables`);
        ``""`` when the wavelengths are the file's own. The file itself then
        has band numbers (display data, engiNIR 1.7.2).
    binning : int
        ``k`` when the dataset averages ``k x k`` blocks of frames and rows of
        its file (:data:`enginir.io.BINNING_FACTORS`), else 1. Every read of the
        file bins it; ``cube_shape`` and the references are binned. Content,
        never changed; stored only when above 1 (engiNIR 1.7.5).
    flip_frames, flip_rows : bool
        How the dataset is shown: frames running right to left, rows running
        bottom to top (both: turned 180°), so the image looks as the operator
        sees the samples. Display data, a mutable label like ``label``: pixels,
        ROI bounds and every array stay in recorded order. Stored only when
        set (engiNIR 1.9).
    frame_size_mm, row_size_mm : float
        Size of a pixel of the dataset along the scan (from frame to frame) and across
        it (from row to row), so that images show true proportions and mm; 0 when not
        known. Display data, a mutable label like the flips (engiNIR 1.10.1).
    sensor_name : str
        The camera the file is from, as the file or the user says; ``""`` when not known. A
        mutable label, stored only when set (engiNIR 2.0).
    wavelength_unit : str
        The unit of ``wavelengths`` (:data:`enginir.io.AXIS_UNITS`): ``"nm"``, ``"cm-1"``,
        ``"raman_shift"``, ``"band_index"`` or ``"unknown"``.
    wavelength_unit_in_file : str
        What the file itself calls it, e.g. ``"um"`` or ``"eV"``; ``""`` when it does not say.
    source_size_bytes, source_modified_at : int, str or None
        Size and modification time (UTC, ISO 8601) of the data file when it was added or
        located; ``None`` when not known. Opening a file that differs gives a warning.
    """

    dataset_id: str
    source_path: str
    source_format: str
    source_modality: str
    cube_shape: tuple[int, int, int]
    n_bands: int
    wavelengths: np.ndarray
    wavelength_unit: str
    loader_metadata: dict[str, Any]
    import_timestamp: str
    relative_path: str = ""
    label: str = ""
    wavelength_table: str = ""
    wavelength_table_id: str = ""
    binning: int = 1
    flip_frames: bool = False
    flip_rows: bool = False
    frame_size_mm: float = 0.0
    row_size_mm: float = 0.0
    sensor_name: str = ""
    wavelength_unit_in_file: str = ""
    source_size_bytes: int | None = None
    source_modified_at: str | None = None

    def __post_init__(self) -> None:
        if self.source_size_bytes is not None:
            self.source_size_bytes = check_integer(self.source_size_bytes, "source_size_bytes",
                                                   minimum=0)
        if self.source_modified_at is not None:
            self.source_modified_at = _timestamp(self.source_modified_at, "source_modified_at")
        self.dataset_id = _text(self.dataset_id, "dataset_id")
        self.binning = _binning(self.binning)
        # Display data: None (not stored) is "not flipped".
        self.flip_frames = False if self.flip_frames is None else _flag(self.flip_frames,
                                                                         "flip_frames")
        self.flip_rows = False if self.flip_rows is None else _flag(self.flip_rows, "flip_rows")
        self.frame_size_mm, self.row_size_mm = pixel_size(self.frame_size_mm, self.row_size_mm)
        self.source_path = _text(self.source_path, "source_path")
        self.sensor_name = _text(self.sensor_name or "", "sensor_name", required=False)
        # Display data: None (not stored) is "not defined", an empty string.
        self.relative_path = ("" if self.relative_path is None
                              else _text(self.relative_path, "relative_path", required=False))
        self.label = "" if self.label is None else _text(self.label, "label", required=False)
        self.wavelength_table = ("" if self.wavelength_table is None else _text(
            self.wavelength_table, "wavelength_table", required=False))
        self.wavelength_table_id = ("" if self.wavelength_table_id is None else _text(
            self.wavelength_table_id, "wavelength_table_id", required=False))
        if bool(self.wavelength_table) != bool(self.wavelength_table_id):
            log_and_raise("wavelength_table and wavelength_table_id are given together or not "
                          "at all, got {!r} and {!r}", self.wavelength_table,
                          self.wavelength_table_id)
        self.source_format = _text(self.source_format, "source_format")
        self.source_modality = _text(self.source_modality, "source_modality")
        self.n_bands = check_integer(self.n_bands, "n_bands", minimum=1)
        shape = _int_tuple(self.cube_shape, "cube_shape", 3, minimum=1)
        self.cube_shape = (shape[0], shape[1], shape[2])
        if self.cube_shape[2] != self.n_bands:
            log_and_raise("cube_shape {} does not have n_bands={} bands", self.cube_shape,
                          self.n_bands)
        self.wavelengths = _wavelengths(self.wavelengths, "wavelengths", size=self.n_bands)
        self.wavelength_unit = _axis_unit(self.wavelength_unit, self.wavelengths)
        self.wavelength_unit_in_file = _text(self.wavelength_unit_in_file or "",
                                             "wavelength_unit_in_file", required=False)
        self.loader_metadata = _mapping(self.loader_metadata, "loader_metadata")
        self.import_timestamp = _timestamp(self.import_timestamp, "import_timestamp")

    @property
    def axis(self) -> SpectralAxis:
        """``wavelengths`` with their unit."""
        return SpectralAxis(self.wavelengths, self.wavelength_unit)

    def to_dict(self) -> dict[str, Any]:
        """The fields; ``binning`` only when there is one, so unbinned datasets keep the
        content they had before binning existed (a stored object never changes), and the
        flips and the pixel size only when set."""
        payload = SerializableModel.to_dict(self)
        if self.binning == 1:
            payload["binning"] = None
        for key in ("flip_frames", "flip_rows", "frame_size_mm", "row_size_mm", "sensor_name"):
            if not payload[key]:
                payload[key] = None
        return payload


@dataclass(slots=True, eq=False)
class ReferenceCorrection(SerializableModel):
    """How the raw spectra of one dataset are converted to physical units.

    ``mode`` selects the conversion:

    ``"raw_dn"``
        No conversion; spectra stay detector counts (``output_signal_unit``
        ``"DN"``). No reference context may be stored.
    ``"dark_white_reference"``
        Reflectance ``(raw - dark) / (white - dark)`` from either embedded
        dark/white reference arrays or scalar ``black_level``/``white_level``
        (not both), optionally converted to absorbance ``-log10(R)``.
        ``output_signal_unit`` is ``"Reflectance"`` or ``"Absorbance"``.
    ``"already_corrected"``
        Spectra are already reflectance or absorbance. No reference context
        may be stored.

    Attributes
    ----------
    reference_correction_id : str
        Stable id, unique within the project. Empty only for an unbound
        template that receives its ids before it is stored.
    dataset_id : str
        Dataset the reference correction belongs to (empty for an unbound template).
    mode : str
        One of the modes above.
    dark_ref_source, white_ref_source : FileLink or None
        Provenance: files the reference arrays were read from (both or
        neither; only together with the arrays). A path is accepted too.
    dark_ref_data, white_ref_data : numpy.ndarray of float32 or None
        Dark and white reference spectra, ``(n_bands,)`` or one per sensor
        pixel ``(height, n_bands)``; same shape, both or neither.
    black_level, white_level : float or None
        Scalar dark and white levels (both or neither).
    output_signal_unit : str
        ``"DN"``, ``"Reflectance"`` or ``"Absorbance"``.
    created_at : str
        ISO 8601 creation time.
    """

    reference_correction_id: str
    dataset_id: str
    mode: str
    dark_ref_source: FileLink | None
    white_ref_source: FileLink | None
    dark_ref_data: np.ndarray | None
    white_ref_data: np.ndarray | None
    black_level: float | None
    white_level: float | None
    output_signal_unit: str
    created_at: str

    def __post_init__(self) -> None:
        # Empty ids mark an unbound template (e.g. from the prediction dialog) that
        # receives its ids before it is stored; stored reference corrections always have ids.
        self.reference_correction_id = _text(self.reference_correction_id, "reference_correction_id", required=False)
        self.dataset_id = _text(self.dataset_id, "dataset_id", required=False)
        self.mode = _choice(self.mode, "mode", CORRECTION_MODES)
        self.output_signal_unit = _signal_unit(self.output_signal_unit, "output_signal_unit")
        self.created_at = _timestamp(self.created_at, "created_at")
        self.dark_ref_source = _file_link(self.dark_ref_source, "dark_ref_source")
        self.white_ref_source = _file_link(self.white_ref_source, "white_ref_source")
        for name in ("dark_ref_data", "white_ref_data"):
            value = getattr(self, name)
            setattr(self, name, None if value is None else _float_array(value, name))
        for name in ("black_level", "white_level"):
            value = getattr(self, name)
            setattr(self, name, None if value is None else check_real(value, name))
        self._check_mode()

    def to_dict(self) -> dict[str, Any]:
        """The fields; the sources as mappings of what is known of them."""
        payload = SerializableModel.to_dict(self)
        for key in ("dark_ref_source", "white_ref_source"):
            if isinstance(payload[key], FileLink):
                payload[key] = payload[key].to_dict()
        return payload

    def same_content_as(self, other: ReferenceCorrection) -> bool:
        """Whether ``other`` is the same executable reference correction of the same dataset.

        Compares the dataset, mode, output unit, the files and frames of the references,
        scalar levels and reference arrays; ids and creation times are ignored. An
        explicit reference correction that matches an existing one must reuse it
        instead of creating a duplicate (dataset-reference-correction contract).
        """
        scalars = ("dataset_id", "mode", "output_signal_unit", "black_level", "white_level")
        if any(getattr(self, name) != getattr(other, name) for name in scalars) or any(
                str(getattr(self, name)) != str(getattr(other, name))
                for name in ("dark_ref_source", "white_ref_source")):
            return False
        return all(
            (mine is None and theirs is None)
            or (mine is not None and theirs is not None and np.array_equal(mine, theirs))
            for mine, theirs in ((self.dark_ref_data, other.dark_ref_data),
                                 (self.white_ref_data, other.white_ref_data))
        )

    def _check_mode(self) -> None:
        has_paths = self.dark_ref_source is not None
        has_arrays = self.dark_ref_data is not None
        has_levels = self.black_level is not None
        for first, second in (("dark_ref_source", "white_ref_source"),
                              ("dark_ref_data", "white_ref_data"),
                              ("black_level", "white_level")):
            if (getattr(self, first) is None) != (getattr(self, second) is None):
                log_and_raise("Reference correction '{}': {} and {} must be set together",
                              self.reference_correction_id, first, second)
        if self.mode != "dark_white_reference":
            expected_units = ("DN",) if self.mode == "raw_dn" else ("Reflectance", "Absorbance")
            if self.output_signal_unit not in expected_units:
                log_and_raise("Reference correction '{}': mode {!r} requires output_signal_unit in {}",
                              self.reference_correction_id, self.mode, list(expected_units))
            if has_paths or has_arrays or has_levels:
                log_and_raise("Reference correction '{}': mode {!r} must not store reference context",
                              self.reference_correction_id, self.mode)
            return
        if self.output_signal_unit == "DN":
            log_and_raise("Reference correction '{}': mode 'dark_white_reference' produces "
                          "Reflectance or Absorbance, not raw counts (DN)", self.reference_correction_id)
        if has_arrays == has_levels:
            log_and_raise("Reference correction '{}' needs either reference arrays or scalar levels "
                          "(exactly one of them)", self.reference_correction_id)
        if has_paths and not has_arrays:
            log_and_raise("Reference correction '{}': reference source paths are provenance only and "
                          "need the reference arrays", self.reference_correction_id)
        if (self.dark_ref_data is not None and self.white_ref_data is not None
                and self.dark_ref_data.shape != self.white_ref_data.shape):
            log_and_raise("Reference correction '{}': dark and white reference arrays differ in shape",
                          self.reference_correction_id)


# ---------------------------------------------------------------------------
# ROIs and targets
# ---------------------------------------------------------------------------


#: What an ROI is for (roi-target contract, ``role``; terminology contract, Calibration,
#: Prediction and Excluded).
ROI_ROLES = ("calibration", "prediction", "excluded")


def check_roi_role(value: Any) -> str:
    """An ROI's ``role``: one of :data:`ROI_ROLES`; anything else is refused."""
    if isinstance(value, bytes):
        value = value.decode()
    if value not in ROI_ROLES:
        log_and_raise("An ROI's role must be one of {}, got {!r}", list(ROI_ROLES), value,
                      depth=2)
    return str(value)


def sample_label(value: Any) -> str | None:
    """A sample label as stored: text without surrounding spaces, ``None`` when empty.

    Labels are compared as exact strings (roi-target contract, ``sample``).
    """
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode()
    if not isinstance(value, str):
        log_and_raise("A sample label must be text, got {}", type(value).__name__, depth=2,
                      error=TypeError)
    value = value.strip()
    return value or None


@dataclass(slots=True, eq=False)
class TrainingROI(SerializableModel):
    """Region of interest whose pixel spectra are stored in the project file.

    Attributes
    ----------
    roi_id : str
        Stable id.
    dataset_id, reference_correction_id : str
        Dataset the pixels were taken from and the reference correction active then.
    name : str
        Display name (may be changed).
    wavelengths : numpy.ndarray of float32
        Spectral axis of the stored spectra, in ``wavelength_unit``.
    wavelength_unit : str
        The unit of ``wavelengths``, as in :class:`DatasetRecord`.
    n_pixels : int
        Number of stored pixel spectra.
    spatial_bounds : tuple of int
        ``(x0, x1, y0, y1)`` with ``x0 <= x1`` and ``y0 <= y1``.
    source_file : str
        Absolute path of the data file.
    created_at : str
        ISO 8601 creation time.
    provenance : dict
        Capture context with at least ``dataset_id`` and ``reference_correction_id``
        (matching the ROI), ``signal_unit``, ``preview_recipe_summary`` and
        ``created_at``.
    sample : str or None
        Label of the physical sample the ROI was taken from (may be changed);
        ROIs with equal labels are held out together when folds are grouped
        by sample. ``None`` (default): the ROI is its own sample.
    role : str
        ``"calibration"`` (default), ``"prediction"`` or ``"excluded"`` (may be
        changed): a prediction ROI marks a sample to predict, an excluded one is left
        out of everything; neither enters a calibration set (roi-target contract,
        ``role``).
    excluded_reason : str or None
        Why the ROI is excluded, ``""`` when nobody said; ``None``, and then not stored, for
        the other roles.
    """

    roi_id: str
    dataset_id: str
    reference_correction_id: str
    name: str
    wavelengths: np.ndarray
    wavelength_unit: str
    n_pixels: int
    spatial_bounds: tuple[int, int, int, int]
    source_file: str
    created_at: str
    provenance: dict[str, Any]
    sample: str | None = None
    role: str = "calibration"
    excluded_reason: str | None = None

    def __post_init__(self) -> None:
        self.roi_id = _text(self.roi_id, "roi_id")
        self.sample = sample_label(self.sample)
        self.role = check_roi_role(self.role)
        reason = _text(self.excluded_reason or "", "excluded_reason", required=False)
        if self.role != "excluded" and reason:
            log_and_raise("ROI '{}': only an excluded ROI has an excluded_reason (role {!r}, "
                          "reason {!r})", self.roi_id, self.role, reason)
        self.excluded_reason = reason if self.role == "excluded" else None
        self.dataset_id = _text(self.dataset_id, "dataset_id")
        self.reference_correction_id = _text(self.reference_correction_id, "reference_correction_id")
        self.name = _text(self.name, "name")
        self.n_pixels = check_integer(self.n_pixels, "n_pixels", minimum=1)
        self.wavelengths = _wavelengths(self.wavelengths, "wavelengths")
        self.wavelength_unit = _axis_unit(self.wavelength_unit, self.wavelengths)
        x0, x1, y0, y1 = _int_tuple(self.spatial_bounds, "spatial_bounds", 4, minimum=0)
        if x0 > x1 or y0 > y1:
            log_and_raise("ROI '{}': spatial_bounds must be (x0, x1, y0, y1) with x0 <= x1 "
                          "and y0 <= y1, got {}", self.roi_id, (x0, x1, y0, y1))
        self.spatial_bounds = (x0, x1, y0, y1)
        if (x1 - x0 + 1) * (y1 - y0 + 1) != self.n_pixels:
            # An ROI is a rectangle of the dataset's (binned) cube: its pixels fill it.
            log_and_raise("ROI '{}': spatial_bounds {} hold {} pixels, but n_pixels is {}",
                          self.roi_id, self.spatial_bounds, (x1 - x0 + 1) * (y1 - y0 + 1),
                          self.n_pixels)
        self.source_file = os.path.abspath(_text(self.source_file, "source_file"))
        self.created_at = _timestamp(self.created_at, "created_at")
        self.provenance = self._checked_provenance(_mapping(self.provenance, "provenance"))

    def _checked_provenance(self, provenance: dict[str, Any]) -> dict[str, Any]:
        required = ("dataset_id", "reference_correction_id", "signal_unit", "preview_recipe_summary",
                    "created_at")
        missing = [key for key in required if key not in provenance]
        if missing:
            log_and_raise("ROI '{}': provenance is missing {}", self.roi_id, missing)
        for key in required:
            provenance[key] = _text(provenance[key], f"provenance {key}")
        for key in ("dataset_id", "reference_correction_id"):
            if provenance[key] != getattr(self, key):
                log_and_raise("ROI '{}': provenance {} {!r} differs from the ROI's {!r}",
                              self.roi_id, key, provenance[key], getattr(self, key))
        provenance["signal_unit"] = _signal_unit(provenance["signal_unit"],
                                                 "provenance signal_unit")
        return provenance

    @property
    def axis(self) -> SpectralAxis:
        """``wavelengths`` with their unit."""
        return SpectralAxis(self.wavelengths, self.wavelength_unit)

    @property
    def spectra_storage_key(self) -> str:
        """HDF5 path of the ROI spectra in the project file."""
        return f"/rois/{self.roi_id}/spectra"

    def load_spectra(self, project_path: str) -> np.ndarray:
        """Read the ROI spectra ``(n_pixels, n_bands)`` from the project file."""
        from ..io.project_store import load_roi_spectra

        return load_roi_spectra(project_path, self.spectra_storage_key)


@dataclass(slots=True)
class TargetDefinition(SerializableModel):
    """A measured reference property (e.g. moisture content) assigned to ROIs.

    Attributes
    ----------
    target_id : str
        Stable id.
    name : str
        Display name (may be changed).
    unit : str
        Unit of the values, may be empty.
    value_type : str
        ``"float"``, or ``"class"`` for a target whose values are names.
    missing_value_policy : str
        ``"allowed"`` or ``"forbidden_for_modeling"``.
    created_at : str
        ISO 8601 creation time.
    classes : list of str or None
        The names of a class target; an ROI's value is the position of its class here, from
        0. Classes are only added at the end, never removed or moved. ``None``, and then
        not stored, for numbers.
    """

    target_id: str
    name: str
    unit: str
    value_type: str
    missing_value_policy: str
    created_at: str
    classes: list[str] | None = None

    def __post_init__(self) -> None:
        self.target_id = _text(self.target_id, "target_id")
        self.name = _text(self.name, "target name")
        self.unit = _text(self.unit, "unit", required=False)
        self.value_type = _choice(self.value_type, "value_type", ("float", "class"))
        if self.value_type == "class":
            self.classes = [_text(name, "class name") for name in
                            ([] if self.classes is None else self.classes)]
            if len(set(self.classes)) != len(self.classes):
                log_and_raise("Target '{}' lists a class twice: {}", self.name, self.classes)
        elif self.classes is not None:
            log_and_raise("Target '{}' has classes, but its values are numbers", self.name)
        self.missing_value_policy = _choice(self.missing_value_policy, "missing_value_policy",
                                            ("allowed", "forbidden_for_modeling"))
        self.created_at = _timestamp(self.created_at, "created_at")


    @property
    def is_class(self) -> bool:
        """Whether the values are classes, not numbers."""
        return self.value_type == "class"

    def class_position(self, name: str) -> int:
        """The stored value of a class; refused when the target has no such class."""
        classes = self.classes or []
        if name not in classes:
            log_and_raise("Target '{}' has no class '{}'; its classes are {}", self.name, name,
                          ", ".join(f"'{known}'" for known in classes) or "none yet")
        return classes.index(name)

    def value_text(self, value: float | None) -> str:
        """A stored value as people read it: the class, or the number; ``""`` for none."""
        if value is None:
            return ""
        if not self.is_class:
            return f"{value:g}"
        classes, position = self.classes or [], int(value)
        return classes[position] if 0 <= position < len(classes) else f"class {position}"


@dataclass(slots=True)
class TargetAssignment(SerializableModel):
    """The reference value of one target for one ROI.

    Attributes
    ----------
    roi_id, target_id : str
        The ROI and the target.
    value : float
        Finite reference value.
    assigned_at : str
        ISO 8601 time of assignment.
    """

    roi_id: str
    target_id: str
    value: float
    assigned_at: str

    def __post_init__(self) -> None:
        self.roi_id = _text(self.roi_id, "roi_id")
        self.target_id = _text(self.target_id, "target_id")
        self.value = check_real(self.value, "target value")
        self.assigned_at = _timestamp(self.assigned_at, "assigned_at")


# ---------------------------------------------------------------------------
# Modeling objects
# ---------------------------------------------------------------------------


@dataclass(slots=True, eq=False)
class InputContract(SerializableModel):
    """The spectral input a model was trained on, and that prediction must reproduce.

    Attributes
    ----------
    input_contract_id : str
        Stable id.
    input_format : str
        Source format of the calibration data, e.g. ``"eiff"``.
    source_modality : str
        Measurement modality, e.g. ``"NIR"``.
    required_signal_unit : str
        ``"DN"``, ``"Reflectance"`` or ``"Absorbance"``.
    required_correction_mode : str
        Reference correction mode of the calibration data.
    requires_dark_ref, requires_white_ref : bool
        Whether prediction data need dark/white reference context; only
        allowed for ``"dark_white_reference"``.
    corrected_input_allowed : bool
        Whether already corrected input may be used.
    n_bands : int
        Number of bands.
    wavelengths : numpy.ndarray of float32, shape (n_bands,)
        Spectral axis, in ``wavelength_unit``.
    wavelength_tolerance_nm : float
        Allowed wavelength difference, ``>= 0``.
    band_mapping_policy : str
        ``"exact"`` (the only value; reserved for a future remapping contract).
    output_dtype : str
        ``"float32"``.
    created_at : str
        ISO 8601 creation time.
    binning : int
        The binning of the calibration datasets (:attr:`DatasetRecord.binning`);
        a scan is binned the same way to be predicted. Stored only when above 1
        (engiNIR 1.7.5).
    wavelength_unit : str
        The unit of ``wavelengths``, as in :class:`DatasetRecord`.
    """

    input_contract_id: str
    input_format: str
    source_modality: str
    required_signal_unit: str
    required_correction_mode: str
    requires_dark_ref: bool
    requires_white_ref: bool
    corrected_input_allowed: bool
    n_bands: int
    wavelengths: np.ndarray
    wavelength_unit: str
    wavelength_tolerance_nm: float
    band_mapping_policy: str
    output_dtype: str
    created_at: str
    binning: int = 1

    def __post_init__(self) -> None:
        self.input_contract_id = _text(self.input_contract_id, "input_contract_id")
        self.input_format = _text(self.input_format, "input_format")
        self.source_modality = _text(self.source_modality, "source_modality")
        self.required_signal_unit = _signal_unit(self.required_signal_unit,
                                                 "required_signal_unit")
        self.required_correction_mode = _choice(
            self.required_correction_mode, "required_correction_mode", CORRECTION_MODES
        )
        self.requires_dark_ref = _flag(self.requires_dark_ref, "requires_dark_ref")
        self.requires_white_ref = _flag(self.requires_white_ref, "requires_white_ref")
        self.corrected_input_allowed = _flag(self.corrected_input_allowed,
                                              "corrected_input_allowed")
        produces_dn = self.required_correction_mode == "raw_dn"
        if produces_dn != (self.required_signal_unit == "DN"):
            log_and_raise("Input contract '{}': reference correction mode {!r} cannot produce {!r} spectra",
                          self.input_contract_id, self.required_correction_mode,
                          self.required_signal_unit)
        if ((self.requires_dark_ref or self.requires_white_ref)
                and self.required_correction_mode != "dark_white_reference"):
            log_and_raise("Input contract '{}': reference requirements need reference correction mode "
                          "'dark_white_reference', got {!r}", self.input_contract_id,
                          self.required_correction_mode)
        self.n_bands = check_integer(self.n_bands, "n_bands", minimum=1)
        self.wavelengths = _wavelengths(self.wavelengths, "wavelengths", size=self.n_bands)
        self.wavelength_unit = _axis_unit(self.wavelength_unit, self.wavelengths)
        self.wavelength_tolerance_nm = check_real(self.wavelength_tolerance_nm,
                                                  "wavelength_tolerance_nm")
        if self.wavelength_tolerance_nm < 0:
            log_and_raise("wavelength_tolerance_nm must be >= 0, got {}",
                          self.wavelength_tolerance_nm)
        self.band_mapping_policy = _choice(self.band_mapping_policy, "band_mapping_policy",
                                           ("exact",))
        self.output_dtype = _choice(self.output_dtype, "output_dtype", ("float32",))
        self.created_at = _timestamp(self.created_at, "created_at")
        self.binning = _binning(self.binning)

    @property
    def axis(self) -> SpectralAxis:
        """``wavelengths`` with their unit."""
        return SpectralAxis(self.wavelengths, self.wavelength_unit)

    def to_dict(self) -> dict[str, Any]:
        """The fields; ``binning`` only when above 1, so existing contracts keep their content."""
        payload = SerializableModel.to_dict(self)
        if self.binning == 1:
            payload["binning"] = None
        return payload

    @classmethod
    def for_training_data(
        cls,
        *,
        dataset: DatasetRecord,
        reference_correction: ReferenceCorrection,
        required_signal_unit: str,
        input_contract_id: str | None = None,
        created_at: str | None = None,
    ) -> InputContract:
        """Return the contract of a model trained on ``dataset`` with ``reference_correction``.

        Follows the writer rules of the dataset-reference-correction contract: the
        dataset's format, modality, bands and wavelengths; the reference correction's
        mode; dark/white references required when the reference correction has any
        reference context; already corrected input allowed exactly when the
        calibration data were already corrected; an ``"exact"`` band mapping, a
        wavelength tolerance of 0 and ``float32`` output.

        ``required_signal_unit`` is the signal the model works in; ``input_contract_id`` and
        ``created_at`` are new ones by default.
        """
        from ._ids import new_id, now_iso

        if reference_correction.dataset_id != dataset.dataset_id:
            log_and_raise("Reference correction '{}' belongs to dataset '{}', not '{}'",
                          reference_correction.reference_correction_id, reference_correction.dataset_id, dataset.dataset_id)
        has_dark = any(value is not None for value in (
            reference_correction.dark_ref_source, reference_correction.dark_ref_data, reference_correction.black_level))
        has_white = any(value is not None for value in (
            reference_correction.white_ref_source, reference_correction.white_ref_data, reference_correction.white_level))
        return cls(
            input_contract_id=input_contract_id or new_id(),
            input_format=dataset.source_format,
            source_modality=dataset.source_modality,
            required_signal_unit=required_signal_unit,
            required_correction_mode=reference_correction.mode,
            requires_dark_ref=has_dark,
            requires_white_ref=has_white,
            corrected_input_allowed=reference_correction.mode == "already_corrected",
            n_bands=dataset.n_bands,
            wavelengths=dataset.wavelengths,
            wavelength_unit=dataset.wavelength_unit,
            wavelength_tolerance_nm=0.0,
            band_mapping_policy="exact",
            output_dtype="float32",
            created_at=created_at or now_iso(),
            binning=dataset.binning,
        )


@dataclass(slots=True)
class CalibrationSet(SerializableModel):
    """The ROIs and target used to fit a model, with the fixed v3 modeling semantics.

    Pixels are the observations, each ROI's target value applies to all of its
    pixels, cross-validation keeps the pixels of an ROI together, and results
    are reported per ROI as the mean over its pixels. The fields
    ``observation_unit`` to ``roi_aggregation`` therefore have exactly one
    allowed value each.

    Attributes
    ----------
    calibration_set_id : str
        Stable id.
    roi_ids : list of str
        ROIs in the calibration set (non-empty, no duplicates).
    target_id : str
        Modeled target; empty for a PCA, which has none.
    observation_unit : str
        ``"pixel"``.
    target_level, grouping_unit, validation_unit, reporting_level : str
        ``"roi"``.
    weighting_policy : str
        ``"per_pixel_unweighted"``.
    roi_aggregation : str
        ``"mean"``.
    preprocessing_recipe_id : str
        Recipe applied before modeling.
    dataset_ids : list of str
        Datasets the ROIs come from (non-empty).
    created_at : str
        ISO 8601 creation time.
    """

    calibration_set_id: str
    roi_ids: list[str]
    target_id: str
    observation_unit: str
    target_level: str
    grouping_unit: str
    validation_unit: str
    weighting_policy: str
    reporting_level: str
    roi_aggregation: str
    preprocessing_recipe_id: str
    dataset_ids: list[str]
    created_at: str

    def __post_init__(self) -> None:
        self.calibration_set_id = _text(self.calibration_set_id, "calibration_set_id")
        self.target_id = _text(self.target_id, "target_id", required=False)
        self.preprocessing_recipe_id = _text(self.preprocessing_recipe_id,
                                             "preprocessing_recipe_id")
        self.roi_ids = _text_list(self.roi_ids, "roi_ids")
        if not self.roi_ids:
            log_and_raise("Calibration set '{}' has no roi_ids", self.calibration_set_id)
        if len(set(self.roi_ids)) != len(self.roi_ids):
            log_and_raise("Calibration set '{}' lists an ROI more than once: {}", self.calibration_set_id,
                          self.roi_ids)
        self.dataset_ids = _text_list(self.dataset_ids, "dataset_ids")
        if not self.dataset_ids:
            log_and_raise("Calibration set '{}' has no dataset_ids", self.calibration_set_id)
        for name, allowed in CALIBRATION_SET_SEMANTICS.items():
            setattr(self, name, _choice(getattr(self, name), name, (allowed,)))
        self.created_at = _timestamp(self.created_at, "created_at")


#: The packages whose versions a model records (calibration-set-model contract §7).
SOFTWARE_PACKAGES = ("enginir", "numpy", "scipy", "scikit-learn")


def software_versions() -> dict[str, str]:
    """The installed versions of :data:`SOFTWARE_PACKAGES`, from the package metadata."""
    from importlib.metadata import PackageNotFoundError, version

    versions = {}
    for package in SOFTWARE_PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "unknown"
    return versions


def check_software(value: Any) -> dict[str, str]:
    """A model's ``software``: every package of :data:`SOFTWARE_PACKAGES` with its version."""
    value = _mapping(value, "software")
    missing = [package for package in SOFTWARE_PACKAGES if package not in value]
    if missing:
        log_and_raise("software is missing the version(s) of {}", missing, depth=2)
    return {package: _text(value[package], f"software/{package}")
            for package in SOFTWARE_PACKAGES}


@dataclass(slots=True, eq=False)
class ModelRecord(SerializableModel):
    """One fitted model with its cross-validation results and saved artifacts.

    Attributes
    ----------
    model_id : str
        Stable id.
    calibration_set_id, input_contract_id : str
        Calibration data and their spectral domain.
    model_type : str
        ``"PLS"``, ``"PCR"``, ``"OPLS"``, ``"PCA"`` or ``"PLS-DA"``.
    hyperparameters : dict
        Estimator parameters, e.g. ``{"n_components": 5}``.
    cv_spec : dict
        Cross-validation scheme.
    metrics : dict
        Figures of merit (ROI-level, with pixel-level variants).
    artifact_refs : dict
        Saved artifacts, e.g. ``prediction_model`` and ``diagnostics``.
    created_at : str
        ISO 8601 creation time.
    name : str or None
        Display name (a label that may change); ``None`` for runs saved
        without one.
    fit_spec : dict
        The fit specification (:meth:`FitSpec.to_dict
        <enginir.project.FitSpec.to_dict>`), complete; required.
    software : dict
        The versions the model was fitted with: ``enginir``, ``numpy``,
        ``scipy``, ``scikit-learn`` (:func:`software_versions`); required in a
        project file, the running versions by default.
    retired_at, retired_reason, retired_enginir : str or None
        When the model was retired (ISO 8601), why (may be empty) and the
        engiNIR version that retired it; ``None`` while it is active, and then
        not stored, so an active model keeps its content.
    """

    model_id: str
    calibration_set_id: str
    input_contract_id: str
    model_type: str
    hyperparameters: dict[str, Any]
    cv_spec: dict[str, Any]
    metrics: dict[str, Any]
    artifact_refs: dict[str, Any]
    created_at: str
    name: str | None = None
    fit_spec: dict[str, Any] | None = None
    software: dict[str, Any] | None = None
    retired_at: str | None = None
    retired_reason: str | None = None
    retired_enginir: str | None = None

    def __post_init__(self) -> None:
        self.model_id = _text(self.model_id, "model_id")
        if self.retired_at is None:
            if self.retired_reason is not None or self.retired_enginir is not None:
                log_and_raise("Model '{}' has retirement details without retired_at",
                              self.model_id)
        else:
            self.retired_at = _timestamp(self.retired_at, "retired_at")
            self.retired_reason = _text(self.retired_reason or "", "retired_reason",
                                        required=False)
            self.retired_enginir = _text(self.retired_enginir or "", "retired_enginir",
                                         required=False)
        # In memory a new model is fitted by the running software; a stored model
        # must carry its own (project-schema contract, Core and display data).
        self.software = check_software(software_versions() if self.software is None
                                       else self.software)
        if self.fit_spec is None:
            log_and_raise("Model '{}' has no fit_spec; every model stores its fit "
                          "specification", self.model_id)
        self.fit_spec = FitSpec.from_dict(self.fit_spec, stored=True).to_dict()
        if self.name is not None:  # an empty stored name means no name
            self.name = _text(self.name, "name", required=False) or None
        self.calibration_set_id = _text(self.calibration_set_id, "calibration_set_id")
        self.input_contract_id = _text(self.input_contract_id, "input_contract_id")
        self.model_type = _choice(self.model_type, "model_type", MODEL_TYPES)
        for name in ("hyperparameters", "artifact_refs"):
            setattr(self, name, _mapping(getattr(self, name), name))
        # Display data (project-schema contract, Core and display data): a
        # missing or malformed value is logged and shown as "–", never refused.
        for name in ("cv_spec", "metrics"):
            value = getattr(self, name)
            if not isinstance(value, dict):
                logger.warning("Model '{}' has no readable {} (got {}); it is shown as "
                               "not available", self.model_id, name, type(value).__name__)
                value = {}
            setattr(self, name, value)
        self.created_at = _timestamp(self.created_at, "created_at")

    @property
    def fit_specification(self) -> FitSpec:
        """The stored specification of the fit, as a :class:`FitSpec`."""
        return FitSpec.from_dict(self.fit_spec or {}, stored=True)


@dataclass(slots=True, eq=False)
class PredictionRun(SerializableModel):
    """Predictions of one model for one dataset.

    Attributes
    ----------
    prediction_run_id : str
        Stable id.
    dataset_id, reference_correction_id : str
        Predicted dataset and the reference correction used.
    model_id, input_contract_id, preprocessing_recipe_id : str
        Model and the spectral domain and recipe it was applied with.
    artifact_refs : dict
        Prediction outputs (``y_pred``, ``spatial_map``) and their metadata.
    created_at : str
        ISO 8601 creation time.
    """

    prediction_run_id: str
    dataset_id: str
    reference_correction_id: str
    model_id: str
    input_contract_id: str
    preprocessing_recipe_id: str
    artifact_refs: dict[str, Any]
    created_at: str

    def __post_init__(self) -> None:
        for name in ("prediction_run_id", "dataset_id", "reference_correction_id", "model_id",
                     "input_contract_id", "preprocessing_recipe_id", "created_at"):
            setattr(self, name, _text(getattr(self, name), name))
        self.artifact_refs = _mapping(self.artifact_refs, "artifact_refs")


__all__ = [
    "check_software",
    "software_versions",
    "validate_project_meta",
    "CORRECTION_MODES",
    "MODEL_TYPES",
    "MODEL_TYPE_NAMES",
    "CALIBRATION_SET_SEMANTICS",
    "FileLink",
    "SIGNAL_UNITS",
    "ReferenceCorrection",
    "DatasetRecord",
    "ModelRecord",
    "PredictionRun",
    "CalibrationSet",
    "SerializableModel",
    "InputContract",
    "TargetAssignment",
    "TargetDefinition",
    "TrainingROI",
]

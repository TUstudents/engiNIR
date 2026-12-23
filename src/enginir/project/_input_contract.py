"""Conversion of raw spectra into the input contract of a model.

Calibration (:func:`enginir.modeling.fit_model`) and prediction
(:func:`enginir.prediction.predict_with_model`) both use
:func:`transform_spectra_to_input_contract`, so a model always sees spectra
computed in exactly the same way.

For a ``"dark_white_reference"`` reference correction, raw detector counts ``x`` are
converted to reflectance

.. math:: R = \\operatorname{clip}\\left(\\frac{x - d}{w - d},\\ 10^{-6},\\ 1\\right)

with the dark and white references ``d`` and ``w`` (per band, per sensor
pixel, or scalar levels), and optionally to absorbance :math:`A = -\\log_{10} R`.
Denominators ``|w - d| < 1e-10`` are replaced by ``+/-1e-10``. Clipping and
replaced denominators are counted in :class:`ReferenceCorrectionStats` and logged.
All results are ``float32``. Raw spectra stay in their source dtype until
this conversion, which allocates at most one float32 working array; float32
input that needs no conversion is returned without a copy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Callable
from typing import Any, NoReturn

import numpy as np

from enginir._checks import log_and_raise
from enginir._logging import get_logger

from ._models import ReferenceCorrection, DatasetRecord, InputContract

logger = get_logger(__name__)

REFLECTANCE_MIN = np.float32(1e-6)
REFLECTANCE_MAX = np.float32(1.0)
_EPS = np.float32(1e-10)
_WORKING_DTYPE = np.float32


class InputContractCompatibilityError(ValueError):
    """A dataset or reference correction cannot produce the spectra a model was trained on."""


@dataclass(slots=True)
class ReferenceCorrectionStats:
    """Counters of an input contract conversion, accumulated over calls.

    Attributes
    ----------
    clip_low_count, clip_high_count : int
        Reflectance values raised to ``1e-6`` or lowered to ``1``.
    near_zero_denominator_count : int
        Reference denominators ``|w - d| < 1e-10`` that were replaced.
    """

    clip_low_count: int = 0
    clip_high_count: int = 0
    near_zero_denominator_count: int = 0
    # Denominator w - d of the reference arrays it was computed from, reused
    # across chunks of the same reference correction.
    _denominator: np.ndarray | None = field(default=None, repr=False)
    _denominator_source: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False)


def _fail(message: str, *args: Any) -> NoReturn:
    log_and_raise(message, *args, error=InputContractCompatibilityError, depth=3)


def check_input_contract_compatibility(
    *,
    dataset: DatasetRecord,
    reference_correction: ReferenceCorrection,
    input_contract: InputContract,
) -> None:
    """Check that ``dataset`` with ``reference_correction`` can produce ``input_contract`` spectra.

    The correction must belong to the dataset. Its source format, modality and band count must match the
    contract, embedded dark/white references must be one spectrum
    ``(n_bands,)`` or one per sensor pixel ``(height, n_bands)`` of the
    dataset, and the reference correction must pass
    :func:`check_reference_correction_compatibility`.

    Raises
    ------
    InputContractCompatibilityError
    """
    if reference_correction.dataset_id != dataset.dataset_id:
        _fail("Reference correction '{}' belongs to dataset '{}', but this scan is dataset '{}'",
              reference_correction.reference_correction_id, reference_correction.dataset_id,
              dataset.dataset_id)
    dataset_format = dataset.source_format.lower()
    domain_format = input_contract.input_format.lower()
    if dataset_format != domain_format:
        _fail("Dataset '{}' has source_format {!r}, but input contract '{}' requires {!r}",
              dataset.dataset_id, dataset.source_format, input_contract.input_contract_id,
              input_contract.input_format)
    if dataset.source_modality != input_contract.source_modality:
        _fail("Dataset '{}' has source_modality {!r}, but the model requires {!r}",
              dataset.dataset_id, dataset.source_modality, input_contract.source_modality)
    if dataset.binning != input_contract.binning:
        _fail("Dataset '{}' is binned {} x {}, but the model was fitted on {} x {} binning; add "
              "the file to another project to bin it like the model",
              dataset.dataset_id, dataset.binning, dataset.binning, input_contract.binning,
              input_contract.binning)
    if dataset.n_bands != input_contract.n_bands:
        _fail("Dataset '{}' has n_bands={}, but the model requires n_bands={}",
              dataset.dataset_id, dataset.n_bands, input_contract.n_bands)
    if reference_correction.dark_ref_data is not None:
        allowed = ((dataset.n_bands,), (dataset.cube_shape[1], dataset.n_bands))
        if reference_correction.dark_ref_data.shape not in allowed:
            _fail("Reference correction '{}' references have shape {}, but dataset '{}' needs {} or {}",
                  reference_correction.reference_correction_id, reference_correction.dark_ref_data.shape,
                  dataset.dataset_id, *allowed)
    check_reference_correction_compatibility(reference_correction=reference_correction,
                                                  input_contract=input_contract)


def check_reference_correction_compatibility(
    *,
    reference_correction: ReferenceCorrection,
    input_contract: InputContract,
) -> None:
    """Check that ``reference_correction`` can produce the signal unit ``input_contract`` requires.

    The reference correction mode must equal the required mode (or be
    ``"already_corrected"`` where the contract allows calibrated input),
    required dark/white references must be present, and the reference correction's
    output unit must equal the required unit or convert to it (reflectance and
    absorbance convert into each other).

    Raises
    ------
    InputContractCompatibilityError
    """
    mode = reference_correction.mode
    mode_ok = mode == input_contract.required_correction_mode or (
        mode == "already_corrected" and input_contract.corrected_input_allowed
    )
    if not mode_ok:
        _fail("Reference correction '{}' has mode={!r}, but the model requires "
              "required_correction_mode={!r}", reference_correction.reference_correction_id, mode,
              input_contract.required_correction_mode)
    if mode == "dark_white_reference":
        has_references = reference_correction.dark_ref_data is not None or reference_correction.black_level is not None
        if (input_contract.requires_dark_ref or input_contract.requires_white_ref) and not has_references:
            _fail("Reference correction '{}' has no dark/white reference", reference_correction.reference_correction_id)
    if not _can_produce(reference_correction.output_signal_unit, input_contract.required_signal_unit):
        _fail("Reference correction '{}' produces {!r} and cannot provide required_signal_unit={!r}",
              reference_correction.reference_correction_id, reference_correction.output_signal_unit,
              input_contract.required_signal_unit)


def transform_spectra_to_input_contract(
    raw_spectra: np.ndarray,
    *,
    dataset: DatasetRecord,
    reference_correction: ReferenceCorrection,
    input_contract: InputContract,
    spatial_shape: tuple[int, int] | None = None,
    stats: ReferenceCorrectionStats | None = None,
    check_compatibility: bool = True,
    per_spectrum_references: bool = False,
    valid_rows: np.ndarray | None = None,
) -> np.ndarray:
    """Correct raw spectra and convert them to the model's signal unit.

    Parameters
    ----------
    raw_spectra:
        Spectra as stored (e.g. uint16 counts), shape ``(n_spectra, n_bands)``.
    dataset, reference_correction, input_contract:
        Source dataset, its reference correction and the model's input contract.
    spatial_shape:
        ``(n_frames, height)`` of the rows of ``raw_spectra``. Needed when the
        reference correction stores one reference spectrum per sensor pixel,
        ``(height, n_bands)``. If omitted, the rows are taken to be whole
        frames of the dataset (``height = dataset.cube_shape[1]``), starting
        at a frame boundary.
    stats:
        Optional counters to accumulate clipping and flooring statistics into.
    check_compatibility:
        Run :func:`check_input_contract_compatibility` first. Callers that
        convert many chunks of one dataset check once and pass ``False``.
    per_spectrum_references:
        If ``True``, the reference correction's reference arrays hold one spectrum per
        row of ``raw_spectra`` (e.g. the reference snapshot stored with an
        ROI) and must have its shape. Combine with
        ``check_compatibility=False`` after checking the dataset reference correction
        itself.
    valid_rows:
        Boolean mask of the rows that are valid pixels; only they are counted
        in ``stats`` (the others hold a stand-in for pixels that are not finite,
        which are left out of every count: prediction-runtime contract).

    Returns
    -------
    numpy.ndarray of float32, shape (n_spectra, n_bands)

    Raises
    ------
    InputContractCompatibilityError
        If the inputs are incompatible.
    ValueError
        If ``raw_spectra`` is not a finite real 2-D array.
    """
    if check_compatibility:
        check_input_contract_compatibility(dataset=dataset, reference_correction=reference_correction,
                                          input_contract=input_contract)
    raw = _raw_matrix(raw_spectra)
    if spatial_shape is None:
        spatial_shape = _whole_frames_spatial_shape(raw, dataset)
    stats = ReferenceCorrectionStats() if stats is None else stats

    if reference_correction.mode == "dark_white_reference":
        signal = _reflectance(raw, reference_correction, spatial_shape, stats, per_spectrum_references,
                              valid_rows)
        unit = "Reflectance"
    else:
        # Raw counts are converted to float32 here, once; float32 input is not copied.
        signal = np.asarray(raw, dtype=_WORKING_DTYPE)
        unit = reference_correction.output_signal_unit
    target = input_contract.required_signal_unit
    if unit != target and np.shares_memory(signal, raw):
        signal = signal.copy()  # the unit conversion below works in place
    if unit == "Reflectance" and target == "Absorbance":
        _reflectance_to_absorbance(signal, reference_correction, stats, valid_rows)
    elif unit == "Absorbance" and target == "Reflectance":
        np.negative(signal, out=signal)
        np.power(_WORKING_DTYPE(10.0), signal, out=signal)
    elif unit != target:
        _fail("Cannot convert {!r} spectra to {!r}", unit, target)
    return signal


def viewable_signal_units(reference_correction: ReferenceCorrection | None) -> tuple[str, ...]:
    """The signal units the stored spectra of ``reference_correction`` can be shown in.

    Raw counts are always stored, so ``DN`` shows them as they are;
    reflectance and absorbance are computed from them with the reference correction's
    references or detector levels at any time. ``raw_dn`` has neither, so it
    gives counts only. Already corrected data hold no counts.
    ``None`` (no reference correction yet) allows all three.
    """
    if reference_correction is None or reference_correction.mode == "dark_white_reference":
        return ("DN", "Reflectance", "Absorbance")
    if reference_correction.mode == "raw_dn":
        return ("DN",)
    return ("Reflectance", "Absorbance")


def _can_produce(unit: str, required: str) -> bool:
    return unit == required or {unit, required} == {"Reflectance", "Absorbance"}


def _raw_matrix(value: Any) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        log_and_raise("raw_spectra must be a real numeric array, got dtype {}", raw.dtype,
                      depth=3)
    if raw.ndim != 2 or 0 in raw.shape:
        log_and_raise("raw_spectra must be a 2-D matrix with at least one spectrum and band, "
                      "got shape {}", raw.shape, depth=3)
    if raw.dtype.kind == "f" and not np.all(np.isfinite(raw)):
        log_and_raise("raw_spectra must contain only finite values", depth=3)
    return raw


def _whole_frames_spatial_shape(raw: np.ndarray, dataset: DatasetRecord) -> tuple[int, int] | None:
    height = dataset.cube_shape[1]
    if height > 0 and raw.shape[0] % height == 0:
        return raw.shape[0] // height, height
    return None


def _reflectance(
    raw: np.ndarray,
    reference_correction: ReferenceCorrection,
    spatial_shape: tuple[int, int] | None,
    stats: ReferenceCorrectionStats,
    per_spectrum_references: bool,
    valid_rows: np.ndarray | None = None,
) -> np.ndarray:
    """Return clipped reflectance ``(raw - d) / (w - d)`` as float32."""
    out = np.empty(raw.shape, dtype=_WORKING_DTYPE)
    if reference_correction.dark_ref_data is not None and reference_correction.white_ref_data is not None:
        dark = reference_correction.dark_ref_data
        white = reference_correction.white_ref_data
        cached = stats._denominator_source
        if stats._denominator is None or cached is None or cached[0] is not dark \
                or cached[1] is not white:
            stats._denominator = _safe_denominator(white - dark, reference_correction, stats)
            stats._denominator_source = (dark, white)
        denominator = stats._denominator
        rows_shape = _reference_layout(raw, dark, spatial_shape, reference_correction,
                                       per_spectrum_references)
        np.subtract(raw.reshape(rows_shape), dark, out=out.reshape(rows_shape))
        np.divide(out.reshape(rows_shape), denominator, out=out.reshape(rows_shape))
    elif reference_correction.black_level is not None and reference_correction.white_level is not None:
        denominator = _safe_denominator(
            np.asarray(reference_correction.white_level - reference_correction.black_level, dtype=_WORKING_DTYPE),
            reference_correction, stats,
        )
        np.subtract(raw, _WORKING_DTYPE(reference_correction.black_level), out=out)
        np.divide(out, denominator, out=out)
    else:
        _fail("Reference correction '{}' has no dark/white reference", reference_correction.reference_correction_id)
    _clip_reflectance(out, reference_correction, stats, valid_rows)
    return out


def _safe_denominator(
    denominator: np.ndarray, reference_correction: ReferenceCorrection, stats: ReferenceCorrectionStats
) -> np.ndarray:
    denominator = np.asarray(denominator, dtype=_WORKING_DTYPE)
    small = np.abs(denominator) < _EPS
    n_small = int(np.count_nonzero(small))
    if n_small:
        stats.near_zero_denominator_count += n_small
        logger.warning("Reference correction '{}': {} white - dark value(s) are near zero; using +/-{}",
                       reference_correction.reference_correction_id, n_small, float(_EPS))
        denominator = np.where(small, np.where(denominator >= 0, _EPS, -_EPS), denominator)
    return denominator.astype(_WORKING_DTYPE, copy=False)


def _reference_layout(
    raw: np.ndarray,
    reference: np.ndarray,
    spatial_shape: tuple[int, int] | None,
    reference_correction: ReferenceCorrection,
    per_spectrum_references: bool,
) -> tuple[int, ...]:
    """Return the shape to view ``raw`` in so that ``reference`` broadcasts against it.

    References are one spectrum ``(n_bands,)``, one per sensor pixel
    ``(height, n_bands)``, which needs the ``(n_frames, height)`` layout, or,
    with ``per_spectrum_references``, one per row of ``raw`` (ROI snapshots).
    """
    n_bands = raw.shape[1]
    if per_spectrum_references:
        if reference.shape != raw.shape:
            _fail("Reference correction '{}' per-spectrum references of shape {} do not match spectra "
                  "of shape {}", reference_correction.reference_correction_id, reference.shape, raw.shape)
        return raw.shape
    if reference.shape == (n_bands,):
        return raw.shape
    if spatial_shape is None:
        _fail("Reference correction '{}' has references of shape {} for spectra of shape {}; the "
              "spectra's spatial layout is needed", reference_correction.reference_correction_id,
              reference.shape, raw.shape)
    n_frames, height = spatial_shape
    if n_frames * height != raw.shape[0] or reference.shape != (height, n_bands):
        _fail("Reference correction '{}' references of shape {} do not fit spectra of shape {} with "
              "spatial layout {}", reference_correction.reference_correction_id, reference.shape, raw.shape,
              spatial_shape)
    return (n_frames, height, n_bands)


#: Clipping results already warned about (bounded, so a long session cannot grow it).
_REPORTED_CLIPS: set[tuple[str, tuple[int, ...], int, int]] = set()
_MAX_REPORTED_CLIPS = 10_000


def _count_valid(values: np.ndarray, valid_rows: np.ndarray | None,
                 test: Callable[[np.ndarray], np.ndarray]) -> int:
    """Count in the comparison mask without copying any rows of the spectra."""
    passed = test(values)
    if valid_rows is not None:
        passed[~valid_rows] = False
    return int(np.count_nonzero(passed))


def _clip_reflectance(out: np.ndarray, reference_correction: ReferenceCorrection,
                      stats: ReferenceCorrectionStats,
                      valid_rows: np.ndarray | None = None) -> None:
    n_low = _count_valid(out, valid_rows, lambda values: values < REFLECTANCE_MIN)
    n_high = _count_valid(out, valid_rows, lambda values: values > REFLECTANCE_MAX)
    stats.clip_low_count += n_low
    stats.clip_high_count += n_high
    if n_low or n_high:
        # The viewer converts the same ROI on every redraw: warn once per result, repeat in debug.
        key = (reference_correction.reference_correction_id, out.shape, n_low, n_high)
        log = logger.debug if key in _REPORTED_CLIPS else logger.warning
        if len(_REPORTED_CLIPS) < _MAX_REPORTED_CLIPS:
            _REPORTED_CLIPS.add(key)
        log("Reference correction '{}': clipped {} reflectance value(s) below {:g} and {} above {:g} "
            "(spectra of shape {})", reference_correction.reference_correction_id, n_low, float(REFLECTANCE_MIN),
            n_high, float(REFLECTANCE_MAX), out.shape)
    np.clip(out, REFLECTANCE_MIN, REFLECTANCE_MAX, out=out)


def _reflectance_to_absorbance(reflectance: np.ndarray, reference_correction: ReferenceCorrection,
                               stats: ReferenceCorrectionStats,
                               valid_rows: np.ndarray | None = None) -> None:
    # Clipped dark/white reflectance is already >= REFLECTANCE_MIN; already corrected
    # reflectance may not be, and log10 needs a positive floor.
    if reference_correction.mode != "dark_white_reference":
        n_low = _count_valid(reflectance, valid_rows, lambda values: values < REFLECTANCE_MIN)
        if n_low:
            stats.clip_low_count += n_low
            logger.warning("Reference correction '{}': raised {} reflectance value(s) below {} "
                           "to {} before converting to absorbance",
                           reference_correction.reference_correction_id, n_low,
                           float(REFLECTANCE_MIN), float(REFLECTANCE_MIN))
        np.maximum(reflectance, REFLECTANCE_MIN, out=reflectance)
    np.log10(reflectance, out=reflectance)
    np.negative(reflectance, out=reflectance)


__all__ = [
    "REFLECTANCE_MAX",
    "REFLECTANCE_MIN",
    "ReferenceCorrectionStats",
    "InputContractCompatibilityError",
    "check_reference_correction_compatibility",
    "check_input_contract_compatibility",
    "transform_spectra_to_input_contract",
    "viewable_signal_units",
]

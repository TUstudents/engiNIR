"""Converting a project of an earlier format, ``enginir-1.7`` or ``enginir-1.5``, into
``enginir-2.0``.

The conversion reads every object of the source and writes it into a new file in the
layout of ``enginir-2.0`` (project-schema contract, Compatibility policy); it never changes
the source, keeps ``project_id``, ``FileCreator``, ``created_at`` and every object id, value
and array, and ends by reading the new file with the strict reader. What changes:

- names: ``sample_sets`` are ``calibration_sets``, ``signal_domains`` are
  ``input_contracts``, ``model_runs`` are ``models``, with their ids, and an ROI's ``job``
  is its ``role``;
- layout: a field is stored one way whatever its length, and every array has a checksum;
- an ROI's dark and white references are one spectrum per sensor row. 1.x stored them per
  pixel; the rows are compared first, and references that differ from frame to frame stop
  the conversion;
- the source of a dark or white reference is a link with path and frames, not a text;
- every spectral axis says its unit. Axes stored in nm stay in nm; a dataset that kept the
  wavenumbers of its ENVI file (added before engiNIR 1.9.7) says so;
- the audit trail begins, with one entry for the conversion.

A root group of another program is copied as it is.

``enginir-1.5`` is brought to 1.7 first: its names of the reference correction said
"calibration" (``calibrations/``, ``calibration_id``, ``precalibrated_import``, ...). Every
model gets the 0.95 limits ``dcrit_095`` and ``t2_crit_095``, computed from its stored
``n_train``, band count and components with the formulas of the fit, and the per-ROI shares
above the 0.99 limits are renamed to ``roi_share_above_dcrit_099`` and
``roi_share_above_t2crit_099`` (the fit stores them at 0.95).

Command line: ``enginir-migrate SOURCE TARGET``.
"""
# pyright: reportIndexIssue=false, reportAttributeAccessIssue=false, reportArgumentType=false
# h5py's stubs do not describe Group/Dataset item access.

from __future__ import annotations

import argparse
import os
import re
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .._axis import SpectralAxis, is_band_numbers, project_axis, unit_in_file
from .._checks import log_and_raise
from ..errors import ExistingFileError, MissingFileError
from .._logging import get_logger
from . import _audit, _file_access
from ._hdf5_groups import PROJECT_COMPRESSION, create_file, decode, read_mapping, write_mapping
from .project_store import (
    EARLIER_FILE_SCHEMA_VERSIONS,
    FILE_SCHEMA_VERSION,
    PROJECT_TOP_LEVEL_GROUPS,
    REQUIRED_FEATURES,
    STAGING_GROUP,
    _now_iso,
    file_writer_label,
)

logger = get_logger(__name__)

#: ``enginir-1.5`` -> 1.7: groups, attributes and the values of the correction mode.
RENAMED_1_5 = {
    "calibrations": "reference_corrections",
    "calibration_refs": "reference_spectra",
    "calibration_id": "reference_correction_id",
    "active_calibration_id": "active_reference_correction_id",
    "required_calibration_mode": "required_correction_mode",
    "calibrated_input_allowed": "corrected_input_allowed",
    "calibration_mode": "correction_mode",
}
RENAMED_VALUES = {"precalibrated_import": "already_corrected"}
#: The attributes that hold those values; a user's text elsewhere (a sample label) is kept.
RENAMED_VALUE_KEYS = frozenset({"mode", "required_correction_mode", "correction_mode"})
#: Per-ROI shares in a model's diagnostics that the old fit took at 0.99.
RENAMED_SHARES = {
    "roi_share_above_dcrit": "roi_share_above_dcrit_099",
    "roi_share_above_t2crit": "roi_share_above_t2crit_099",
}
#: 1.7 -> 2.0: the collections and the ids that name their objects.
RENAMED_COLLECTIONS = {"sample_sets": "calibration_sets", "signal_domains": "input_contracts",
                       "model_runs": "models"}
RENAMED_IDS = {"sample_set_id": "calibration_set_id", "signal_domain_id": "input_contract_id",
               "model_run_id": "model_id"}
#: The collections of 1.x: a root group with another name is not engiNIR's.
EARLIER_COLLECTIONS = frozenset({"datasets", "targets", "target_assignments", "recipes",
                                 "signal_domains", "rois", "sample_sets", "model_runs",
                                 "predictions"})
#: How 1.x wrote the source of a reference.
_FRAMES = re.compile(r"^(?P<path>.+) frames (?P<first>\d+)-(?P<last>\d+)$")
_SHARED = "references of "
#: ``wavelength units`` of an ENVI file whose numbers a dataset kept before engiNIR 1.9.7.
_WAVENUMBERS = frozenset({"wavenumber", "wavenumbers", "cm-1", "1/cm"})


def migrate_project(source: str | os.PathLike[str], target: str | os.PathLike[str]) -> Path:
    """Convert a project of an earlier format into a new ``enginir-2.0`` file.

    Parameters
    ----------
    source : str or path-like
        A project written by engiNIR 1.7 to 1.10 (format ``enginir-1.7``) or 1.5.1 to
        1.6.1 (``enginir-1.5``). It is only read.
    target : str or path-like
        The new project file; it must not exist. Keep it in the source's
        folder (or move the data files with it): data files are found next
        to the project.

    Returns
    -------
    pathlib.Path
        ``target``.

    Raises
    ------
    FileNotFoundError
        If ``source`` does not exist.
    FileExistsError
        If ``target`` exists (or is ``source``).
    ValueError
        If ``source`` has none of these formats, or the converted
        file does not pass the reader; nothing is left at ``target`` then.
    """
    source, target = Path(source), Path(target)
    if not source.is_file():
        log_and_raise("Not converted: {} does not exist", source, error=MissingFileError)
    if target.exists() or target.resolve() == source.resolve():
        log_and_raise("Not converted: {} exists; choose a new file name", target,
                      error=ExistingFileError)
    found = _file_format(source)
    if found not in EARLIER_FILE_SCHEMA_VERSIONS:
        log_and_raise("Not converted: {} is in format {!r}; only projects of the formats {} are "
                      "converted to {!r}", source, found, ", ".join(EARLIER_FILE_SCHEMA_VERSIONS),
                      FILE_SCHEMA_VERSION)
    partial = target.with_name(target.name + ".partial")
    partial.unlink(missing_ok=True)
    try:
        counts = _convert(source, partial, found)
        _check(partial)
        partial.replace(target)
    except BaseException:
        partial.unlink(missing_ok=True)
        logger.error("Conversion of {} to {} failed; nothing was written", source, target)
        raise
    logger.info("Converted {} ({}) to {} ({}): {}", source, found, target, FILE_SCHEMA_VERSION,
                ", ".join(f"{number} {what}" for what, number in counts.items()))
    return target


def _file_format(path: Path) -> str:
    try:
        with _file_access.reading(path), h5py.File(path, "r") as f:
            meta = f.get("project_meta")
            if not isinstance(meta, h5py.Group):
                return "none (not an engiNIR project)"
            attrs = meta.attrs
            return decode(attrs.get("FileSchemaVersion", attrs.get("schema_version", ""))) or "unknown"
    except OSError as exc:
        log_and_raise("Not converted: {} is not an HDF5 file ({})", path, exc)


def _convert(source: Path, target: Path, found: str) -> Counter[str]:
    """Write every object of ``source`` into the new file ``target``; what it held."""
    from enginir import __version__

    now, counts = _now_iso(), Counter[str]()
    with _file_access.reading(source), h5py.File(source, "r") as old, \
            _file_access.writing(target), create_file(target) as new, \
            _audit.journal() as notes:
        for name in PROJECT_TOP_LEVEL_GROUPS:
            new.create_group(name)
        new["project_meta"].create_group(REQUIRED_FEATURES)
        meta = new["project_meta"].attrs
        for key, value in old["project_meta"].attrs.items():
            meta[key] = value
        units = _Units(old)
        new.attrs.update(dict(old.attrs))
        for name, group in old.items():
            collection = RENAMED_COLLECTIONS.get(name, name)
            if name == "project_meta":
                continue
            if name == STAGING_GROUP or (name in PROJECT_TOP_LEVEL_GROUPS
                                         and name not in EARLIER_COLLECTIONS):
                logger.warning("Not converted: '{}' of {} (unfinished predictions, or not engiNIR's "
                               "but with the name of a group of {})", name, source,
                               FILE_SCHEMA_VERSION)
                continue
            if collection not in PROJECT_TOP_LEVEL_GROUPS:
                old.copy(group, new, name=name)  # another program's, e.g. engiNIR-PRINT's records
                counts[f"group '{name}' of another program"] = 1
                continue
            for object_id, stored in group.items():
                _write(new[collection], object_id, _converted(
                    name, stored, units, from_1_5=found == "enginir-1.5"))
                counts[collection] += 1
        _audit.note("converted", "project", str(decode(meta.get("project_id", ""))),
                    field="format", old=found, new=FILE_SCHEMA_VERSION)
        _audit.append(new, notes, at=now, enginir=__version__)
        meta["FileSchemaVersion"] = FILE_SCHEMA_VERSION
        meta["FileWriter"] = file_writer_label()
        meta["updated_at"] = now  # as every write
    return counts


def _write(parent: h5py.Group, name: str, payload: dict[str, Any]) -> None:
    write_mapping(parent.create_group(name), payload, PROJECT_COMPRESSION)


def _converted(collection: str, group: h5py.Group, units: _Units, *,
               from_1_5: bool) -> dict[str, Any]:
    """One object of ``collection`` (its 1.x name) as 2.0 stores it."""
    payload = read_mapping(group)
    if from_1_5:
        payload = _names_of_1_7(payload)
        if collection == "model_runs":
            _add_limits_095(payload)
    payload = {RENAMED_IDS.get(key, key): value for key, value in payload.items()}
    where = str(group.name)
    if collection == "datasets":
        payload["wavelength_unit"], payload["wavelength_unit_in_file"] = \
            units.of_dataset(payload)
        for correction in payload.get("reference_corrections", {}).values():
            for key in ("dark_ref_source", "white_ref_source"):
                if isinstance(correction.get(key), str):
                    correction[key] = _link(correction[key]) if correction[key] else None
    elif collection == "rois":
        if "job" in payload:
            payload["role"] = payload.pop("job")
        payload["wavelength_unit"] = units.of(payload.get("wavelengths"),
                                              payload.get("dataset_id"))
        if "reference_spectra" in payload:
            payload["reference_spectra"] = {
                key: _per_row(value, payload.get("spatial_bounds"), f"{where} ({key})")
                for key, value in payload["reference_spectra"].items()}
    elif collection == "signal_domains":
        payload["wavelength_unit"] = units.of(payload.get("wavelengths"))
    elif collection == "model_runs":
        unit = units.of_contract(payload.get("input_contract_id"))
        for name in ("prediction_model", "diagnostics"):
            artifact = payload.get("artifact_refs", {}).get(name)
            if isinstance(artifact, dict) and "wavelengths" in artifact:
                artifact["wavelength_unit"] = unit
    elif collection == "recipes":
        ranges = np.size(payload.get("bands_keep", ())) + np.size(payload.get("bands_exclude", ()))
        payload["bands_unit"] = units.of_recipe(where.rsplit("/", 1)[-1]) if ranges else ""
    return payload


class _Units:
    """The unit of every axis of a 1.x project, from its datasets' metadata and the numbers.

    The axis of an ROI, an input contract or a model is that of the dataset with the same
    numbers. The band numbers 0, 1, ... are recognized as such. An axis no dataset has is
    ``"unknown"``.
    """

    def __init__(self, f: h5py.File) -> None:
        self._axes: dict[str, SpectralAxis] = {}
        for dataset_id, group in f["datasets"].items():
            stored = read_mapping(group, keys={"wavelengths", "loader_metadata"})
            if "wavelengths" in stored:
                self._axes[dataset_id] = SpectralAxis(np.asarray(stored["wavelengths"]),
                                                      self.of_dataset(stored)[0])
        self._contracts = {
            contract_id: self.of(read_mapping(group, keys={"wavelengths"}).get("wavelengths"))
            for contract_id, group in f["signal_domains"].items()}
        recipes = {run_set: decode(group.attrs.get("preprocessing_recipe_id"))
                   for run_set, group in f["sample_sets"].items()}
        #: Recipe id -> the unit of the first model fitted with it.
        self._recipes: dict[str, str] = {}
        for group in f["model_runs"].values():
            recipe = recipes.get(decode(group.attrs.get("sample_set_id")))
            if recipe:
                self._recipes.setdefault(recipe, self.of_contract(
                    decode(group.attrs.get("signal_domain_id"))))

    @staticmethod
    def of_dataset(payload: Mapping[str, Any]) -> tuple[str, str]:
        """The unit of a dataset's axis, and what its file calls it."""
        meta, axis = payload.get("loader_metadata", {}), np.asarray(payload["wavelengths"])
        named = str(meta.get("x_units_in_file") or unit_in_file(meta))
        if payload.get("wavelength_table"):
            return "nm", "band_index"
        if meta.get("x_units") == "unknown" and bool(np.all(axis > 0)) \
                and str(meta.get("wavelength units", "")).strip().lower() in _WAVENUMBERS:
            return "cm-1", named
        return project_axis(axis, meta).unit, named

    def of(self, values: Any, dataset_id: Any = None) -> str:
        """The unit of an axis with these numbers, of ``dataset_id`` first."""
        axis = SpectralAxis(np.asarray(values if values is not None else ()), "unknown")
        if is_band_numbers(axis.values):
            return "band_index"
        own = self._axes.get(str(dataset_id))
        for known in ([] if own is None else [own]) + list(self._axes.values()):
            if axis.same_as(known):
                return known.unit
        return "unknown"

    def of_contract(self, contract_id: Any) -> str:
        return self._contracts.get(str(contract_id), "unknown")

    def of_recipe(self, recipe_id: str) -> str:
        """The unit of a recipe's band ranges; ``""`` for a recipe no model was fitted with."""
        return self._recipes.get(recipe_id, "")


def _link(source: str) -> dict[str, Any]:
    """The text 1.x stored for the source of a reference, as the fields of a link."""
    if source.startswith(_SHARED):
        return {"path": source[len(_SHARED):], "note": "references"}
    frames = _FRAMES.match(source)
    if frames is None:
        return {"path": source}
    return {"path": frames["path"], "first_frame": int(frames["first"]),
            "last_frame": int(frames["last"])}


def _per_row(references: Any, bounds: Any, where: str) -> np.ndarray:
    """Per-pixel references as one spectrum per sensor row; refused when a row's differ."""
    values = np.asarray(references)
    f0, f1, r0, r1 = (int(value) for value in np.asarray(bounds).reshape(-1))
    n_frames, n_rows = f1 - f0 + 1, r1 - r0 + 1
    if values.ndim != 2 or values.shape[0] != n_frames * n_rows:
        log_and_raise("{}: references of shape {} do not fit {} frames x {} rows", where,
                      values.shape, n_frames, n_rows)
    by_frame = values.reshape(n_frames, n_rows, values.shape[1])
    if not np.array_equal(by_frame, np.broadcast_to(by_frame[:1], by_frame.shape), equal_nan=True):
        log_and_raise("{}: the references of one sensor row differ from frame to frame, which "
                      "format {} cannot hold; the project is not converted", where,
                      FILE_SCHEMA_VERSION)
    return by_frame[0]


def _names_of_1_7(payload: dict[str, Any]) -> dict[str, Any]:
    """A mapping of ``enginir-1.5`` with the names of 1.7, at every depth."""
    renamed = {}
    for key, value in payload.items():
        key = RENAMED_1_5.get(key, key)
        if isinstance(value, dict):
            value = _names_of_1_7(value)
        elif key in RENAMED_VALUE_KEYS and isinstance(value, str):
            value = RENAMED_VALUES.get(value, value)
        renamed[key] = value
    return renamed


def _add_limits_095(run: dict[str, Any]) -> None:
    """Add the 0.95 limits to one model and rename its 0.99 shares.

    DCrit = :func:`~enginir.validation.dmodx_limit` (N, K, A, 0.95) and
    T²Crit = A(N − 1)/(N − A) · F(0.95; A, N − A), as the fit computes them;
    NaN where the fit leaves them undefined (K − A < 1 or N − A − 1 < 1 for
    DCrit, N − A < 1 for T²Crit).
    """
    from scipy.stats import f as f_distribution

    from ..validation.outliers import dmodx_limit

    artifacts = run.get("artifact_refs", {})
    model, diagnostics = artifacts.get("prediction_model"), artifacts.get("diagnostics")
    if not isinstance(model, dict):
        return  # not executable; the reader refuses it as before
    n, a = int(model.get("n_train", -1)), int(model.get("n_components", -1))
    k = int(np.size(model["x_mean"])) if "x_mean" in model else -1
    if min(n, a, k) < 1:
        return
    limits = {
        "dcrit_095": float(dmodx_limit(n, k, a, 0.95)) if k - a >= 1 and n - a - 1 >= 1
        else float("nan"),
        "t2_crit_095": float(a * (n - 1) / (n - a) * f_distribution.ppf(0.95, a, n - a))
        if n - a >= 1 else float("nan")}
    for group in (model, diagnostics):
        if isinstance(group, dict):
            for key, value in limits.items():
                group.setdefault(key, value)
    if isinstance(diagnostics, dict):
        for old, new in RENAMED_SHARES.items():
            if old in diagnostics:
                diagnostics[new] = diagnostics.pop(old)


def _check(path: Path) -> None:
    """Read the converted file as a project is opened: strict on the core."""
    from ..project import hydrate_project_store
    from .project_store import load_project_store

    hydrate_project_store(load_project_store(path))


def main(argv: list[str] | None = None) -> int:
    """``enginir-migrate SOURCE TARGET``: convert an engiNIR 1.5 to 1.10 project; 0 on success."""
    parser = argparse.ArgumentParser(
        prog="enginir-migrate",
        description="Convert an engiNIR project of format enginir-1.7 (engiNIR 1.7 to 1.10) or "
                    "enginir-1.5 (engiNIR 1.5.1 to 1.6.1) into a new file of format "
                    f"{FILE_SCHEMA_VERSION}. "
                    "The source is not changed.")
    parser.add_argument("source", help="the project to convert")
    parser.add_argument("target", help="the new project file (must not exist)")
    args = parser.parse_args(argv)
    try:
        migrate_project(args.source, args.target)
    except (OSError, ValueError) as exc:
        print(f"enginir-migrate: {exc}", file=sys.stderr)
        return 1
    print(f"Converted {args.source} to {args.target} (format {FILE_SCHEMA_VERSION}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

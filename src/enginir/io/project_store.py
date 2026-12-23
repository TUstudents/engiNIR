"""Reading and writing engiNIR project files (format ``enginir-2.0``).

A project file is an HDF5 file holding the scientific workspace: datasets and
their reference corrections, ROIs with their spectra, targets and target assignments,
preprocessing recipes, input contracts, calibration sets, models and
prediction runs. Every object is stored as one group under a top-level
collection, keyed by its stable id:

=====================================================  ================================
Group                                                  Object
=====================================================  ================================
``/project_meta`` (attributes)                         project id, file format, writers
``/datasets/{dataset_id}``                             dataset
``/datasets/{dataset_id}/reference_corrections/{id}``  reference correction
``/targets/{target_id}``                               target definition
``/target_assignments/{target_id}/{roi_id}``           target value of one ROI
``/recipes/{recipe_id}``                               preprocessing recipe
``/input_contracts/{input_contract_id}``               input contract
``/rois/{roi_id}``                                     ROI metadata and spectra
``/calibration_sets/{calibration_set_id}``             calibration set
``/models/{model_id}``                                 model and artifacts
``/predictions/{prediction_run_id}``                   prediction run and maps
``/audit_trail``                                       every change
=====================================================  ================================

Stable ids are immutable: saving an existing id with different content is
refused (only display names may change). Loading is metadata-first; ROI spectra
and large model/prediction arrays are read on request. The normative schema is
``contracts/project-schema-contract_v3.md``; ``docs/hdf5_format.md`` describes
the layout.

The functions here work on plain dicts; :mod:`enginir.project` converts them to
typed objects.

What most of them take:

``path``
    The project file.
``..._id``
    The stable id of the object. For a new object, any text not used yet in its
    collection.
``..._dict``
    The object's fields as ``to_dict()`` of its class in :mod:`enginir.project` gives
    them; the format's document lists which are required.
``compression``
    ``"blosc"`` (default), ``"gzip"``, ``"lzf"`` or ``"none"``. The values do not depend
    on it.
"""
# pyright: reportIndexIssue=false, reportAttributeAccessIssue=false
# pyright: reportArgumentType=false, reportOperatorIssue=false
# h5py's stubs do not describe Group/Dataset item access.

from __future__ import annotations

import datetime as dt
import io
import os
import re
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np

from enginir._checks import log_and_raise
from enginir.errors import (ExistingFileError, MissingFileError, NotFoundError,
                            ProjectFormatError)
from enginir._logging import get_logger
from enginir._write_queue import wait_for_queued_writes
from enginir.preprocessing import PreprocessingRecipe

from . import _audit, _backups, _block_cache, _file_access, _roi_cache
from ._blocks import read_rows

from ._hdf5_groups import (
    FIXED_VECTORS,
    PROJECT_COMPRESSION,
    array_options,
    child_group,
    create_file,
    decode,
    is_scalar_like,
    stored_members,
    open_for_writing,
    read_mapping,
    readable,
    replacement_group,
    values_equal,
    write_mapping,
    write_strings,
)

if TYPE_CHECKING:
    from ..project import TrainingROI

logger = get_logger(__name__)

#: The project file format (``/project_meta/@FileSchemaVersion``). engiNIR
#: reads and writes only this format; it changes only when a field becomes
#: required, is removed or changes meaning (project-schema contract).
FILE_SCHEMA_VERSION = "enginir-2.0"
#: The formats converted by :func:`enginir.io.migrate_project` (engiNIR 1.7 to 1.10, and
#: 1.5.1 to 1.6.1).
EARLIER_FILE_SCHEMA_VERSIONS = ("enginir-1.7", "enginir-1.5")
PROJECT_TOP_LEVEL_GROUPS = (
    "project_meta",
    "datasets",
    "targets",
    "target_assignments",
    "recipes",
    "input_contracts",
    "rois",
    "calibration_sets",
    "models",
    "predictions",
    "transfers",
    _audit.GROUP,
)
#: Group of ``/project_meta`` naming what a reader must know to read the project: one
#: attribute per feature, its value the engiNIR version that brought it (project-schema
#: contract, Compatibility policy). A later 2.x adds a name here when an earlier one
#: would misread its files.
REQUIRED_FEATURES = "required_features"
#: The features this engiNIR reads.
KNOWN_FEATURES: frozenset[str] = frozenset()
#: Optional top-level group of a file written by a method run (method contract).
RESULT_GROUP = "result"
_PREDICTION_RUN_FIELDS = frozenset({
    "dataset_id",
    "reference_correction_id",
    "model_id",
    "input_contract_id",
    "preprocessing_recipe_id",
    "created_at",
    "artifact_refs",
})
_PREDICTION_ARRAYS = ("y_pred",)
#: Optional top-level group of staged prediction writes not yet finalized
#: (project-schema contract §7); the reader ignores it apart from a warning.
STAGING_GROUP = "staging"
_PREVIEW_BLOCK_VALUES = 2**22  # values read per block for a map preview

PathLike = str | os.PathLike[str]


# ---------------------------------------------------------------------------
# Project files
# ---------------------------------------------------------------------------


def has_project_meta(handle: h5py.File) -> bool:
    """Return ``True`` if the open HDF5 file is an engiNIR project of any format.

    Every engiNIR project has ``/project_meta``; whether its format can be read is
    :func:`is_project_file`. A project in an earlier format is refused as a project
    (:func:`format_refusal`), never read as a dataset.
    """
    return isinstance(handle.get("project_meta"), h5py.Group)


def is_project_file(handle: h5py.File) -> bool:
    """Return ``True`` if the open HDF5 file is an engiNIR project in the current format."""
    project_meta = handle.get("project_meta")
    return (
        isinstance(project_meta, h5py.Group)
        and decode(project_meta.attrs.get("FileSchemaVersion", "")) == FILE_SCHEMA_VERSION
    )


def _version() -> str:
    # Imported here: the package metadata is read once per call, never typed in.
    from enginir import __version__

    return __version__


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", version)[:3])


def file_writer_label() -> str:
    """``"engiNIR <version>"`` of the running package, for ``FileCreator`` and ``FileWriter``."""
    return f"engiNIR {_version()}"


def create_project(path: PathLike, *, project_id: str | None = None,
                   overwrite: bool = False) -> None:
    """Create an empty project file; an existing file is refused unless ``overwrite``.

    Parameters
    ----------
    path:
        File to create.
    project_id:
        Stable project id; a random UUID by default.
    overwrite:
        Replace an existing file at ``path``, with everything in it.

    Raises
    ------
    FileExistsError
        If ``path`` exists and ``overwrite`` is ``False``; the file is not changed.
    """
    now = _now_iso()
    writer = file_writer_label()
    wait_for_queued_writes(path)  # an existing file is replaced
    with _file_access.writing(path):
        _create_project_file(path, project_id, now, writer, overwrite)
    logger.info("Created project {}", path)


def _create_project_file(path: PathLike, project_id: str | None, now: str, writer: str,
                         overwrite: bool) -> None:
    if not overwrite and os.path.lexists(path):
        log_and_raise("{} already exists and is not replaced. Open a project with "
                      "Project.open(path); to replace the file and everything in it, create the "
                      "project with overwrite=True", path, error=ExistingFileError)
    try:
        # "x" refuses a file made since the check above.
        handle = create_file(path, overwrite=overwrite)
    except OSError as exc:
        reason = os.strerror(exc.errno) if exc.errno else str(exc)
        log_and_raise("Cannot create project {}: {}", path, reason, error=type(exc), cause=exc)
    with handle as f:
        project_meta = f.create_group("project_meta")
        project_meta.attrs.update(
            project_id=project_id or str(uuid.uuid4()),
            FileSchemaVersion=FILE_SCHEMA_VERSION,
            FileCreator=writer,
            FileWriter=writer,
            created_at=now,
            updated_at=now,
        )
        project_meta.create_group(REQUIRED_FEATURES)
        for name in PROJECT_TOP_LEVEL_GROUPS[1:]:
            f.create_group(name)
        with _audit.journal() as notes:
            _audit.note("created", "project", project_meta.attrs["project_id"])
            _audit.append(f, notes, at=now, enginir=_version())


def load_project_store(
    path: PathLike,
    *,
    include_roi_spectra: bool = False,
    include_artifact_arrays: bool = False,
) -> dict[str, Any]:
    """Read all objects of a project into nested dicts keyed by stable id.

    This is the raw reader: it checks the file structure (schema version,
    top-level groups, interrupted writes) and decodes values, but does not
    validate field values, types or references. Pass the result to
    :func:`enginir.project.hydrate_project_store` for the fully validated,
    typed workspace; only that step guarantees a contract-conforming project.

    Parameters
    ----------
    path:
        Project file.
    include_roi_spectra:
        Also read ROI spectra and reference correction reference arrays (large).
        Default ``False``: they stay on disk, see :func:`load_roi_spectra`.
    include_artifact_arrays:
        Also read the arrays under ``artifact_refs`` of model and prediction
        runs (cross-validation outputs, prediction maps). Default ``False``:
        only their scalar attributes are read.

    Returns
    -------
    dict
        ``{"project_meta": {...}, "datasets": {id: {...}}, ...}`` with one
        entry per top-level group; target assignments are nested as
        ``{target_id: {roi_id: {...}}}``.

    Raises
    ------
    ValueError
        If the file is not a valid v3 project or holds an interrupted
        prediction write.
    """
    roi_options: dict[str, Any] = {}
    if not include_roi_spectra:
        roi_options = {"skip_datasets": ("spectra",), "metadata_only_groups": ("reference_spectra",)}
    artifact_options: dict[str, Any] = {}
    if not include_artifact_arrays:
        artifact_options = {"metadata_only_groups": ("artifact_refs",)}

    with _read_metadata(path) as f:
        def read_all(collection: str, **options: Any) -> dict[str, dict[str, Any]]:
            return {key: read_mapping(group, **options) for key, group in stored_members(f[collection])}

        # Every check below reads names, attributes and shapes only, no array data.
        for _id, roi_group in stored_members(f["rois"]):
            _check_roi_arrays(roi_group)
            _check_roi_references(f, roi_group)
        for _id, model_group in stored_members(f["models"]):
            _check_executable_model(model_group)
        for _id, prediction_group in stored_members(f["predictions"]):
            _check_prediction_values(prediction_group)
        predictions = read_all("predictions", **artifact_options)
        if not include_artifact_arrays:
            predictions = {
                key: {field: value for field, value in run.items()
                      if field in _PREDICTION_RUN_FIELDS}
                for key, run in predictions.items()
            }
        for key, group in f["predictions"].items():
            if isinstance(group.get("artifact_refs"), h5py.Group):
                predictions[key].setdefault("artifact_refs", {})
        return {
            "project_meta": {key: decode(value) for key, value in f["project_meta"].attrs.items()},
            "datasets": read_all("datasets"),
            "targets": read_all("targets"),
            "target_assignments": {
                target_id: {roi_id: read_mapping(group) for roi_id, group in stored_members(assignments)}
                for target_id, assignments in stored_members(f["target_assignments"])
            },
            "recipes": read_all("recipes"),
            "input_contracts": read_all("input_contracts"),
            "rois": read_all("rois", **roi_options),
            "calibration_sets": read_all("calibration_sets"),
            "models": read_all("models", **artifact_options),
            "predictions": predictions,
        }


# ---------------------------------------------------------------------------
# Saving objects
# ---------------------------------------------------------------------------


def save_dataset_record(
    path: PathLike, dataset_id: str, dataset_dict: dict[str, Any], compression: str = PROJECT_COMPRESSION
) -> None:
    """Save a dataset to ``/datasets/{dataset_id}``; its display fields may change."""
    _save_object(path, "datasets", dataset_id, dataset_dict, "DatasetRecord", compression,
                 mutable_fields=_DATASET_DISPLAY,
                 child_members=frozenset({"reference_corrections", "active_reference_correction_id"}))


#: How a dataset is shown, its orientation and pixel size, and its camera: labels, not content
#: (project-schema contract §5).
_DATASET_DISPLAY = frozenset({"flip_frames", "flip_rows", "frame_size_mm", "row_size_mm",
                              "sensor_name"})


def save_reference_correction(
    path: PathLike,
    dataset_id: str,
    reference_correction_id: str,
    reference_correction_dict: dict[str, Any],
    compression: str = PROJECT_COMPRESSION,
) -> None:
    """Save a reference correction of a dataset and make it the dataset's active reference correction.

    Written to ``/datasets/{dataset_id}/reference_corrections/{reference_correction_id}``; the
    dataset's ``active_reference_correction_id`` attribute is set to ``reference_correction_id``.
    A reference correction belongs to one dataset and is never changed:
    saving an id of another dataset, or different content under a stored id,
    is refused; saving identical content again only makes it active.
    """
    location = f"/datasets/{dataset_id}/reference_corrections/{reference_correction_id}"
    _validate_payload("ReferenceCorrection", location, reference_correction_dict,
                      {"reference_correction_id": reference_correction_id, "dataset_id": dataset_id})
    payload = {key: value for key, value in reference_correction_dict.items() if value is not None}
    with _open_project(path, writable=True) as f:
        datasets = f["datasets"]
        if not isinstance(datasets.get(dataset_id), h5py.Group):
            log_and_raise("Cannot save reference correction '{}': dataset '{}' is not in {}",
                          reference_correction_id, dataset_id, path, error=NotFoundError)
        for other_id, other in datasets.items():
            if (other_id != dataset_id and isinstance(other, h5py.Group)
                    and isinstance(other.get("reference_corrections"), h5py.Group)
                    and reference_correction_id in other["reference_corrections"]):
                log_and_raise("Reference correction id '{}' already belongs to dataset '{}'; "
                              "a reference correction belongs to one dataset, use a new id",
                              reference_correction_id, other_id)
        dataset_group = datasets[dataset_id]
        _audit.note("changed", "dataset", dataset_id, name=_dataset_name(dataset_group),
                    field="reference correction",
                    old=dataset_group.attrs.get("active_reference_correction_id"),
                    new=reference_correction_id)
        reference_corrections = child_group(dataset_group, "reference_corrections", create=True)
        existing = reference_corrections.get(reference_correction_id)
        if existing is None:
            with replacement_group(reference_corrections, reference_correction_id) as group:
                write_mapping(group, payload, compression)
        else:
            stored = read_mapping(existing) if isinstance(existing, h5py.Group) else None
            if stored is None or not values_equal(stored, payload):
                log_and_raise("Refusing to overwrite reference correction '{}' of dataset '{}' "
                              "with different content; stable ids are immutable, use a new id",
                              reference_correction_id, dataset_id)
        dataset_group.attrs["active_reference_correction_id"] = reference_correction_id
    logger.info("Saved reference correction '{}' of dataset '{}' to {}", reference_correction_id, dataset_id, path)


def save_target_definition(
    path: PathLike, target_id: str, target_dict: dict[str, Any], compression: str = PROJECT_COMPRESSION
) -> None:
    """Save a target definition to ``/targets/{target_id}`` (its ``name`` may change)."""
    _save_object(path, "targets", target_id, target_dict, "TargetDefinition", compression,
                 mutable_fields=frozenset({"name"}))


def save_target_classes(path: PathLike, target_id: str, classes: Sequence[str]) -> None:
    """Add classes at the end of a class target's list; the stored ones must stay as they are."""
    with _open_project(path, writable=True) as f:
        group = _object_group(f, "targets", target_id)
        stored = [str(name) for name in read_mapping(group).get("classes", [])]
        if list(classes[:len(stored)]) != stored:
            log_and_raise("Not saved: the classes of target '{}' in {} are {}; they cannot be "
                          "changed, only added to", target_id, path, stored)
        if "classes" in group:
            del group["classes"]
        write_strings(group, "classes", list(classes))
        for name in classes[len(stored):]:
            _audit.note("added", "class", target_id, name=group.attrs.get("name"), field="class",
                        new=name)
    logger.info("Target '{}' has the classes {} in {}", target_id, list(classes), path)


def save_target_assignment(
    path: PathLike,
    target_id: str,
    roi_id: str,
    assignment_dict: dict[str, Any],
    compression: str = PROJECT_COMPRESSION,
) -> None:
    """Save (or replace) the value of one target for one ROI.

    Written to ``/target_assignments/{target_id}/{roi_id}``. Several values:
    :func:`save_target_assignments`, one open of the file for all.
    """
    save_target_assignments(path, [(target_id, roi_id, assignment_dict)], compression=compression)


def save_target_assignments(
    path: PathLike,
    assignments: Iterable[tuple[str, str, dict[str, Any]]],
    *,
    removed: Iterable[tuple[str, str]] = (),
    compression: str = PROJECT_COMPRESSION,
) -> None:
    """Save (or replace) several target values and remove others, opening the file once.

    Parameters
    ----------
    path:
        Project file.
    assignments:
        ``(target_id, roi_id, assignment_dict)`` per value, written to
        ``/target_assignments/{target_id}/{roi_id}``.
    removed:
        ``(target_id, roi_id)`` per value to delete; a value that does not
        exist is skipped.
    compression:
        HDF5 compression of array values.

    Every value is validated before anything is written. On a network drive each
    open of the file costs about 0.8 s, so a pasted column of values is one open,
    not one per value.
    """
    items = _checked_assignments(assignments)
    gone = [(str(target_id), str(roi_id)) for target_id, roi_id in removed]
    if not items and not gone:
        return
    removed_now: list[tuple[str, str]] = []
    with _open_project(path, writable=True) as f:
        _write_assignments(f, path, items, compression)
        for target_id, roi_id in gone:
            stored = f["target_assignments"].get(target_id)
            if isinstance(stored, h5py.Group) and roi_id in stored:
                _audit.note("removed", "target value", roi_id, name=_name(f, "rois", roi_id),
                            field=_name(f, "targets", target_id),
                            old=stored[roi_id].attrs.get("value"))
                del stored[roi_id]
                removed_now.append((target_id, roi_id))
    for target_id, roi_id, _payload in items:
        logger.info("Saved target assignment target='{}' roi='{}' to {}", target_id, roi_id, path)
    for target_id, roi_id in removed_now:
        logger.info("Removed target assignment target='{}' roi='{}' from {}", target_id, roi_id,
                    path)


def _checked_assignments(assignments: Iterable[tuple[str, str, dict[str, Any]]]
                         ) -> list[tuple[str, str, dict[str, Any]]]:
    """Target values as ``(target_id, roi_id, payload)``, every payload validated."""
    items = [(str(target_id), str(roi_id), payload) for target_id, roi_id, payload in assignments]
    for target_id, roi_id, payload in items:
        _validate_payload("TargetAssignment", f"/target_assignments/{target_id}/{roi_id}",
                          payload, {"target_id": target_id, "roi_id": roi_id})
    return items


def _write_assignments(f: h5py.File, path: PathLike,
                       items: list[tuple[str, str, dict[str, Any]]], compression: str) -> None:
    """Write checked target values into the open project.

    Under the write lock: another handle may have removed the ROI or the target since
    this one read the project, and a value of neither makes the project unreadable.
    """
    for target_id, roi_id, _payload in items:
        if roi_id not in f["rois"] or target_id not in f["targets"]:
            log_and_raise("Not saved: the value of target '{}' for ROI '{}': {} no longer "
                          "has that {} (removed in another window or program); reload the "
                          "project", target_id, roi_id, path,
                          "ROI" if roi_id not in f["rois"] else "target", error=NotFoundError,
                          depth=2)
    for target_id, roi_id, payload in items:
        target_group = child_group(f["target_assignments"], target_id, create=True)
        old = target_group[roi_id].attrs.get("value") if roi_id in target_group else None
        _audit.note("added" if old is None else "changed", "target value", roi_id,
                    name=_name(f, "rois", roi_id), field=_name(f, "targets", target_id), old=old,
                    new=payload["value"])
        with replacement_group(target_group, roi_id) as group:
            write_mapping(group, payload, compression)


def save_preprocessing_recipe(
    path: PathLike, recipe_id: str, recipe_dict: dict[str, Any], compression: str = PROJECT_COMPRESSION
) -> None:
    """Save a preprocessing recipe to ``/recipes/{recipe_id}`` after validating it.

    Saving the same recipe again under its id is a no-op.
    """
    recipe_id = str(recipe_id).strip()
    if not recipe_id:
        log_and_raise("recipe_id must be a non-empty string")
    location = f"/recipes/{recipe_id}"
    payload = PreprocessingRecipe.from_dict(recipe_dict, location=location).to_dict()
    with _open_project(path) as f:
        existing = f["recipes"].get(recipe_id)
        stored = read_mapping(existing) if isinstance(existing, h5py.Group) else None
    if stored is not None:
        # Compare normalized content (project-schema contract §4).
        if PreprocessingRecipe.from_dict(stored, location=location).to_dict() == payload:
            return
        log_and_raise("Refusing to overwrite PreprocessingRecipe '{}' with different content; "
                      "stable ids are immutable, use a new id", recipe_id)
    # Band ranges are stored as float64 (n, 2) datasets, (0, 2) when empty (contract §4).
    stored_payload = {**payload, **{name: np.asarray(payload[name], dtype=np.float64)
                                    .reshape(-1, 2) for name in ("bands_keep", "bands_exclude")}}
    _save_object(path, "recipes", recipe_id, stored_payload, "PreprocessingRecipe", compression)


def save_input_contract(
    path: PathLike,
    input_contract_id: str,
    input_contract_dict: dict[str, Any],
    compression: str = PROJECT_COMPRESSION,
) -> None:
    """Save an input contract to ``/input_contracts/{input_contract_id}``."""
    _save_object(path, "input_contracts", input_contract_id, input_contract_dict,
                 "InputContract", compression)


def save_training_roi(
    path: PathLike,
    roi_id: str,
    roi_dict: dict[str, Any],
    spectra: np.ndarray,
    *,
    dark_ref_spectra: np.ndarray | None = None,
    white_ref_spectra: np.ndarray | None = None,
    compression: str = PROJECT_COMPRESSION,
) -> None:
    """Save an ROI with its spectra to ``/rois/{roi_id}`` (its ``name`` may change).

    Parameters
    ----------
    path:
        Project file.
    roi_id:
        Stable ROI id.
    roi_dict:
        ROI metadata; ``n_pixels`` and ``wavelengths``, if present, must match
        ``spectra``.
    spectra:
        ROI pixel spectra, shape ``(n_pixels, n_bands)``. Floating spectra
        are stored as float32, everything else as uint16 (raw counts).
    dark_ref_spectra, white_ref_spectra:
        Optional dark and white references (both or neither), one spectrum per sensor row
        of the ROI, ``(rows, n_bands)``, stored under ``reference_spectra``.
    compression:
        HDF5 compression (default :data:`PROJECT_COMPRESSION`, Blosc-Zstandard).
    """
    payload = _roi_payload(roi_dict, spectra, dark_ref_spectra, white_ref_spectra)
    _save_object(path, "rois", roi_id, payload, "TrainingROI", compression,
                 mutable_fields=frozenset({"name"}))  # sample, role: only their writers


def save_batch(
    path: PathLike,
    *,
    targets: Iterable[dict[str, Any]] = (),
    rois: Sequence[tuple[dict[str, Any], np.ndarray, tuple[np.ndarray, np.ndarray] | None]] = (),
    assignments: Iterable[tuple[str, str, dict[str, Any]]] = (),
    samples: Iterable[tuple[str, str]] = (),
    compression: str = PROJECT_COMPRESSION,
) -> None:
    """Save new targets and ROIs, target values and sample labels, opening the file once:
    all of them or none.

    Parameters
    ----------
    path:
        Project file.
    targets:
        New target definitions.
    rois:
        New ROIs, ``(roi_dict, spectra, references)`` each as in :func:`save_training_roi`;
        ``references`` are its ``(dark, white)`` spectra per sensor row or ``None``.
    assignments:
        ``(target_id, roi_id, assignment_dict)`` per target value; a stored value is replaced.
    samples:
        ``(roi_id, label)`` for ROIs the project has; an empty label removes it.
    compression:
        HDF5 compression of the arrays.

    Everything is validated before the file is opened. If a write fails, what was
    written is taken back, in reverse order.
    """
    new: dict[str, dict[str, dict[str, Any]]] = {
        "targets": {str(target["target_id"]): target for target in targets},
        "rois": {str(roi_dict["roi_id"]): _roi_payload(roi_dict, spectra, *(refs or (None, None)))
                 for roi_dict, spectra, refs in rois}}
    if len(new["rois"]) != len(rois):
        log_and_raise("ROI ids repeat within the batch")
    for collection, label in (("targets", "TargetDefinition"), ("rois", "TrainingROI")):
        for object_id, payload in new[collection].items():
            _validate_payload(label, f"/{collection}/{object_id}", payload,
                              {_ID_FIELDS[collection]: object_id})
    values, labels = _checked_assignments(assignments), list(samples)
    if not (new["targets"] or new["rois"] or values or labels):
        return
    with _open_project(path, writable=True) as f:
        for collection, payloads in new.items():
            existing = sorted(set(payloads) & set(f[collection]))
            if existing:
                log_and_raise("Not saved: {} already has {} {}; reload the project", path,
                              collection, existing)
        gone = sorted(roi_id for roi_id, _label in labels if roi_id not in f["rois"])
        if gone:
            log_and_raise("Not saved: {} no longer has ROI(s) {}; reload the project", path, gone,
                          error=NotFoundError)
        undo: list[Callable[[], None]] = []
        try:
            for collection, payloads in new.items():
                for object_id, payload in payloads.items():
                    _require_unique_stored_name(f, collection, object_id, payload)
                    _require_stored_references(f, collection, object_id, payload)
                    with replacement_group(f[collection], object_id) as group:
                        write_mapping(group, payload, compression)
                    _audit.note("added", _KIND_NAMES[collection], object_id,
                                name=payload.get("name"))
                    undo.append(partial(f[collection].__delitem__, object_id))
            for target_id, roi_id, _payload in values:
                undo.append(partial(_restore_assignment, f, target_id, roi_id, _stored_assignment(
                    f, target_id, roi_id), compression))
            _write_assignments(f, path, values, compression)
            for roi_id, label in labels:
                attributes = f["rois"][roi_id].attrs
                undo.append(partial(attributes.__setitem__, "sample",
                                    attributes.get("sample", "")))
                _audit.note("changed", "ROI", roi_id, name=attributes.get("name"),
                            field="sample label", old=attributes.get("sample", ""), new=label)
                attributes["sample"] = label
        except BaseException:
            for take_back in reversed(undo):
                take_back()
            raise
    logger.info("Saved {} target(s), {} ROI(s), {} target value(s) and {} sample label(s) to {}",
                len(new["targets"]), len(new["rois"]), len(values), len(labels), path)


def _stored_assignment(f: h5py.File, target_id: str, roi_id: str) -> dict[str, Any] | None:
    group = f.get(f"target_assignments/{target_id}/{roi_id}")
    return read_mapping(group) if isinstance(group, h5py.Group) else None


def _restore_assignment(f: h5py.File, target_id: str, roi_id: str,
                        payload: dict[str, Any] | None, compression: str) -> None:
    """Put a target value back as it was before a failed batch (``None``: there was none)."""
    group = f["target_assignments"].get(target_id)
    if payload is not None:
        with replacement_group(child_group(f["target_assignments"], target_id, create=True),
                               roi_id) as stored:
            write_mapping(stored, payload, compression)
    elif isinstance(group, h5py.Group) and roi_id in group:
        del group[roi_id]


def _roi_payload(roi_dict: dict[str, Any], spectra: np.ndarray,
                 dark_ref_spectra: np.ndarray | None,
                 white_ref_spectra: np.ndarray | None) -> dict[str, Any]:
    """What :func:`save_training_roi` stores of an ROI, its arrays checked against each other."""
    spectra = as_roi_storage_array(spectra)
    if spectra.ndim != 2:
        log_and_raise("ROI spectra must be 2-D (n_pixels, n_bands), got shape {}", spectra.shape)
    n_pixels, n_bands = spectra.shape
    declared_pixels = roi_dict.get("n_pixels")
    if declared_pixels is not None and int(declared_pixels) != n_pixels:
        log_and_raise("ROI n_pixels={} does not match {} spectra rows", declared_pixels, n_pixels)
    declared_wavelengths = roi_dict.get("wavelengths")
    if declared_wavelengths is not None and np.shape(declared_wavelengths) != (n_bands,):
        log_and_raise("ROI wavelengths shape {} does not match {} bands",
                      np.shape(declared_wavelengths), n_bands)
    payload = {**roi_dict, "spectra": spectra}
    if payload.get("sample") is None:  # no label: an empty string, never left out
        payload["sample"] = ""
    if (dark_ref_spectra is None) != (white_ref_spectra is None):
        log_and_raise("ROI references need both dark_ref_spectra and white_ref_spectra")
    if dark_ref_spectra is not None and white_ref_spectra is not None:
        dark = np.asarray(dark_ref_spectra, dtype=np.float32)
        white = np.asarray(white_ref_spectra, dtype=np.float32)
        expected = (_n_rows(roi_dict["spatial_bounds"]), n_bands)
        if dark.shape != expected or white.shape != expected:
            log_and_raise("ROI references must have shape {} (one spectrum per sensor row), got "
                          "dark={} white={}", expected, dark.shape, white.shape)
        payload["reference_spectra"] = {"dark": dark, "white": white}
    return payload


def _n_rows(spatial_bounds: Any) -> int:
    """The sensor rows of an ROI with the bounds ``(f0, f1, r0, r1)``."""
    return int(spatial_bounds[3]) - int(spatial_bounds[2]) + 1


def save_roi_samples(path: PathLike, changes: Iterable[tuple[str, str | None]]) -> None:
    """Set the sample labels of several stored ROIs (``(roi_id, label)``), opening the file once.

    ``None`` clears a label. The label is the only field written: the ROIs' identity,
    spectra and other fields are never touched (roi-target contract, ``sample``). Every
    label and ROI is checked before anything is written.
    """
    items = [(str(roi_id), sample) for roi_id, sample in changes]
    for _roi_id, sample in items:
        if sample is not None and (not isinstance(sample, str) or sample != sample.strip()
                                   or not sample):
            log_and_raise("A stored sample label must be non-empty text without surrounding "
                          "spaces, got {!r}", sample)
    _set_roi_attributes(path, "sample", [(roi_id, "" if sample is None else sample)
                                         for roi_id, sample in items])
    for roi_id, sample in items:
        logger.info("Set the sample label of ROI '{}' to {!r} in {}", roi_id, sample, path)


def save_roi_roles(path: PathLike, changes: Iterable[tuple[str, str]],
                  excluded_reason: str = "") -> None:
    """Set the roles of several stored ROIs (``(roi_id, role)``), opening the file once.

    The only field written (roi-target contract, ``role``). Every role and ROI is checked
    before anything is written.
    ``excluded_reason`` is stored with the ROIs that become ``"excluded"``.
    """
    from enginir.project._models import check_roi_role  # enginir.project imports this module

    items = [(str(roi_id), check_roi_role(role)) for roi_id, role in changes]
    _set_roi_attributes(path, "role", items, excluded_reason)
    for roi_id, role in items:
        logger.info("Set the role of ROI '{}' to {!r} in {}", roi_id, role, path)


def _set_roi_attributes(path: PathLike, name: str, values: list[tuple[str, str]],
                        excluded_reason: str = "") -> None:
    """Write attribute ``name`` of several ROIs in one open; every ROI must exist first."""
    if not values:
        return
    with _open_project(path, writable=True) as f:
        groups = []
        for roi_id, _value in values:
            group = f["rois"].get(roi_id)
            if not isinstance(group, h5py.Group):
                log_and_raise("No ROI '{}' in {}", roi_id, path, error=NotFoundError, depth=2)
            groups.append(group)
        for group, (roi_id, value) in zip(groups, values):
            _audit.note("changed", "ROI", roi_id, name=group.attrs.get("name"),
                        field=_ROI_FIELD_NAMES[name], old=group.attrs.get(name, ""), new=value)
            group.attrs[name] = value
            if name == "role":
                if value == "excluded":
                    group.attrs["excluded_reason"] = excluded_reason
                elif "excluded_reason" in group.attrs:
                    del group.attrs["excluded_reason"]


def save_calibration_set(
    path: PathLike, calibration_set_id: str, calibration_set_dict: dict[str, Any], compression: str = PROJECT_COMPRESSION
) -> None:
    """Save a calibration set to ``/calibration_sets/{calibration_set_id}``."""
    _save_object(path, "calibration_sets", calibration_set_id, calibration_set_dict, "CalibrationSet", compression)


def save_model(
    path: PathLike, model_id: str, model_dict: dict[str, Any], compression: str = PROJECT_COMPRESSION
) -> None:
    """Save a model, including its ``artifact_refs``, to ``/models/{model_id}``.

    Its ``name`` may change.
    """
    if model_dict.get("name") is None:  # no name: an empty string, never left out
        model_dict = {**model_dict, "name": ""}
    _save_object(path, "models", model_id, model_dict, "ModelRecord", compression,
                 mutable_fields=frozenset({"name"}))


def save_prediction_run(
    path: PathLike,
    prediction_run_id: str,
    prediction_run_dict: dict[str, Any],
    compression: str = PROJECT_COMPRESSION,
) -> None:
    """Save a complete prediction run to ``/predictions/{prediction_run_id}``.

    Large predictions are better written incrementally with
    :func:`initialize_prediction_run_artifacts`.
    """
    _save_object(path, "predictions", prediction_run_id, prediction_run_dict, "PredictionRun",
                 compression)


def relocate_dataset(path: PathLike, dataset_id: str, source_path: str,
                         relative_path: str = "", *, size_bytes: int | None = None,
                         modified_at: str | None = None) -> None:
    """Point a stored dataset at the new location of its data file.

    Only ``source_path``, ``relative_path`` (to the project file's folder,
    ``""`` when not computable) and the size and time of the file change: the path is a location, not identity
    (``project-schema-contract_v3.md`` §5). The caller verifies the file first
    (:func:`enginir._workflow.check_data_file_location`).
    """
    if not str(source_path).strip():
        log_and_raise("source_path must be a non-empty string")
    with _open_project(path, writable=True) as f:
        group = f["datasets"].get(dataset_id)
        if not isinstance(group, h5py.Group):
            log_and_raise("Unknown dataset '{}' in {}", dataset_id, path, error=NotFoundError)
        previous = group.attrs.get("source_path")
        _audit.note("changed", "dataset", dataset_id, name=_dataset_name(group),
                    field="data file", old=previous, new=str(source_path))
        group.attrs["source_path"] = str(source_path)
        group.attrs["relative_path"] = str(relative_path)
        for key, value in (("source_size_bytes", size_bytes), ("source_modified_at", modified_at)):
            if value is not None:
                group.attrs[key] = value
            elif key in group.attrs:
                del group.attrs[key]
    logger.info("Dataset '{}' moved from {} to {} in {}", dataset_id, previous, source_path, path)


def set_dataset_wavelengths(path: PathLike, dataset_id: str, wavelengths: np.ndarray, *,
                            table: str, table_id: str, roi_ids: list[str]) -> None:
    """Give a stored dataset and its ROIs the wavelengths of a wavelength table.

    For a dataset added with band numbers (its file stores no wavelengths):
    the axis of the dataset and of each ROI in ``roi_ids`` is replaced, and
    the table's name and id are recorded on the dataset. An identity
    exception of ``project-schema-contract_v3.md`` §5, like a relocation:
    pixels, values and every other field stay. The caller checks that the
    replaced axes are band numbers (:meth:`enginir.Dataset.set_wavelengths`).
    Everything is checked before anything is written.
    """
    axis = np.asarray(wavelengths, dtype=np.float32).reshape(-1)
    if not str(table).strip() or not str(table_id).strip():
        log_and_raise("A wavelength table needs a name and an id")
    with _open_project(path, writable=True) as f:
        group = f["datasets"].get(dataset_id)
        if not isinstance(group, h5py.Group):
            log_and_raise("Unknown dataset '{}' in {}", dataset_id, path, error=NotFoundError)
        targets: list[h5py.Group] = [group]
        rois = f["rois"]
        for roi_id in roi_ids:
            roi = rois.get(roi_id)
            if not isinstance(roi, h5py.Group) or roi.attrs.get("dataset_id") != dataset_id:
                log_and_raise("ROI '{}' is not an ROI of dataset '{}' in {}", roi_id, dataset_id,
                              path, error=NotFoundError)
            targets.append(roi)
        for target in targets:
            stored = target.get("wavelengths")
            if not isinstance(stored, h5py.Dataset) or stored.shape != axis.shape:
                log_and_raise("{} has no wavelength axis of {} bands", target.name, axis.size)
        _audit.note("changed", "dataset", dataset_id, name=_dataset_name(group),
                    field="wavelength table", old=group.attrs.get("wavelength_table", ""),
                    new=str(table))
        for target in targets:
            target["wavelengths"][...] = axis
            target.attrs["wavelength_unit"] = "nm"
        group.attrs["wavelength_table"] = str(table)
        group.attrs["wavelength_table_id"] = str(table_id)
    logger.info("Dataset '{}' and {} ROI(s) have the wavelengths of table '{}' ({}) in {}",
                dataset_id, len(roi_ids), table, table_id, path)


def save_dataset_label(path: PathLike, dataset_id: str, label: str) -> None:
    """Set the display label of a stored dataset (``""``: show the file name).

    A label is a mutable name, not identity (``project-schema-contract_v3.md`` §5).
    """
    with _open_project(path, writable=True) as f:
        group = f["datasets"].get(dataset_id)
        if not isinstance(group, h5py.Group):
            log_and_raise("Unknown dataset '{}' in {}", dataset_id, path, error=NotFoundError)
        group.attrs["label"] = str(label).strip()
    logger.info("Dataset '{}' named '{}' in {}", dataset_id, label, path)


def save_dataset_orientation(path: PathLike, dataset_id: str, *, flip_frames: bool,
                             flip_rows: bool) -> None:
    """Set how a stored dataset is shown: frames right to left, rows bottom to top.

    Display data like a label (``project-schema-contract_v3.md`` §5): only these two
    attributes change; a flag that is not set is not stored.
    """
    with _open_project(path, writable=True) as f:
        group = f["datasets"].get(dataset_id)
        if not isinstance(group, h5py.Group):
            log_and_raise("Unknown dataset '{}' in {}", dataset_id, path, error=NotFoundError)
        for key, value in (("flip_frames", flip_frames), ("flip_rows", flip_rows)):
            if value:
                group.attrs[key] = True
            elif key in group.attrs:
                del group.attrs[key]
    logger.info("Dataset '{}' shown with flip_frames={} and flip_rows={} in {}", dataset_id,
                bool(flip_frames), bool(flip_rows), path)


def save_dataset_pixel_size(path: PathLike, dataset_id: str, frame_mm: float,
                            row_mm: float) -> None:
    """Set the size of a stored dataset's pixels in mm, or remove it (two zeros).

    Display data like the orientation (``project-schema-contract_v3.md`` §5): only these
    two attributes change.
    """
    with _open_project(path, writable=True) as f:
        group = f["datasets"].get(dataset_id)
        if not isinstance(group, h5py.Group):
            log_and_raise("Unknown dataset '{}' in {}", dataset_id, path, error=NotFoundError)
        for key, value in (("frame_size_mm", frame_mm), ("row_size_mm", row_mm)):
            if value:
                group.attrs[key] = float(value)
            elif key in group.attrs:
                del group.attrs[key]
    logger.info("Dataset '{}' has pixels of {:g} x {:g} mm in {}", dataset_id, frame_mm, row_mm,
                path)


def save_model_name(path: PathLike, model_id: str, name: str) -> None:
    """Rename a stored model; a name is a mutable label, not identity (§5)."""
    with _open_project(path, writable=True) as f:
        group = f["models"].get(model_id)
        if not isinstance(group, h5py.Group):
            log_and_raise("Unknown model '{}' in {}", model_id, path, error=NotFoundError)
        _audit.note("changed", "model", model_id, name=name, field="name",
                    old=group.attrs.get("name", ""), new=str(name))
        group.attrs["name"] = str(name)
    logger.info("Model '{}' renamed to '{}' in {}", model_id, name, path)


#: The per-pixel arrays of a model's diagnostics, one row per calibration pixel; retiring
#: a model removes them (project-schema contract §5, Retired models). Named, never found
#: by their length: a model with as many bands as pixels must keep its coefficients.
PER_PIXEL_DIAGNOSTICS = ("x_scores_", "scores_", "t2", "dmodx")


def retire_model(path: PathLike, model_id: str, *, retired_at: str, reason: str,
                     enginir_version: str) -> int:
    """Retire a model in one write: record when, why and by which engiNIR, and delete its
    per-pixel diagnostics (:data:`PER_PIXEL_DIAGNOSTICS`); return the bytes they held.

    Its predictive core, metrics and the other diagnostics stay. The file does not
    shrink until :func:`compact_project`; HDF5 reuses the space for later writes.
    """
    with _open_project(path, writable=True) as f:
        group = f["models"].get(model_id)
        if not isinstance(group, h5py.Group):
            log_and_raise("Unknown model '{}' in {}", model_id, path, error=NotFoundError)
        if "retired_at" in group.attrs:
            log_and_raise("Model '{}' is already retired ({})", model_id,
                          group.attrs["retired_at"])
        freed = 0
        diagnostics = group.get("artifact_refs/diagnostics")
        if isinstance(diagnostics, h5py.Group):
            for name in PER_PIXEL_DIAGNOSTICS:
                member = diagnostics.get(name)
                if isinstance(member, h5py.Dataset):
                    freed += int(member.id.get_storage_size())
                    del diagnostics[name]
                elif name in diagnostics.attrs:
                    freed += int(np.asarray(diagnostics.attrs[name]).nbytes)
                    del diagnostics.attrs[name]
        with _audit.because(reason):
            _audit.note("retired", "model", model_id, name=group.attrs.get("name"))
        group.attrs["retired_at"] = retired_at
        group.attrs["retired_reason"] = str(reason)
        group.attrs["retired_enginir"] = str(enginir_version)
    logger.info("Retired model '{}' in {} ({} bytes of per-pixel diagnostics freed){}",
                model_id, path, freed, f": {reason}" if reason else "")
    return freed


def compact_project(path: PathLike) -> tuple[int, int]:
    """Rewrite a project without its free space; return its size before and after.

    HDF5 never shrinks a file when data are deleted (a retired model's diagnostics,
    removed datasets or ROIs); the space is only reused. Every group, array and
    attribute is copied as stored (same values, dtypes and compression) into a new
    file beside it, which is checked and then replaces the project in one rename.
    The project is unchanged if anything fails. No other thread of this process reads
    or writes the project meanwhile (the file is replaced at the end).
    """
    source = Path(path)
    temporary = source.with_name(source.name + ".compacting")
    before = source.stat().st_size
    try:
        wait_for_queued_writes(source)
        _backups.back_up_before_write(source)
        with _file_access.writing(source):
            with _open_project(source) as f, create_file(temporary, overwrite=True) as copy:
                copy.attrs.update(dict(f.attrs))
                for name in f:
                    f.copy(f[name], copy, name=name)
            with _open_project(temporary):  # the copy is a project in the current format
                pass
            os.replace(temporary, source)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    after = source.stat().st_size
    logger.info("Compacted {}: {} -> {} bytes", source, before, after)
    return before, after


#: Order of the collections a copy writes (a referenced object before its users).
_COPY_ORDER = ("targets", "recipes", "input_contracts", "datasets", "rois", "calibration_sets",
               "models")
#: Fields that may differ between two stored copies of one object (labels, locations, the
#: Set Wavelengths identity exception, a model's retirement): not compared by a copy.
_COPY_MUTABLE = {
    "datasets": frozenset({"label", *_DATASET_DISPLAY, "relative_path", "source_path",
                           "source_size_bytes", "source_modified_at",
                           "wavelength_table", "wavelength_table_id",
                           "wavelengths", "wavelength_unit",
                           "active_reference_correction_id", "reference_corrections"}),
    "rois": frozenset({"name", "sample", "role", "excluded_reason", "wavelengths",
                       "wavelength_unit"}),
    "models": frozenset({"name", "retired_at", "retired_reason", "retired_enginir"}),
}


def copy_project_objects(source: PathLike, target: PathLike, objects: Mapping[str, Iterable[str]],
                         *, corrections: Mapping[str, Iterable[str]] = {},
                         assignments: Iterable[tuple[str, str]] = (),
                         relative_paths: Mapping[str, str] = {}) -> dict[str, int]:
    """Copy stored objects of the project ``source`` into the project ``target``, keeping ids.

    ``objects`` maps collections (``datasets``, ``targets``, ``recipes``,
    ``input_contracts``, ``rois``, ``calibration_sets``, ``models``) to ids;
    ``corrections`` maps a copied dataset to the reference corrections it needs in the
    target; ``assignments`` are ``(target_id, roi_id)`` target values to copy;
    ``relative_paths`` the copied datasets' ``relative_path`` for the target's folder.

    An object the target has already is reused when it is the same object, refused
    otherwise (stable ids are immutable): its attributes are compared, but for labels and
    locations (:data:`_COPY_MUTABLE`), and its arrays by shape and dtype; pixels are not
    read (ids are random, a same id is the same origin). A target name another target of
    the target project has is refused. Everything is checked before anything is written.
    The groups are copied by HDF5 (compressed chunks as they are, no pixel in memory).
    Returns the number of objects copied per collection; a target value the target
    project has already keeps its value (values are edits).
    """
    if os.path.abspath(os.fspath(source)) == os.path.abspath(os.fspath(target)):
        log_and_raise("A model is copied into another project, not into {} itself", source)
    wanted = {collection: list(dict.fromkeys(map(str, ids)))
              for collection, ids in objects.items()}
    unknown = set(wanted) - set(_COPY_ORDER)
    if unknown:
        log_and_raise("Cannot copy {}: only {}", sorted(unknown), list(_COPY_ORDER))
    copied: dict[str, int] = {}
    with _open_project(source) as src, _open_project(target, writable=True) as dst:
        plan: list[tuple[h5py.Group, h5py.Group, str]] = []  # (source group, parent, name)
        for collection in _COPY_ORDER:
            for object_id in wanted.get(collection, ()):
                group = _object_group(src, collection, object_id)
                existing = dst[collection].get(object_id)
                if existing is None:
                    if collection == "targets":
                        _require_unique_stored_name(dst, "targets", object_id,
                                                    {"name": decode(group.attrs.get("name"))})
                    plan.append((group, dst[collection], object_id))
                    continue
                difference = _object_difference(group, existing, _COPY_MUTABLE.get(collection,
                                                                                    frozenset()))
                if difference:
                    log_and_raise("Not copied: {} has {} '{}' with other content ({}); stable "
                                  "ids are immutable", target, collection.rstrip("s"), object_id,
                                  difference)
        for dataset_id, ids in corrections.items():
            if any(group.name == f"/datasets/{dataset_id}" for group, _p, _n in plan):
                continue  # a new dataset comes with its reference corrections
            source_corrections = child_group(_object_group(src, "datasets", dataset_id),
                                             "reference_corrections")
            target_corrections = child_group(_object_group(dst, "datasets", dataset_id),
                                             "reference_corrections", create=True)
            for correction_id in dict.fromkeys(map(str, ids)):
                group = child_group(source_corrections, correction_id)
                existing = target_corrections.get(correction_id)
                if existing is None:
                    plan.append((group, target_corrections, correction_id))
                elif difference := _object_difference(group, existing, frozenset()):
                    log_and_raise("Not copied: {} has reference correction '{}' with other "
                                  "content ({})", target, correction_id, difference)
        new_values = []
        for target_id, roi_id in dict.fromkeys(assignments):
            values = dst["target_assignments"].get(target_id)
            if not (isinstance(values, h5py.Group) and roi_id in values):
                new_values.append((target_id, roi_id))
        for group, parent, name in plan:  # checked: now written
            src.copy(group, parent, name=name)
            collection = (parent.name or "").strip("/").split("/")[0]
            if collection in _KIND_NAMES and parent.name == f"/{collection}":
                _audit.note("added", _KIND_NAMES[collection], name, name=group.attrs.get("name"),
                            field="copied from project",
                            new=src["project_meta"].attrs.get("project_id"))
            copied[collection] = copied.get(collection, 0) + 1
        for dataset_id, relative in relative_paths.items():
            if any(group.name == f"/datasets/{dataset_id}" for group, _p, _n in plan):
                dst["datasets"][dataset_id].attrs["relative_path"] = str(relative)
        for _group, parent, name in plan:
            if parent.name == "/datasets":
                _relink_references(parent[name].get("reference_corrections"), target)
            elif str(parent.name).endswith("/reference_corrections"):
                _relink_references({name: parent[name]}, target)
        for target_id, roi_id in new_values:
            src.copy(src[f"target_assignments/{target_id}/{roi_id}"],
                     dst["target_assignments"].require_group(target_id), name=roi_id)
        copied["target_assignments"] = len(new_values)
    logger.info("Copied {} from {} into {}", copied, source, target)
    return copied


def _relink_references(corrections: Mapping[str, h5py.Group] | None, project: PathLike) -> None:
    """Give the links of copied reference corrections their paths from ``project``'s folder."""
    from enginir.project._data_paths import relative_data_path  # enginir.project imports this

    for correction in (corrections or {}).values():
        for name in ("dark_ref_source", "white_ref_source"):
            if isinstance(source := correction.get(name), h5py.Group):
                link = source.attrs
                link["relative_path"] = relative_data_path(project, decode(link["path"]))


def _object_difference(source: h5py.Group, target: h5py.Group,
                       mutable: frozenset[str]) -> str:
    """What differs between two stored copies of one object, ``""`` when nothing does:
    attributes by value, arrays by shape and dtype, subgroups alike (``mutable`` names
    skipped at the top level)."""
    names = (set(source.attrs) | set(target.attrs)) - mutable
    for name in sorted(names):
        if name not in source.attrs or name not in target.attrs \
                or not values_equal(decode(source.attrs[name]), decode(target.attrs[name])):
            return f"attribute '{name}'"
    members = (set(source) | set(target)) - mutable
    for name in sorted(members):
        one, other = source.get(name), target.get(name)
        if isinstance(one, h5py.Group) and isinstance(other, h5py.Group):
            if inner := _object_difference(one, other, frozenset({"relative_path"})):
                return f"{name}/{inner}"
        elif isinstance(one, h5py.Dataset) and isinstance(other, h5py.Dataset):
            if one.shape != other.shape or one.dtype != other.dtype:
                return f"'{name}' {one.shape} {one.dtype} != {other.shape} {other.dtype}"
        else:
            return f"member '{name}'"
    return ""


def remove_target_assignment(path: PathLike, target_id: str, roi_id: str) -> None:
    """Delete the value of one target for one ROI; the ROI is then unlabeled for it.

    Removing a value that does not exist is a no-op. Several values:
    :func:`save_target_assignments` with ``removed``.
    """
    save_target_assignments(path, [], removed=[(target_id, roi_id)])


def remove_dataset(path: PathLike, dataset_id: str) -> None:
    """Delete a dataset and its reference corrections in one write; the data file stays.

    The caller checks that nothing refers to it (:meth:`enginir.Project.remove_dataset`).
    """
    with _open_project(path, writable=True) as f:
        datasets = f["datasets"]
        if dataset_id not in datasets:
            log_and_raise("Dataset '{}' not found in project {}", dataset_id, path,
                          error=NotFoundError)
        _refuse_used_dataset(f, path, dataset_id, "removed", ("rois", "predictions"))
        _audit.note("removed", "dataset", dataset_id, name=_dataset_name(datasets[dataset_id]))
        del datasets[dataset_id]
    logger.info("Removed dataset '{}' and its reference corrections from {}", dataset_id, path)


def _of_dataset(collection: Any, dataset_id: str) -> list[str]:
    """The ids in ``collection`` (a group or ``None``) whose objects belong to a dataset."""
    if not isinstance(collection, h5py.Group):
        return []
    return [object_id for object_id, group in collection.items() if isinstance(group, h5py.Group)
            and decode(group.attrs.get("dataset_id", "")) == dataset_id]


def _refuse_used_dataset(f: h5py.File, path: PathLike, dataset_id: str, what: str,
                         collections: tuple[str, ...]) -> None:
    """Refuse a change of a dataset (``what``) that objects in the file refer to.

    The caller has checked its own objects: another handle may have added some meanwhile.
    """
    users = [f"{collection} '{object_id}'" for collection in collections
             for object_id in _of_dataset(f[collection], dataset_id)]
    users += [f"calibration_sets '{object_id}'" for object_id, group in f["calibration_sets"].items()
              if isinstance(group, h5py.Group)
              and dataset_id in _referenced_ids(read_mapping(group, keys={"dataset_ids"})
                                                .get("dataset_ids"))]
    if users:
        log_and_raise("Dataset '{}' is not {}: {} in {} refer to it (added in "
                      "another window or program); reload the project", dataset_id, what,
                      ", ".join(users), path, depth=2)
    # A prediction being written would be stored for a dataset that is gone or changed.
    staged = sorted(_of_dataset(f.get(STAGING_GROUP), dataset_id))
    if staged:
        log_and_raise("Dataset '{}' is not {}: prediction(s) {} of it are being "
                      "written in {}; wait for them to end (one left by a crash is "
                      "removed with discard_staged_predictions())", dataset_id, what,
                      ", ".join(f"'{run_id}'" for run_id in staged), path, depth=2)


def replace_dataset_reference_correction(
    path: PathLike,
    dataset_id: str,
    reference_correction_id: str,
    reference_correction_dict: dict[str, Any],
    rois: Mapping[str, tuple[str, dict[str, Any]]],
    reference_spectra: Callable[[str], tuple[np.ndarray, np.ndarray] | None],
    compression: str = PROJECT_COMPRESSION,
) -> None:
    """Make a reference correction active and make all ROIs of the dataset again with it.

    ``rois`` maps the id of every stored ROI of the dataset to the new id and the
    metadata of the ROI that takes its place; ``reference_spectra(old_id)`` gives its
    dark and white references per sensor row, or ``None``. The raw spectra and the target
    values pass to the new ROIs unchanged. All in one write, refused while a calibration
    set or a stored prediction refers to the dataset; a failure leaves the project as it was.
    """
    for roi_id, payload in rois.values():
        _validate_payload("TrainingROI", f"/rois/{roi_id}", payload, {"roi_id": roi_id})
    with _open_project(path, writable=True) as f:
        _refuse_used_dataset(f, path, dataset_id, "corrected again", ("predictions",))
        stored = f["rois"]
        if set(_of_dataset(stored, dataset_id)) != set(rois):
            log_and_raise("The ROIs of dataset '{}' changed in {} (another window or program); "
                          "reload the project", dataset_id, path)
        made: list[str] = []
        try:
            for old_id, (roi_id, payload) in rois.items():
                group = stored.create_group(roi_id)
                made.append(roi_id)
                references = reference_spectra(old_id)
                members = {key: value for key, value in payload.items() if value is not None}
                members.setdefault("sample", "")
                if references is not None:
                    members["reference_spectra"] = dict(zip(("dark", "white"), references))
                write_mapping(group, members, compression)
                group["spectra"] = stored[old_id]["spectra"]  # a second link: nothing is copied
                _check_roi_arrays(group)
            save_reference_correction(path, dataset_id, reference_correction_id,
                                      reference_correction_dict, compression)
        except BaseException:
            for roi_id in made:
                del stored[roi_id]
            raise
        for old_id, (roi_id, _payload) in rois.items():
            for values in f["target_assignments"].values():
                if old_id in values:
                    values.move(old_id, roi_id)
                    values[roi_id].attrs["roi_id"] = roi_id
            _audit.note("changed", "ROI", roi_id, name=stored[old_id].attrs.get("name"),
                        field="id, made again with another reference correction", old=old_id,
                        new=roi_id)
            del stored[old_id]
    logger.info("Dataset '{}' has reference correction '{}'; its {} ROI(s) were made again in {}",
                dataset_id, reference_correction_id, len(rois), path)


def remove_roi_from_project(path: PathLike, roi_id: str) -> None:
    """Delete an ROI and all target values assigned to it."""
    with _open_project(path, writable=True) as f:
        rois = f["rois"]
        if roi_id not in rois:
            log_and_raise("ROI '{}' not found in project {}", roi_id, path, error=NotFoundError)
        name = rois[roi_id].attrs.get("name")
        for target_id, assignments in f["target_assignments"].items():
            if roi_id in assignments:
                _audit.note("removed", "target value", roi_id, name=name,
                            field=_name(f, "targets", target_id),
                            old=assignments[roi_id].attrs.get("value"))
                del assignments[roi_id]
        _audit.note("removed", "ROI", roi_id, name=name)
        del rois[roi_id]
    logger.info("Removed ROI '{}' from {}", roi_id, path)


# ---------------------------------------------------------------------------
# Incremental prediction artifacts
# ---------------------------------------------------------------------------


def initialize_prediction_run_artifacts(
    path: PathLike,
    prediction_run_id: str,
    prediction_run_dict: dict[str, Any],
    *,
    y_pred_shape: tuple[int, ...],
    compression: str = PROJECT_COMPRESSION,
) -> None:
    """Stage a prediction run under ``/staging/{id}``; its ``y_pred`` is filled later.

    The run reaches ``/predictions`` only through
    :func:`finalize_prediction_run_artifacts`, so ``/predictions`` holds only
    complete runs. A crash leaves the staging group behind; the project still
    opens, and :func:`discard_staged_predictions` removes it. An id that already
    exists in ``/predictions`` or ``/staging`` is refused.

    Parameters
    ----------
    path:
        Project file.
    prediction_run_id:
        Stable id of the new run.
    prediction_run_dict:
        Run metadata; array entries in its ``artifact_refs`` are ignored.
    y_pred_shape:
        Shape of the per-pixel predictions, ``(n_pixels,)`` or
        ``(n_pixels, n_targets)``.
    compression:
        HDF5 compression (default :data:`PROJECT_COMPRESSION`, Blosc-Zstandard).
    """
    artifact_refs = {key: value for key, value in prediction_run_dict.get("artifact_refs", {}).items()
                     if key not in _PREDICTION_ARRAYS}
    payload = {**prediction_run_dict, "artifact_refs": artifact_refs}
    with _open_project(path, writable=True) as f:
        staging = f.require_group(STAGING_GROUP)
        if prediction_run_id in f["predictions"] or prediction_run_id in staging:
            log_and_raise("Prediction run '{}' already exists in {}; use a new id",
                          prediction_run_id, path)
        _require_prediction_dataset(f, prediction_run_id,
                                    str(prediction_run_dict.get("dataset_id", "")), path)
        with replacement_group(staging, prediction_run_id) as group:
            write_mapping(group, payload, compression)
            artifact_group = child_group(group, "artifact_refs", create=True)
            shape = tuple(int(dim) for dim in y_pred_shape)
            artifact_group.create_dataset("y_pred", shape=shape, dtype=np.float32,
                                          chunks=_chunk_shape(shape),
                                          **array_options(compression))
    logger.info("Staged prediction artifacts '{}' in {}", prediction_run_id, path)


@dataclass(slots=True)
class PredictionArtifactWriter:
    """Writes prediction chunks into the staged ``y_pred`` created by
    :func:`initialize_prediction_run_artifacts`; see
    :func:`open_prediction_run_artifact_writer`."""

    prediction_run_id: str
    y_dataset: h5py.Dataset
    rows_written: int = 0  # stored once when the writer closes (no metadata write per chunk)

    def write_chunk(self, *, row_start: int, y_pred_chunk: np.ndarray) -> None:
        """Store predictions for rows ``row_start:``."""
        y_chunk = np.asarray(y_pred_chunk, dtype=np.float32)
        self.y_dataset[row_start : row_start + y_chunk.shape[0], ...] = y_chunk
        # Counted for finalize: a written chunk of HDF5 cannot tell a row that was never written.
        self.rows_written += int(y_chunk.shape[0])


#: Rows a staged prediction's writer stored (an attribute of the staged ``y_pred``).
_ROWS_WRITTEN = "rows_written"


@contextmanager
def open_prediction_run_artifact_writer(
    path: PathLike, prediction_run_id: str
) -> Iterator[PredictionArtifactWriter]:
    """Keep the project open while all chunks of a staged prediction are written.

    Yields
    ------
    PredictionArtifactWriter
    """
    with _open_project(path, writable=True) as f:
        artifact_group = child_group(_staged_group(f, prediction_run_id), "artifact_refs")
        y_dataset = artifact_group.get("y_pred")
        if not isinstance(y_dataset, h5py.Dataset):
            log_and_raise("PredictionRun '{}' has no y_pred dataset", prediction_run_id,
                          error=NotFoundError)
        writer = PredictionArtifactWriter(prediction_run_id, y_dataset)
        try:
            yield writer
        finally:  # the rows this writer stored, added to those of earlier writers
            if writer.rows_written:
                y_dataset.attrs[_ROWS_WRITTEN] = \
                    int(y_dataset.attrs.get(_ROWS_WRITTEN, 0)) + writer.rows_written


def finalize_prediction_run_artifacts(
    path: PathLike, prediction_run_id: str, artifact_metadata: dict[str, Any]
) -> None:
    """Store the summary metadata of a staged run and move it to ``/predictions``.

    Scalars and shapes of ``artifact_metadata`` become attributes of
    ``artifact_refs``; arrays and ``None`` values are skipped.
    The move is a rename inside the file (project-schema contract §7).
    """
    with _open_project(path, writable=True) as f:
        group = _staged_group(f, prediction_run_id)
        _require_prediction_dataset(f, prediction_run_id,
                                    decode(group.attrs.get("dataset_id", "")), path)
        _audit.note("added", "prediction", prediction_run_id)
        artifact_group = child_group(group, "artifact_refs")
        y_dataset = artifact_group.get("y_pred")
        if isinstance(y_dataset, h5py.Dataset):
            written = int(y_dataset.attrs.get(_ROWS_WRITTEN, 0))
            if written != y_dataset.shape[0]:
                log_and_raise("Prediction '{}' has {} of its {} rows written; it stays staged and "
                              "is not stored as complete", prediction_run_id, written,
                              y_dataset.shape[0])
            del y_dataset.attrs[_ROWS_WRITTEN]
        for key, value in artifact_metadata.items():
            if key in _PREDICTION_ARRAYS or value is None:
                continue
            if is_scalar_like(value):
                artifact_group.attrs[key] = value
                continue
            array = np.asarray(value)
            if array.ndim == 0:
                artifact_group.attrs[key] = array.item()
            elif key in FIXED_VECTORS:
                artifact_group.attrs[key] = array
        f.move(group.name, f"/predictions/{prediction_run_id}")
        if len(f[STAGING_GROUP]) == 0:
            del f[STAGING_GROUP]
    logger.info("Finalized prediction artifacts '{}' in {}", prediction_run_id, path)


def discard_prediction_run_artifacts(path: PathLike, prediction_run_id: str) -> None:
    """Delete the staged run ``prediction_run_id`` if it exists.

    Only ``/staging`` is touched, so cleaning up a failed attempt can never
    remove a finished run in ``/predictions``.
    """
    with _open_project(path, writable=True) as f:
        staging = f.get(STAGING_GROUP)
        if not isinstance(staging, h5py.Group) or prediction_run_id not in staging:
            return
        del staging[prediction_run_id]
        if len(staging) == 0:
            del f[STAGING_GROUP]
    logger.warning("Discarded staged prediction artifacts '{}' in {}", prediction_run_id, path)


def discard_staged_predictions(path: PathLike) -> list[str]:
    """Delete every staged prediction (left by a crash); return their ids.

    A write (it updates ``FileWriter`` and ``updated_at``); ``/predictions`` is
    never touched.
    """
    with _open_project(path, writable=True) as f:
        staging = f.get(STAGING_GROUP)
        if not isinstance(staging, h5py.Group):
            return []
        removed = sorted(staging)
        del f[STAGING_GROUP]
    if removed:
        logger.warning("Discarded {} staged prediction(s) in {}: {}", len(removed), path, removed)
    return removed


def _require_prediction_dataset(f: h5py.File, prediction_run_id: str, dataset_id: str,
                                path: PathLike) -> None:
    """A stored prediction needs its dataset: without it the project does not open."""
    if dataset_id not in f["datasets"]:
        log_and_raise("Prediction '{}' is not stored: its dataset '{}' is not in {} (never "
                      "added, or removed meanwhile)", prediction_run_id, dataset_id, path,
                      depth=3)


def _staged_group(f: h5py.File, prediction_run_id: str) -> h5py.Group:
    staging = f.get(STAGING_GROUP)
    group = staging.get(prediction_run_id) if isinstance(staging, h5py.Group) else None
    if not isinstance(group, h5py.Group):
        log_and_raise("No staged prediction '{}' in {}", prediction_run_id, f.filename,
                      error=NotFoundError)
    return group


def has_prediction_run(path: PathLike, prediction_run_id: str) -> bool:
    """Return whether the project already contains a prediction run with this id."""
    with _open_project(path) as f:
        return prediction_run_id in f["predictions"]


# ---------------------------------------------------------------------------
# On-demand loading
# ---------------------------------------------------------------------------


def save_dataset_sensor(path: PathLike, dataset_id: str, sensor_name: str) -> None:
    """Name the camera of a stored dataset; ``""`` removes the name."""
    with _open_project(path, writable=True) as f:
        group = _object_group(f, "datasets", dataset_id)
        _audit.note("changed", "dataset", dataset_id, name=_dataset_name(group), field="camera",
                    old=group.attrs.get("sensor_name", ""), new=str(sensor_name))
        if sensor_name:
            group.attrs["sensor_name"] = str(sensor_name)
        elif "sensor_name" in group.attrs:
            del group.attrs["sensor_name"]
    logger.info("Dataset '{}' is from camera '{}' in {}", dataset_id, sensor_name, path)


def save_result(path: PathLike, payload: dict[str, Any],
                compression: str = PROJECT_COMPRESSION) -> None:
    """Write the group ``result`` of a method run (method contract); once per file."""
    with _open_project(path, writable=True) as f:
        if RESULT_GROUP in f:
            log_and_raise("{} has a result already; it is never changed", path)
        with replacement_group(f, RESULT_GROUP) as group:
            write_mapping(group, payload, compression)
        _audit.note("added", "result", decode(f["project_meta"].attrs["project_id"]),
                    name=payload.get("method_name"), field="status", new=payload.get("status"))
    logger.info("Saved the result of method '{}' to {}", payload.get("method_name"), path)


def load_result(path: PathLike) -> dict[str, Any] | None:
    """The group ``result`` of a file written by a method run, ``None`` without one. Members
    other programs added are returned too; engiNIR does not use them."""
    with _open_project(path) as f:
        group = f.get(RESULT_GROUP)
        return read_mapping(group) if isinstance(group, h5py.Group) else None


def load_audit_trail(path: PathLike) -> tuple[list[_audit.AuditEntry], str]:
    """The audit trail, oldest entry first, and why it does not hold together (``""``: it does)."""
    with _open_project(path) as f:
        return _audit.read(f)


def load_roi_spectra(path: PathLike, hdf5_key: str) -> np.ndarray:
    """Return the ROI spectra stored at ``hdf5_key`` (e.g. ``"/rois/{id}/spectra"``).

    Raw spectra are returned as uint16, already corrected spectra as float32.
    """
    return load_roi_spectra_batch(path, [hdf5_key])[hdf5_key]


#: Bytes of stored ROI spectra (uint16 estimated) read per file open by the fit, the ROI
#: summaries and the ROI prediction: a 7 MB ROI is read alone, small ROIs together.
_ROI_BATCH_BYTES = 4 << 20


def _roi_batches(rois: Sequence[TrainingROI], *,
                 max_bytes: int | None = None) -> Iterator[list[TrainingROI]]:
    """Keep small ROIs together for network reads and process large ones individually.

    Estimate the size from the metadata in uint16 counts. Corrected float32
    data need twice this space, and dark and white snapshots are additional.
    ``max_bytes`` defaults to ``_ROI_BATCH_BYTES``.
    """
    if max_bytes is None:
        max_bytes = _ROI_BATCH_BYTES
    batch: list[TrainingROI] = []
    size = 0
    for roi in rois:
        roi_bytes = int(roi.n_pixels) * len(roi.wavelengths) * 2
        if batch and size + roi_bytes > max_bytes:
            yield batch
            batch, size = [], 0
        batch.append(roi)
        size += roi_bytes
    if batch:
        yield batch


def load_roi_spectra_batch(path: PathLike, hdf5_keys: Iterable[str]) -> dict[str, np.ndarray]:
    """Return ``{hdf5_key: spectra}`` for several ROIs, opening the file once.

    For a project on a network drive, the pixels come from the local cache when it
    has them, and are kept there after a read (:mod:`enginir.io._roi_cache`).
    """
    spectra: dict[str, np.ndarray] = {}
    with _read_file(path) as f:
        cache = _roi_cache.for_project(path, f)
        for key in map(str, hdf5_keys):
            dataset = f.get(key)
            if not isinstance(dataset, h5py.Dataset):
                log_and_raise("HDF5 key '{}' not found in {}", key, path, error=NotFoundError)
            array = None if cache is None else cache.get(key, dataset)
            if array is None:
                with readable(dataset):
                    array = as_roi_storage_array(read_rows(dataset))
                if cache is not None:
                    cache.put(key, array)
            spectra[key] = array
    return spectra


def load_roi_spectra_matrix(
    path: PathLike, hdf5_keys: Iterable[str], *, n_bands: int
) -> tuple[np.ndarray, dict[str, slice]]:
    """Read several ROIs directly into one stacked matrix.

    Parameters
    ----------
    path:
        Project file.
    hdf5_keys:
        Spectra datasets to stack, in order.
    n_bands:
        Expected number of bands of every dataset.

    Returns
    -------
    matrix : numpy.ndarray, shape (total_pixels, n_bands)
        uint16, or float32 if any ROI stores floating spectra.
    rows : dict
        ``{hdf5_key: slice}`` with the rows of every ROI in ``matrix``.
    """
    keys = [str(key) for key in hdf5_keys]
    with _read_file(path) as f:
        datasets = []
        for key in keys:
            dataset = f.get(key)
            if not isinstance(dataset, h5py.Dataset):
                log_and_raise("ROI spectra dataset '{}' not found in {}", key, path,
                              error=NotFoundError)
            if dataset.ndim != 2 or dataset.shape[1] != n_bands:
                log_and_raise("ROI spectra '{}' must have shape (n_pixels, {}), got {}", key,
                              n_bands, dataset.shape)
            datasets.append(dataset)
        dtype = np.float32 if any(d.dtype.kind == "f" for d in datasets) else np.uint16
        matrix = np.empty((sum(d.shape[0] for d in datasets), n_bands), dtype=dtype)
        rows: dict[str, slice] = {}
        start = 0
        cache = _roi_cache.for_project(path, f)
        for key, dataset in zip(keys, datasets):
            rows[key] = slice(start, start + dataset.shape[0])
            target = matrix[rows[key]]
            cached = None if cache is None else cache.get(key, dataset)
            if cached is not None:
                target[...] = cached
            elif cache is None:
                with readable(dataset):
                    read_rows(dataset, out=target)
            else:
                with readable(dataset):
                    stored = as_roi_storage_array(read_rows(dataset))
                target[...] = stored
                cache.put(key, stored)
            start = rows[key].stop
    return matrix, rows


def load_roi_spectra_dtypes(path: PathLike, hdf5_keys: Iterable[str]) -> dict[str, np.dtype]:
    """The stored dtype of each ROI spectra dataset, read from HDF5 metadata only."""
    dtypes: dict[str, np.dtype] = {}
    with _read_file(path) as f:
        for key in (str(k) for k in hdf5_keys):
            dataset = f.get(key)
            if not isinstance(dataset, h5py.Dataset):
                log_and_raise("ROI spectra dataset '{}' not found in {}", key, path,
                              error=NotFoundError)
            dtypes[key] = np.dtype(dataset.dtype)
    return dtypes


def load_roi_band_images(
    path: PathLike, rois: Mapping[str, Any], band_indices: Sequence[int]
) -> dict[str, np.ndarray]:
    """Read a few bands of each ROI's stored pixels as an image patch.

    ``rois`` maps ROI ids to objects with ``spatial_bounds`` ``(f0, f1, r0,
    r1)``; stored spectra are in frame x row order. Returns ``{roi_id: array
    (frames, rows, len(band_indices))}`` in the stored dtype. Only the
    requested bands are read from the file.
    """
    bands = [int(b) for b in band_indices]
    order = sorted(set(bands))  # h5py reads increasing column indices
    images: dict[str, np.ndarray] = {}
    with _open_project(path) as f:
        cache = _roi_cache.for_project(path, f)
        for roi_id, roi in rois.items():
            f0, f1, r0, r1 = (int(v) for v in roi.spatial_bounds)
            key = f"/rois/{roi_id}/spectra"
            dataset = f[key]
            if not isinstance(dataset, h5py.Dataset):
                log_and_raise("ROI '{}' has no stored spectra", roi_id, error=NotFoundError)
            cached = None if cache is None else cache.get(key, dataset)
            columns = cached[:, order] if cached is not None else read_rows(dataset,
                                                                            columns=order)
            picked = columns[:, [order.index(b) for b in bands]]
            images[roi_id] = picked.reshape(f1 - f0 + 1, r1 - r0 + 1, len(bands))
    return images


def iter_roi_reference_spectra(
    path: PathLike, roi_ids: Iterable[str]
) -> Iterator[tuple[str, tuple[np.ndarray, np.ndarray] | None]]:
    """Yield ``(roi_id, (dark, white))`` per ROI, or ``(roi_id, None)`` without references.

    ``dark`` and ``white`` hold one spectrum per sensor row of the ROI, ``(rows, n_bands)``:
    pixel ``i`` of its spectra, stored frame by frame, belongs to row ``i % rows``.

    The file is read in batches of up to :data:`_REFERENCE_BATCH_BYTES` (one open for a
    usual project) and closed before a batch is yielded: the caller's loop holds no read,
    so a queued edit and a read of the caller's thread cannot wait for each other.
    """
    ids = [str(roi_id) for roi_id in roi_ids]
    position = 0
    while position < len(ids):
        batch: list[tuple[str, tuple[np.ndarray, np.ndarray] | None]] = []
        size = 0
        with _open_project(path) as f:
            while position < len(ids) and (not batch or size < _REFERENCE_BATCH_BYTES):
                roi_id = ids[position]
                position += 1
                refs = _object_group(f, "rois", roi_id).get("reference_spectra")
                if refs is None:
                    batch.append((roi_id, None))
                    continue
                if not isinstance(refs, h5py.Group) or "dark" not in refs or "white" not in refs:
                    log_and_raise("ROI '{}' reference_spectra needs dark and white datasets",
                                  roi_id, error=NotFoundError)
                pair = (np.asarray(refs["dark"][()], np.float32),
                        np.asarray(refs["white"][()], np.float32))
                size += pair[0].nbytes + pair[1].nbytes
                batch.append((roi_id, pair))
        yield from batch


#: Bytes of references read per open of the project by :func:`iter_roi_reference_spectra`.
_REFERENCE_BATCH_BYTES = 64 * 1024 * 1024


def load_model_artifact_refs(
    path: PathLike, model_id: str, keys: Iterable[str] | None = None
) -> dict[str, Any]:
    """Read ``/models/{model_id}/artifact_refs``, optionally only ``keys``."""
    with _open_project(path) as f:
        artifact_group = _object_group(f, "models", model_id).get("artifact_refs")
        if not isinstance(artifact_group, h5py.Group):
            return {}
        return read_mapping(artifact_group, keys=None if keys is None else set(map(str, keys)))


def load_model_diagnostics(path: PathLike, model_id: str,
                               keys: Iterable[str]) -> dict[str, Any]:
    """Only the members ``keys`` of a model's ``artifact_refs/diagnostics``.

    The group also holds per-pixel arrays (scores, T², DModX of every calibration
    pixel); callers that need per-ROI values read just those.
    """
    with _open_project(path) as f:
        group = _object_group(f, "models", model_id).get("artifact_refs/diagnostics")
        if not isinstance(group, h5py.Group):
            return {}
        return read_mapping(group, keys=set(map(str, keys)))


def load_model_prediction_artifact(
    path: PathLike, model_id: str, *, active: bool = False,
    recipe: PreprocessingRecipe | None = None, preprocessing_recipe_id: str | None = None,
) -> dict[str, Any]:
    """Return the ``prediction_model`` artifact needed to apply a saved model.

    ``active``: refuse a model the file records as retired, also when the caller's
    project handle has not seen the retirement yet (the same read, one attribute).
    When supplied, ``recipe`` and ``preprocessing_recipe_id`` must agree with the
    recipe of the stored model's calibration set.

    Raises
    ------
    KeyError
        If the model has no ``prediction_model`` artifact.
    ValueError
        If ``active`` and the model is retired in the file, or the recipe differs.
    """
    with _open_project(path) as f:
        group = _object_group(f, "models", model_id)
        if active and "retired_at" in group.attrs:
            log_and_raise("Model '{}' was retired ({}) by another window or program; it does "
                          "not predict. Reload the project", model_id,
                          decode(group.attrs["retired_at"]))
        if recipe is not None or preprocessing_recipe_id is not None:
            _check_prediction_recipe(f, group, recipe, preprocessing_recipe_id)
        artifact_group = group.get("artifact_refs")
        artifact = {} if not isinstance(artifact_group, h5py.Group) else read_mapping(
            artifact_group, keys={"prediction_model"})
    prediction_model = artifact.get("prediction_model")
    if not isinstance(prediction_model, dict):
        log_and_raise("ModelRecord '{}' has no prediction_model artifact", model_id,
                      error=NotFoundError)
    return prediction_model


def _check_prediction_recipe(f: h5py.File, model: h5py.Group, recipe: PreprocessingRecipe | None,
                             recipe_id: str | None) -> None:
    """Check both identity and content while the model file is already open."""
    sample_id = decode(model.attrs.get("calibration_set_id"))
    sample = f["calibration_sets"].get(sample_id) if sample_id else None
    if not isinstance(sample, h5py.Group):
        log_and_raise("Stored model '{}' has no calibration set '{}'", model.name, sample_id)
    stored_id = decode(sample.attrs.get("preprocessing_recipe_id"))
    if recipe_id is not None and recipe_id != stored_id:
        log_and_raise("Stored model '{}' requires recipe '{}', received '{}'",
                      model.name, stored_id, recipe_id)
    stored = f["recipes"].get(stored_id) if stored_id else None
    if not isinstance(stored, h5py.Group):
        log_and_raise("Stored model '{}' has no recipe '{}'", model.name, stored_id)
    if recipe is not None and recipe != PreprocessingRecipe.from_dict(
            read_mapping(stored), location=str(stored.name)):
        log_and_raise("The supplied preprocessing differs from recipe '{}' of stored model '{}'",
                      stored_id, model.name)


def load_prediction_run_artifact_refs(
    path: PathLike, prediction_run_id: str, keys: Iterable[str] | None = None
) -> dict[str, Any]:
    """Read the artifacts of a prediction run, optionally only ``keys``.

    If no ``spatial_map`` dataset is stored but ``spatial_map_shape`` is,
    ``"spatial_map"`` is reconstructed by reshaping ``y_pred``.
    """
    wanted = None if keys is None else set(map(str, keys))
    with _open_project(path) as f:
        group = _object_group(f, "predictions", prediction_run_id)
        # Read the run's own fields without the artifact arrays; those follow below.
        names = (set(group.attrs) | set(group)) - {"artifact_refs"}
        refs = {key: value
                for key, value in read_mapping(group, keys=names if wanted is None
                                               else names & wanted).items()
                if key not in _PREDICTION_RUN_FIELDS}
        artifact_group = group.get("artifact_refs")
        if isinstance(artifact_group, h5py.Group):
            refs.update(read_mapping(artifact_group, keys=wanted))
            wants_map = wanted is None or "spatial_map" in wanted
            y_dataset = artifact_group.get("y_pred")
            shape = _spatial_map_shape(artifact_group)
            if (wants_map and "spatial_map" not in refs and shape is not None
                    and y_dataset is not None
                    and int(np.prod(shape)) == int(np.prod(y_dataset.shape))):
                y_pred = refs["y_pred"] if "y_pred" in refs else y_dataset[()]
                refs["spatial_map"] = np.asarray(y_pred).reshape(shape)
    return refs


def load_prediction_spatial_map_preview(
    path: PathLike, prediction_run_id: str, *, max_pixels: int = 512 * 512
) -> np.ndarray:
    """Return a subsampled prediction map with at most about ``max_pixels`` pixels.

    Both spatial axes are subsampled with the same step; only the selected
    values are read from disk.
    """
    with _open_project(path) as f:
        artifact_group = child_group(_object_group(f, "predictions", prediction_run_id),
                                     "artifact_refs")
        spatial = artifact_group.get("spatial_map")
        if isinstance(spatial, h5py.Dataset):
            shape = tuple(int(dim) for dim in spatial.shape)
            if len(shape) < 2:
                return np.asarray(spatial[()], dtype=np.float32)
            step = _preview_step(shape, max_pixels)
            return np.asarray(spatial[::step, ::step, ...], dtype=np.float32)

        y_dataset = artifact_group.get("y_pred")
        shape = _spatial_map_shape(artifact_group)
        if not isinstance(y_dataset, h5py.Dataset) or shape is None:
            log_and_raise("PredictionRun '{}' has no spatial prediction artifact",
                          prediction_run_id, error=NotFoundError)
        if int(np.prod(shape)) != int(np.prod(y_dataset.shape)):
            log_and_raise("PredictionRun '{}' spatial_map_shape does not match y_pred",
                          prediction_run_id)
        if len(shape) < 2:
            return np.asarray(y_dataset[()], dtype=np.float32).reshape(shape)
        step = _preview_step(shape, max_pixels)
        # Read whole frames in contiguous blocks and subsample in memory; h5py point
        # selection of scattered pixels is orders of magnitude slower.
        frame_rows = y_dataset.shape[0] // shape[0]  # y_pred rows per frame
        frames_per_block = step * max(1, _PREVIEW_BLOCK_VALUES // (step * frame_rows))
        blocks = []
        for start in range(0, shape[0], frames_per_block):
            stop = min(start + frames_per_block, shape[0])
            block = y_dataset[start * frame_rows:stop * frame_rows]
            blocks.append(block.reshape(stop - start, *shape[1:])[::step, ::step])
        return np.asarray(np.concatenate(blocks), dtype=np.float32)


def as_roi_storage_array(value: Any) -> np.ndarray:
    """Return ROI spectra in their storage dtype: float32 if floating, else uint16.

    Raises
    ------
    ValueError
        If integer spectra do not fit into uint16 or the dtype is not numeric.
    """
    array = np.asarray(value)
    if array.dtype.kind == "f":
        return array.astype(np.float32, copy=False)
    if array.dtype.kind not in "iu":
        log_and_raise("ROI spectra must be numeric, got dtype {}", array.dtype)
    if array.dtype != np.uint16 and array.size and array.min() < 0:
        log_and_raise("The spectra hold negative integers (values from {} to {}), so they are "
                      "not raw counts. Save the data as floating-point reflectance or "
                      "absorbance and add that file", array.min(), array.max())
    if array.dtype != np.uint16 and array.size and array.max() > 65535:
        log_and_raise("Integer ROI spectra must fit into uint16 (0..65535), got values from {} "
                      "to {}", array.min(), array.max())
    return array.astype(np.uint16, copy=False)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


_ID_FIELDS = {
    "datasets": "dataset_id", "targets": "target_id", "recipes": "recipe_id",
    "input_contracts": "input_contract_id", "rois": "roi_id", "calibration_sets": "calibration_set_id",
    "models": "model_id", "predictions": "prediction_run_id",
}

#: The stored objects each kind refers to (field, collection), checked in the file when a
#: new object is written, under the write lock: another handle of the project (a second
#: window, another program) may have deleted one since this handle read the project, and
#: the reader refuses a project with a dangling reference.
_REFERENCES: dict[str, tuple[tuple[str, str], ...]] = {
    "rois": (("dataset_id", "datasets"),),
    "calibration_sets": (("target_id", "targets"), ("preprocessing_recipe_id", "recipes"),
                    ("dataset_ids", "datasets"), ("roi_ids", "rois")),
    "models": (("calibration_set_id", "calibration_sets"), ("input_contract_id", "input_contracts")),
    "predictions": (("dataset_id", "datasets"), ("model_id", "models"),
                    ("input_contract_id", "input_contracts"),
                    ("preprocessing_recipe_id", "recipes")),
}
#: What the audit trail calls the objects it records; recipes, input contracts and
#: calibration sets are parts of a model.
_KIND_NAMES = {"datasets": "dataset", "targets": "target", "rois": "ROI", "models": "model",
               "predictions": "prediction"}
_ROI_FIELD_NAMES = {"sample": "sample label", "role": "set"}


def _name(f: h5py.File, collection: str, object_id: str) -> str:
    group = f[collection].get(object_id)
    return str(decode(group.attrs.get("name", ""))) if isinstance(group, h5py.Group) else ""


def _dataset_name(group: h5py.Group) -> str:
    """A dataset's label, else its file name."""
    path = str(decode(group.attrs.get("source_path", "")))
    return str(decode(group.attrs.get("label", ""))) or path.replace("\\", "/").rsplit("/", 1)[-1]


#: Kinds whose names are unique in the file, checked under the write lock (two handles
#: can each pass the workflow's check against what they read).
_UNIQUE_NAMES = frozenset({"targets"})


def _referenced_ids(value: Any) -> list[str]:
    if value is None or (isinstance(value, (str, bytes)) and not decode(value)):
        return []  # a PCA's calibration set names no target
    if isinstance(value, (str, bytes)):
        return [decode(value)]
    return [decode(item) if isinstance(item, bytes) else str(item)
            for item in np.asarray(value, dtype=object).reshape(-1)]


def _require_stored_references(f: h5py.File, collection: str, object_id: str,
                               payload: dict[str, Any]) -> None:
    """Refuse an object that refers to an object the file does not have (see _REFERENCES)."""
    for field_name, target in _REFERENCES.get(collection, ()):
        missing = [ref for ref in _referenced_ids(payload.get(field_name)) if ref not in f[target]]
        if missing:
            log_and_raise("Not saved: {} '{}' refers to {} {} that {} no longer has (removed in "
                          "another window or program); reload the project", collection,
                          object_id, field_name, missing, f.filename, depth=3)
    dataset_id, correction_id = payload.get("dataset_id"), payload.get("reference_correction_id")
    if collection in ("rois", "predictions") and dataset_id and correction_id:
        dataset = f["datasets"].get(str(dataset_id))
        corrections = dataset.get("reference_corrections") if isinstance(dataset, h5py.Group) \
            else None
        if not isinstance(corrections, h5py.Group) or str(correction_id) not in corrections:
            log_and_raise("Not saved: {} '{}' refers to reference correction '{}' that dataset "
                          "'{}' in {} does not have; reload the project", collection, object_id,
                          correction_id, dataset_id, f.filename, depth=3)


def _require_unique_stored_name(f: h5py.File, collection: str, object_id: str,
                                payload: dict[str, Any]) -> None:
    name = payload.get("name")
    if collection not in _UNIQUE_NAMES or not isinstance(name, str) or not name:
        return
    for other_id, other in f[collection].items():
        if other_id != object_id and isinstance(other, h5py.Group) \
                and decode(other.attrs.get("name", "")) == name:
            log_and_raise("Not saved: {} already has a {} called '{}' ('{}'); reload the "
                          "project", f.filename, collection.rstrip("s"), name, other_id, depth=3)


def _validate_payload(label: str, location: str, payload: dict[str, Any],
                      ids: dict[str, str]) -> None:
    """Reject a payload that hydration would refuse, before anything is written."""
    # Imported here: enginir.project imports this module.
    from enginir.project._hydration import validate_object_payload

    validate_object_payload(label, location, payload, ids)


def _opened[T](open_file: Callable[[], T], path: PathLike) -> T:
    """The file ``open_file`` opens. HDF5's own errors for a file that is missing or no HDF5
    file name neither the project nor what to do."""
    try:
        return open_file()
    except FileNotFoundError as exc:
        log_and_raise("The project {} does not exist", path, error=MissingFileError, cause=exc,
                      depth=3)
    except OSError as exc:
        if "file signature not found" not in str(exc):
            raise
        log_and_raise("{} is not an engiNIR project file (no HDF5 file)", path,
                      error=ProjectFormatError, cause=exc, depth=3)


@contextmanager
def _read_file(path: PathLike) -> Iterator[h5py.File]:
    """Open a project file read-only, sharing it with other reads of this process."""
    with _file_access.reading(path), _opened(lambda: h5py.File(path, "r"), path) as f:
        yield f


@contextmanager
def _open_project(path: PathLike, *, writable: bool = False) -> Iterator[h5py.File]:
    """Open and validate a project; after a successful write, set ``FileWriter`` and
    ``updated_at`` and append the write's changes to the audit trail.

    All of it only after the write succeeded; reading changes nothing.
    A write waits for the reads other threads of this process have open, and reads
    wait for a write (:mod:`enginir.io._file_access`): HDF5 refuses to open a file for
    writing while the process reads it.
    """
    if writable and not _file_access.writing_here(path):  # a nested write: done by the outer one
        wait_for_queued_writes(path)  # nothing overtakes a queued small edit
        _backups.back_up_before_write(path)  # a session's first write to a network project
    access = _file_access.writing(path) if writable else _file_access.reading(path)
    if not writable:
        with access, _opened(lambda: h5py.File(path, "r"), path) as f:
            _check_project_file(f, path)
            yield f
        return
    with access, _opened(lambda: open_for_writing(path), path) as f, _audit.journal() as notes:
        _check_project_file(f, path)
        yield f
        now = _now_iso()
        f["project_meta"].attrs["FileWriter"] = file_writer_label()
        f["project_meta"].attrs["updated_at"] = now
        _audit.append(f, notes, at=now, enginir=_version())


@contextmanager
def _read_metadata(path: PathLike) -> Iterator[h5py.File]:
    """Open a project read-only through a cache of 64 KB blocks, for reading its objects.

    About 50 reads instead of about a thousand small ones, which on a network drive
    each cost a round trip. Not for ROI pixels or other large
    arrays: they are read with HDF5's own driver (:func:`_read_file`).
    """
    if _file_access.writing_here(path):
        # Inside this thread's own write HDF5 has the file open for writing; it reuses
        # that file, while a second handle (the block cache's) may not read it on Windows.
        # The write already waited for the queue (waiting here would deadlock it).
        with _open_project(path) as f:
            yield f
        return
    wait_for_queued_writes(path)  # the objects include every queued small edit
    with _file_access.reading(path):
        cache = _opened(lambda: _block_cache.BlockCacheFile(io.FileIO(path, "rb")), path)
        try:
            with _opened(lambda: h5py.File(cache, "r"), path) as f:
                _check_project_file(f, path)
                yield f
        finally:
            cache.close()


def _check_project_file(f: h5py.File, path: PathLike) -> None:
    """Refuse any file that is not in the current format, before anything else is read."""
    if not is_project_file(f):
        log_and_raise("{}", format_refusal(f, path), error=ProjectFormatError, depth=3)
    missing = [name for name in PROJECT_TOP_LEVEL_GROUPS if name not in f]
    if missing:
        log_and_raise("Project {} is missing top-level group(s) {}", path, missing,
                      error=ProjectFormatError, depth=3)
    features = child_group(f["project_meta"], REQUIRED_FEATURES).attrs
    unknown = {name: str(decode(features[name])) for name in features
               if name not in KNOWN_FEATURES}
    if unknown:
        log_and_raise("Project {} needs engiNIR {} or later; this is engiNIR {} (not known "
                      "here: {})", path, max(unknown.values(), key=_version_key), _version(),
                      ", ".join(sorted(unknown)), error=ProjectFormatError, depth=3)
    extra = tuple(sorted(set(f) - set(PROJECT_TOP_LEVEL_GROUPS) - {STAGING_GROUP, RESULT_GROUP}))
    if extra:
        _warn_extra_groups(str(Path(path).resolve()), extra)
    staging = f.get(STAGING_GROUP)
    if isinstance(staging, h5py.Group) and len(staging):
        _warn_stale_staging(str(Path(path).resolve()), tuple(sorted(staging)))


@lru_cache(maxsize=256)
def _warn_stale_staging(path: str, names: tuple[str, ...]) -> None:
    logger.warning("Project {} has staged prediction(s) {} that were not finalized (a crash "
                   "or an interrupted write); they are ignored. Remove them with "
                   "discard_staged_predictions().", path, list(names))


@lru_cache(maxsize=256)
def _warn_extra_groups(path: str, names: tuple[str, ...]) -> None:
    logger.warning("Project {} has unknown top-level group(s) {}; ignoring them", path,
                   list(names))


def _object_group(f: h5py.File, collection: str, object_id: str) -> h5py.Group:
    group = f[collection].get(object_id)
    if not isinstance(group, h5py.Group):
        log_and_raise("'{}' not found in /{} of {}", object_id, collection, f.filename,
                      error=NotFoundError, depth=2)
    return group


def _save_object(
    path: PathLike,
    collection: str,
    object_id: str,
    payload: dict[str, Any],
    label: str,
    compression: str,
    *,
    mutable_fields: frozenset[str] = frozenset(),
    child_members: frozenset[str] = frozenset(),
) -> None:
    """Validate ``payload`` and write it to ``/{collection}/{object_id}``.

    The payload is checked as hydration will read it back (see
    :func:`_validate_payload`); a stable object is never changed.

    Re-saving identical content is a no-op; only ``mutable_fields`` (scalar
    labels) may change, and are updated in place. ``child_members`` are
    written by other functions (e.g. a dataset's reference corrections) and are
    neither compared nor touched.
    """
    if label != "PreprocessingRecipe":  # validated by its writer
        _validate_payload(label, f"/{collection}/{object_id}", payload,
                          {_ID_FIELDS[collection]: object_id})
    payload = {key: value for key, value in payload.items() if value is not None}
    with _open_project(path, writable=True) as f:
        parent = f[collection]
        existing = parent.get(object_id)
        _require_unique_stored_name(f, collection, object_id, payload)
        if existing is None:
            _require_stored_references(f, collection, object_id, payload)
            with replacement_group(parent, object_id) as group:
                write_mapping(group, payload, compression)
                name = _dataset_name(group) if collection == "datasets" else payload.get("name")
            if collection in _KIND_NAMES:
                _audit.note("added", _KIND_NAMES[collection], object_id, name=name)
        else:
            if not isinstance(existing, h5py.Group):
                log_and_raise("{} '{}' in {} is not a group", label, object_id, path)
            stored = {key: value for key, value in read_mapping(existing).items()
                      if key not in child_members}
            fixed = set(stored) | set(payload)
            fixed -= mutable_fields
            if not values_equal({k: stored.get(k) for k in fixed},
                                {k: payload.get(k) for k in fixed}):
                log_and_raise(
                    "Refusing to overwrite {} '{}' with different content; stable ids are "
                    "immutable, use a new id",
                    label,
                    object_id,
                )
            for key in mutable_fields & set(payload):
                if key == "name":
                    _audit.note("changed", _KIND_NAMES[collection], object_id,
                                name=payload[key], field="name", old=existing.attrs.get("name"),
                                new=payload[key])
                existing.attrs[key] = payload[key]
    logger.info("Saved {} '{}' to {}", label, object_id, path)


#: Members of ``artifact_refs/prediction_model`` without which a model cannot predict:
#: coefficients, intercept, wavelengths, target names and the projection data of the
#: applicability diagnostics (project-schema contract, Core and display data).
_EXECUTABLE_MODEL_MEMBERS = ("wavelengths", "wavelength_unit", "target_names", "coef_", "intercept_", "x_mean",
                             "x_std", "rotations", "loadings", "score_variances", "s0",
                             "n_train", "t2_crit_095", "dcrit_095")


def _check_executable_model(group: h5py.Group) -> None:
    """Refuse a model whose executable model lacks a core member, without reading arrays."""
    if not isinstance(group, h5py.Group):
        return  # reported by hydration
    model = group.get("artifact_refs/prediction_model")
    if not isinstance(model, h5py.Group):
        return  # reported by hydration, which names the model
    missing = [name for name in _EXECUTABLE_MODEL_MEMBERS
               if name not in model.attrs and name not in model]
    if missing:
        log_and_raise("{} is missing required field(s) {}: the model cannot be used; refit it",
                      model.name, missing)
    # The model's band count, from the shapes alone: the per-band vectors and the first
    # axis of the coefficients and the projection agree (the model's wavelengths can be
    # more, a recipe's band ranges select from them).
    shapes = {name: tuple(member.shape) for name in ("coef_", "x_mean", "x_std", "rotations",
                                                     "loadings", "score_variances")
              if isinstance(member := model.get(name), h5py.Dataset)}
    bands = {name: shape[0] for name, shape in shapes.items()
             if name != "score_variances" and shape}
    components = {name: shape[1] for name, shape in shapes.items()
                  if name in ("rotations", "loadings") and len(shape) == 2}
    if "score_variances" in shapes and shapes["score_variances"]:
        components["score_variances"] = shapes["score_variances"][0]
    for what, sizes in (("bands", bands), ("components", components)):
        if len(set(sizes.values())) > 1:
            log_and_raise("{} has arrays of different {}: {}; the model cannot be used; refit it",
                          model.name, what, ", ".join(f"{name} {size}"
                                                      for name, size in sizes.items()))


def _check_roi_arrays(group: h5py.Group) -> None:
    """Validate stored ROI array shapes without reading the arrays."""
    spectra = group.get("spectra")
    if not isinstance(spectra, h5py.Dataset) or spectra.ndim != 2 or spectra.dtype.kind not in "iuf":
        log_and_raise("ROI group '{}' must store a numeric 2-D spectra dataset", group.name)
    n_pixels = group.attrs.get("n_pixels")
    if n_pixels is not None and int(n_pixels) != spectra.shape[0]:
        log_and_raise("ROI group '{}' n_pixels={} does not match {} stored rows", group.name,
                      int(n_pixels), spectra.shape[0])
    wavelengths = group.get("wavelengths")
    if isinstance(wavelengths, h5py.Dataset) and wavelengths.shape != (spectra.shape[1],):
        log_and_raise("ROI group '{}' wavelengths shape {} does not match {} bands", group.name,
                      wavelengths.shape, spectra.shape[1])
    refs = group.get("reference_spectra")
    bounds = [int(value) for value in np.ravel(group.attrs.get("spatial_bounds", ()))]
    if (isinstance(refs, h5py.Group) and len(bounds) == 4  # else reported by hydration
            and _n_rows(bounds) * (bounds[1] - bounds[0] + 1) == spectra.shape[0]):
        expected = (_n_rows(bounds), spectra.shape[1])
        for key in ("dark", "white"):
            ref = refs.get(key)
            if not isinstance(ref, h5py.Dataset) or ref.shape != expected:
                log_and_raise("ROI group '{}' reference_spectra/{} shape {} is not one spectrum "
                              "per sensor row, {}", group.name, key, getattr(ref, "shape", None),
                              expected)


def _check_roi_references(f: h5py.File, group: h5py.Group) -> None:
    """Refuse an ROI whose reference correction has reference spectra but that stores
    none of its own (its pixels could not be converted), from names alone."""
    if "reference_spectra" in group:
        return
    dataset_id = decode(group.attrs.get("dataset_id"))
    correction_id = decode(group.attrs.get("reference_correction_id"))
    correction = f.get(f"datasets/{dataset_id}/reference_corrections/{correction_id}") \
        if isinstance(dataset_id, str) and isinstance(correction_id, str) else None
    if not isinstance(correction, h5py.Group):
        return  # reported by the relationship check, which names it
    if "dark_ref_data" in correction:
        log_and_raise("ROI group '{}' has no reference_spectra, which its reference correction "
                      "'{}' needs: its pixels cannot be converted", group.name, correction_id)


def _check_prediction_values(group: h5py.Group) -> None:
    """Refuse a stored prediction without its values, from names alone."""
    artifacts = group.get("artifact_refs")
    if not isinstance(artifacts, h5py.Group) or "y_pred" not in artifacts:
        log_and_raise("Prediction group '{}' has no artifact_refs/y_pred: its values are missing",
                      group.name)


def _spatial_map_shape(artifact_group: h5py.Group) -> tuple[int, ...] | None:
    value = artifact_group.attrs.get("spatial_map_shape")
    if value is None:
        return None
    return tuple(int(dim) for dim in np.ravel(value)) or None


def _preview_step(shape: tuple[int, ...], max_pixels: int) -> int:
    return max(1, int(np.ceil(np.sqrt(shape[0] * shape[1] / max(1, max_pixels)))))


def _chunk_shape(shape: tuple[int, ...]) -> tuple[int, ...] | None:
    """HDF5 chunks of up to 65536 values (1-D) or 32 frames (n-D)."""
    if not shape:
        return None
    if len(shape) == 1:
        return (min(max(shape[0], 1), 65536),)
    return (min(max(shape[0], 1), 32), *shape[1:])


def format_refusal(f: h5py.File, path: PathLike) -> str:
    """The one message for a file that is not an ``enginir-2.0`` project.

    It names the file's format (and its writer, when it records one); earlier
    files stored ``schema_version``, which is read here for the message only.
    A project of an earlier format is told how to convert it
    (project-schema contract, Compatibility policy).
    """
    meta = f.get("project_meta")
    if not isinstance(meta, h5py.Group):
        return f"{path} is not an engiNIR project file (no /project_meta)"
    attrs = meta.attrs
    found = decode(attrs.get("FileSchemaVersion", attrs.get("schema_version", ""))) or "unknown"
    writer = decode(attrs.get("FileWriter", ""))
    by = f", written by {writer}" if writer else ""
    if found in EARLIER_FILE_SCHEMA_VERSIONS:
        return (f"{path} is an engiNIR project in format {found!r}{by}; this engiNIR reads only "
                f"{FILE_SCHEMA_VERSION!r} projects. Convert it into a new file with: "
                f'enginir-migrate "{path}" "{migrated_name(path)}"')
    return (f"{path} is an engiNIR project in format {found!r}{by}; this engiNIR reads only "
            f"{FILE_SCHEMA_VERSION!r} projects, so the project must be created again")


def migrated_name(path: PathLike) -> str:
    """The suggested target of a conversion: ``<name> (enginir-2.0).h5`` next to the source."""
    source = Path(path)
    return str(source.with_name(f"{source.stem} ({FILE_SCHEMA_VERSION}){source.suffix}"))


def _now_iso() -> str:
    """Now, in UTC with an explicit offset and microseconds (project-schema contract)."""
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="microseconds")


__all__ = [
    "FILE_SCHEMA_VERSION",
    "PROJECT_TOP_LEVEL_GROUPS",
    "PredictionArtifactWriter",
    "as_roi_storage_array",
    "compact_project",
    "copy_project_objects",
    "create_project",
    "discard_prediction_run_artifacts",
    "discard_staged_predictions",
    "file_writer_label",
    "finalize_prediction_run_artifacts",
    "format_refusal",
    "has_prediction_run",
    "has_project_meta",
    "initialize_prediction_run_artifacts",
    "is_project_file",
    "iter_roi_reference_spectra",
    "load_audit_trail",
    "load_model_artifact_refs",
    "load_model_diagnostics",
    "load_model_prediction_artifact",
    "load_prediction_run_artifact_refs",
    "load_prediction_spatial_map_preview",
    "load_project_store",
    "load_result",
    "load_roi_band_images",
    "load_roi_spectra",
    "load_roi_spectra_batch",
    "load_roi_spectra_dtypes",
    "load_roi_spectra_matrix",
    "migrated_name",
    "open_prediction_run_artifact_writer",
    "relocate_dataset",
    "remove_dataset",
    "remove_roi_from_project",
    "remove_target_assignment",
    "retire_model",
    "save_dataset_label",
    "save_dataset_orientation",
    "save_dataset_record",
    "save_dataset_sensor",
    "save_result",
    "save_model",
    "save_model_name",
    "save_prediction_run",
    "save_preprocessing_recipe",
    "save_reference_correction",
    "save_roi_roles",
    "save_roi_samples",
    "save_calibration_set",
    "save_input_contract",
    "save_target_assignment",
    "save_target_assignments",
    "save_target_classes",
    "save_target_definition",
    "save_training_roi",
    "replace_dataset_reference_correction",
    "save_batch",
    "save_dataset_pixel_size",
    "set_dataset_wavelengths",
]

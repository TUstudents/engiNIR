"""Build typed workspace objects from the dicts read by :func:`~enginir.io.project_store.load_project_store`."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, TypeVar

import numpy as np

from enginir._checks import log_and_raise
from enginir.io.project_store import FILE_SCHEMA_VERSION, PROJECT_TOP_LEVEL_GROUPS
from enginir._logging import get_logger
from enginir.preprocessing import PreprocessingRecipe

from ._models import (
    ReferenceCorrection,
    DatasetRecord,
    ModelRecord,
    PredictionRun,
    CalibrationSet,
    InputContract,
    TargetAssignment,
    TargetDefinition,
    TrainingROI,
    pixel_size,
    validate_project_meta,
)
from ._validation import validate_project_relationships

logger = get_logger(__name__)

_Model = TypeVar("_Model")
_PROJECT_META_FIELDS = ("project_id", "FileSchemaVersion", "FileCreator", "FileWriter",
                        "created_at", "updated_at")
#: Stored only on a retired model (engiNIR 1.7.7); absent on an active one.
_RETIREMENT_FIELDS = ("retired_at", "retired_reason", "retired_enginir")
_MODEL_DISPLAY_FIELDS = ("cv_spec", "metrics")
#: Display data of a dataset: tolerated when missing or malformed (schema contract).
_DATASET_DISPLAY_FIELDS = ("relative_path", "label", "wavelength_table", "wavelength_table_id",
                           "sensor_name", "wavelength_unit_in_file")
#: A dataset's display orientation (engiNIR 1.9): missing or malformed read as not flipped.
_DATASET_FLIPS = ("flip_frames", "flip_rows")
#: A dataset's pixel size (engiNIR 1.10.1): missing or malformed read as not known.
_DATASET_PIXEL_SIZE = ("frame_size_mm", "row_size_mm")
#: Size and time of the data file; absent when not known (converted projects).
_DATASET_FILE = ("source_size_bytes", "source_modified_at")
_REFERENCE_FIELDS = ("dark_ref_source", "white_ref_source", "dark_ref_data",
                                 "white_ref_data", "black_level", "white_level")


@dataclass(slots=True)
class ProjectWorkspace:
    """All objects of one project, validated and keyed by stable id.

    Attributes
    ----------
    project_meta : dict
        ``project_id``, ``FileSchemaVersion``, ``FileCreator``, ``FileWriter``,
        ``created_at`` and ``updated_at``.
    datasets, reference_corrections, rois, targets, input_contracts, calibration_sets, models,
    predictions : dict
        Typed objects keyed by their id.
    active_reference_correction_ids : dict
        ``{dataset_id: reference_correction_id}`` of every dataset with reference corrections.
    target_assignments : dict
        ``{(roi_id, target_id): TargetAssignment}``.
    recipes : dict
        ``{recipe_id: recipe dict}`` (see :class:`~enginir.preprocessing.PreprocessingRecipe`).
    """

    project_meta: dict[str, Any]
    datasets: dict[str, DatasetRecord]
    active_reference_correction_ids: dict[str, str]
    reference_corrections: dict[str, ReferenceCorrection]
    rois: dict[str, TrainingROI]
    targets: dict[str, TargetDefinition]
    target_assignments: dict[tuple[str, str], TargetAssignment]
    recipes: dict[str, dict[str, Any]]
    input_contracts: dict[str, InputContract]
    calibration_sets: dict[str, CalibrationSet]
    models: dict[str, ModelRecord]
    predictions: dict[str, PredictionRun]


def hydrate_project_store(
    store: dict[str, Any],
    *,
    allow_stale_calibration_set_rois: bool = True,
) -> ProjectWorkspace:
    """Validate a raw project store and build the typed workspace.

    Parameters
    ----------
    store:
        Result of :func:`enginir.io.project_store.load_project_store`.
    allow_stale_calibration_set_rois:
        If ``True`` (default), calibration sets may reference deleted ROIs (with a
        warning), so that their models stay usable for prediction.

    Returns
    -------
    ProjectWorkspace

    Raises
    ------
    ValueError
        If an object misses required fields or has invalid values; the
        message names the object's location, e.g. ``/rois/roi_1``.
    ProjectRelationshipError
        If ids reference missing or foreign objects.

    Notes
    -----
    Unknown fields are ignored with a warning. Every dataset with
    reference corrections must name one of them as ``active_reference_correction_id``.
    """
    store = _known_fields(store, PROJECT_TOP_LEVEL_GROUPS, location="/")
    project_meta = validate_project_meta(
        _known_fields(store.get("project_meta", {}), _PROJECT_META_FIELDS,
                      location="/project_meta", required=_PROJECT_META_FIELDS),
        file_schema_version=FILE_SCHEMA_VERSION,
    )

    datasets: dict[str, DatasetRecord] = {}
    reference_corrections: dict[str, ReferenceCorrection] = {}
    active_reference_correction_ids: dict[str, str] = {}
    for dataset_id, payload in store.get("datasets", {}).items():
        location = f"/datasets/{dataset_id}"
        datasets[dataset_id] = _dataset_ref(location, payload, dataset_id)
        stored_reference_corrections = payload.get("reference_corrections", {})
        for reference_correction_id, reference_correction_payload in stored_reference_corrections.items():
            if reference_correction_id in reference_corrections:
                log_and_raise(
                    "Reference correction id '{}' of dataset '{}' is already used by dataset '{}'; "
                    "reference correction ids must be unique in a project",
                    reference_correction_id, dataset_id, reference_corrections[reference_correction_id].dataset_id,
                )
            reference_corrections[reference_correction_id] = _build(
                ReferenceCorrection, f"{location}/reference_corrections/{reference_correction_id}", reference_correction_payload,
                {"reference_correction_id": reference_correction_id, "dataset_id": dataset_id},
                optional=_REFERENCE_FIELDS,
            )
        if stored_reference_corrections or "active_reference_correction_id" in payload:
            active = payload.get("active_reference_correction_id")
            if not isinstance(active, str) or not active:
                log_and_raise("{} has reference corrections but no active_reference_correction_id", location)
            active_reference_correction_ids[dataset_id] = active

    targets = {
        target_id: _build(TargetDefinition, f"/targets/{target_id}", payload,
                          {"target_id": target_id}, optional=("classes",))
        for target_id, payload in store.get("targets", {}).items()
    }
    target_assignments = {
        (roi_id, target_id): _build(TargetAssignment, f"/target_assignments/{target_id}/{roi_id}",
                                    payload, {"roi_id": roi_id, "target_id": target_id})
        for target_id, assignments in store.get("target_assignments", {}).items()
        for roi_id, payload in assignments.items()
    }
    rois = {
        roi_id: _build(TrainingROI, f"/rois/{roi_id}", payload, {"roi_id": roi_id},
                       ignored={"spectra", "reference_spectra"},
                       optional=("sample", "excluded_reason"))
        for roi_id, payload in store.get("rois", {}).items()
    }
    recipes = {
        recipe_id: PreprocessingRecipe.from_dict(payload, location=f"/recipes/{recipe_id}")
        .to_dict()
        for recipe_id, payload in store.get("recipes", {}).items()
    }
    input_contracts = _build_all(InputContract, "input_contracts", "input_contract_id", store,
                                optional=("binning",))
    calibration_sets = _build_all(CalibrationSet, "calibration_sets", "calibration_set_id", store)
    # cv_spec and metrics are display data: tolerated when missing
    # (project-schema contract, Core and display data).
    models = _build_all(ModelRecord, "models", "model_id", store,
                            optional=("name",) + _MODEL_DISPLAY_FIELDS + _RETIREMENT_FIELDS)
    predictions = _build_all(PredictionRun, "predictions", "prediction_run_id", store)

    _check_executable_models(models, calibration_sets, recipes)
    validate_project_relationships(
        datasets=datasets,
        reference_corrections=reference_corrections,
        rois=rois,
        targets=targets,
        target_assignments=target_assignments.values(),
        active_reference_correction_ids=active_reference_correction_ids,
        recipes=recipes,
        input_contracts=input_contracts,
        calibration_sets=calibration_sets,
        models=models,
        predictions=predictions,
        allow_stale_calibration_set_rois=allow_stale_calibration_set_rois,
    )
    logger.info("Hydrated project: {} datasets, {} ROIs, {} models, {} predictions",
                len(datasets), len(rois), len(models), len(predictions))
    return ProjectWorkspace(
        project_meta=project_meta,
        datasets=datasets,
        active_reference_correction_ids=active_reference_correction_ids,
        reference_corrections=reference_corrections,
        rois=rois,
        targets=targets,
        target_assignments=target_assignments,
        recipes=recipes,
        input_contracts=input_contracts,
        calibration_sets=calibration_sets,
        models=models,
        predictions=predictions,
    )


def _check_executable_models(models: dict[str, ModelRecord], calibration_sets: dict[str, CalibrationSet],
                             recipes: dict[str, dict[str, Any]]) -> None:
    """Every model has its executable model, with the MSC/EMSC state its recipe needs.

    Core of the format (project-schema contract, Core and display data). The
    arrays are read lazily; prediction preflight checks them when they load.
    """
    for run_id, run in models.items():
        location = f"/models/{run_id}/artifact_refs/prediction_model"
        model = run.artifact_refs.get("prediction_model")
        if not isinstance(model, dict):
            log_and_raise("{} is missing: the model cannot be used", location)
        missing = [key for key in ("model_type", "n_components") if key not in model]
        if missing:
            log_and_raise("{} is missing required field(s): {}", location, missing)
        calibration_set = calibration_sets.get(run.calibration_set_id)
        recipe = None if calibration_set is None else recipes.get(calibration_set.preprocessing_recipe_id)
        steps = [step for step in ("msc", "emsc") if recipe and recipe.get(step)]
        state = model.get("preprocessing_state")
        if steps and not isinstance(state, dict):
            log_and_raise("{} has no preprocessing_state, which its MSC/EMSC recipe needs",
                          location)
        for step in steps:
            if not isinstance(state, dict) or not isinstance(state.get(step), dict):
                log_and_raise("{} has no fitted {} state in its preprocessing_state, which its "
                              "recipe needs", location, step.upper())


def _dataset_ref(location: str, payload: dict[str, Any], dataset_id: str) -> DatasetRecord:
    """A dataset; ``relative_path``, ``label`` and the wavelength table's name and id are
    display data: missing or malformed read as ``""``."""
    display = {}
    for key in _DATASET_DISPLAY_FIELDS:
        value = payload.get(key, "")
        if not isinstance(value, str):
            logger.warning("{}: {} {!r} is not text; it is ignored", location, key, value)
            value = ""
        display[key] = value
    if bool(display["wavelength_table"]) != bool(display["wavelength_table_id"]):
        logger.warning("{}: the wavelength table's name and id come together; {!r} and {!r} "
                       "are ignored", location, display["wavelength_table"],
                       display["wavelength_table_id"])
        display["wavelength_table"] = display["wavelength_table_id"] = ""
    flips = {}
    for key in _DATASET_FLIPS:
        value = payload.get(key, False)
        if not isinstance(value, (bool, np.bool_)):
            logger.warning("{}: {} {!r} is not a bool; the dataset is shown unflipped",
                           location, key, value)
            value = False
        flips[key] = bool(value)
    try:
        size = pixel_size(*(payload.get(key) for key in _DATASET_PIXEL_SIZE))
    except (TypeError, ValueError):
        logger.warning("{}: its pixel size is not usable; the dataset is shown in pixels", location)
        size = (0.0, 0.0)
    # binning is stored only when a dataset has one (engiNIR 1.7.5): absent means none
    return _build(DatasetRecord, location, {**payload, **display, **flips,
                                            **dict(zip(_DATASET_PIXEL_SIZE, size)),
                                            "binning": payload.get("binning", 1)},
                  {"dataset_id": dataset_id}, optional=_DATASET_FILE,
                  ignored={"reference_corrections", "active_reference_correction_id"})


def _build_all(
    cls: type[_Model], collection: str, id_field: str, store: dict[str, Any],
    *, optional: tuple[str, ...] = (),
) -> dict[str, _Model]:
    return {
        object_id: _build(cls, f"/{collection}/{object_id}", payload, {id_field: object_id},
                          optional=optional)
        for object_id, payload in store.get(collection, {}).items()
    }


def _build(
    cls: type[_Model],
    location: str,
    payload: dict[str, Any],
    ids: dict[str, str],
    *,
    optional: tuple[str, ...] = (),
    ignored: set[str] | frozenset[str] = frozenset(),
    strict: bool = False,
) -> _Model:
    """Construct ``cls`` from a stored payload; the ids come from the HDF5 path.

    Every dataclass field except ``ids`` and ``optional`` is required.
    Stored values are passed unchanged so that the class validates them. A
    stored id field is accepted when it repeats the path id and rejected when
    it contradicts it.
    """
    for name, value in ids.items():
        if name in payload and payload[name] != value:
            log_and_raise("{} stores {}={!r}, but its location gives {!r}", location, name,
                          payload[name], value)
    names = [field.name for field in fields(cls) if field.name not in ids]  # type: ignore[arg-type]
    values = _known_fields(payload, names, location=location,
                           required=[name for name in names if name not in optional],
                           ignored=set(ignored) | set(ids), strict=strict)
    try:
        return cls(**ids, **{name: values.get(name) for name in names})
    except (TypeError, ValueError) as exc:
        log_and_raise("Invalid {} at {}: {}", cls.__name__, location, exc, cause=exc)


def _known_fields(
    payload: Any,
    names: tuple[str, ...] | list[str],
    *,
    location: str,
    required: tuple[str, ...] | list[str] = (),
    ignored: set[str] | frozenset[str] = frozenset(),
    strict: bool = False,
) -> dict[str, Any]:
    """Return the entries of ``payload`` named in ``names``.

    Unknown entries are warned about and ignored, or rejected if ``strict``.
    """
    if not isinstance(payload, dict):
        log_and_raise("{} must be a group of fields, got {}", location, type(payload).__name__,
                      depth=2)
    missing = [name for name in required if name not in payload]
    if missing:
        log_and_raise("{} is missing required field(s): {}", location, missing, depth=2)
    unknown = sorted(set(payload) - set(names) - set(ignored))
    if unknown and strict:
        log_and_raise("{} has unknown field(s): {}", location, unknown, depth=2)
    if unknown:
        logger.warning("Ignoring unknown field(s) at {}: {}", location, unknown)
    return {key: value for key, value in payload.items() if key in names}


_WRITABLE_MODELS: dict[str, type] = {
    "DatasetRecord": DatasetRecord,
    "ReferenceCorrection": ReferenceCorrection,
    "TargetDefinition": TargetDefinition,
    "TargetAssignment": TargetAssignment,
    "TrainingROI": TrainingROI,
    "InputContract": InputContract,
    "CalibrationSet": CalibrationSet,
    "ModelRecord": ModelRecord,
    "PredictionRun": PredictionRun,
}
_WRITE_OPTIONS: dict[str, dict[str, Any]] = {
    "DatasetRecord": {"ignored": {"reference_corrections", "active_reference_correction_id"},
                      "optional": (*_DATASET_DISPLAY_FIELDS, *_DATASET_FLIPS,
                                   *_DATASET_PIXEL_SIZE, *_DATASET_FILE, "binning")},
    "ReferenceCorrection": {"optional": _REFERENCE_FIELDS},
    "TrainingROI": {"ignored": {"spectra", "reference_spectra"},
                    "optional": ("sample", "excluded_reason")},
    "TargetDefinition": {"optional": ("classes",)},
    "ModelRecord": {"optional": ("name", *_RETIREMENT_FIELDS)},
    "InputContract": {"optional": ("binning",)},
}


def validate_object_payload(label: str, location: str, payload: dict[str, Any],
                            ids: dict[str, str]) -> None:
    """Check a payload about to be written exactly as hydration will read it back.

    Used by the :mod:`enginir.io.project_store` writers so that a direct
    library write cannot store an object the project would refuse to open.
    Unlike hydration, unknown fields are rejected rather than ignored.
    """
    _build(_WRITABLE_MODELS[label], location, payload, ids, strict=True,
           **_WRITE_OPTIONS.get(label, {}))


__all__ = ["ProjectWorkspace", "hydrate_project_store", "validate_object_payload"]

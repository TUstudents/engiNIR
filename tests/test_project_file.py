"""The project file: HDF5 layout, the strict core and tolerant display data, immutable stable objects (project-schema contract)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import h5py
from loguru import logger
import numpy as np
import pytest
from enginir import PreprocessingRecipe, Project
from enginir.io.project_store import (
    load_roi_spectra_batch,
    create_project,
    discard_prediction_run_artifacts,
    load_audit_trail,
    finalize_prediction_run_artifacts,
    initialize_prediction_run_artifacts,
    iter_roi_reference_spectra,
    load_prediction_run_artifact_refs,
    load_prediction_spatial_map_preview,
    load_project_store,
    open_prediction_run_artifact_writer,
    save_reference_correction,
    save_dataset_ref,
    save_model,
    save_prediction_run,
    save_preprocessing_recipe,
    save_calibration_set,
    save_input_contract,
    save_target_assignment,
    save_target_definition,
    save_training_roi,
)
from enginir.project import FitSpec, hydrate_project_store
from enginir.project._models import software_versions
from tests._project_payloads import projection_payload, recipe_payload
from tests._tables import check_all
from tests._scans import every_stored_object_project, labelled_project, tray_project


# -- Contract tests for the v3 HDF5 project API and model artifact serializers ---------


@pytest.fixture()
def rng():
    return np.random.RandomState(42)


@pytest.fixture()
def project_path(tmp_path):
    return str(tmp_path / "project.h5")


@pytest.fixture()
def wavelengths():
    return np.linspace(900, 1700, 50, dtype=np.float32)


@pytest.fixture()
def regression_data(rng, wavelengths):
    X = rng.randn(40, wavelengths.shape[0])
    y = rng.randn(40)
    return X, wavelengths, y


@pytest.fixture()
def classification_data(rng, wavelengths):
    n_per_class = 20
    X = np.vstack([rng.randn(n_per_class, wavelengths.shape[0]) + 2 * idx for idx in range(3)])
    y = np.array(["A"] * n_per_class + ["B"] * n_per_class + ["C"] * n_per_class)
    return X, wavelengths, y


def _seed_dataset_context(
    path: str, wavelengths: np.ndarray, *, source_file: str = "/data/cube.eiff"
) -> None:
    save_dataset_ref(
        path,
        "dataset_1",
        {
            "source_path": source_file,
            "source_format": "eiff",
            "source_modality": "nir_hsi",
            "cube_shape": (20, 15, len(wavelengths)),
            "n_bands": len(wavelengths),
            "wavelengths": wavelengths,
            "wavelength_unit": "nm",
            "loader_metadata": {},
            "import_timestamp": "2026-03-28T10:00:00+00:00",
        },
    )
    save_reference_correction(
        path,
        "dataset_1",
        "cal_1",
        {
            "mode": "raw_dn",
            "dark_ref_source": None,
            "white_ref_source": None,
            "dark_ref_data": None,
            "white_ref_data": None,
            "black_level": None,
            "white_level": None,
            "output_signal_unit": "DN",
            "created_at": "2026-03-28T10:00:00+00:00",
        },
    )


def _roi_payload(
    wavelengths: np.ndarray,
    *,
    name: str,
    source_file: str = "/data/cube.eiff",
    n_pixels: int,
) -> dict:
    return {
        "dataset_id": "dataset_1",
        "reference_correction_id": "cal_1",
        "name": name,
        "wavelengths": wavelengths,
        "wavelength_unit": "nm",
        "source_file": source_file,
        "role": "calibration",
        "spatial_bounds": (0, n_pixels - 1, 0, 0),  # a rectangle of n_pixels
        "n_pixels": n_pixels,
        "created_at": "2026-03-28T10:00:00+00:00",
        "provenance": {
            "dataset_id": "dataset_1",
            "reference_correction_id": "cal_1",
            "signal_unit": "DN",
            "preview_recipe_summary": "none",
            "created_at": "2026-03-28T10:00:00+00:00",
        },
    }


def test_v3_project_store_round_trip_and_skip_flags(project_path, rng, wavelengths):
    create_project(project_path)
    _seed_dataset_context(project_path, wavelengths, source_file="/data/train_a.eiff")

    save_target_definition(
        project_path,
        "target_moisture",
        {
            "name": "moisture",
            "unit": "% w/w",
            "value_type": "float",
            "missing_value_policy": "allowed",
            "created_at": "2026-04-02T10:02:00+00:00",
        },
    )
    save_preprocessing_recipe(
        project_path,
        "recipe_1",
        recipe_payload(filter="sg_d1", snv=True),
    )
    save_input_contract(
        project_path,
        "input_contract_1",
        {
            "input_format": "eiff",
            "source_modality": "nir_hsi",
            "required_signal_unit": "Absorbance",
            "required_correction_mode": "dark_white_reference",
            "requires_dark_ref": True,
            "requires_white_ref": True,
            "corrected_input_allowed": False,
            "n_bands": len(wavelengths),
            "wavelengths": wavelengths,
            "wavelength_unit": "nm",
            "wavelength_tolerance_nm": 0.0,
            "band_mapping_policy": "exact",
            "output_dtype": "float32",
            "created_at": "2026-04-02T10:04:00+00:00",
        },
    )

    spectra = rng.randint(0, 4095, (12, len(wavelengths))).astype(np.uint16)
    dark_refs = np.zeros((1, spectra.shape[1]), dtype=np.float32)
    white_refs = np.full((1, spectra.shape[1]), 4095.0, dtype=np.float32)
    save_training_roi(
        project_path,
        "roi_1",
        _roi_payload(wavelengths, name="ROI 1", n_pixels=12),
        spectra,
        dark_ref_spectra=dark_refs,
        white_ref_spectra=white_refs,
    )
    save_target_assignment(
        project_path,
        "target_moisture",
        "roi_1",
        {"value": 12.3, "assigned_at": "2026-04-02T10:06:00+00:00"},
    )
    save_calibration_set(
        project_path,
        "calibration_set_1",
        {
            "roi_ids": ["roi_1"],
            "target_id": "target_moisture",
            "observation_unit": "pixel",
            "target_level": "roi",
            "grouping_unit": "roi",
            "validation_unit": "roi",
            "weighting_policy": "per_pixel_unweighted",
            "reporting_level": "roi",
            "roi_aggregation": "mean",
            "preprocessing_recipe_id": "recipe_1",
            "dataset_ids": ["dataset_1"],
            "created_at": "2026-04-02T10:07:00+00:00",
        },
    )
    save_model(
        project_path,
        "model_1",
        {
            "calibration_set_id": "calibration_set_1",
            "input_contract_id": "input_contract_1",
            "model_type": "PLS",
            "fit_spec": FitSpec(groups=(0,)).to_dict(),
            "software": software_versions(),
            "hyperparameters": {"n_components": 3},
            "cv_spec": {"type": "GroupKFold", "n_splits": 5},
            "metrics": {"rmsecv": 1.23},
            "artifact_refs": {
                "prediction_model": {
                    "n_components": 1,
                    "model_type": "PLSRegression",
                    "coef_": np.ones(50, dtype=np.float32),
                    "intercept_": 0.0,
                    "x_mean_": np.zeros(50, dtype=np.float32),
                    "x_std_": np.ones(50, dtype=np.float32),
                    "y_mean_": np.zeros(1, dtype=np.float32),
                    "y_std_": np.ones(1, dtype=np.float32),
                    "wavelengths": wavelengths,
                    "wavelength_unit": "nm",
                    "target_names": ["moisture"],
                    **projection_payload(50),
                },
                "cv_outputs": {
                    "roi_ids": np.array(["roi_1", "roi_2"], dtype=object),
                    "y_true_roi": np.array([1.0, 2.0], dtype=np.float32),
                    "y_pred_roi": np.array([1.1, 1.9], dtype=np.float32),
                },
            },
            "created_at": "2026-04-02T10:08:00+00:00",
        },
    )
    save_prediction_run(
        project_path,
        "prediction_run_1",
        {
            "dataset_id": "dataset_1",
            "reference_correction_id": "cal_1",
            "model_id": "model_1",
            "input_contract_id": "input_contract_1",
            "preprocessing_recipe_id": "recipe_1",
            "artifact_refs": {
                "source_path": "/data/predict.eiff",
                "y_pred": np.array([11.9, 12.1], dtype=np.float32),
                "spatial_map": np.array([[11.9, 12.1]], dtype=np.float32),
            },
            "created_at": "2026-04-02T10:09:00+00:00",
        },
    )

    full_store = load_project_store(
        project_path,
        include_roi_spectra=True,
        include_artifact_arrays=True,
    )
    trimmed_store = load_project_store(project_path)

    meta = full_store["project_meta"]
    assert meta["FileSchemaVersion"] == "enginir-2.0"
    assert meta["FileCreator"].startswith("engiNIR ") and meta["FileWriter"].startswith("engiNIR ")
    assert "schema_version" not in meta
    assert full_store["datasets"]["dataset_1"]["active_reference_correction_id"] == "cal_1"
    assert full_store["targets"]["target_moisture"]["name"] == "moisture"
    assert full_store["recipes"]["recipe_1"]["filter"] == "sg_d1"
    np.testing.assert_array_equal(full_store["rois"]["roi_1"]["spectra"], spectra)
    np.testing.assert_allclose(full_store["rois"]["roi_1"]["reference_spectra"]["dark"], dark_refs)
    np.testing.assert_allclose(full_store["rois"]["roi_1"]["reference_spectra"]["white"], white_refs)
    assert "spectra" not in trimmed_store["rois"]["roi_1"]
    assert trimmed_store["rois"]["roi_1"].get("reference_spectra") == {}
    loaded_refs = dict(iter_roi_reference_spectra(project_path, ["roi_1"]))
    assert loaded_refs["roi_1"] is not None
    loaded_dark, loaded_white = loaded_refs["roi_1"]
    np.testing.assert_allclose(loaded_dark, dark_refs)
    np.testing.assert_allclose(loaded_white, white_refs)
    assert full_store["calibration_sets"]["calibration_set_1"]["observation_unit"] == "pixel"
    assert full_store["models"]["model_1"]["metrics"]["rmsecv"] == pytest.approx(1.23)
    np.testing.assert_allclose(
        full_store["predictions"]["prediction_run_1"]["artifact_refs"]["y_pred"],
        np.array([11.9, 12.1], dtype=np.float32),
    )

    assert "spectra" not in trimmed_store["rois"]["roi_1"]
    assert trimmed_store["models"]["model_1"]["artifact_refs"]["cv_outputs"] == {}
    assert (
        trimmed_store["predictions"]["prediction_run_1"]["artifact_refs"]["source_path"]
        == "/data/predict.eiff"
    )
    assert "y_pred" not in trimmed_store["predictions"]["prediction_run_1"]["artifact_refs"]

    workspace = hydrate_project_store(trimmed_store)
    assert workspace.datasets["dataset_1"].n_bands == len(wavelengths)
    assert workspace.rois["roi_1"].spectra_storage_key == "/rois/roi_1/spectra"
    assert workspace.models["model_1"].model_type == "PLS"
    assert workspace.predictions["prediction_run_1"].dataset_id == "dataset_1"

    trimmed_store["datasets"]["dataset_1"]["legacy_label"] = "ignored"
    trimmed_store["datasets"]["dataset_1"]["loader_metadata"]["sensor_extension"] = "kept"
    messages: list[str] = []
    sink_id = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        workspace_with_extra = hydrate_project_store(trimmed_store)
    finally:
        logger.remove(sink_id)
    assert not hasattr(workspace_with_extra.datasets["dataset_1"], "legacy_label")
    assert (
        workspace_with_extra.datasets["dataset_1"].loader_metadata["sensor_extension"]
        == "kept"
    )
    assert any(
        "/datasets/dataset_1" in message and "legacy_label" in message
        for message in messages
    )

    invalid_dataset = dict(trimmed_store["datasets"]["dataset_1"])
    del invalid_dataset["source_modality"]
    invalid_store = dict(trimmed_store)
    invalid_store["datasets"] = {"dataset_1": invalid_dataset}
    with pytest.raises(
        ValueError,
        match=r"/datasets/dataset_1.*source_modality",
    ):
        hydrate_project_store(invalid_store)


def test_incremental_prediction_artifacts_are_staged_then_moved(project_path, wavelengths):
    """Project-schema contract §7: a staged run lives under /staging until it is finalized;
    the project opens meanwhile (with a warning), and /predictions holds only complete runs."""
    create_project(project_path)
    _seed_dataset_context(project_path, wavelengths)  # a stored prediction needs its dataset
    payload = {
        "dataset_id": "dataset_1",
        "reference_correction_id": "cal_1",
        "model_id": "model_1",
        "input_contract_id": "input_contract_1",
        "preprocessing_recipe_id": "recipe_1",
        "artifact_refs": {
            "source_path": "/data/predict.eiff",
            "chunk_size": 1,
            "n_chunks": 2,
            "prediction_shape": (4,),
            "spatial_shape": (2, 2),
            "spatial_map_shape": (2, 2),
            "output_dtype": "float32",
        },
        "created_at": "2026-04-02T10:09:00+00:00",
    }

    initialize_prediction_run_artifacts(project_path, "prediction_stream", payload,
                                        y_pred_shape=(4,))
    with open_prediction_run_artifact_writer(project_path, "prediction_stream") as writer:
        writer.write_chunk(row_start=0, y_pred_chunk=np.array([1.0, 2.0], dtype=np.float32))

    store = load_project_store(project_path)  # opens while the run is staged
    assert "prediction_stream" not in store["predictions"]
    with h5py.File(project_path, "r") as handle:
        assert "staging/prediction_stream" in handle

    with open_prediction_run_artifact_writer(project_path, "prediction_stream") as writer:
        writer.write_chunk(row_start=2, y_pred_chunk=np.array([3.0, 4.0], dtype=np.float32))
    finalize_prediction_run_artifacts(
        project_path,
        "prediction_stream",
        {"completed_chunks": 2, "clip_low_count": 0, "clip_high_count": 1},
    )
    with h5py.File(project_path, "r") as handle:
        assert "staging" not in handle, "an empty staging group is removed"

    artifact_refs = load_project_store(project_path)["predictions"]["prediction_stream"][
        "artifact_refs"]
    assert "artifact_write_status" not in artifact_refs
    assert artifact_refs["completed_chunks"] == 2
    assert "y_pred" not in artifact_refs

    selected_refs = load_prediction_run_artifact_refs(project_path, "prediction_stream",
                                                      keys=("spatial_map",))
    np.testing.assert_allclose(selected_refs["spatial_map"],
                               np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    np.testing.assert_allclose(
        load_prediction_spatial_map_preview(project_path, "prediction_stream", max_pixels=1),
        np.array([[1.0]], dtype=np.float32),
    )
    all_refs = load_prediction_run_artifact_refs(project_path, "prediction_stream")
    np.testing.assert_allclose(all_refs["y_pred"], np.array([1.0, 2.0, 3.0, 4.0]))

    discard_prediction_run_artifacts(project_path, "prediction_stream")  # only touches /staging
    assert "prediction_stream" in load_project_store(project_path)["predictions"]
    with pytest.raises(ValueError, match="already exists"):
        initialize_prediction_run_artifacts(project_path, "prediction_stream", {},
                                            y_pred_shape=(4,))


def test_a_staged_prediction_with_rows_missing_is_not_finalized(project_path, wavelengths):
    """Two rows of 72 written: finalize refuses, the run stays staged, the project opens."""
    create_project(project_path)
    _seed_dataset_context(project_path, wavelengths)  # a stored prediction needs its dataset
    payload = {"dataset_id": "dataset_1", "reference_correction_id": "cal_1",
               "model_id": "model_1", "input_contract_id": "input_contract_1",
               "preprocessing_recipe_id": "recipe_1",
               "artifact_refs": {"spatial_map_shape": (18, 4)},
               "created_at": "2026-04-02T10:09:00+00:00"}
    initialize_prediction_run_artifacts(project_path, "partial", payload, y_pred_shape=(72,))
    with open_prediction_run_artifact_writer(project_path, "partial") as writer:
        writer.write_chunk(row_start=0, y_pred_chunk=np.array([1.0], dtype=np.float32))
        writer.write_chunk(row_start=1, y_pred_chunk=np.array([2.0], dtype=np.float32))
        assert "rows_written" not in writer.y_dataset.attrs, "counted in memory, not per chunk"
    with h5py.File(project_path, "r") as handle:
        assert handle["staging/partial/artifact_refs/y_pred"].attrs["rows_written"] == 2
    with pytest.raises(ValueError, match="2 of its 72 rows written"):
        finalize_prediction_run_artifacts(project_path, "partial", {})
    store = load_project_store(project_path)
    assert "partial" not in store["predictions"]
    with h5py.File(project_path, "r") as handle:
        assert "staging/partial" in handle


def test_hydration_rejects_calibration_id_collision_across_datasets(project_path, wavelengths):
    create_project(project_path)
    _seed_dataset_context(project_path, wavelengths)
    save_dataset_ref(
        project_path,
        "dataset_2",
        {
            "source_path": "/data/other.eiff",
            "source_format": "eiff",
            "source_modality": "nir_hsi",
            "cube_shape": (10, 8, len(wavelengths)),
            "n_bands": len(wavelengths),
            "wavelengths": wavelengths,
            "wavelength_unit": "nm",
            "loader_metadata": {},
            "import_timestamp": "2026-03-28T11:00:00+00:00",
        },
    )
    raw = {"mode": "raw_dn", "output_signal_unit": "DN",
           "created_at": "2026-03-28T11:01:00+00:00"}
    # The writer refuses the id of another dataset's reference correction ...
    with pytest.raises(ValueError, match="already belongs to dataset 'dataset_1'"):
        save_reference_correction(project_path, "dataset_2", "cal_1", raw)
    hydrate_project_store(load_project_store(project_path))

    # ... and the reader refuses a file that has one anyway.
    with h5py.File(project_path, "r+") as handle:
        group = handle["datasets/dataset_2"].create_group("reference_corrections")
        handle.copy(handle["datasets/dataset_1/reference_corrections/cal_1"], group, "cal_1")
        handle["datasets/dataset_2"].attrs["active_reference_correction_id"] = "cal_1"
    with pytest.raises(ValueError, match="is already used by dataset"):
        hydrate_project_store(load_project_store(project_path))


def test_a_crash_while_staging_leaves_a_project_that_opens(project_path, wavelengths):
    """Fault case of contract §7: the writer dies between initialize and finalize. The project
    still opens, the run is not in /predictions, and discard_staged_predictions removes it
    (as a write)."""
    from enginir.io import discard_staged_predictions

    create_project(project_path)
    _seed_dataset_context(project_path, wavelengths)
    initialize_prediction_run_artifacts(project_path, "crashed", {"dataset_id": "dataset_1"},
                                        y_pred_shape=(2,))
    # ... no finalize: the process died here.
    store = load_project_store(project_path)
    assert "crashed" not in store["predictions"]
    with pytest.raises(ValueError, match="already exists"):
        initialize_prediction_run_artifacts(project_path, "crashed", {}, y_pred_shape=(2,))
    writer_before = store["project_meta"]["updated_at"]

    assert discard_staged_predictions(project_path) == ["crashed"]
    with h5py.File(project_path, "r") as handle:
        assert "staging" not in handle
    assert load_project_store(project_path)["project_meta"]["updated_at"] > writer_before
    assert discard_staged_predictions(project_path) == []


def test_save_recipe_enforces_current_schema_and_discards_extras(tmp_path):
    path = str(tmp_path / "recipe_schema.h5")
    create_project(path)
    payload = recipe_payload(snv=True, created_at="2026-01-01T00:00:00+00:00")
    messages: list[str] = []
    sink_id = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        save_preprocessing_recipe(path, "recipe_1", payload)
    finally:
        logger.remove(sink_id)

    saved = load_project_store(path)["recipes"]["recipe_1"]
    assert set(saved) == set(recipe_payload())
    assert saved["bands_keep"].shape == (0, 2), "empty band ranges are a (0, 2) dataset"
    assert PreprocessingRecipe.from_dict(saved) == PreprocessingRecipe.from_dict(
        recipe_payload(snv=True))
    assert any("/recipes/recipe_1" in message and "created_at" in message for message in messages)

    incomplete = recipe_payload()
    del incomplete["msc"]
    with pytest.raises(ValueError, match=r"/recipes/incomplete.*msc"):
        save_preprocessing_recipe(path, "incomplete", incomplete)
    with h5py.File(path, "r") as handle:
        assert "incomplete" not in handle["recipes"]

    save_preprocessing_recipe(path, "recipe_1", recipe_payload(snv=True))
    with pytest.raises(ValueError, match="Refusing to overwrite PreprocessingRecipe"):
        save_preprocessing_recipe(path, "recipe_1", recipe_payload(msc=True))
    assert PreprocessingRecipe.from_dict(load_project_store(path)["recipes"]["recipe_1"]) \
        == PreprocessingRecipe.from_dict(recipe_payload(snv=True))


def test_stored_objects_never_change_except_their_labels(project_path, wavelengths):
    """Stable ids: an identical re-save is a no-op, a label may change, any other content
    is refused (project-schema contract §5). NaN counts as content like any value."""
    create_project(project_path)
    _seed_dataset_context(project_path, wavelengths)
    _seed_dataset_context(project_path, wavelengths)  # identical: a no-op

    stored = load_project_store(project_path)["datasets"]["dataset_1"]["reference_corrections"][
        "cal_1"]
    payload = dict(stored)
    save_reference_correction(project_path, "dataset_1", "cal_1", payload)
    with pytest.raises(ValueError, match="Refusing to overwrite reference correction"):
        save_reference_correction(project_path, "dataset_1", "cal_1",
                                  {**payload, "created_at": "2026-03-29T00:00:00+00:00"})
    with pytest.raises(KeyError, match="dataset 'dataset_9' is not in"):
        save_reference_correction(project_path, "dataset_9", "cal_9", payload)

    target = {"name": "moisture", "unit": "%", "value_type": "float",
              "missing_value_policy": "allowed", "created_at": "2026-04-02T10:00:00+00:00"}
    save_target_definition(project_path, "target_imm", target)
    save_target_definition(project_path, "target_imm", dict(target))
    save_target_definition(project_path, "target_imm", {**target, "name": "renamed"})
    with pytest.raises(ValueError, match="Refusing to overwrite TargetDefinition"):
        save_target_definition(project_path, "target_imm", {**target, "unit": "mg"})

    spectra = np.arange(2 * len(wavelengths), dtype=np.uint16).reshape(2, len(wavelengths))
    save_training_roi(project_path, "roi_imm", _roi_payload(wavelengths, name="A", n_pixels=2),
                      spectra)
    save_training_roi(project_path, "roi_imm",
                      _roi_payload(wavelengths, name="Renamed", n_pixels=2), spectra)
    with pytest.raises(ValueError, match="Refusing to overwrite TrainingROI"):
        save_training_roi(project_path, "roi_imm",
                          _roi_payload(wavelengths, name="Renamed", n_pixels=2), spectra + 1)

    run = {"calibration_set_id": "s", "input_contract_id": "d", "model_type": "PLS",
           "hyperparameters": {"n_components": 1}, "cv_spec": {"type": "KFold"},
           "metrics": {"rmsecv": np.nan}, "artifact_refs": {},
           "fit_spec": FitSpec().to_dict(), "software": software_versions(),
           "created_at": "2026-01-01T00:00:00+00:00"}
    with pytest.raises(ValueError, match="refers to calibration_set_id"):
        save_model(project_path, "run_1", run)  # its calibration set is not stored
    with h5py.File(project_path, "r+") as f:  # stand-ins: only their ids are looked up
        f["calibration_sets"].create_group("s")
        f["input_contracts"].create_group("d")
    save_model(project_path, "run_1", run)
    save_model(project_path, "run_1", run)
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        save_model(project_path, "run_1", {**run, "metrics": {"rmsecv": 0.0}})

    store = load_project_store(project_path)
    assert store["targets"]["target_imm"]["name"] == "renamed"
    assert store["rois"]["roi_imm"]["name"] == "Renamed"


def test_failed_object_serialization_preserves_previous_group(tmp_path, monkeypatch):
    path = str(tmp_path / "atomic_object_write.h5")
    create_project(path)
    original = {
        "name": "moisture",
        "unit": "%",
        "value_type": "float",
        "missing_value_policy": "allowed",
        "created_at": "2026-04-02T10:00:00+00:00",
    }
    save_target_definition(path, "target_1", original)

    import enginir.io.project_store as store

    def write_then_fail(group, payload, compression):
        group.attrs["name"] = "partial"
        raise TypeError("cannot serialize")

    with monkeypatch.context() as patch:
        patch.setattr(store, "write_mapping", write_then_fail)
        with pytest.raises(TypeError):
            save_target_definition(path, "target_2", {**original, "name": "water"})
    with h5py.File(path, "r") as handle:
        assert "target_2" not in handle["targets"]
        assert not any(name.startswith("__enginir_write_") for name in handle)

    assert load_project_store(path)["targets"]["target_1"] == original
    with h5py.File(path, "r") as handle:
        assert not any(name.startswith("__enginir_write_") for name in handle)


def test_save_training_roi_rejects_metadata_spectra_mismatch(project_path, wavelengths):
    create_project(project_path)
    _seed_dataset_context(project_path, wavelengths)
    spectra = np.zeros((3, len(wavelengths)), dtype=np.uint16)

    with pytest.raises(ValueError, match="n_pixels=2 does not match 3 spectra rows"):
        save_training_roi(
            project_path,
            "roi_bad_pixels",
            _roi_payload(wavelengths, name="X", n_pixels=2),
            spectra,
        )
    with pytest.raises(ValueError, match="wavelengths shape"):
        save_training_roi(
            project_path,
            "roi_bad_bands",
            _roi_payload(wavelengths[:-1], name="X", n_pixels=3),
            spectra,
        )
    with h5py.File(project_path, "r") as handle:
        assert "roi_bad_pixels" not in handle["rois"]
        assert "roi_bad_bands" not in handle["rois"]


def test_load_project_store_rejects_corrupt_roi_arrays(project_path, wavelengths):
    create_project(project_path)
    _seed_dataset_context(project_path, wavelengths)
    save_training_roi(
        project_path,
        "roi_1",
        _roi_payload(wavelengths, name="A", n_pixels=2),
        np.zeros((2, len(wavelengths)), dtype=np.uint16),
    )

    with h5py.File(project_path, "r+") as handle:
        handle["rois/roi_1"].attrs["n_pixels"] = 5
    with pytest.raises(ValueError, match="n_pixels=5 does not match 2 stored rows"):
        load_project_store(project_path)

    with h5py.File(project_path, "r+") as handle:
        handle["rois/roi_1"].attrs["n_pixels"] = 2
        refs = handle["rois/roi_1"].create_group("reference_spectra")
        refs.create_dataset("dark", data=np.zeros((1, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="reference_spectra/dark shape"):
        load_project_store(project_path)


def test_current_project_ignores_legacy_extras_at_root_and_roi(tmp_path, wavelengths):
    path = str(tmp_path / "legacy_extras.h5")
    create_project(path)
    _seed_dataset_context(path, wavelengths)
    save_training_roi(
        path,
        "roi_1",
        _roi_payload(wavelengths, name="ROI 1", n_pixels=2),
        np.zeros((2, len(wavelengths)), dtype=np.uint16),
    )
    with h5py.File(path, "a") as handle:
        handle.create_group("calibration")
        handle["rois/roi_1"].attrs["y_value"] = 1.0

    messages: list[str] = []
    sink_id = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        workspace = hydrate_project_store(load_project_store(path))
    finally:
        logger.remove(sink_id)

    assert "roi_1" in workspace.rois
    assert not hasattr(workspace.rois["roi_1"], "y_value")
    assert any("top-level" in message and "calibration" in message for message in messages)
    assert any("/rois/roi_1" in message and "y_value" in message for message in messages)


def test_updated_at_changes_only_after_a_successful_write(project_path, monkeypatch):
    import enginir.io.project_store as store

    monkeypatch.setattr(store, "_now_iso", lambda: "2026-01-01T00:00:00+00:00")
    create_project(project_path)
    target = {"name": "moisture", "unit": "%", "value_type": "float",
              "missing_value_policy": "allowed", "created_at": "2026-01-01T00:00:00+00:00"}

    monkeypatch.setattr(store, "_now_iso", lambda: "2026-02-02T00:00:00+00:00")
    with monkeypatch.context() as patch:
        patch.setattr(store, "write_mapping", lambda *args: (_ for _ in ()).throw(TypeError()))
        with pytest.raises(TypeError):
            save_target_definition(project_path, "target_1", target)
    meta = load_project_store(project_path)["project_meta"]
    assert meta["updated_at"] == "2026-01-01T00:00:00+00:00"

    save_target_definition(project_path, "target_1", target)
    meta = load_project_store(project_path)["project_meta"]
    assert meta["created_at"] == "2026-01-01T00:00:00+00:00"
    assert meta["updated_at"] == "2026-02-02T00:00:00+00:00"


@pytest.mark.parametrize(
    ("change", "message"),
    [({"created_at": "yesterday"}, "ISO 8601"), ({"colour": "red"}, "unknown field"),
     ({"unit": None}, "unit must be a string")],
)
def test_writers_refuse_payloads_that_hydration_would_reject(project_path, change, message):
    """G03: direct writes are validated by the typed models before anything is stored."""
    create_project(project_path)
    target = {"name": "moisture", "unit": "%", "value_type": "float",
              "missing_value_policy": "allowed", "created_at": "2026-01-01T00:00:00+00:00"}

    with pytest.raises(ValueError, match=message):
        save_target_definition(project_path, "target_1", {**target, **change})

    assert load_project_store(project_path)["targets"] == {}


def test_child_object_writers_validate_too(project_path, wavelengths):
    from enginir.io.project_store import save_reference_correction, save_target_assignment

    create_project(project_path)
    _seed_dataset_context(project_path, wavelengths, source_file="/data/a.eiff")

    with pytest.raises(ValueError, match="mode"):
        save_reference_correction(project_path, "dataset_1", "cal_x", {
            "mode": "guess", "output_signal_unit": "Reflectance",
            "created_at": "2026-01-01T00:00:00+00:00"})
    with pytest.raises(ValueError, match="assigned_at"):
        save_target_assignment(project_path, "target_1", "roi_1",
                               {"value": 1.0, "assigned_at": "now"})

    store = load_project_store(project_path)
    assert "cal_x" not in store["datasets"]["dataset_1"]["reference_corrections"]
    assert "roi_1" not in store["target_assignments"].get("target_1", {})


# -- The project file format ``enginir-2.0``: a strict core and tolerant display data ----


#: Core fields of the format, as HDF5 paths: ``group@attribute`` or a
#: dataset/group path. Placeholders are filled with the ids of the project.
CORE_FIELDS = (
    "project_meta@project_id",
    "project_meta@FileSchemaVersion",
    "project_meta@FileCreator",
    "project_meta@FileWriter",
    "project_meta@created_at",
    "project_meta@updated_at",
    *(f"datasets/{{dataset}}@{name}" for name in (
        "source_path", "source_format", "source_modality", "cube_shape", "n_bands",
        "import_timestamp", "active_reference_correction_id")),
    "datasets/{dataset}/wavelengths",
    "datasets/{dataset}/loader_metadata",
    *(f"datasets/{{dataset}}/reference_corrections/{{reference_correction}}@{name}" for name in (
        "mode", "output_signal_unit", "created_at")),
    *(f"rois/{{roi}}@{name}" for name in (
        "dataset_id", "reference_correction_id", "name", "n_pixels", "created_at", "spatial_bounds",
        "source_file", "role")),
    "rois/{roi}/wavelengths",
    "rois/{roi}/spectra",
    "rois/{roi}/provenance",
    *(f"targets/{{target}}@{name}" for name in (
        "name", "unit", "value_type", "missing_value_policy", "created_at")),
    "target_assignments/{target}/{roi}@value",
    "target_assignments/{target}/{roi}@assigned_at",
    *(f"recipes/{{recipe}}@{name}" for name in (
        "filter", "sg_window", "sg_polyorder", "snv", "msc", "emsc", "detrend",
        "detrend_order", "sg_edges", "asls", "asls_lambda", "asls_p", "asls_iterations")),
    "recipes/{recipe}/bands_keep",
    "recipes/{recipe}/bands_exclude",
    *(f"input_contracts/{{input_contract}}@{name}" for name in (
        "input_format", "source_modality", "required_signal_unit", "required_correction_mode",
        "requires_dark_ref", "requires_white_ref", "corrected_input_allowed", "n_bands",
        "wavelength_tolerance_nm", "band_mapping_policy", "output_dtype", "created_at")),
    "input_contracts/{input_contract}/wavelengths",
    *(f"calibration_sets/{{calibration_set}}@{name}" for name in (
        "target_id", "observation_unit", "target_level", "grouping_unit", "validation_unit",
        "weighting_policy", "reporting_level", "roi_aggregation", "preprocessing_recipe_id",
        "created_at")),
    "calibration_sets/{calibration_set}/roi_ids",
    "calibration_sets/{calibration_set}/dataset_ids",
    *(f"models/{{model}}@{name}" for name in (
        "calibration_set_id", "input_contract_id", "model_type", "created_at")),
    "models/{model}/hyperparameters",
    "models/{model}/fit_spec",
    "models/{model}/software",
    *(f"models/{{model}}/software@{package}"
      for package in ("enginir", "numpy", "scipy", "scikit-learn")),
    "models/{model}/artifact_refs",
    "models/{model}/artifact_refs/prediction_model",
    "models/{model}/artifact_refs/prediction_model@model_type",
    "models/{model}/artifact_refs/prediction_model@n_components",
    # the limits in use, SIMCA's 0.95 level (since format enginir-1.7)
    "models/{model}/artifact_refs/prediction_model@dcrit_095",
    "models/{model}/artifact_refs/prediction_model@t2_crit_095",
)


#: Display data: removing it never stops the project from opening.
DISPLAY_FIELDS = (
    "models/{model}/metrics",
    "models/{model}/cv_spec",
    "models/{model}/artifact_refs/prediction_model@dcrit_099",
    "models/{model}/artifact_refs/prediction_model@t2_crit_099",
)


@pytest.fixture(scope="module")
def complete_project(tmp_path_factory):
    """One complete project (dataset, ROIs, target values, a fitted model) and its ids."""
    tmp_path = tmp_path_factory.mktemp("format")
    project, _scan = labelled_project(tmp_path)
    model = project.fit("API", recipe=PreprocessingRecipe(snv=True), n_components=2)
    ws = project.workspace
    roi = next(iter(ws.rois))
    ids = {
        "dataset": next(iter(ws.datasets)),
        "reference_correction": next(iter(ws.reference_corrections)),
        "roi": roi,
        "target": next(iter(ws.targets)),
        "recipe": next(iter(ws.recipes)),
        "input_contract": next(iter(ws.input_contracts)),
        "calibration_set": next(iter(ws.calibration_sets)),
        "model": model.record.model_id,
    }
    return project.path, ids


def _without(source, tmp_path, field, ids):
    """A copy of the project with ``field`` removed."""
    copy = tmp_path / "copy.h5"
    tmp_path.mkdir(parents=True, exist_ok=True)
    shutil.copy(source, copy)
    path = field.format(**ids)
    with h5py.File(copy, "r+") as f:
        if "@" in path:
            group, attribute = path.split("@")
            assert attribute in f[group].attrs, f"{path} is not in the complete project"
            del f[group].attrs[attribute]
        elif path in f:
            del f[path]
        else:  # a small array is stored as an attribute of its group
            group, name = path.rsplit("/", 1)
            assert name in f[group].attrs, f"{path} is not in the complete project"
            del f[group].attrs[name]
    return copy


def test_a_project_without_a_core_field_is_refused(complete_project, tmp_path):
    """Each of the core fields is needed: the project without it does not open."""
    path, ids = complete_project

    def refused(field):
        copy = _without(path, tmp_path / field.replace("/", "_").replace("@", "_"), field, ids)
        with pytest.raises(Exception):  # noqa: B017 - ValueError or a relationship error
            Project.open(copy)

    check_all(CORE_FIELDS, refused)


@pytest.fixture(scope="module")
def needing_project(tmp_path_factory):
    """A project whose objects need more than their core fields: ROIs with reference
    spectra, a stored prediction and a model fitted with MSC."""
    tmp_path = tmp_path_factory.mktemp("needing")
    path = every_stored_object_project(tmp_path)
    project = Project.open(path)
    msc = project.fit("API", recipe=PreprocessingRecipe(msc=True), n_components=2)
    roi = next(roi.roi_id for roi in project.workspace.rois.values() if roi.role == "calibration")
    return path, {"roi": roi, "model": msc.record.model_id}


def _damage_rotations(f, ids):
    model = f[f"models/{ids['model']}/artifact_refs/prediction_model"]
    rotations = model["rotations"][()]
    del model["rotations"]
    model["rotations"] = rotations[:-1]  # one band short


def _damage_bounds(f, ids):
    f[f"rois/{ids['roi']}"].attrs["spatial_bounds"] = np.array([0, 0, 0, 0])  # one pixel


@pytest.mark.parametrize("damage, message", [
    ("rois/{roi}/reference_spectra", "no reference_spectra"),
    ("predictions/stored-prediction/artifact_refs/y_pred", "no artifact_refs/y_pred"),
    ("models/{model}/artifact_refs/prediction_model/preprocessing_state/msc",
     "no fitted MSC state"),
    (_damage_rotations, "arrays of different bands"),
    (_damage_bounds, "spatial_bounds .* hold 1 pixels"),
])
def test_a_project_missing_what_an_object_needs_is_refused_when_opened(
        needing_project, tmp_path, damage, message):
    """Not only later, when the object is used: the message names the object."""
    path, ids = needing_project
    copy = tmp_path / "copy.h5"
    shutil.copy(path, copy)
    with h5py.File(copy, "r+") as f:
        if callable(damage):
            damage(f, ids)
        else:
            del f[damage.format(**ids)]
    with pytest.raises(ValueError, match=message):
        Project.open(copy)


def test_a_malformed_interval_input_leaves_the_intervals_out_not_the_prediction(
        needing_project, tmp_path):
    """pixel_rmsee is display data: text there drops the intervals, the values stay."""
    path, ids = needing_project
    copy = tmp_path / "copy.h5"
    shutil.copy(path, copy)
    with h5py.File(copy, "r+") as f:
        metrics = f[f"models/{ids['model']}/metrics"].attrs
        metrics["pixel_rmsee"] = "n/a"
        metrics["rmsee"] = "n/a"
    project = Project.open(copy)
    model = project.models[next(name for name, m in project.models.items()
                                if m.record.model_id == ids["model"])]
    dataset = next(d for d in project.datasets.values() if d.record.binning == 1
                   and d.reference_correction.mode == "dark_white_reference")
    result = model.predict(dataset.record.source_path)
    assert np.isfinite(result.y_pred).all()


def test_a_project_without_display_data_opens(complete_project, tmp_path):
    """Display data (metrics, limits, ...) may be missing: the project opens without it."""
    path, ids = complete_project

    def opens(field):
        copy = _without(path, tmp_path / field.replace("/", "_").replace("@", "_"), field, ids)
        models = Project.open(copy).models
        assert isinstance(models[next(iter(models))].metrics, dict)

    check_all(DISPLAY_FIELDS, opens)


def test_undefined_values_are_written_not_left_out(complete_project):
    """Writers write every field; what is not defined is NaN or empty (Core and display data)."""
    import numpy as np

    path, ids = complete_project
    with h5py.File(path, "r") as f:
        exclusion = f[f"models/{ids['model']}/artifact_refs/exclusion"]
        assert np.isnan(exclusion.attrs["dcrit"]), "no DModX exclusion: dcrit not defined"
        assert np.size(exclusion.get("counts", exclusion.attrs.get("counts"))) == 0
        assert f[f"rois/{ids['roi']}"].attrs["sample"] == "", "no sample label: empty"
        metrics = f[f"models/{ids['model']}/metrics"].attrs
        for key in ("rmsee", "pixel_rmsee", "interval_coverage_roi", "interval_coverage_pixel"):
            assert key in metrics, f"{key} is written even when it is not defined"


def test_a_project_of_an_earlier_format_is_refused_as_a_project_not_read_as_data(
        complete_project, tmp_path, qapp):
    """An earlier project goes to the project path and is refused naming its format."""
    from enginir.io import load_spectra
    from enginir.viewer import _is_project_file

    path, _ids = complete_project
    old = tmp_path / "old.h5"
    shutil.copy(path, old)
    with h5py.File(old, "r+") as f:
        meta = f["project_meta"].attrs
        for name in ("FileSchemaVersion", "FileCreator", "FileWriter"):
            del meta[name]
        meta["schema_version"] = "viewer-v3"
    assert _is_project_file(old), "the viewer opens it as a project, which refuses it"
    for read in (load_project_store, load_spectra):
        with pytest.raises(ValueError, match="format 'viewer-v3'.*created again"):
            read(old)


def test_the_projects_objects_are_read_in_few_blocks_and_its_pixels_without_them(
        example, monkeypatch):
    """HDF5 reads a project's objects in about a thousand small reads, each a round trip on
    a network drive (12 s for a 70 MB project); read through 64 KB blocks they are about 50
    (5 s on the same share; plan project-io, I2)."""
    from enginir.io import _block_cache
    from enginir.io._hdf5_groups import values_equal

    caches: list = []
    calls: list[int] = []

    class Recorded(_block_cache.BlockCacheFile):
        def __init__(self, path):
            super().__init__(path)
            caches.append(self)

        def readinto(self, buffer):
            calls.append(len(buffer))
            return super().readinto(buffer)

    monkeypatch.setattr(_block_cache, "BlockCacheFile", Recorded)
    cached = load_project_store(example)
    assert len(caches) == 1 and caches[0].closed
    assert 0 < caches[0].reads <= 40 and len(calls) >= 10 * caches[0].reads, (caches[0].reads,
                                                                           len(calls))

    class Uncached(_block_cache.BlockCacheFile):  # every read of HDF5 a read of the file
        def readinto(self, buffer):
            self._file.seek(self._pos)
            n = self._file.readinto(buffer) or 0
            self._pos += n
            return n

    monkeypatch.setattr(_block_cache, "BlockCacheFile", Uncached)
    assert values_equal(cached, load_project_store(example))

    monkeypatch.setattr(_block_cache, "BlockCacheFile", Recorded)
    caches.clear()
    roi_id = sorted(cached["rois"])[0]
    load_roi_spectra_batch(example, [f"/rois/{roi_id}/spectra"])
    assert caches == [], "ROI pixels are read with HDF5's own driver, not through the cache"


def test_roi_pixels_are_read_chunk_by_chunk_by_every_reader(tmp_path, monkeypatch):
    """h5py runs one call at a time per process: a 7 MB ROI read in one call kept every other
    h5py call of the window waiting about 6 s on a network drive, three times while a dataset
    was added (plan network-speed, P8)."""
    from enginir.io import _blocks, save_hdf5
    from enginir.io.project_store import load_roi_band_images, load_roi_spectra_matrix

    cube = np.random.default_rng(5).integers(1000, 3000, (200, 10, 10)).astype(np.uint16)
    save_hdf5(str(tmp_path / "s.h5"), cube, np.linspace(1000.0, 1600.0, 10))
    project = Project.create(tmp_path / "p.h5")
    roi = project.add_dataset(tmp_path / "s.h5", unit="DN").add_roi(
        "R", frames=(0, 199), rows=(0, 9))
    key = f"/rois/{roi.roi_id}/spectra"
    with h5py.File(project.path, "r") as f:
        chunk_rows = f[key].chunks[0]
    assert chunk_rows < roi.n_pixels, "the test needs a ROI of several chunks"
    monkeypatch.setattr(_blocks, "BLOCK_BYTES", 1)  # one chunk per read

    reads: list[int] = []
    real_getitem = h5py.Dataset.__getitem__

    def counting(self, selection, *args, **kwargs):
        block = real_getitem(self, selection, *args, **kwargs)
        if self.name == key:
            reads.append(int(np.shape(block)[0]))
        return block

    monkeypatch.setattr(h5py.Dataset, "__getitem__", counting)
    pixels = cube.reshape(-1, 10)
    for read, expected in (
            (lambda: load_roi_spectra_batch(project.path, [key])[key], pixels),
            (lambda: load_roi_spectra_matrix(project.path, [key], n_bands=10)[0], pixels),
            (lambda: load_roi_band_images(project.path, {roi.roi_id: roi}, [7, 2])[roi.roi_id],
             cube[:, :, [7, 2]])):
        reads.clear()
        np.testing.assert_array_equal(read(), expected)
        assert len(reads) > 1 and max(reads) <= chunk_rows, reads


def test_roi_spectra_preserve_float32_for_already_corrected_sources(project_path, wavelengths):
    create_project(project_path)
    _seed_dataset_context(project_path, wavelengths)
    n_bands = len(wavelengths)
    reflectance = np.linspace(0.01, 0.99, 2 * n_bands, dtype=np.float32).reshape(2, n_bands)
    raw_dn = np.arange(2 * n_bands, dtype=np.uint16).reshape(2, n_bands) + 10
    save_training_roi(
        project_path,
        "roi_float",
        _roi_payload(wavelengths, name="Float", n_pixels=2),
        reflectance,
    )
    save_training_roi(
        project_path,
        "roi_raw",
        _roi_payload(wavelengths, name="Raw", n_pixels=2),
        raw_dn,
    )

    with h5py.File(project_path, "r") as handle:
        assert handle["rois/roi_float/spectra"].dtype == np.float32
        assert handle["rois/roi_raw/spectra"].dtype == np.uint16

    loaded = load_roi_spectra_batch(project_path, ["/rois/roi_float/spectra"])
    np.testing.assert_array_equal(loaded["/rois/roi_float/spectra"], reflectance)

    from enginir.io.project_store import load_roi_spectra_matrix

    matrix, slices = load_roi_spectra_matrix(
        project_path,
        ["/rois/roi_raw/spectra", "/rois/roi_float/spectra"],
        n_bands=len(wavelengths),
    )
    assert matrix.dtype == np.float32
    np.testing.assert_array_equal(matrix[slices["/rois/roi_float/spectra"]], reflectance)
    np.testing.assert_array_equal(
        matrix[slices["/rois/roi_raw/spectra"]],
        raw_dn.astype(np.float32),
    )

    raw_only, _ = load_roi_spectra_matrix(
        project_path,
        ["/rois/roi_raw/spectra"],
        n_bands=len(wavelengths),
    )
    assert raw_only.dtype == np.uint16


# -- Two handles of one project: the writers check the file, not the handle's copy -----
# A handle (a window, a script) works on what it read; another handle may have removed
# an object since. A write that refers to it is refused in the file, under the write
# lock, so the project still opens (the reader refuses a dangling reference).


def test_a_value_for_an_roi_another_handle_removed_is_refused(tmp_path):
    project, _dataset = labelled_project(tmp_path)
    other = Project.open(project.path)
    project.remove_roi(project.roi("s0").roi_id)
    with pytest.raises(KeyError, match="no longer has that ROI"):
        other.set_value("s0", "API", 9.9)
    assert "s0" not in {roi.name for roi in Project.open(project.path).rois.values()}


def test_an_roi_of_a_dataset_another_handle_removed_is_refused(tmp_path):
    from tests._scans import scan_file

    project = Project.create(tmp_path / "project.h5")
    dataset = project.add_dataset(scan_file(tmp_path / "scan.h5"))
    other = Project.open(project.path)
    other.remove_dataset(dataset.record.dataset_id)
    with pytest.raises(ValueError, match="no longer has"):
        dataset.add_roi("s0", frames=(0, 2), rows=(0, 3))
    assert not Project.open(project.path).rois


def test_a_dataset_another_handle_gave_an_roi_is_not_removed(tmp_path):
    from tests._scans import scan_file

    project = Project.create(tmp_path / "project.h5")
    dataset = project.add_dataset(scan_file(tmp_path / "scan.h5"))
    other = Project.open(project.path)
    dataset.add_roi("s0", frames=(0, 2), rows=(0, 3))
    with pytest.raises(ValueError, match="is not removed: rois"):
        other.remove_dataset(dataset.record.dataset_id)
    reopened = Project.open(project.path)
    assert len(reopened.datasets) == 1 and len(reopened.rois) == 1


def test_a_dataset_is_not_removed_while_a_prediction_of_it_is_written(tmp_path):
    """A prediction stored for a removed dataset makes the project refuse to open
    (relationship validation): removal waits for the staged run, and a run whose dataset
    is gone (removed by an older engiNIR meanwhile) is not stored."""
    from enginir.io import discard_staged_predictions
    from tests._scans import scan_file

    project = Project.create(tmp_path / "project.h5")
    dataset_id = project.add_dataset(scan_file(tmp_path / "scan.h5")).record.dataset_id
    run = {"dataset_id": dataset_id, "artifact_refs": {}}
    initialize_prediction_run_artifacts(project.path, "running", run, y_pred_shape=(2,))
    with pytest.raises(ValueError, match="'running' of it are being written"):
        project.remove_dataset(dataset_id)
    with h5py.File(project.path, "a") as handle:  # what a version without the check did
        del handle[f"datasets/{dataset_id}"]
    with pytest.raises(ValueError, match="is not stored: its dataset"):
        finalize_prediction_run_artifacts(project.path, "running", {})
    with pytest.raises(ValueError, match="is not stored: its dataset"):
        initialize_prediction_run_artifacts(project.path, "next", run, y_pred_shape=(2,))
    assert discard_staged_predictions(project.path) == ["running"]
    Project.open(project.path)  # opens: nothing refers to the missing dataset


def test_target_names_stay_unique_across_handles_and_spaces(tmp_path):
    project, _dataset = labelled_project(tmp_path)
    with pytest.raises(ValueError, match="already exists"):
        project.add_target(" API ", unit="%")
    other = Project.open(project.path)
    project.add_target("Water", unit="%")
    with pytest.raises(ValueError, match="already has a target called 'Water'"):
        other.add_target("Water", unit="%")
    assert sorted(t.name for t in Project.open(project.path).workspace.targets.values()) \
        == ["API", "Water"]


def test_checks_work_when_two_handles_gave_two_models_one_name(tmp_path):
    project, _dataset = labelled_project(tmp_path)
    other = Project.open(project.path)
    project.fit("API", model="PLS", n_components=1)
    other.fit("API", model="PLS", n_components=1)  # the same default name, from its own copy
    reopened = Project.open(project.path)
    assert len({run.name for run in reopened.workspace.models.values()}) == 1
    model_checks = [check for check in reopened.checks(files=False, predict=False)
                    if check.step == "model"]
    assert model_checks  # both models checked (it raised KeyError on the repeated name)


def test_reload_finds_a_data_file_another_handle_located(tmp_path):
    project, dataset = labelled_project(tmp_path)
    other = Project.open(project.path)
    dataset_id = dataset.record.dataset_id
    assert other.data_file(dataset_id) == dataset.record.source_path  # found, kept
    moved = tmp_path / "moved" / "scan.h5"
    moved.parent.mkdir()
    shutil.copy(dataset.record.source_path, moved)
    dataset.locate(moved)
    other.reload()
    assert other.data_file(dataset_id) == str(moved)


def test_a_model_another_handle_retired_does_not_predict(tmp_path):
    project, dataset = labelled_project(tmp_path)
    model = project.fit("API", recipe=PreprocessingRecipe(snv=True), n_components=2)
    stale = Project.open(project.path).models[model.name]
    model.retire("replaced")
    refusal = stale.check_file(dataset.record.source_path)
    assert refusal is not None and "retired" in refusal and "another window" in refusal
    with pytest.raises(ValueError, match="was retired"):
        stale.predict(dataset.record.source_path)


# -- What the format promises for the years to come --------------------------------------


def test_a_project_that_needs_a_later_version_is_refused_with_its_name(tmp_path):
    path = Project.create(tmp_path / "p.h5").path
    with h5py.File(path, "r+") as f:
        f["project_meta/required_features"].attrs["calibration_transfer"] = "2.1"
        f["project_meta/required_features"].attrs["opus"] = "2.10.1"
    for access in (Project.open, load_audit_trail):
        with pytest.raises(ValueError, match="needs engiNIR 2.10.1 or later.*calibration_transfer"):
            access(path)


def test_a_dataset_file_that_changed_since_it_was_added_is_named(tmp_path):


    project, scan, _path = tray_project(tmp_path)
    reopened = Project.open(project.path)
    dataset_id = scan.record.dataset_id
    assert reopened.data_file_change(dataset_id) == ""
    stamp = os.stat(scan.path)
    os.utime(scan.path, (stamp.st_atime, stamp.st_mtime + 3600))
    changed = Project.open(project.path)
    assert "modified at" in changed.data_file_change(dataset_id)
    (check,) = [c for c in changed.checks() if c.check_id == "data.files_changed"]
    assert check.severity == "attention" and check.dataset_ids == (dataset_id,)
    changed.dataset(scan.path).locate(scan.path)  # it is this file: its time is taken
    assert Project.open(project.path).data_file_change(dataset_id) == ""


def test_a_field_is_stored_the_same_way_whatever_its_length(tmp_path):
    from enginir.io._hdf5_groups import read_mapping, write_mapping

    with h5py.File(tmp_path / "x.h5", "w") as f:
        for n in (0, 1, 16, 17):
            group = f.create_group(str(n))
            write_mapping(group, {"values": np.arange(n), "cube_shape": np.arange(3)}, "blosc")
            assert list(group) == ["values"] and list(group.attrs) == ["cube_shape"]
            np.testing.assert_array_equal(read_mapping(group)["values"], np.arange(n))


def test_a_program_that_dies_while_writing_leaves_a_project_that_opens(tmp_path):
    """The file header of HDF5 1.10 would keep such a file "already open for write"."""
    project = labelled_project(tmp_path)[0]
    before = project.workspace.target_assignments
    code = ("import os, signal, sys\n"
            "from enginir.io.project_store import _open_project\n"
            "with _open_project(sys.argv[1], writable=True) as f:\n"
            "    f['targets'].attrs['half'] = 'written'\n"
            "    f.flush()\n"
            "    os._exit(9)\n")
    assert subprocess.run([sys.executable, "-c", code, project.path]).returncode == 9
    reopened = Project.open(project.path)
    assert reopened.workspace.target_assignments == before
    reopened.set_value("s0", "API", 5.5)
    assert Project.open(project.path).verify_audit_trail() == ""


def test_a_damaged_target_value_is_noticed(tmp_path):
    """An attribute has no checksum of its own; the header it is in has one."""
    project = labelled_project(tmp_path)[0]
    project.set_value("s0", "API", 1234.5678)
    data = bytearray(Path(project.path).read_bytes())
    pattern = struct.pack("<d", 1234.5678)
    damaged = 0
    for position in range(len(data)):
        if data.startswith(pattern, position):
            data[position + 6] ^= 1
            damaged += 1
    assert damaged
    Path(project.path).write_bytes(data)
    with pytest.raises(OSError, match="/target_assignments/.* cannot be read .* open a backup"):
        Project.open(project.path)


def test_damaged_pixels_name_the_roi(tmp_path):
    project = labelled_project(tmp_path)[0]
    roi_id = project.roi("s0").roi_id
    with h5py.File(project.path, "r") as f:
        chunk = f[f"rois/{roi_id}/spectra"].id.get_chunk_info(0)
    data = bytearray(Path(project.path).read_bytes())
    data[chunk.byte_offset + chunk.size // 2] ^= 1
    Path(project.path).write_bytes(data)
    reopened = Project.open(project.path)  # the pixels are read when they are needed
    with pytest.raises(OSError, match=f"/rois/{roi_id}/spectra cannot be read"):
        reopened.fit("API", n_components=1)

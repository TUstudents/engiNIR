"""Projects of other versions: the committed ones of format 1.5, 1.7 and 2.0 (tests/data)."""

from __future__ import annotations

import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

from enginir import Project
from enginir.io import migrate_project
from enginir.io.project_store import iter_roi_reference_spectra, load_project_store
from enginir.io import _migrate
from enginir.io._hdf5_groups import values_equal
from tests._scans import warnings_during

OLD = Path(__file__).parent / "data" / "enginir_1_5"


def copy_old_project(tmp_path) -> Path:
    """A copy of the enginir-1.5 project with its data files; returns the project path."""
    folder = tmp_path / "old"
    shutil.copytree(OLD, folder, ignore=shutil.ignore_patterns("*.py", "__pycache__"))
    return folder / "project.h5"


def objects_of(path) -> dict[str, dict]:
    """Every object of a 1.x or 2.0 project file as nested mappings, under its 2.0 names."""
    from enginir.io._hdf5_groups import read_mapping

    with h5py.File(path, "r") as f:
        return {_migrate.RENAMED_COLLECTIONS.get(name, name): read_mapping(group)
                for name, group in f.items()
                if name not in ("project_meta", "audit_trail", "transfers")}


def missing_values(old, new, where="") -> list[str]:
    """The values of ``old`` that ``new`` does not hold unchanged, by their place."""
    found = []
    for key, value in old.items():
        key = _migrate.RENAMED_IDS.get(key, key)
        if isinstance(value, dict) and isinstance(new.get(key), dict):
            found += missing_values(value, new[key], f"{where}/{key}")
        elif key not in new or not values_equal(value, new[key]):
            found.append(f"{where}/{key}")
    return found


def test_a_1_7_project_predicts_as_before_and_refits_without_the_removed_algorithms(tmp_path):
    """Written by engiNIR 1.10 (tests/data/enginir_1_7), with models by NIPALS and full SVD."""
    folder = tmp_path / "old"
    shutil.copytree(OLD.with_name("enginir_1_7"), folder)
    source, content = folder / "project.h5", (folder / "project.h5").read_bytes()
    with pytest.raises(ValueError, match="enginir-migrate"):
        Project.open(source)
    project = Project.open(migrate_project(source, folder / "converted.h5"))
    assert source.read_bytes() == content
    lost = missing_values(objects_of(source), objects_of(project.path))
    assert all(place.endswith("/job") for place in lost), lost
    expected = np.load(folder / "expected.npz")

    def predicts_as_before(model, name):
        # float32 with coefficients up to 17: processors differ by up to 6e-5 (values 1 to 6)
        np.testing.assert_allclose(model.predict(folder / "scan.h5").map, expected[name],
                                   rtol=0, atol=2e-4)

    for name, model in project.models.items():
        predicts_as_before(model, name)
    old = project.model("nipals")
    assert old.record.hyperparameters["algorithm"] == "nipals", "a model is a record"
    refitted, warnings = warnings_during(old.refit)
    assert any("no longer has" in text for text in warnings)
    assert refitted.record.hyperparameters["algorithm"] == "kernel"
    predicts_as_before(refitted, "nipals")
    predicts_as_before(project.model("svd").refit(), "svd")
    (converted, *rest) = project.audit_trail()
    assert (converted.action, converted.old, converted.new) == ("converted", "enginir-1.7",
                                                                "enginir-2.0")
    assert [entry.kind for entry in rest] == ["model", "model"]
    assert project.verify_audit_trail() == ""


def test_only_an_earlier_project_is_converted(tmp_path):
    current = Project.create(tmp_path / "current.h5").path
    with pytest.raises(ValueError, match="format 'enginir-2.0'; only projects of the formats"):
        migrate_project(current, tmp_path / "new.h5")
    older = tmp_path / "older.h5"
    with h5py.File(older, "w") as f:
        f.create_group("project_meta").attrs["schema_version"] = "viewer-v3"
    with pytest.raises(ValueError, match="format 'viewer-v3'"):
        migrate_project(older, tmp_path / "new.h5")
    with pytest.raises(FileNotFoundError):
        migrate_project(tmp_path / "missing.h5", tmp_path / "new.h5")
    assert not (tmp_path / "new.h5").exists()


def _with_per_pixel_references(source: Path) -> dict[str, np.ndarray]:
    """Give every ROI of a 1.7 project a dark and white spectrum per pixel, as 1.x stored
    them, and their source as text; the dark spectra per row by ROI name."""
    rows = {}
    with h5py.File(source, "r+") as f:
        (dataset,) = f["datasets"].values()
        (correction,) = dataset["reference_corrections"].values()
        height, n_bands = (int(n) for n in dataset.attrs["cube_shape"][1:])
        dark = np.arange(height * n_bands, dtype=np.float32).reshape(height, n_bands) / 100
        for key in ("black_level", "white_level"):
            del correction.attrs[key]
        correction.attrs["dark_ref_source"] = "/data/dark.h5"
        correction.attrs["white_ref_source"] = "/data/scan 1.h5 frames 1300-1800"
        correction["dark_ref_data"], correction["white_ref_data"] = dark, dark + 3000
        for roi in f["rois"].values():
            f0, f1, r0, r1 = roi.attrs["spatial_bounds"]
            pixels = np.tile(dark[r0:r1 + 1], (f1 - f0 + 1, 1))
            for name in ("dark", "white"):
                roi.require_group("reference_spectra")[name] = pixels + 3000 * (name == "white")
            rows[roi.attrs["name"]] = dark[r0:r1 + 1]
    return rows


def _copy_1_7(tmp_path) -> Path:
    shutil.copytree(OLD.with_name("enginir_1_7"), tmp_path / "old")
    return tmp_path / "old" / "project.h5"


def test_references_per_pixel_become_one_spectrum_per_sensor_row(tmp_path):
    source = _copy_1_7(tmp_path)
    rows = _with_per_pixel_references(source)
    project = Project.open(migrate_project(source, source.with_name("converted.h5")))
    stored = {project.workspace.rois[roi_id].name: pair for roi_id, pair in
              iter_roi_reference_spectra(project.path, list(project.workspace.rois))}
    for name, dark in rows.items():
        np.testing.assert_array_equal(stored[name][0], dark)
        np.testing.assert_array_equal(stored[name][1], dark + 3000)
    (correction,) = project.workspace.reference_corrections.values()
    assert correction.dark_ref_source.path == "/data/dark.h5"
    assert correction.white_ref_source.path == "/data/scan 1.h5"
    assert correction.white_ref_source.frames == (1300, 1800)


def test_the_group_of_another_program_is_kept(tmp_path):
    """engiNIR-PRINT records its layers in the group ``print`` of a project; the conversion
    of 2.0.0rc1 left such a group out."""
    source = _copy_1_7(tmp_path)
    with h5py.File(source, "r+") as f:
        f.attrs["made_by"] = "another program"
        layer = f.create_group("print/layers/0001")
        layer.attrs["state"] = "done"
        layer["map"] = np.arange(12, dtype=np.float32).reshape(3, 4)
        f.create_group("staging/unfinished").attrs["dataset_id"] = "x"
    converted = migrate_project(source, source.with_name("converted.h5"))
    with h5py.File(converted, "r") as f:
        assert f.attrs["made_by"] == "another program" and "staging" not in f
        assert f["print/layers/0001"].attrs["state"] == "done"
        np.testing.assert_array_equal(f["print/layers/0001/map"], np.arange(12).reshape(3, 4))
    assert Project.open(converted).verify_audit_trail() == ""


def test_references_that_differ_from_frame_to_frame_stop_the_conversion(tmp_path):
    source = _copy_1_7(tmp_path)
    _with_per_pixel_references(source)
    with h5py.File(source, "r+") as f:
        roi = next(iter(f["rois"].values()))
        roi["reference_spectra/dark"][-1, 3] += 1  # the last frame only
    target = source.with_name("converted.h5")
    with pytest.raises(ValueError, match="differ from frame to frame"):
        migrate_project(source, target)
    assert not list(source.parent.glob("converted*")), "nothing is left"


def test_every_axis_says_its_unit_after_the_conversion(tmp_path):
    """Also a dataset that kept the wavenumbers of its ENVI file (added before 1.9.7)."""
    in_nm, in_wavenumbers = _copy_1_7(tmp_path / "a"), _copy_1_7(tmp_path / "b")
    with h5py.File(in_wavenumbers, "r+") as f:
        numbers = np.linspace(10000, 5000, 20, dtype=np.float32)
        f.visititems(lambda name, item: item.write_direct(numbers)
                     if name.endswith("/wavelengths") else None)
        for dataset in f["datasets"].values():
            dataset["loader_metadata"].attrs["x_units"] = "unknown"
            dataset["loader_metadata"].attrs["wavelength units"] = "Wavenumber"
        recipe = next(iter(f["recipes"].values()))
        for name in ("bands_keep", "bands_exclude"):
            if name in recipe:
                del recipe[name]
        recipe["bands_keep"], recipe["bands_exclude"] = [[4000.0, 9000.0]], np.empty((0, 2))
    for source, unit in ((in_nm, "nm"), (in_wavenumbers, "cm-1")):
        converted = migrate_project(source, source.with_name("converted.h5"))
        workspace = Project.open(converted).workspace
        assert {record.wavelength_unit for records in (
            workspace.datasets, workspace.rois, workspace.input_contracts)
            for record in records.values()} == {unit}
        with h5py.File(converted, "r") as f:
            assert {str(model[f"artifact_refs/{name}"].attrs["wavelength_unit"])
                    for model in f["models"].values()
                    for name in ("prediction_model", "diagnostics")} == {unit}
        ranges = {recipe["bands_unit"] for recipe in workspace.recipes.values()}
        assert ranges == ({""} if unit == "nm" else {"cm-1"} | ranges & {""})


def test_every_array_of_a_converted_project_has_a_checksum_and_damage_is_found(tmp_path):
    source = _copy_1_7(tmp_path)
    converted = migrate_project(source, source.with_name("converted.h5"))
    with h5py.File(converted, "r+") as f:
        unprotected = []
        f.visititems(lambda name, item: unprotected.append(name) if isinstance(
            item, h5py.Dataset) and item.dtype.kind != "O" and not item.fletcher32 else None)
        assert unprotected == []
        spectra = next(iter(f["rois"].values()))["spectra"]
        filters, chunk = spectra.id.read_direct_chunk((0, 0))
        damaged = bytearray(chunk)
        damaged[len(damaged) // 2] ^= 1
        spectra.id.write_direct_chunk((0, 0), bytes(damaged), filters)
        name = spectra.name
    with h5py.File(converted, "r") as f, pytest.raises(OSError):
        f[name][()]


def _limits(path: Path) -> list[tuple[float, float]]:
    with h5py.File(path, "r") as f:
        return [(float(run["artifact_refs/prediction_model"].attrs["dcrit_095"]),
                 float(run["artifact_refs/prediction_model"].attrs["t2_crit_095"]))
                for run in f["models"].values()]


def test_a_model_of_many_bands_gets_its_limits_too(tmp_path):
    """1.x stored the mean spectrum of up to 16 bands as an attribute, of more as a dataset."""
    source = copy_old_project(tmp_path)
    reference = migrate_project(source, source.with_name("as_attribute.h5"))
    with h5py.File(source, "r+") as f:
        for run in f["model_runs"].values():
            model = run["artifact_refs/prediction_model"]
            x_mean = model.attrs["x_mean"]
            del model.attrs["x_mean"]
            model.create_dataset("x_mean", data=x_mean)
    converted = migrate_project(source, source.with_name("as_dataset.h5"))
    assert _limits(converted) == _limits(reference)
    assert all(dcrit > 0 for dcrit, _t2 in _limits(converted))
    Project.open(converted)


def test_a_sample_named_like_an_old_value_keeps_its_name(tmp_path):
    """Only the attributes that held the old mode value are renamed, not a user's text."""
    source = copy_old_project(tmp_path)
    with h5py.File(source, "r+") as f:
        roi_id = next(iter(f["rois"]))
        f["rois"][roi_id].attrs["sample"] = "precalibrated_import"
    converted = migrate_project(source, source.with_name("converted.h5"))
    assert Project.open(converted).workspace.rois[roi_id].sample == "precalibrated_import"


def test_the_command_converts_and_reports_errors(tmp_path, capsys):
    source = copy_old_project(tmp_path)
    target = source.with_name("converted.h5")
    assert _migrate.main([str(source), str(target)]) == 0
    assert "Converted" in capsys.readouterr().out and target.exists()
    assert _migrate.main([str(source), str(target)]) == 1
    assert "exists" in capsys.readouterr().err


def test_the_viewer_opens_an_old_project_as_a_project_and_shows_the_command(tmp_path):
    """The viewer recognizes the file as a project; reading it gives the conversion message."""
    from enginir.viewer import _is_project_file

    path = copy_old_project(tmp_path)
    assert _is_project_file(path)
    with pytest.raises(ValueError, match="enginir-migrate"):
        load_project_store(path)


# -- A project of 2.0, which every 2.x reads directly ----------------------------------------


@pytest.fixture()
def project_2_0(tmp_path) -> Project:
    shutil.copytree(OLD.with_name("enginir_2_0"), tmp_path / "p",
                    ignore=shutil.ignore_patterns("*.py", "__pycache__"))
    return Project.open(tmp_path / "p" / "project.h5")


def test_a_2_0_project_opens_unchanged_with_everything_known(project_2_0):
    """No field is unknown to this version, reading writes nothing, and what 2.0 added is there."""
    before = Path(project_2_0.path).read_bytes()
    project, warnings = warnings_during(lambda: Project.open(project_2_0.path))
    assert warnings == [] and Path(project.path).read_bytes() == before
    assert project.verify_audit_trail() == ""
    entry = next(e for e in project.audit_trail() if e.reason == "counted again")
    assert (entry.name, entry.field, entry.old, entry.new) == ("S1_T3", "Layers", 7.0, 7.1)
    assert (entry.user, entry.computer) == ("analyst", "laboratory")
    assert {model.record.model_type for model in project.models.values()} \
        == {"PLS", "OPLS", "PCA", "PLS-DA"}
    assert list(project.retired_models) == ["PLS 1 LV"]
    assert project.target("Supplier").classes == ["A", "B"]
    assert project.roi("S1_T7").excluded_reason == "The tablet is cracked"
    records = project.workspace.datasets.values()
    assert {record.wavelength_unit for record in records} == {"nm", "cm-1"}
    (named,) = [record for record in records if record.sensor_name]
    assert (named.sensor_name, named.flip_frames, named.frame_size_mm) \
        == ("Example camera", True, 0.2)


def test_a_2_0_project_predicts_and_refits_as_when_it_was_made(project_2_0):
    folder = Path(project_2_0.path).parent
    expected = np.load(folder / "expected.npz")
    rois = {roi.name: roi for roi in project_2_0.rois.values()}
    for name, model in project_2_0.models.items():
        names = [key.split("|")[1] for key in expected.files if key.startswith(f"{name}|")]
        for row in model.predict_rois([rois[roi] for roi in names]).rois:
            roi = project_2_0.workspace.rois[row.roi_id].name
            np.testing.assert_allclose(
                [row.mean, row.mean_dmodx, row.mean_t2, row.share_outside],
                expected[f"{name}|{roi}"], rtol=2e-3, atol=2e-3, err_msg=f"{name}, {roi}")
        assert len(names) >= 8
    model = project_2_0.model("PLS 2 LV")
    np.testing.assert_allclose(model.predict(folder / "tablets_to_predict.h5").map,
                               project_2_0.predictions["stored-prediction"].map, atol=2e-3)
    model = project_2_0.model("Moisture, cm-1")
    assert model.refit().metrics["rmsecv"] == pytest.approx(model.metrics["rmsecv"], rel=1e-3)
    assert Project.open(project_2_0.path).verify_audit_trail() == "", "and it can be changed"

"""Wavelength tables for files without wavelengths."""

from __future__ import annotations

import ntpath
import posixpath
import shutil

import h5py
import numpy as np
import pytest

from enginir import PreprocessingRecipe, Project
from enginir.io import load_wavelength_table, save_hdf5, wavelength_table, wavelength_tables
from enginir.io.wavelength_tables import user_table_folder
from tests._scans import warnings_during

KESTRELEYE = "Kestreleye 176 bands"
N_BANDS = 176
CONTENT = np.linspace(1.0, 6.0, 6)


def stream_file(path, *, n_bands=N_BANDS) -> str:
    """A Kestreleye-like ``stream_hsi.h5``: only ``data``, no wavelengths; six samples of
    three frames whose absorption around band 90 grows with CONTENT."""
    rng = np.random.default_rng(3)
    peak = np.exp(-((np.arange(n_bands) - 90) / 12) ** 2)
    content = np.repeat(CONTENT, 3)[:, None, None]
    cube = 2500 - 150 * content * peak + rng.normal(0, 3, (len(content), 4, n_bands))
    with h5py.File(path, "w") as f:
        f["data"] = cube.astype(np.uint16)
    return str(path)


def labelled(project, path, **kwargs):
    if not project.workspace.targets:
        project.add_target("API", unit="%")
    dataset = project.add_dataset(path, **kwargs)
    for i, value in enumerate(CONTENT):
        dataset.add_roi(f"{dataset.record.dataset_id[:4]}{i}", frames=(3 * i, 3 * i + 2),
                        rows=(0, 3), values={"API": value})
    return dataset


def _table(tmp_path, name="My table", rows=None, *, header="band,wavelength_nm") -> str:
    rows = rows if rows is not None else [(i, 1000.0 + 5 * i) for i in range(4)]
    path = tmp_path / f"{name.replace(' ', '_')}.csv"
    lines = ([f"# name: {name}"] if name else []) + ["# camera: Test camera", header]
    path.write_text("\n".join(lines + [f"{b},{w}" for b, w in rows]) + "\n", encoding="utf-8")
    return str(path)


# -- the tables -----------------------------------------------------------------------


@pytest.mark.parametrize("problem", ["no name", "header", "gap", "not increasing", "text"])
def test_a_malformed_table_is_refused(tmp_path, problem):
    rows = [(i, 1000.0 + 5 * i) for i in range(4)]
    kwargs = {}
    if problem == "no name":
        kwargs["name"] = ""
    elif problem == "header":
        kwargs["header"] = "index,nm"
    elif problem == "gap":
        rows[2] = (3, rows[2][1])
    elif problem == "not increasing":
        rows[2] = (2, rows[1][1])
    else:
        rows[1] = (1, "one thousand")
    with pytest.raises(ValueError):
        load_wavelength_table(_table(tmp_path, rows=rows, **kwargs))


@pytest.mark.parametrize("pathmodule", [posixpath, ntpath], ids=["posix", "windows"])
def test_the_tests_keep_out_of_the_users_own_home(pathmodule, tmp_path):
    """conftest moves the home folder, as each platform finds it, into the test's folder:
    a test writing to ``~/.enginir`` must never reach the user's own tables or backups."""
    assert pathmodule.expanduser("~") == str(tmp_path / "home")


def test_the_users_tables_are_found_and_a_bad_one_is_skipped(tmp_path):
    folder = user_table_folder()  # in the test's HOME (conftest)
    folder.mkdir(parents=True)
    shutil.copy(_table(tmp_path, "Mine"), folder / "mine.csv")
    shutil.copy(_table(tmp_path, KESTRELEYE), folder / "clash.csv")  # a name taken
    (folder / "broken.csv").write_text("# name: Broken\nband,wavelength_nm\n0,x\n",
                                       encoding="utf-8")
    assert [t.name for t in wavelength_tables()] == [KESTRELEYE, "Mine"]
    assert wavelength_table("Mine").n_bands == 4
    with pytest.raises(KeyError):
        wavelength_table("Broken")


# -- adding a dataset with a table ----------------------------------------------------


def test_a_table_is_refused_for_a_file_with_wavelengths_or_other_bands(tmp_path):
    project = Project.create(tmp_path / "p.h5")
    own = tmp_path / "own.h5"
    save_hdf5(str(own), np.full((3, 4, N_BANDS), 2000, np.uint16), np.linspace(1000, 1600, 176))
    with pytest.raises(ValueError, match="its own wavelengths"):
        project.add_dataset(own, wavelength_table=KESTRELEYE)
    with pytest.raises(ValueError, match="bands"):
        project.add_dataset(stream_file(tmp_path / "s.h5", n_bands=100),
                            wavelength_table=KESTRELEYE)
    assert project.workspace.datasets == {}, "nothing was written"


def test_a_registered_band_number_dataset_gets_a_table_only_through_set_wavelengths(tmp_path):
    path = stream_file(tmp_path / "stream_hsi.h5")
    project = Project.create(tmp_path / "p.h5")
    project.add_dataset(path)
    with pytest.raises(ValueError, match="set_wavelengths"):
        project.add_dataset(path, wavelength_table=KESTRELEYE)


# -- Set Wavelengths -------------------------------------------------------------


def test_set_wavelengths_changes_the_dataset_and_its_rois_and_keeps_the_pixels(tmp_path):
    path = stream_file(tmp_path / "stream_hsi.h5")
    project = Project.create(tmp_path / "p.h5")
    dataset = labelled(project, path)
    from enginir.io.project_store import load_roi_spectra

    before = {roi_id: load_roi_spectra(project.path, f"/rois/{roi_id}/spectra")
              for roi_id in project.workspace.rois}
    dataset.set_wavelengths(KESTRELEYE)
    table = wavelength_table(KESTRELEYE)
    reopened = Project.open(project.path)
    ref = reopened.workspace.datasets[dataset.record.dataset_id]
    assert ref.wavelength_table == KESTRELEYE
    np.testing.assert_array_equal(ref.wavelengths, table.wavelengths)
    for roi_id, roi in reopened.workspace.rois.items():
        np.testing.assert_array_equal(roi.wavelengths, table.wavelengths)
        np.testing.assert_array_equal(load_roi_spectra(reopened.path, f"/rois/{roi_id}/spectra"),
                                      before[roi_id])
    stamp = (tmp_path / "p.h5").stat().st_mtime_ns
    dataset.set_wavelengths(KESTRELEYE)  # the same table again: nothing changes
    assert (tmp_path / "p.h5").stat().st_mtime_ns == stamp


@pytest.mark.parametrize("n_bands", [12, 24])
def test_set_wavelengths_works_for_axes_stored_as_attribute_or_dataset(tmp_path, n_bands):
    """Up to 16 bands the stored axis is an attribute, above a dataset; both are replaced."""
    from enginir.io import WavelengthTable

    project = Project.create(tmp_path / "p.h5")
    dataset = labelled(project, stream_file(tmp_path / "s.h5", n_bands=n_bands))
    table = WavelengthTable(name="short", wavelengths=np.linspace(900.0, 1700.0, n_bands))
    dataset.set_wavelengths(table)
    reopened = Project.open(project.path)
    ref = reopened.workspace.datasets[dataset.record.dataset_id]
    np.testing.assert_array_equal(ref.wavelengths, table.wavelengths)
    for roi in reopened.workspace.rois.values():
        np.testing.assert_array_equal(roi.wavelengths, table.wavelengths)


def test_set_wavelengths_is_refused_for_wavelengths_and_other_band_counts(tmp_path):
    project = Project.create(tmp_path / "p.h5")
    own = tmp_path / "own.h5"
    save_hdf5(str(own), np.full((3, 4, N_BANDS), 2000, np.uint16), np.linspace(1000, 1600, 176))
    with pytest.raises(ValueError, match="already has wavelengths"):
        project.add_dataset(own).set_wavelengths(KESTRELEYE)
    other = project.add_dataset(stream_file(tmp_path / "s.h5", n_bands=100))
    with pytest.raises(ValueError, match="100"):
        other.set_wavelengths(KESTRELEYE)


@pytest.mark.parametrize("values", [[1000.0, np.nan, 1010.0], [1000.0, 1000.0, 1010.0],
                                    [0.0, 5.0, 10.0], [1000.0]])
def test_a_table_made_in_code_is_checked_like_a_file(values):
    from enginir.io import WavelengthTable

    with pytest.raises(ValueError, match="strictly increasing"):
        WavelengthTable(name="t", wavelengths=np.array(values))


def test_set_wavelengths_writes_nothing_its_new_records_would_refuse(tmp_path):
    """A table that got past its own check (built without it here) is refused by the new
    dataset record before anything is written; the project then still opens."""
    from enginir.io import WavelengthTable

    project = Project.create(tmp_path / "p.h5")
    dataset = labelled(project, stream_file(tmp_path / "s.h5"))
    bad = object.__new__(WavelengthTable)
    for key, value in (("name", "bad"), ("camera", ""), ("path", ""),
                       ("wavelengths", np.r_[np.linspace(1000, 1600, N_BANDS - 1), np.nan]
                        .astype(np.float32))):
        object.__setattr__(bad, key, value)
    with pytest.raises(ValueError, match="finite"):
        dataset.set_wavelengths(bad)
    reopened = Project.open(project.path)
    assert reopened.dataset(dataset_id=dataset.record.dataset_id).record.wavelength_table == ""


def test_a_model_fitted_on_band_numbers_refits_the_same_after_set_wavelengths(tmp_path):
    """Set Wavelengths relabels the axis, not the pixels: the refit reproduces the model
    on its own band numbers, band range included."""
    from enginir import PreprocessingRecipe
    from enginir.io import WavelengthTable

    project = Project.create(tmp_path / "p.h5")
    dataset = labelled(project, stream_file(tmp_path / "s.h5", n_bands=24))
    model = project.fit("API", recipe=PreprocessingRecipe(snv=True, bands_keep=((3, 20),)),
                        n_components=2)
    dataset.set_wavelengths(WavelengthTable(name="t", wavelengths=np.linspace(900, 1700, 24)))
    refitted = Project.open(project.path).models[model.name].refit()
    assert refitted.metrics["rmsecv"] == pytest.approx(model.metrics["rmsecv"])
    np.testing.assert_array_equal(refitted.input_contract.wavelengths,
                                  model.input_contract.wavelengths)


def test_a_model_fitted_on_band_numbers_predicts_the_same_after_set_wavelengths(tmp_path):
    """Prediction builds its steps from the model's own axis."""
    path = stream_file(tmp_path / "stream_hsi.h5")
    project = Project.create(tmp_path / "p.h5")
    dataset = labelled(project, path)
    model = project.fit("API", n_components=2, cv=3)
    before = model.predict(path).map
    dataset.set_wavelengths(KESTRELEYE)
    reopened = Project.open(project.path)
    after = next(iter(reopened.models.values())).predict(path).map
    np.testing.assert_allclose(after, before, rtol=0, atol=1e-6)
    refit = reopened.fit("API", n_components=2, cv=3)  # a new model: in nm
    contract = reopened.workspace.input_contracts[refit.record.input_contract_id]
    assert contract.wavelengths[0] == pytest.approx(1041.75)


def test_a_new_band_number_file_is_predicted_on_the_models_axis(tmp_path):
    """A production line predicts each new Kestreleye stream with a model fitted in nm: the
    stream gets the model's axis (same band count), with no "no wavelengths" warning, and
    predicts as with the table given."""
    from tests._scans import warnings_during

    (tmp_path / "calibration").mkdir()
    project = Project.create(tmp_path / "p.h5")
    labelled(project, stream_file(tmp_path / "calibration" / "stream_hsi.h5"),
             wavelength_table=KESTRELEYE)
    model = project.fit("API", n_components=2, cv=3)
    layer = stream_file(tmp_path / "stream_hsi.h5")
    prediction, warnings = warnings_during(lambda: model.predict(layer))
    assert not [w for w in warnings if "band indices" in w], warnings
    contract = project.workspace.input_contracts[model.record.input_contract_id]
    np.testing.assert_array_equal(prediction.result.dataset.wavelengths, contract.wavelengths)
    assert prediction.result.dataset.wavelength_table == f"axis of model '{model.name}'"
    np.testing.assert_allclose(prediction.map,
                               model.predict(layer, wavelength_table=KESTRELEYE).map, atol=1e-6)
    with pytest.raises(ValueError, match=f"n_bands={N_BANDS - 6}, but the model requires"):
        model.predict(stream_file(tmp_path / "other.h5", n_bands=N_BANDS - 6))


# -- the check -------------------------------------------------------------------


# -- the viewer -----------------------------------------------------------------------


def test_the_add_dataset_dialog_preselects_the_one_table(qapp, tmp_path):
    from enginir._workflow import read_header
    from enginir.viewer._data_files import AddDataFileDialog

    path = stream_file(tmp_path / "stream_hsi.h5")
    dialog = AddDataFileDialog(path, read_header(path), {}, {})
    combo = dialog._wavelengths
    assert combo is not None and combo.currentData() == KESTRELEYE, "preselected"
    assert dialog.build_request().add_dataset_kwargs()["wavelength_table"] == KESTRELEYE
    combo.setCurrentIndex(0)
    assert dialog.build_request().wavelength_table is None, "band numbers stay possible"
    own = tmp_path / "own.h5"
    save_hdf5(str(own), np.full((3, 4, N_BANDS), 2000, np.uint16), np.linspace(1000, 1600, 176))
    assert AddDataFileDialog(str(own), read_header(str(own)), {}, {})._wavelengths is None


def test_a_table_dataset_is_shown_in_nm(qapp, tmp_path):
    from enginir.viewer import open_project, open_viewer

    path = stream_file(tmp_path / "stream_hsi.h5")
    project = Project.create(tmp_path / "p.h5")
    dataset = labelled(project, path, wavelength_table=KESTRELEYE)
    window = open_project(str(project.path))
    try:
        window.show_data_file(dataset.record.dataset_id)
        window.wait_for_data_file()
        assert window.state.wavelengths[0] == pytest.approx(1041.75)
    finally:
        window.close()
    window = open_viewer(path, project=str(project.path))  # the file first, then its project
    try:
        assert window.state.wavelengths[0] == pytest.approx(1041.75)
    finally:
        window.close()


def test_the_checks_fix_sets_the_wavelengths_of_the_shown_dataset(qapp, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QDialog

    from enginir.viewer import open_project
    from enginir.viewer._data_files import SetWavelengthsDialog

    path = stream_file(tmp_path / "stream_hsi.h5")
    project = Project.create(tmp_path / "p.h5")
    dataset = labelled(project, path)
    seen = []

    def accept(dialog):
        seen.append([dialog._list.item(i).checkState() for i in range(dialog._list.count())])
        dialog._accept()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(SetWavelengthsDialog, "exec", accept)
    window = open_project(str(project.path))
    try:
        window.show_data_file(dataset.record.dataset_id)
        window.wait_for_data_file()
        assert window.state.wavelengths[0] == 0.0, "band numbers"
        window.refresh_checks()
        check = next(c for c in window._checks_panel.checks()
                     if c.check_id == "data.no_wavelengths")
        assert check.fix is not None
        window.run_fix(check.fix)
        assert seen, "the fix asks first: it changes stored ROIs"
        ref = window.project_state.datasets[dataset.record.dataset_id]
        assert ref.wavelength_table == KESTRELEYE
        assert all(roi.wavelengths[0] == pytest.approx(1041.75)
                   for roi in window.project_state.rois.values())
        assert window.state.wavelengths[0] == pytest.approx(1041.75), "the shown file too"
    finally:
        window.close()


def test_the_kestreleye_table_holds_the_helios_wavelengths():
    """Extracted from an .eiff of the Kestreleye setting (EVK-Helios-EC-32, 176 bands from
    wavelength start 36); a changed value changes the id."""
    table = wavelength_table(KESTRELEYE)
    assert table.n_bands == N_BANDS and "Helios" in table.camera
    assert table.wavelengths[[0, 1, 90, 175]].tolist() == pytest.approx(
        [1041.75, 1044.9, 1323.45, 1589.5], abs=1e-4)
    assert np.all(np.diff(table.wavelengths) > 3.1) and np.all(np.diff(table.wavelengths) < 3.2)
    assert table.table_id == "wlt-4927c6969fd7d903"
    assert [t.name for t in wavelength_tables(N_BANDS)] == [KESTRELEYE]
    assert wavelength_tables(220) == []


# -- A file in wavenumbers ----------------------------------------------------------------


def test_a_model_in_wavenumbers_takes_ranges_and_scans_in_nm(tmp_path):
    """The same bands in cm⁻¹ and in nm: a fit stores its ranges in cm⁻¹, whichever unit they
    were given in, and predicts the scan in nm as its own, without a warning."""
    rng = np.random.default_rng(5)
    numbers = np.linspace(10000.0, 5000.0, 51)
    content = np.linspace(1.0, 8.0, 8)
    peak = np.exp(-((numbers - 7000.0) / 400.0) ** 2)
    cube = np.vstack([2600 - 150 * value * peak + rng.normal(0, 8, (4, 3, 51))
                      for value in content]).astype(np.uint16)
    save_hdf5(tmp_path / "cm.h5", cube, numbers, meta={"x_units": "cm-1"})
    save_hdf5(tmp_path / "nm.h5", cube, 1e7 / numbers)
    project = Project.create(tmp_path / "p.h5")
    scan = project.add_dataset(tmp_path / "cm.h5")
    project.add_target("API")
    for index, value in enumerate(content):
        scan.add_roi(f"s{index}", frames=(4 * index, 4 * index + 3), rows=(0, 2),
                     values={"API": float(value)})
    ranges = PreprocessingRecipe(bands_exclude=[(1e7 / 6000.0, 1e7 / 5500.0)], bands_unit="nm")
    model = project.fit("API", recipe=ranges, n_components=2)
    stored = Project.open(project.path).model(model_id=model.id)
    assert stored.recipe.bands_unit == "cm-1"
    np.testing.assert_allclose(stored.recipe.bands_exclude, [(5500.0, 6000.0)])
    assert np.size(stored.diagnostics["wavelengths"]) == 51 - 6
    assert stored.recipe.describe() == "Bands (exclude 5500-6000 cm⁻¹)"

    own = stored.predict(tmp_path / "cm.h5").map
    other, warnings = warnings_during(lambda: stored.predict(tmp_path / "nm.h5").map)
    np.testing.assert_array_equal(own, other)
    assert not [text for text in warnings if "wavelengths" in text]
    with pytest.raises(ValueError, match="band ranges are in 'band_index'"):
        project.fit("API", n_components=2, recipe=PreprocessingRecipe(
            bands_keep=[(0, 20)], bands_unit="band_index"))

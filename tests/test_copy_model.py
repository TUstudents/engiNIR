"""Copying a model and what it was made from into another project (``Project.copy_model``)."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from enginir import Project

from ._scans import every_stored_object_project


@pytest.fixture()
def source(tmp_path):
    """The every-object project: a model fitted with reference files, an already corrected
    dataset outside its chain, and a stored prediction."""
    project = Project.open(every_stored_object_project(tmp_path))
    model = next(iter(project.models.values()))
    scan = next(d for d in project.datasets.values()
                if d.reference_correction.mode == "dark_white_reference")
    return project, model, scan.record.source_path


def _members(path, collection: str) -> set[str]:
    with h5py.File(path, "r") as f:
        return set(f[collection])


def test_a_copied_model_keeps_its_id_predicts_and_refits_the_same(source, tmp_path):
    project, model, scan = source
    copy = project.copy_model(model, tmp_path / "line.h5")
    assert copy.id == model.id and copy.name == model.name
    np.testing.assert_array_equal(copy.predict(scan).map, model.predict(scan).map)
    assert copy.refit().metrics["rmsecv"] == pytest.approx(model.metrics["rmsecv"])
    assert _members(copy.project.path, "rois") == set(
        project.workspace.calibration_sets[model.record.calibration_set_id].roi_ids)
    assert len(copy.project.workspace.target_assignments) == len(
        _members(copy.project.path, "rois"))
    # Nothing outside the model's chain: not the other dataset, not the stored prediction.
    assert _members(copy.project.path, "predictions") == set()
    assert len(copy.project.workspace.datasets) == 1


def test_a_copy_without_rois_predicts_but_is_not_refitted(source, tmp_path):
    project, model, scan = source
    full = project.copy_model(model, tmp_path / "full.h5")
    small = project.copy_model(model, tmp_path / "small.h5", rois=False)
    np.testing.assert_array_equal(small.predict(scan).map, model.predict(scan).map)
    assert _members(small.project.path, "rois") == set()
    assert (tmp_path / "small.h5").stat().st_size < (tmp_path / "full.h5").stat().st_size
    with pytest.raises(ValueError, match="deleted ROI"):
        small.refit()
    assert full.id == small.id


def test_each_object_is_written_once_for_two_models_of_one_calibration_set(source, tmp_path):
    project, model, _scan = source
    other = model.refit(name="second")  # the same calibration set, input contract, recipe
    target = tmp_path / "line.h5"
    project.copy_model(model, target)
    project.copy_model(model, target)  # again: nothing new
    project.copy_model(other, target)
    assert _members(target, "models") == {model.id, other.id}
    assert len(_members(target, "calibration_sets")) == 1
    assert len(_members(target, "rois")) == len(
        project.workspace.calibration_sets[model.record.calibration_set_id].roi_ids)


def test_an_object_of_the_target_with_the_same_id_and_other_content_is_refused(source,
                                                                               tmp_path):
    project, model, _scan = source
    other = model.refit(name="second")
    target = tmp_path / "line.h5"
    project.copy_model(model, target)
    with h5py.File(target, "r+") as f:  # the target's input contract is another one now
        f[f"input_contracts/{model.record.input_contract_id}"].attrs["n_bands"] = 999
    with pytest.raises(ValueError, match="other content.*n_bands"):
        project.copy_model(other, target)
    assert _members(target, "models") == {model.id}, "nothing written"


def test_a_target_name_the_target_project_has_already_is_refused(source, tmp_path):
    project, model, _scan = source
    target = Project.create(tmp_path / "line.h5")
    target.add_target("API", unit="%")  # another target of that name
    with pytest.raises(ValueError, match="already has a target called 'API'"):
        project.copy_model(model, target.path)
    assert _members(target.path, "models") == set()


def test_the_copy_reads_no_pixels(source, tmp_path, monkeypatch):
    """The groups are copied by HDF5, compressed chunks as they are: no ROI pixel passes
    through memory (a copy through numpy would read every one)."""
    project, model, _scan = source
    read: list[str] = []
    real = h5py.Dataset.__getitem__

    def recording(self, key):
        read.append(self.name)
        return real(self, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", recording)
    project.copy_model(model, tmp_path / "line.h5")
    assert not [name for name in read if name.endswith("/spectra")], read


def test_a_retired_model_is_not_copied(source, tmp_path):
    project, model, _scan = source
    model.retire("replaced")
    with pytest.raises(ValueError, match="retired"):
        project.copy_model(model.id, tmp_path / "line.h5")

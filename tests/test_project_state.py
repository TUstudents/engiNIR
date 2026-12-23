"""ProjectState: the viewer's mirror of a project, written only through ``Project``.

Every change is written at once, signalled, and validated against the
project's relationships before anything is written; opening a project reads
no ROI spectra and no artifact arrays until they are needed.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from enginir.errors import ProjectRelationshipError
from enginir.project import PredictionRun
from enginir.viewer._state import ProjectState

from tests import _project_payloads as build
from tests._hdf5_counts import counting_opens
from tests._qt import wait_until
from tests._sessions import CoreSession

N_BANDS = 50


@pytest.fixture()
def wl():
    return np.linspace(900, 1700, N_BANDS, dtype=np.float32)


def _spectra(n_pixels: int = 4) -> np.ndarray:
    return np.arange(n_pixels * N_BANDS, dtype=np.uint16).reshape(n_pixels, N_BANDS)


@pytest.fixture()
def state(tmp_path, wl, qapp) -> ProjectState:
    """A project with two datasets, a target, a recipe, an input contract and one ROI."""
    ps = ProjectState()
    ps.new_project(str(tmp_path / "project.h5"))
    for name in ("a", "b"):
        ps.register_dataset(build.dataset(wl, f"dataset_{name}"))
        ps.set_active_reference_correction(build.reference_correction(f"dataset_{name}", f"cal_{name}"))
    ps.define_target(build.target())
    ps.register_recipe("recipe_1", build.recipe_payload())
    ps.register_input_contract(build.input_contract(wl))
    ps.add_roi(build.roi(wl, "roi_1", "dataset_a", "cal_a"), _spectra())
    return ps


@pytest.fixture()
def fitted(state) -> ProjectState:
    """``state`` with a value, a calibration set and a model with its artifacts."""
    wl = state.datasets["dataset_a"].wavelengths
    state.assign_target_to_roi(build.assignment("roi_1", value=12.3))
    state.create_calibration_set(build.calibration_set(["roi_1"], dataset_ids=["dataset_a"]))
    state.register_model(build.model_record(artifact_refs={
        "prediction_model": build.prediction_model_payload(wl),
        "cv_outputs": {"roi_ids": np.array(["roi_1"], dtype=object),
                       "y_true_roi": np.array([12.3], dtype=np.float32),
                       "y_pred_roi": np.array([12.0], dtype=np.float32)}}))
    return state


def test_rois_and_values_are_written_signalled_and_reopen_with_their_ids(state, wl):
    changed, targets, values = [], [], []
    state.rois_changed.connect(lambda: changed.append(True))
    state.targets_changed.connect(lambda: targets.append(True))
    state.target_assignments_changed.connect(lambda: values.append(True))

    spectra = _spectra(6)
    state.add_roi(build.roi(wl, "roi_2", "dataset_b", "cal_b", n_pixels=6,
                            spatial_bounds=(0, 1, 0, 2)), spectra)
    state.define_target(build.target("target_2", "protein"))
    state.assign_target_to_roi(build.assignment("roi_2", "target_2", 19.4))
    assert (changed, targets, values) == ([True], [True], [True])
    roi = state.rois["roi_2"]
    assert not hasattr(roi, "spectra"), "ROI spectra stay in the file"
    assert roi.spectra_storage_key == "/rois/roi_2/spectra"
    np.testing.assert_array_equal(roi.load_spectra(state.project_path), spectra)

    reopened = ProjectState()
    reopened.open_project(state.project_path)
    assert (reopened.rois["roi_2"].dataset_id, reopened.rois["roi_2"].reference_correction_id) == (
        "dataset_b", "cal_b")
    assert reopened.active_reference_correction_ids == {"dataset_a": "cal_a", "dataset_b": "cal_b"}
    assert reopened.target_assignments[("roi_2", "target_2")].value == pytest.approx(19.4)

    state.remove_roi("roi_2")
    assert "roi_2" not in state.rois and changed == [True, True]


def test_changes_are_written_without_rereading_the_project(state, wl):
    state.ask_reason = lambda change: "a test"
    with patch.object(state.project, "_reload", side_effect=AssertionError("reload")):
        state.register_dataset(build.dataset(wl, "dataset_c"))
        state.set_active_reference_correction(build.reference_correction("dataset_c", "cal_c"))
        state.register_recipe("recipe_2", build.recipe_payload(snv=True))
        state.register_input_contract(build.input_contract(wl, "signal_2"))
        state.add_roi(build.roi(wl, "roi_2", "dataset_a", "cal_a"), _spectra())
        state.define_target(build.target("target_2", "protein"))
        state.assign_target_to_roi(build.assignment("roi_2", "target_2", 8.5))
        state.create_calibration_set(build.calibration_set(["roi_2"], target_id="target_2",
                                                 dataset_ids=["dataset_a"]))
        state.register_model(build.model_record())
        state.remove_roi("roi_2")
    assert state.models["model_1"].calibration_set_id == "calibration_set_1"


def test_a_pasted_column_of_values_labels_or_jobs_is_one_write(state, wl, monkeypatch):
    """On a network drive each open of the project costs about 0.8 s, and a pasted column of
    15 values opened it 15 times (plan project-io, I3)."""
    for i in range(2, 6):
        state.add_roi(build.roi(wl, f"roi_{i}", "dataset_a", "cal_a"), _spectra())
    ids = [f"roi_{i}" for i in range(1, 6)]
    path = state.project_path
    for edit in (
            lambda: state.set_roi_values([(roi_id, "target_1", 10.0 + i)
                                          for i, roi_id in enumerate(ids)]),
            lambda: state.set_roi_values([("roi_1", "target_1", None),
                                          ("roi_2", "target_1", 20.0)]),
            lambda: state.set_roi_samples([(roi_id, "S-1") for roi_id in ids[:4]]
                                          + [("roi_5", None)]),
            lambda: state.set_roi_roles([(roi_id, "prediction") for roi_id in ids[3:]])):
        with counting_opens(monkeypatch, path) as opens:
            edit()
            state.wait_for_writes()  # written behind (I5)
        assert opens.modes == ["r+"], opens.modes

    reopened = ProjectState()
    reopened.open_project(path)
    values = {roi_id: a.value for (roi_id, _t), a in reopened.target_assignments.items()}
    assert values == pytest.approx({"roi_2": 20.0, "roi_3": 12.0, "roi_4": 13.0, "roi_5": 14.0})
    assert [reopened.rois[r].sample for r in ids] == ["S-1"] * 4 + [None]
    assert [reopened.rois[r].role for r in ids] == ["calibration"] * 3 + ["prediction"] * 2

    with counting_opens(monkeypatch, path) as opens, pytest.raises(KeyError, match="roi_9"):
        state.set_roi_samples([("roi_1", "S-2"), ("roi_9", "S-2")])
    assert opens.writes == 0 and state.project.workspace.rois["roi_1"].sample == "S-1"
    from enginir.io.project_store import save_roi_samples
    with pytest.raises(KeyError, match="roi_9"):
        save_roi_samples(path, [("roi_1", "S-2"), ("roi_9", "S-2")])
    reopened.open_project(path)
    assert reopened.rois["roi_1"].sample == "S-1", "a batch with a missing ROI writes nothing"


def test_a_second_window_takes_a_write_from_memory_without_reading_the_project(
        state, wl, qapp, monkeypatch):
    """Every write made the other windows on the project read it again: about 10 s each on a
    network drive (plan project-io, I4)."""
    from enginir.io import project_store

    other = ProjectState()
    other.open_project(state.project_path)
    loads: list[str] = []
    real_load = project_store.load_project_store
    monkeypatch.setattr(project_store, "load_project_store",
                        lambda path, **kw: loads.append(str(path)) or real_load(path, **kw))
    signals: list[str] = []
    other.rois_changed.connect(lambda: signals.append("rois"))
    other.target_assignments_changed.connect(lambda: signals.append("values"))
    try:
        state.add_roi(build.roi(wl, "roi_2", "dataset_a", "cal_a"), _spectra())
        state.set_roi_values([("roi_2", "target_1", 5.0)])
        assert "roi_2" in other.rois and ("roi_2", "target_1") in other.target_assignments
        wait_until(qapp, lambda: {"rois", "values"} <= set(signals))
        other.set_roi_samples([("roi_2", "S-9")])  # the other window writes on top
        assert state.rois["roi_2"].sample == "S-9"
        assert loads == [], "no window read the project file"

        other.writing = True  # in its own large write: it takes nothing, reads afterwards
        state.set_roi_values([("roi_1", "target_1", 7.0)])
        assert ("roi_1", "target_1") not in other.target_assignments
        qapp.processEvents()
        assert loads == []
        other.writing = False
        wait_until(qapp, lambda: loads == [state.project_path])
        assert other.target_assignments[("roi_1", "target_1")].value == pytest.approx(7.0)
    finally:
        other.close()

    reopened = ProjectState()
    reopened.open_project(state.project_path)
    assert reopened.rois["roi_2"].sample == "S-9"
    assert reopened.target_assignments[("roi_2", "target_1")].value == pytest.approx(5.0)


def _refused(match: str, write) -> None:
    with pytest.raises(ProjectRelationshipError, match=match):
        write()


def test_broken_relationships_are_refused_before_anything_is_written(state, wl):
    _refused("missing reference_correction_id 'cal_missing'", lambda: state.add_roi(
        build.roi(wl, "roi_orphan", "dataset_a", "cal_missing"), _spectra()))
    _refused("missing target_id 'target_missing'", lambda: state.create_calibration_set(
        build.calibration_set(["roi_1"], target_id="target_missing", dataset_ids=["dataset_a"])))
    state.create_calibration_set(build.calibration_set(["roi_1"], dataset_ids=["dataset_a"]))
    _refused("missing input_contract_id 'signal_missing'", lambda: state.register_model(
        build.model_record(input_contract_id="signal_missing")))
    state.register_model(build.model_record(
        artifact_refs={"prediction_model": build.prediction_model_payload(wl)}))

    def prediction(**fields):
        values = dict(prediction_run_id="prediction_1", dataset_id="dataset_a",
                      reference_correction_id="cal_a", model_id="model_1",
                      input_contract_id="signal_1", preprocessing_recipe_id="recipe_1",
                      artifact_refs={"y_pred": np.array([1.0], dtype=np.float32)},
                      created_at=build.T0)
        return PredictionRun(**{**values, **fields})

    _refused("missing model_id 'model_missing'", lambda: state.project.save_prediction_run(
        prediction(model_id="model_missing")))
    _refused("uses reference correction 'cal_b' of dataset 'dataset_b'",
             lambda: state.project.save_prediction_run(prediction(reference_correction_id="cal_b")))

    reopened = ProjectState()
    reopened.open_project(state.project_path)
    assert set(reopened.rois) == {"roi_1"}
    assert set(reopened.calibration_sets) == {"calibration_set_1"}
    assert set(reopened.models) == {"model_1"}
    assert reopened.project.workspace.predictions == {}


def test_a_deleted_roi_leaves_its_calibration_set_stale_but_the_model_usable(fitted, wl):
    assert fitted.calibration_sets_referencing_roi("roi_1") == ["calibration_set_1"]
    assert fitted.models_for_calibration_sets(["calibration_set_1"]) == ["model_1"]
    fitted.ask_reason = lambda change: None
    fitted.remove_roi("roi_1")
    assert "roi_1" in fitted.rois, "canceled: a model used it, and no reason was given"
    fitted.ask_reason = lambda change: "wrong tablet"
    fitted.remove_roi("roi_1")
    assert fitted.project.audit_trail()[-1].reason == "wrong tablet"

    reopened = ProjectState()
    reopened.open_project(fitted.project_path)
    assert "roi_1" not in reopened.rois
    assert reopened.calibration_sets["calibration_set_1"].roi_ids == ["roi_1"]
    assert reopened.missing_roi_ids_for_calibration_set("calibration_set_1") == ["roi_1"]
    assert reopened.build_prediction_job_context(model_id="model_1").model_record \
        .model_id == "model_1"
    refit = CoreSession()
    refit.open_project(fitted.project_path)
    with pytest.raises(ValueError, match="cannot be altered or refit"):
        refit.fit_model(calibration_set_id="calibration_set_1", input_contract_id="signal_1",
                            model_type="PLS", hyperparameters={"n_components": 1})

    reopened.add_roi(build.roi(wl, "roi_2", "dataset_a", "cal_a"), _spectra())
    reopened.create_calibration_set(build.calibration_set(["roi_2"], "calibration_set_2",
                                                dataset_ids=["dataset_a"]))
    assert reopened.calibration_sets["calibration_set_2"].roi_ids == ["roi_2"]

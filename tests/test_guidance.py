"""Checks and verdicts (headless-workflow contract, Guidance).

``Project.checks()`` must find what a reviewer found by hand on a real
project: missing files, values that differ within a sample, an optimistic
cross-validation, a model that no longer matches its ROIs, pixels far from
the model. ``Model.verdict()`` condenses a model into one level.
"""

from __future__ import annotations

import os
from dataclasses import replace

import numpy as np
import pytest

from enginir import Project
from enginir import _guidance as guidance
from enginir._guidance import Q2_GOOD, RPD_GOOD, RPD_MIN
from enginir._workflow import Model
from enginir.io import save_hdf5

N_BANDS, HEIGHT, FRAMES = 12, 4, 3


def _scan(path, contents, *, wavelengths=None, seed=1):
    """A scan with one block of FRAMES frames per value in ``contents``."""
    rng = np.random.default_rng(seed)
    peak = np.exp(-((np.arange(N_BANDS) - N_BANDS / 2) / 2) ** 2)
    content = np.repeat(np.asarray(contents, dtype=float), FRAMES)[:, None, None]
    cube = 2500 - 150 * content * peak + rng.normal(0, 3, (len(content), HEIGHT, N_BANDS))
    save_hdf5(str(path), cube.astype(np.uint16),
              np.linspace(1000, 1600, N_BANDS) if wavelengths is None else wavelengths)
    return str(path)


def _add_rois(dataset, prefix, contents, *, sample=None, target="API"):
    rois = []
    for i, value in enumerate(contents):
        roi = dataset.add_roi(f"{prefix}{i}", frames=(FRAMES * i, FRAMES * i + FRAMES - 1),
                              rows=(0, HEIGHT - 1), values={target: float(value)})
        if sample is not None:
            dataset.project.set_sample(roi, sample)
        rois.append(roi)
    return rois


def _project(tmp_path, contents=np.linspace(1, 6, 8)):
    """One scan, one ROI per value: nothing to complain about."""
    project = Project.create(tmp_path / "project.h5")
    project.add_target("API", unit="%")
    scan = project.add_dataset(_scan(tmp_path / "scan.h5", contents))
    _add_rois(scan, "s", contents)
    return project, scan


def _two_level_project(tmp_path, *, sample_labels):
    """Two scans, each with four ROIs of one value: the fit can learn the scan."""
    project = Project.create(tmp_path / "project.h5")
    project.add_target("API", unit="%")
    for name, value in (("low", 2.0), ("high", 5.0)):
        scan = project.add_dataset(_scan(tmp_path / f"{name}.h5", [value] * 4,
                                         seed=int(value)))
        _add_rois(scan, name, [value] * 4, sample=name if sample_labels else None)
    return project


def _by_id(checks):
    found = {}
    for check in checks:
        found.setdefault(check.check_id, []).append(check)
    return found


def _open_ids(checks):
    return sorted(check.check_id for check in checks if check.is_open)


def test_an_empty_project_asks_for_a_dataset_then_rois_then_a_target(tmp_path):
    project = Project.create(tmp_path / "project.h5")
    (only,) = project.checks()
    assert (only.check_id, only.step, only.severity) == ("data.none", "data", "attention")
    assert only.fix is not None and only.fix.action == "add_dataset"

    scan = project.add_dataset(_scan(tmp_path / "scan.h5", [1, 2, 3]))
    assert _open_ids(project.checks()) == ["rois.none"]

    scan.add_roi("a", frames=(0, 2), rows=(0, HEIGHT - 1))
    assert _open_ids(project.checks()) == ["values.no_target"]


def test_a_value_that_differs_within_its_sample_is_named(tmp_path):
    project, scan = _project(tmp_path, contents=[4, 4, 4, 4, 7, 7])
    for name in ("s0", "s1", "s2", "s3"):
        project.set_sample(name, "L4")
    assert "values.differ_within_sample" not in _by_id(project.checks())

    project.set_value("s3", "API", 5.0)
    (odd,) = _by_id(project.checks())["values.differ_within_sample"]
    assert odd.severity == "attention"
    assert odd.roi_ids == (project.roi("s3").roi_id,)
    assert "s3" in odd.message and "'L4'" in odd.message and "(4)" in odd.message
    assert odd.fix is not None and odd.fix.arguments == {"roi_id": project.roi("s3").roi_id}

    # Without a majority no ROI is singled out.
    project.set_value("s2", "API", 5.0)
    (tie,) = _by_id(project.checks())["values.differ_within_sample"]
    assert len(tie.roi_ids) == 4


def test_files_that_are_gone_and_bands_without_wavelengths_are_reported(tmp_path):
    project = Project.create(tmp_path / "project.h5")
    project.add_target("API", unit="%")
    path = _scan(tmp_path / "scan.h5", [1, 2, 3], wavelengths=np.arange(N_BANDS, dtype=float))
    scan = project.add_dataset(path)
    _add_rois(scan, "s", [1, 2, 3])
    found = _by_id(project.checks())
    assert found["data.files_found"][0].severity == "ok"
    (axis,) = found["data.no_wavelengths"]
    assert axis.severity == "info" and axis.dataset_ids == (scan.record.dataset_id,)

    os.rename(path, tmp_path / "moved_away.bin")
    reopened = Project.open(project.path)
    (gone,) = _by_id(reopened.checks())["data.files_missing"]
    assert gone.severity == "attention" and gone.dataset_ids == (scan.record.dataset_id,)
    assert gone.fix is not None and gone.fix.action == "locate_dataset"
    assert not any(check.check_id.startswith("data.files")
                   for check in reopened.checks(files=False))


@pytest.mark.parametrize("sample_labels", [True, False])
def test_an_optimistic_cross_validation_is_a_check_with_its_fix(tmp_path, sample_labels):
    project = _two_level_project(tmp_path, sample_labels=sample_labels)
    model = project.fit("API", n_components=1, fit_spec={"folds": {"group_by": "roi"}})
    assert "one_level_per_file" in str(model.record.cv_spec["warnings"])

    (check,) = _by_id(model.checks())["model.validation.one_level_per_file"]
    assert check.severity == "attention" and check.model_run_id == model.record.model_run_id
    assert check.fix is not None
    if sample_labels:
        assert check.fix.action == "fit_again"
        assert check.fix.arguments == {"model_run_id": model.record.model_run_id,
                                       "group_by": "sample"}
    else:
        assert check.fix.action == "edit_samples" and len(check.fix.arguments["roi_ids"]) == 8
    assert check in project.checks(), "the project lists the checks of its models"

    if sample_labels:  # held out by sample already, the labels are what needs a look
        by_sample = project.fit("API", n_components=1, fit_spec={"folds": {"group_by": "sample"}})
        found = _by_id(by_sample.checks()).get("model.validation.one_level_per_file", [])
        assert all(c.fix is not None and c.fix.action == "edit_samples" for c in found)
    assert model.verdict().level != "good"


def test_a_model_reports_what_changed_in_its_calibration_set(tmp_path):
    project, scan = _project(tmp_path)
    model = project.fit("API", n_components=1)
    assert not [check for check in model.checks() if check.check_id in (
        "model.values_changed", "model.rois_deleted", "model.rois_added")]

    project.set_value("s2", "API", 9.0, reason="assay repeated")
    (changed,) = _by_id(model.checks())["model.values_changed"]
    assert changed.roi_ids == (project.roi("s2").roi_id,)
    assert changed.fix is not None and changed.fix.action == "refit"

    scan.add_roi("new", frames=(0, 1), rows=(0, 1), values={"API": 1.0})
    (added,) = _by_id(model.checks())["model.rois_added"]
    assert added.severity == "info" and added.roi_ids == (project.roi("new").roi_id,)

    deleted_id = project.roi("s5").roi_id
    project.remove_roi(deleted_id, reason="wrong tablet")
    found = _by_id(project.model(model.name).checks())
    assert found["model.rois_deleted"][0].roi_ids == (deleted_id,)
    assert found["model.values_changed"][0].fix is None, "a refit is refused after a deletion"


def test_the_checks_read_each_models_values_once_and_never_its_pixel_diagnostics(tmp_path,
                                                                                 monkeypatch):
    """The viewer asks for the checks and verdicts after every change; each used to read
    a model's whole diagnostics (1-2 s per model on a network drive; plan network-speed,
    P2)."""
    from enginir import _workflow

    project, _scan = _project(tmp_path)
    first = project.fit("API", n_components=1)
    second = project.fit("API", n_components=2)
    reads: list[tuple[str, tuple[str, ...]]] = []
    real = _workflow.store.load_model_run_artifact_refs

    def counting(path, model_run_id, keys=None):
        reads.append((model_run_id, tuple(keys or ())))
        return real(path, model_run_id, keys)

    monkeypatch.setattr(_workflow.store, "load_model_run_artifact_refs", counting)
    for _ in range(3):
        project.checks(predict=False)
        for model in (first, second):
            model.checks()
            model.verdict()
            project.model(model.name).verdict()  # a new Model object of the same run
    assert len(reads) == len(set(reads)), "each stored result is read once"
    assert all(keys and "diagnostics" not in keys for _run, keys in reads), reads
    assert {(run, keys) for run, keys in reads if keys == ("cv_outputs",)} == {
        (first.record.model_run_id, ("cv_outputs",)), (second.record.model_run_id, ("cv_outputs",))}
    project.set_value("s2", "API", 9.0, reason="assay repeated")
    assert "model.values_changed" in _by_id(first.checks()), "the cache keeps the used values"


def _with_metrics(model, **metrics):
    return Model(model.project, replace(model.record, metrics={**model.record.metrics, **metrics}))


def test_the_verdict_follows_its_thresholds_and_the_open_checks(tmp_path):
    project, _scan_ = _project(tmp_path, contents=np.linspace(1, 6, 24))  # as E1655 asks
    model = project.fit("API", n_components=1)
    assert not [check for check in model.checks() if check.is_open], "a clean project"

    def level(**metrics):
        return _with_metrics(model, **metrics).verdict().level

    assert level(rpd=RPD_GOOD, r2=Q2_GOOD) == "good"
    assert level(rpd=RPD_GOOD - 0.01, r2=0.9) == "usable_with_care"
    assert level(rpd=3.0, r2=Q2_GOOD - 0.01) == "usable_with_care"
    assert level(rpd=RPD_MIN, r2=0.6) == "usable_with_care"
    assert level(rpd=RPD_MIN - 0.01, r2=0.6) == "not_usable"
    assert level(rpd=2.0, r2=0.49) == "not_usable"

    good = _with_metrics(model, rpd=4.0, r2=0.94, rmsecv=0.25).verdict()
    assert good.summary == "Good. RMSECV 0.25 %, Q² 0.94, RPD 4."
    assert good.reasons == () and good.evidence == tuple(model.checks())

    # An open check takes a model with good figures down one level, never to "not usable".
    project.set_value("s2", "API", 9.0, reason="assay repeated")
    care = _with_metrics(model, rpd=4.0, r2=0.94).verdict()
    assert care.level == "usable_with_care"
    assert care.summary.endswith(f"1 value(s) changed after '{model.name}' was fitted.")
    assert len(care.reasons) == 1
    # A model that is not usable says why first, not what else is open.
    poor = _with_metrics(model, rpd=1.2, r2=0.3).verdict()
    assert poor.level == "not_usable" and len(poor.reasons) == 2
    assert poor.summary.endswith("(RPD 1.2, Q² 0.3).")


def test_a_small_model_gets_its_distance_check(tmp_path):
    # With 16 ROIs or fewer the per-ROI shares are stored as HDF5 attributes,
    # not datasets; the check must still read them (external review, 1.6.0).
    project, _scan = _project(tmp_path)
    model = project.fit("API", n_components=1)
    guidance._STORED.clear()
    assert np.asarray(model.diagnostics["roi_share_above_dcrit"]).size == 8
    assert "model.distance" in _by_id(model.checks())


# -- predict.rois_outside: prediction ROIs outside the newest model -------------------


def _count_predictions(monkeypatch) -> list[str]:
    calls: list[str] = []
    original = Model.roi_prediction

    def counted(self, rois=None):
        calls.append(self.record.model_run_id)
        return original(self, rois)

    monkeypatch.setattr(Model, "roi_prediction", counted)
    return calls


def test_a_prediction_roi_outside_the_newest_model_is_named_once_predicted(tmp_path, monkeypatch):
    from tests._scans import tray_project

    project, _dataset, _path = tray_project(tmp_path, odd="t09")
    project.set_job("t10", "calibration")  # prediction ROIs: t08 (normal) and t09 (odd)
    older = project.fit("API", n_components=1, cv=3)
    newest = project.fit("API", n_components=2, cv=3)
    calls = _count_predictions(monkeypatch)

    assert "predict.rois_outside" not in _by_id(project.checks(predict=False))
    assert calls == [], "predict=False predicts nothing"

    (check,) = _by_id(project.checks())["predict.rois_outside"]
    assert check.severity == "attention" and check.is_open
    assert check.roi_ids == (project.roi("t09").roi_id,)
    assert check.model_run_id == newest.record.model_run_id != older.record.model_run_id
    assert "1 prediction ROI(s) are outside" in check.message and "0.95" in check.message
    assert check.fix is not None and check.fix.arguments == {"roi_id": project.roi("t09").roi_id}
    assert calls == [newest.record.model_run_id]

    project.checks()
    assert calls == [newest.record.model_run_id], "a second call predicts nothing (cached)"


def test_prediction_rois_within_the_model_are_said_to_be(tmp_path):
    from tests._scans import tray_project

    project, _dataset, _path = tray_project(tmp_path)
    project.set_job("t10", "calibration")  # prediction ROIs: t08 and t09
    model = project.fit("API", n_components=2, cv=3)
    # t09 has some pixels above DCrit: more than the median calibration ROI, fewer than the
    # 90th percentile, so it is inside (a rule with the median would call it outside).
    high = np.percentile(np.asarray(model.diagnostics["roi_share_above_dcrit"]), 90)
    median = np.median(np.asarray(model.diagnostics["roi_share_above_dcrit"]))
    t09 = next(row for row in model.predict_rois(["t09"]).rois)
    assert median < t09.share_above_dcrit <= high
    checks = _by_id(project.checks())
    assert "predict.rois_outside" not in checks
    (ready,) = checks["predict.rois_ready"]
    assert ready.message.endswith(f"; all lie within '{model.name}'.")
    (fast,) = _by_id(project.checks(predict=False))["predict.rois_ready"]
    assert "all lie within" not in fast.message, "not claimed without predicting"


def test_a_prediction_roi_the_model_refuses_is_named_not_counted_as_ready(tmp_path):
    """An ROI of an already corrected dataset, for a model of reflectance from references:
    the run refuses it, so the checks name it with the reason and count only the other."""
    from tests._scans import every_stored_object_project

    project = Project.open(every_stored_object_project(tmp_path))
    scan = next(d for d in project.datasets.values()
                if d.reference_correction.mode == "dark_white_reference")
    scan.add_roi("p1", frames=(0, 2), rows=(0, 3), job="prediction")
    checks = _by_id(project.checks())
    (ready,) = checks["predict.rois_ready"]
    assert ready.message.startswith("1 prediction ROI(s) can be predicted")
    assert ready.roi_ids == (project.roi("p1").roi_id,)
    (refused,) = checks["predict.rois_refused"]
    assert refused.severity == "attention" and refused.roi_ids == (project.roi("p0").roi_id,)
    assert "p0: " in refused.message and "already_corrected" in refused.message
    assert refused.fix is not None and refused.fix.arguments == {"roi_id": project.roi("p0").roi_id}


def test_only_refusals_by_the_input_contract_are_kept_and_late_rois_are_looked_at(
        tmp_path, monkeypatch):
    """A failed read refuses an ROI this time only; the next checks predict it. An ROI
    added after the checks found a model without the rule is still looked at."""
    from enginir.prediction import _rois
    from tests._scans import every_stored_object_project

    project = Project.open(every_stored_object_project(tmp_path))
    scan = next(d for d in project.datasets.values()
                if d.reference_correction.mode == "dark_white_reference")
    scan.add_roi("p1", frames=(0, 2), rows=(0, 3), job="prediction")
    p1 = project.roi("p1").roi_id
    real_read = _rois.load_roi_spectra_batch

    def failing(path, keys):
        if any(p1 in key for key in keys):
            raise KeyError("the drive went away")
        return real_read(path, keys)

    monkeypatch.setattr(_rois, "load_roi_spectra_batch", failing)
    (refused,) = _by_id(project.checks())["predict.rois_refused"]
    assert set(refused.roi_ids) == {p1, project.roi("p0").roi_id}
    monkeypatch.setattr(_rois, "load_roi_spectra_batch", real_read)
    checks = _by_id(project.checks())
    (refused,) = checks["predict.rois_refused"]
    assert refused.roi_ids == (project.roi("p0").roi_id,), "the contract refusal is kept"
    assert checks["predict.rois_ready"][0].roi_ids == (p1,), "the failed read is not"

    model = max(project.models.values(), key=lambda m: m.record.created_at)
    key = (os.path.normcase(os.path.abspath(project.path)), model.record.model_run_id)
    has_rule, known, kept = guidance._OUTSIDE[key]
    guidance._OUTSIDE[key] = (False, known, kept)  # a model without the 0.95 shares
    corrected = next(d for d in project.datasets.values()
                     if d.reference_correction.mode == "already_corrected")
    corrected.add_roi("p2", frames=(0, 2), rows=(0, 3), job="prediction")
    (refused,) = _by_id(project.checks())["predict.rois_refused"]
    assert project.roi("p2").roi_id in refused.roi_ids


def test_a_refused_roi_added_later_keeps_the_outside_check(tmp_path):
    """An ROI the model refuses, added after the checks ran, predicts nothing: it must not
    turn the model into one without the rule (the outside check would vanish)."""
    from tests._scans import tray_project

    project, _dataset, _path = tray_project(tmp_path)
    model = project.fit("API", n_components=2, cv=3)
    assert "predict.rois_outside" in _by_id(project.checks())
    raw = tmp_path / "raw.h5"
    save_hdf5(raw, np.full((4, 5, 24), 2000, dtype=np.uint16), np.linspace(1000, 1600, 24))
    counts = project.add_dataset(raw, unit="DN")
    counts.add_roi("raw", frames=(0, 3), rows=(0, 4), job="prediction")
    checks = _by_id(project.checks())
    assert "predict.rois_refused" in checks
    assert "predict.rois_outside" in checks, f"still judged by '{model.name}'"


def test_the_distance_share_counts_the_pixels_the_exclusion_removed(tmp_path):
    """Each ROI's share above DCrit is over all its drawn pixels; weighting it by the kept
    pixels only understated the model's share (21.5 % read as 13.4 %, "ok")."""
    from tests._scans import tray_project

    project, _dataset, _path = tray_project(tmp_path)
    model = project.fit("API", n_components=2, cv=3)
    roi_ids = np.array([f"r{i}" for i in range(10)])
    key = (str(project.path), model.record.model_run_id)
    guidance._STORED[(*key, "diagnostics")] = {
        "roi_ids": roi_ids,
        "roi_share_above_dcrit": np.array([0.6] * 3 + [0.05] * 7),
        "roi_score_pixels": np.array([400] * 3 + [950] * 7)}
    guidance._STORED[(*key, "exclusion")] = {
        "roi_ids": roi_ids, "counts": np.array([600] * 3 + [50] * 7)}
    try:
        check = guidance._distance_check(model)
    finally:
        guidance._STORED.pop((*key, "diagnostics"), None)
        guidance._STORED.pop((*key, "exclusion"), None)
    assert check is not None and check.severity == "attention"
    assert check.message.startswith("21.5 %")


def test_components_the_data_do_not_support_are_named_with_the_count_to_refit(tmp_path):
    """SNV lowers the rank of the 12 bands to 11: a twelfth component has no score
    variance, and then T² is NaN for every pixel (prediction-runtime contract)."""
    from enginir import PreprocessingRecipe

    project, _scan = _project(tmp_path)
    snv = PreprocessingRecipe(snv=True)
    supported = project.fit("API", recipe=snv, n_components=N_BANDS - 1)
    beyond = project.fit("API", recipe=snv, n_components=N_BANDS)
    assert "model.supported_components" not in _by_id(supported.checks())
    [check] = _by_id(beyond.checks())["model.supported_components"]
    assert check.is_open and f"support {N_BANDS - 1}:" in check.message
    assert check.fix is not None and check.fix.action == "refit"
    assert check.fix.arguments == {"model_run_id": beyond.record.model_run_id,
                                   "n_components": N_BANDS - 1}
    assert np.isnan(beyond.diagnostics["t2"]).all(), "what the check explains"
    assert np.isnan(beyond.diagnostics["roi_share_above_t2crit"]).all(), "not 0 %"


def test_a_model_fitted_before_the_relative_cutoff_is_refit_with_its_own_components(
        tmp_path, monkeypatch):
    """Before 1.9.3 a score variance below an absolute 1e-10 was dropped, also a real one
    of small-scale data: such a model is refit with the components it has, not fewer."""
    from enginir import PreprocessingRecipe
    from enginir.project._models import SOFTWARE_PACKAGES

    monkeypatch.setattr("enginir.modeling._service.software_versions",
                        lambda: dict.fromkeys(SOFTWARE_PACKAGES, "1.9.2"))
    project, _scan = _project(tmp_path)
    old = project.fit("API", recipe=PreprocessingRecipe(snv=True), n_components=N_BANDS)
    [check] = _by_id(old.checks())["model.supported_components"]
    assert check.is_open and "before 1.9.3" in check.message
    assert check.fix is not None and check.fix.arguments == {
        "model_run_id": old.record.model_run_id, "n_components": N_BANDS}


def test_fewer_calibration_samples_than_astm_e1655_asks_are_named(tmp_path):
    """ASTM E1655 §17.4 and §17.5: at least 24 calibration samples for up to three
    components, 6 (A + 1) above; a sample is a sample label, else an ROI, never a pixel
    (decided 2026-12-12). The fix refits with the components the samples allow."""

    def checked(name, n_rois, n_components, *, pairs=False):
        (tmp_path / name).mkdir()
        project, _scan = _project(tmp_path / name, contents=np.linspace(1, 6, n_rois))
        if pairs:  # two ROIs of each tablet
            for i, roi in enumerate(sorted(project.workspace.rois.values(),
                                           key=lambda roi: roi.name)):
                project.set_sample(roi, f"T{i // 2}")
        model = project.fit("API", n_components=n_components)
        return model, _by_id(model.checks()).get("model.calibration_size", [])

    model, [check] = checked("23", 23, 2)
    assert check.is_open and "23 calibration samples" in check.message
    assert "at least 24: add samples" in check.message and check.fix is None
    assert checked("24", 24, 2)[1] == []
    model, [check] = checked("29", 29, 4)
    assert "at least 30." in check.message
    assert check.fix is not None and check.fix.arguments == {
        "model_run_id": model.record.model_run_id, "n_components": 3}
    assert checked("30", 30, 4)[1] == []
    model, [check] = checked("pairs", 24, 2, pairs=True)
    assert "12 calibration samples" in check.message, "replicate ROIs are one sample"
    assert model.verdict().level != "good", "an open check lowers the verdict"


def test_replicates_held_out_in_different_folds_are_a_check_that_follows_the_labels(tmp_path):
    contents = np.repeat(np.linspace(1, 6, 8), 2)  # two measurements of eight samples
    project, scan = _project(tmp_path, contents)
    model = project.fit("API", n_components=1)
    assert "model.validation.sample_split" not in _by_id(model.checks())
    assert "sample_split" not in str(model.record.cv_spec["warnings"])

    for index, roi in enumerate(scan.rois.values()):  # labelled only after the fit
        project.set_sample(roi, f"tablet {index // 2}")
    (check,) = _by_id(model.checks())["model.validation.sample_split"]
    assert check.severity == "attention" and len(check.roi_ids) == 16
    assert check.fix is not None and check.fix.arguments == {
        "model_run_id": model.record.model_run_id, "group_by": "sample"}

    per_roi = project.fit("API", n_components=1)
    assert "sample_split" in str(per_roi.record.cv_spec["warnings"])
    together = project.fit("API", n_components=1, fit_spec={"folds": {"group_by": "sample"}})
    assert "model.validation.sample_split" not in _by_id(together.checks())
    assert together.record.cv_spec["n_groups"] == 8

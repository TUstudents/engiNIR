"""The Project facade rules of the headless workflow contract."""

from __future__ import annotations

import numpy as np
import pytest

from enginir import PreprocessingRecipe, Project
from enginir._workflow import DEFAULT_BLACK_LEVEL, DEFAULT_WHITE_LEVEL
from enginir.io import save_hdf5
from tests._scans import (
    CONTENT, FRAMES_PER_SAMPLE, HEIGHT, N_BANDS, N_SAMPLES, framed_scan, labelled_project,
    scan_file, stored_counts, warnings_during,
)


def test_workflow_fits_predicts_and_reopens_identically(tmp_path):
    project, scan = labelled_project(tmp_path)
    model = project.fit("API", recipe=PreprocessingRecipe(snv=True), n_components=2)
    prediction = model.predict(scan.path)

    assert model.name == "PLS 2 LV, SNV"
    assert model.metrics["r2"] > 0.9
    per_sample = prediction.map.reshape(N_SAMPLES, -1).mean(axis=1)
    np.testing.assert_allclose(per_sample, CONTENT, atol=0.5)
    assert set(model.diagnostics) >= {"roi_ids", "y_true_roi", "y_pred_roi"}

    reopened = Project.open(project.path)
    assert list(reopened.models) == [model.name]
    assert reopened.model(model.name).metrics == model.metrics
    assert set(reopened.rois) == set(project.rois)
    assert reopened.predictions == {}, "predictions are never stored by the facade"


def test_the_facade_refuses_names_it_creates_itself(tmp_path):
    from enginir._workflow import roi_grid

    project, scan = labelled_project(tmp_path)
    with pytest.raises(ValueError, match="ROI called 's0' already exists"):
        scan.add_roi("s0", frames=(0, 0), rows=(0, 0))
    with pytest.raises(ValueError, match="ROI called 's1' already exists"):
        scan.add_rois(roi_grid(n_rows=1, n_columns=2, size=(1, 1), name_pattern="s{n}"))
    with pytest.raises(ValueError, match="target called 'API' already exists"):
        project.add_target("API", unit="%")

    first = project.fit("API", n_components=1)
    second = project.fit("API", n_components=1)
    assert (first.name, second.name) == ("PLS 1 LV, raw", "PLS 1 LV, raw (2)")
    with pytest.raises(ValueError, match="model called 'PLS 1 LV, raw' already exists"):
        project.fit("API", n_components=1, name="PLS 1 LV, raw")
    # Terminology contract (LV, PC): PCR counts principal components.
    assert project.fit("API", model="PCR", n_components=1).name == "PCR 1 PC, raw"


def _with_repeated_names(tmp_path):
    """The labelled project plus a second scan whose ROIs repeat the names s0..s5,
    stored through the typed, id-based layer as the viewer does."""
    from enginir._workflow import make_roi, read_frames

    project, scan = labelled_project(tmp_path)
    other = project.add_dataset(scan_file(tmp_path / "other.h5", offset=40.0))
    pixels = read_frames(other.path, 0, N_SAMPLES * FRAMES_PER_SAMPLE - 1)
    built = [make_roi(other.record, other.reference_correction, name=f"s{i}",
                      frames=(FRAMES_PER_SAMPLE * i, FRAMES_PER_SAMPLE * (i + 1) - 1),
                      rows=(0, HEIGHT - 1),
                      pixels=pixels[FRAMES_PER_SAMPLE * i:FRAMES_PER_SAMPLE * (i + 1)])
             for i in range(N_SAMPLES)]
    project.save_rois(built)
    return project, scan, other, [roi for roi, _spectra, _refs in built]


def test_names_are_labels_and_may_repeat(tmp_path):
    project, scan, other, repeated = _with_repeated_names(tmp_path)
    reopened = Project.open(project.path)
    assert len(reopened.workspace.rois) == 2 * N_SAMPLES  # both s0..s5 sets are stored

    # A shared name is never resolved to one of them, and name-keyed views refuse.
    with pytest.raises(KeyError, match="2 ROIs share the name 's0'"):
        reopened.roi("s0")
    with pytest.raises(KeyError, match="ROI names repeat"):
        _ = reopened.rois
    assert set(reopened.dataset(other.path).rois) == {f"s{i}" for i in range(N_SAMPLES)}

    # Ids and objects are the reproducible references.
    s0_other = reopened.roi(roi_id=repeated[0].roi_id)
    assert s0_other.dataset_id == other.record.dataset_id
    api = reopened.target(target_id=project.target("API").target_id)
    for i, roi in enumerate(repeated):
        reopened.set_value(reopened.roi(roi_id=roi.roi_id), api, float(CONTENT[i]))
    model = reopened.fit(api, n_components=1)
    calibration_set = reopened.workspace.calibration_sets[model.record.calibration_set_id]
    assert len(calibration_set.roi_ids) == 2 * N_SAMPLES
    assert reopened.model(model_id=model.record.model_id).name == model.name
    assert reopened.dataset(dataset_id=other.record.dataset_id).path == other.path


def test_id_lookups_are_strict(tmp_path):
    project, scan = labelled_project(tmp_path)
    with pytest.raises(TypeError, match="not both or neither"):
        project.roi()
    with pytest.raises(TypeError, match="not both or neither"):
        project.roi("s0", roi_id=project.roi("s0").roi_id)
    with pytest.raises(KeyError, match="No ROI with id 's0'"):
        project.roi(roi_id="s0")  # a name is never taken for an id
    (tmp_path / "b").mkdir()
    elsewhere, _scan_b = labelled_project(tmp_path / "b")
    with pytest.raises(KeyError, match="No ROI with id"):
        project.set_value(elsewhere.roi("s0"), "API", 1.0)  # an ROI of another project


def test_typed_writes_check_ids_not_names(tmp_path):
    from enginir._workflow import make_roi, read_frames

    project, scan = labelled_project(tmp_path)
    pixels = read_frames(scan.path, 0, 0)
    roi, spectra, refs = make_roi(scan.record, scan.reference_correction, name="s0", frames=(0, 0),
                                  rows=(0, 0), pixels=pixels)
    with pytest.raises(ValueError, match="ROI ids already exist or repeat"):
        project.save_rois([(roi, spectra, refs), (roi, spectra, refs)])
    project.save_rois([(roi, spectra, refs)])  # "s0" exists already: a label, accepted
    assert sum(r.name == "s0" for r in project.workspace.rois.values()) == 2


@pytest.mark.parametrize("per_sensor_pixel", [False, True])
def test_an_roi_takes_its_reference_pixels_from_per_band_or_per_pixel_references(
        tmp_path, per_sensor_pixel):
    """References ``(bands,)`` hold for every pixel; ``(height, bands)`` per sensor row."""
    from dataclasses import replace

    from enginir._workflow import make_roi, read_frames

    _project, scan = labelled_project(tmp_path)
    height, n_bands = scan.record.cube_shape[1:]
    shape = (height, n_bands) if per_sensor_pixel else (n_bands,)
    dark = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    white = dark + 1000.0
    correction = replace(scan.reference_correction, mode="dark_white_reference",
                         dark_ref_data=dark, white_ref_data=white, black_level=None,
                         white_level=None, dark_ref_source="d.h5", white_ref_source="w.h5",
                         output_signal_unit="Reflectance")
    _roi, spectra, refs = make_roi(scan.record, correction, name="r", frames=(0, 1),
                                   rows=(1, 2), pixels=read_frames(scan.path, 0, 1))
    assert refs is not None
    expected = np.tile(dark[1:3], (2, 1)) if per_sensor_pixel \
        else np.broadcast_to(dark, spectra.shape)
    assert refs[0].shape == spectra.shape
    np.testing.assert_array_equal(refs[0], expected)
    np.testing.assert_array_equal(refs[1] - refs[0], 1000.0)


@pytest.mark.parametrize("given", [
    {"dark_frames": (0, 1), "white_frames": (2, 3)},
    {"black_level": 100.0, "white_level": 3000.0},
])
def test_references_a_file_would_not_use_are_refused_not_dropped(tmp_path, given):
    """A float file's values are taken as already corrected, and raw counts (DN) stay raw:
    references given for them were dropped silently (float counts read as absorbance)."""
    project = Project.create(tmp_path / "p.h5")
    floats = scan_file(tmp_path / "floats.h5", dtype=np.float32)
    with pytest.raises(ValueError, match="floating-point values.* takes no"):
        project.add_dataset(floats, unit="Absorbance", **given)
    counts = scan_file(tmp_path / "counts.h5")
    with pytest.raises(ValueError, match=r"Raw counts \(DN\) .* take no"):
        project.add_dataset(counts, unit="DN", **given)
    assert project.workspace.datasets == {}, "nothing was written"
    assert project.add_dataset(floats, unit="Absorbance").reference_correction.mode \
        == "already_corrected"


def test_a_registered_file_is_reused_and_a_changed_one_refused(tmp_path):
    project = Project.create(tmp_path / "project.h5")
    path = scan_file(tmp_path / "scan.h5")
    project.add_dataset(path)
    project.add_dataset(path)
    assert stored_counts(project)["datasets"] == 1
    assert len(project.workspace.reference_corrections) == 1  # same content, not duplicated

    save_hdf5(path, np.zeros((2, HEIGHT, N_BANDS), np.uint16), np.linspace(1000, 1600, N_BANDS))
    with pytest.raises(ValueError, match="has shape"):
        project.add_dataset(path)


@pytest.mark.parametrize(
    ("dtype", "kwargs", "mode", "levels"),
    [(np.uint16, {}, "dark_white_reference",
      (float(DEFAULT_BLACK_LEVEL), float(DEFAULT_WHITE_LEVEL))),  # 128 / 3100 since 1.7.3
     (np.uint16, {"unit": "DN"}, "raw_dn", (None, None)),
     (np.float32, {}, "already_corrected", (None, None))],
)
def test_calibration_follows_the_data_and_unit(tmp_path, dtype, kwargs, mode, levels):
    project = Project.create(tmp_path / "project.h5")
    reference_correction = project.add_dataset(scan_file(tmp_path / "scan.h5", dtype=dtype),
                                      **kwargs).reference_correction
    assert reference_correction.mode == mode
    assert (reference_correction.black_level, reference_correction.white_level) == levels


def test_reference_spectra_calibrate_and_travel_with_each_roi(tmp_path):
    from enginir.io import load_roi_spectra_batch, iter_roi_reference_spectra

    dark = np.full((HEIGHT, N_BANDS), 100.0)
    white = np.full((2, HEIGHT, N_BANDS), 3000.0)  # a cube: averaged over frames
    project, _ = labelled_project(tmp_path, dark=dark, white=white)

    reference_correction = next(iter(project.datasets.values())).reference_correction
    np.testing.assert_array_equal(reference_correction.white_ref_data, white.mean(axis=0))
    roi = project.roi("s1")
    dark_pixels, _ = dict(iter_roi_reference_spectra(project.path, [roi.roi_id]))[roi.roi_id]
    assert dark_pixels.shape == load_roi_spectra_batch(
        project.path, [roi.spectra_storage_key])[roi.spectra_storage_key].shape
    with pytest.raises(ValueError, match="both dark and white"):
        project.add_dataset(scan_file(tmp_path / "other.h5"), dark=dark)


def test_refitting_reuses_calibration_set_recipe_and_input_contract(tmp_path):
    project, _ = labelled_project(tmp_path)
    project.fit("API", recipe=PreprocessingRecipe(snv=True), n_components=1)
    project.fit("API", recipe=PreprocessingRecipe(snv=True), n_components=2)
    counts = stored_counts(project)
    assert (counts["recipes"], counts["calibration_sets"], counts["input_contracts"],
            counts["models"]) == (1, 1, 1, 2)


def test_cross_validation_does_not_depend_on_the_random_roi_ids(tmp_path, monkeypatch):
    """Repeating an analysis in a new project (new ids) reproduces its CV metrics.

    With 8 ROIs, ``cv="auto"`` gives 7 round-robin folds, so two ROIs share a fold;
    which two must follow the recorded ROI order, not the sort order of the ids.
    """
    content = np.linspace(1, 9, 8)
    rng = np.random.default_rng(0)
    peak = np.exp(-((np.arange(N_BANDS) - N_BANDS / 2) / 2) ** 2)
    cube = (2500 - 100 * np.repeat(content, 2)[:, None, None] * peak
            + rng.normal(0, 5, (16, HEIGHT, N_BANDS))).astype(np.uint16)
    scan_path = str(tmp_path / "scan.h5")
    save_hdf5(scan_path, cube, np.linspace(1000, 1600, N_BANDS))

    def fit(folder, roi_rank):
        project = Project.create(tmp_path / f"{folder}.h5")
        scan = project.add_dataset(scan_path)
        project.add_target("API", unit="%")
        ranks = iter(roi_rank)
        with monkeypatch.context() as patch:  # the id of each ROI, in creation order
            patch.setattr("enginir._workflow.new_id", lambda: f"{next(ranks):02d}-{folder}")
            for i, value in enumerate(content):
                scan.add_roi(f"s{i}", frames=(2 * i, 2 * i + 1), rows=(0, HEIGHT - 1),
                             values={"API": value})
        model = project.fit("API", n_components=2)
        names = {roi.roi_id: name for name, roi in project.rois.items()}
        cv = dict(zip((names[i] for i in model.diagnostics["roi_ids"]),
                      model.diagnostics["y_pred_roi"], strict=True))
        return model, cv

    # The ROI ids sort in creation order in the first project and rotated by one in
    # the second, so sorting by id would put different ROIs into the shared fold.
    first, first_cv = fit("a", range(8))
    second, second_cv = fit("b", [1, 2, 3, 4, 5, 6, 7, 0])

    assert first.record.cv_spec["type"] == "RoundRobinGroups"
    assert second_cv == pytest.approx(first_cv)
    assert second.metrics["rmsecv"] == pytest.approx(first.metrics["rmsecv"])


def test_one_model_refuses_rois_recorded_in_different_signals(tmp_path):
    project, _ = labelled_project(tmp_path)
    other = project.add_dataset(scan_file(tmp_path / "dn.h5"), unit="DN")
    other.add_roi("dn sample", frames=(0, 2), rows=(0, 3), values={"API": 1.0})
    before = stored_counts(project)

    with pytest.raises(ValueError, match="different signal"):
        project.fit("API", n_components=1)
    assert stored_counts(project) == before


def test_failed_calls_write_nothing(tmp_path):
    project, scan = labelled_project(tmp_path)
    before = stored_counts(project)

    with pytest.raises(KeyError, match="No target called 'water'"):
        scan.add_roi("new", frames=(0, 0), rows=(0, 0), values={"water": 1.0})
    with pytest.raises(ValueError, match="frames must be an inclusive range"):
        scan.add_roi("new", frames=(0, 99), rows=(0, 0))
    with pytest.raises(ValueError):
        project.fit("API", n_components=99)
    assert stored_counts(project) == before


def test_prediction_is_refused_before_an_incompatible_file_is_registered(tmp_path):
    project, _ = labelled_project(tmp_path)
    model = project.fit("API", n_components=1)
    before = stored_counts(project)
    path = tmp_path / "fewer_bands.h5"
    save_hdf5(path, np.full((3, HEIGHT, N_BANDS - 1), 2000, np.uint16),
              np.linspace(1000, 1600, N_BANDS - 1))

    with pytest.raises(ValueError, match="n_bands"):
        model.predict(path)
    assert stored_counts(project) == before


def test_refit_reproduces_a_model_from_its_stored_calibration_set(tmp_path):
    project, scan = labelled_project(tmp_path)
    model = project.fit("API", recipe=PreprocessingRecipe(snv=True), n_components=2, cv=3)
    # A value added later changes what fit() would use, not what refit() uses.
    scan.add_roi("late", frames=(0, 1), rows=(0, 1), values={"API": 9.0})

    refitted, warnings = warnings_during(model.refit)
    # The test project has fewer than 7 fold groups: the fold warning is expected, a refit
    # difference is not.
    assert [w for w in warnings if "likely optimistic" not in w] == []
    assert refitted.record.model_id != model.record.model_id
    assert refitted.name == "PLS 2 LV, SNV (2)"
    for key in ("calibration_set_id", "input_contract_id", "model_type", "hyperparameters"):
        assert getattr(refitted.record, key) == getattr(model.record, key)
    assert refitted.record.fit_specification == model.record.fit_specification
    assert refitted.record.cv_spec["type"] == model.record.cv_spec["type"] == "RoundRobinGroups"
    assert refitted.record.cv_spec["requested"] == "fit_spec"
    for key in ("rmsecv", "r2", "bias", "pixel_rmsecv", "n_rois"):
        assert refitted.metrics[key] == pytest.approx(model.metrics[key], rel=1e-9)
    assert project.fit("API", recipe=PreprocessingRecipe(snv=True), n_components=2,
                       cv=3).metrics["n_rois"] == N_SAMPLES + 1

    reopened = Project.open(project.path)
    again = reopened.model(model_id=model.record.model_id).refit(name="check")
    assert again.metrics["rmsecv"] == pytest.approx(model.metrics["rmsecv"], rel=1e-9)


def test_refit_reports_changed_values_and_refuses_deleted_rois(tmp_path):
    project, scan = labelled_project(tmp_path)
    model = project.fit("API", n_components=1, cv="logo")
    project.set_value("s2", "API", 7.5, reason="assay repeated")
    refitted, warnings = warnings_during(model.refit)
    assert any("1 target value(s) changed" in w for w in warnings)
    assert any("differs in" in w and "rmsecv" in w for w in warnings)
    assert refitted.metrics["rmsecv"] != pytest.approx(model.metrics["rmsecv"])
    with pytest.raises(ValueError, match="model called 'PLS 1 LV, raw' already exists"):
        model.refit(name="PLS 1 LV, raw")

    project.remove_roi(project.roi("s0").roi_id, reason="wrong tablet")
    with pytest.raises(ValueError, match="Cannot refit the model: calibration set .* lists deleted"):
        model.refit()


def test_previewing_the_calibration_set_logs_nothing_and_says_what_a_fit_would_refuse(tmp_path):
    """The viewer asks whether a fit is possible after every edit; asking logged an ERROR
    and a WARNING with every ROI id each time (plan network-speed, P6)."""
    from enginir._workflow import preview_calibration_set, resolve_calibration_set

    project = Project.create(tmp_path / "p.h5")
    target = project.add_target("API", unit="%")
    scan = project.add_dataset(framed_scan(tmp_path / "s.h5"))
    first = scan.add_roi("a", frames=(3, 5), rows=(0, 5))
    scan.add_roi("b", frames=(7, 9), rows=(0, 5))
    ws = project.workspace

    def ask():
        return preview_calibration_set(rois=ws.rois, target_assignments=ws.target_assignments,
                                  target_id=target.target_id, target_name="API")

    reason, messages = warnings_during(ask)
    assert reason == "No selected ROI has a value for target 'API'" and messages == []
    with pytest.raises(ValueError) as refused:
        warnings_during(lambda: resolve_calibration_set(
            rois=ws.rois, target_assignments=ws.target_assignments, target_id=target.target_id,
            recipe_id="r", calibration_sets={}, target_name="API"))
    assert str(refused.value) == reason, "the same rule, the same words"

    project.set_value(first, "API", 5.0)
    planned, messages = warnings_during(ask)
    assert planned.roi_ids == [first.roi_id] and messages == []
    _resolved, messages = warnings_during(lambda: resolve_calibration_set(
        rois=ws.rois, target_assignments=ws.target_assignments, target_id=target.target_id,
        recipe_id="r", calibration_sets={}, target_name="API"))
    assert any("Skipping 1 ROI(s) without a value" in m for m in messages), "a fit still says so"


def _corrected_project(tmp_path, units=("Reflectance",)):
    """Already corrected files, one per unit, each with one ROI per sample; a model of
    them in absorbance (what the viewer offers for reflectance data)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    project = Project.create(tmp_path / "project.h5")
    project.add_target("API", unit="%")
    paths = []
    for unit in units:
        path = scan_file(tmp_path / f"{unit.lower()}.h5", dtype=np.float32)  # about 0.7
        if unit == "Absorbance":  # the same samples, as absorbance
            from enginir.io import load_spectra
            data = load_spectra(path)
            save_hdf5(path, -np.log10(np.asarray(data.X, np.float64)).astype(np.float32),
                      data.wavelengths)
        dataset = project.add_dataset(path, unit=unit)
        for i, value in enumerate(CONTENT):
            first = FRAMES_PER_SAMPLE * i
            dataset.add_roi(f"{unit} s{i}", frames=(first, first + FRAMES_PER_SAMPLE - 1),
                            rows=(0, HEIGHT - 1), values={"API": float(value)})
        paths.append(path)
    return project, project.fit("API", n_components=2, unit="Absorbance"), paths


def test_a_corrected_file_at_a_new_path_holds_what_the_calibration_files_held(tmp_path):
    """Review of 1.9.1: a byte-identical copy of a reflectance calibration file predicted
    [66.99 ...] instead of [1.02 ... 6.02]: it was taken to hold the model's unit."""
    import shutil

    project, model, [path] = _corrected_project(tmp_path)
    copy = tmp_path / "elsewhere" / "copy.h5"
    copy.parent.mkdir()
    shutil.copyfile(path, copy)
    registered = model.predict(path).map
    np.testing.assert_allclose(model.predict(copy).map, registered, rtol=1e-5)
    np.testing.assert_allclose(model.predict(copy, unit="Reflectance").map, registered,
                               rtol=1e-5)
    assert not np.allclose(model.predict(copy, unit="Absorbance").map, registered, rtol=0.1)
    assert model.check_file(copy) is None
    with pytest.raises(ValueError, match="must be 'Reflectance' or 'Absorbance'"):
        model.predict(copy, unit="DN")
    with pytest.raises(ValueError, match="registered as holding reflectance"):
        model.predict(path, unit="Absorbance")


def test_a_corrected_file_needs_its_unit_when_the_calibration_files_disagree(tmp_path):
    project, model, [reflectance, _absorbance] = _corrected_project(
        tmp_path, units=("Reflectance", "Absorbance"))
    copy = tmp_path / "copy.h5"
    copy.write_bytes(open(reflectance, "rb").read())
    assert "give unit=" in (model.check_file(copy) or "")
    np.testing.assert_allclose(model.predict(copy, unit="Reflectance").map,
                               model.predict(reflectance).map, rtol=1e-5)
    counts = scan_file(tmp_path / "counts.h5")
    with pytest.raises(ValueError, match="holds raw counts"):
        model.predict(counts, unit="Reflectance")


def test_project_fit_works_in_the_unit_asked_for_as_the_viewer_does(tmp_path):
    """Reflectance files fitted in absorbance predict as the same samples stored as
    absorbance; raw counts (DN) are not a unit of corrected data."""
    project, model, [path] = _corrected_project(tmp_path)
    assert project.workspace.input_contracts[model.record.input_contract_id] \
        .required_signal_unit == "Absorbance"
    other, same, [absorbance] = _corrected_project(tmp_path / "abs", units=("Absorbance",))
    np.testing.assert_allclose(model.predict(path).map, same.predict(absorbance).map,
                               rtol=1e-4)
    with pytest.raises(ValueError, match=r"raw counts \(DN\) need datasets"):
        project.fit("API", n_components=2, unit="DN")


def test_the_fit_rule_builds_one_input_contract_per_dataset_and_reference_correction(
        tmp_path, monkeypatch):
    """The viewer asks the fit rule for its readiness line: building a domain for every ROI
    cost 38 ms at 406 ROIs on each update (review of 1.9.3)."""
    from enginir._workflow import recipe_id_for, resolve_calibration_set, training_input_contract
    from enginir.project import InputContract

    project, _dataset = labelled_project(tmp_path)
    ws = project.workspace
    calibration_set, _new = resolve_calibration_set(
        rois=ws.rois, target_assignments=ws.target_assignments,
        target_id=next(iter(ws.targets)), recipe_id=recipe_id_for(PreprocessingRecipe()),
        calibration_sets=ws.calibration_sets)
    built: list[int] = []
    real = InputContract.for_training_data.__func__

    def counted(cls, **kwargs):
        built.append(1)
        return real(cls, **kwargs)

    monkeypatch.setattr(InputContract, "for_training_data", classmethod(counted))
    domain = training_input_contract(calibration_set, ws.rois, ws.datasets, ws.reference_corrections)
    assert len(calibration_set.roi_ids) == N_SAMPLES and built == [1]
    assert domain.required_signal_unit == "Absorbance"


def test_create_refuses_an_existing_file_and_leaves_it_as_it_is(tmp_path):
    """Up to 1.9.6 running a script twice emptied its project without a word."""
    from pathlib import Path

    project, _dataset = labelled_project(tmp_path)
    before = Path(project.path).read_bytes()
    with pytest.raises(FileExistsError, match="already exists.*overwrite=True"):
        Project.create(project.path)
    assert Path(project.path).read_bytes() == before
    assert Project.create(project.path, overwrite=True).workspace.rois == {}


def _envi_project(tmp_path, name, cube, header=None, **dataset_kwargs):
    """A project of an ENVI scan of N_SAMPLES samples, one ROI per sample but the last."""
    from enginir.io import save_envi

    save_envi(tmp_path / name, cube, np.linspace(1000, 1600, N_BANDS), header)
    project = Project.create(tmp_path / f"{name}-project.h5")
    project.add_target("API", unit="%")
    dataset = project.add_dataset(tmp_path / f"{name}.hdr", unit="Reflectance", **dataset_kwargs)
    for i, value in enumerate(CONTENT[:-1]):
        first = FRAMES_PER_SAMPLE * i
        dataset.add_roi(f"s{i}", frames=(first, first + FRAMES_PER_SAMPLE - 1),
                        rows=(0, HEIGHT - 1), values={"API": value})
    return project, dataset


def _reflectance(tmp_path):
    from enginir.io import load_spectra

    return np.asarray(load_spectra(scan_file(tmp_path / "f.h5", dtype=np.float32)).X)


def test_a_scaled_envi_file_gives_its_reflectance(tmp_path):
    """Up to 1.9.6 ``reflectance scale factor`` was not read: the levels 128/3100 clipped all
    spectra of such a file to reflectance 1, and no model could be fitted."""
    cube = _reflectance(tmp_path)
    scaled = np.round(cube * 10000).astype(np.int16)
    header = {"reflectance scale factor": "10000"}
    as_float, _ = _envi_project(tmp_path, "float", cube)
    as_int, dataset = _envi_project(tmp_path, "int", scaled, header)
    correction = dataset.reference_correction
    assert (correction.black_level, correction.white_level) == (0.0, 10000.0)
    expected = as_float.fit("API", n_components=1).predict(tmp_path / "float.hdr").map
    model = as_int.fit("API", n_components=1)
    np.testing.assert_allclose(model.predict(tmp_path / "int.hdr").map, expected, atol=0.01)

    # Levels given win; a factor in a floating-point file is refused, not ignored.
    _, given = _envi_project(tmp_path, "given", scaled, header, black_level=5, white_level=9000)
    assert given.reference_correction.white_level == 9000.0
    with pytest.raises(ValueError, match="reflectance scale factor = 10000"):
        _envi_project(tmp_path, "both", cube * 10000, header)
    with pytest.raises(ValueError, match="reflectance scale factor = 10000"):
        model.predict(tmp_path / "both.hdr")


def test_a_scaled_envi_file_of_an_older_project_keeps_its_correction(tmp_path, monkeypatch):
    """Decided 2026-12-22: a dataset added before 1.9.7 keeps the levels it was added with."""
    from enginir.io import envi_io

    header = {"reflectance scale factor": "10000"}
    scaled = np.round(_reflectance(tmp_path) * 10000).astype(np.int16)
    with monkeypatch.context() as patch:  # as 1.9.6 read the file
        patch.setattr(envi_io, "reflectance_scale_factor", lambda _meta: None)
        project, dataset = _envi_project(tmp_path, "old", scaled, header)
    assert dataset.reference_correction.white_level == 3100.0
    project = Project.open(project.path)
    again = project.add_dataset(tmp_path / "old.hdr", unit="Reflectance")
    assert again.reference_correction.white_level == 3100.0
    assert len(project.workspace.reference_corrections) == 1
    # Raw counts have no levels to keep: back from them, the dataset's own rule holds too.
    project.add_dataset(tmp_path / "old.hdr", unit="DN")
    corrected = project.add_dataset(tmp_path / "old.hdr", unit="Reflectance")
    assert corrected.reference_correction.white_level == 3100.0


@pytest.mark.parametrize("marked", ["nan", "ignore value"])
def test_a_calibration_roi_needs_data_in_every_pixel(tmp_path, marked):
    """Up to 1.9.6 such an ROI was stored, no check named it, and the fit failed without
    saying which ROI it was. A prediction ROI may have pixels without data (contract)."""
    from enginir.io import project_store

    cube, header = _reflectance(tmp_path), {}
    if marked == "nan":
        cube[-1, 1, 4] = np.nan
    else:
        cube = np.round(cube * 10000).astype(np.uint16)
        cube[-1, 1] = 0
        cube[0, 0, 0] = 0  # one band of a pixel with data
        header = {"data ignore value": "0", "reflectance scale factor": "10000"}
    project, dataset = _envi_project(tmp_path, "scan", cube, header)
    last = len(cube) - 1
    area = {"frames": (last - 1, last), "rows": (0, HEIGHT - 1)}
    stored = stored_counts(project)
    refused = f"ROI 'edge' has 1 of {2 * HEIGHT} pixels without data.*prediction ROI"
    with pytest.raises(ValueError, match=refused):
        dataset.add_roi("edge", **area)
    from enginir import GridCell

    cells = [GridCell(name="whole", row=1, column=1, frames=(0, 1), rows=(0, 1)),
             GridCell(name="edge", row=1, column=2, **area)]
    with pytest.raises(ValueError, match=refused):
        dataset.add_rois(cells)
    assert stored_counts(project) == stored, "nothing of the grid was stored"

    edge = dataset.add_roi("edge", **area, role="prediction", values={"API": 9.0})
    with pytest.raises(ValueError, match=refused):
        project.set_role(edge, "calibration")
    assert Project.open(project.path).roi("edge").role == "prediction"
    model = project.fit("API", n_components=1)
    values = model.roi_prediction().pixels[edge.roi_id].y
    assert np.isnan(values).sum() == 1 and np.isfinite(values).sum() == 2 * HEIGHT - 1

    # A project that already has one: the fit names it.
    project_store.save_roi_role(project.path, edge.roi_id, "calibration")
    with pytest.raises(ValueError, match=refused):
        Project.open(project.path).fit("API", n_components=1)


def test_a_job_change_of_counts_reads_no_pixels(tmp_path, monkeypatch):
    from enginir.io import project_store

    project, _dataset = labelled_project(tmp_path)
    project.set_role("s0", "prediction")
    monkeypatch.setattr(project_store, "load_roi_spectra", lambda *a: pytest.fail("pixels read"))
    project.set_role("s0", "calibration")
    assert project.roi("s0").role == "calibration"


def test_a_target_with_one_value_is_refused_before_the_fit(tmp_path):
    """It ended in "VIP is undefined: the PLS components explain no Y variance"."""
    project, _dataset = labelled_project(tmp_path)
    for roi in list(project.workspace.rois.values()):
        project.set_value(roi, "API", 3.0)
    check = next(c for c in project.checks() if c.check_id == "values.constant")
    assert check.severity == "blocking" and "'API' (3)" in check.message
    with pytest.raises(ValueError, match=r"same target value \(3\)"):
        project.fit("API", n_components=1)
    project.set_value("s0", "API", 4.0)
    assert not [c for c in project.checks() if c.check_id == "values.constant"]


def test_adding_a_registered_file_again_keeps_its_references(tmp_path):
    """Without references the default levels became active, and new ROIs used them (1.9.6)."""
    dark, white = np.full((HEIGHT, N_BANDS), 100.0), np.full((HEIGHT, N_BANDS), 3600.0)
    project, dataset = labelled_project(tmp_path, dark=dark, white=white, unit="Reflectance")
    stored = dataset.reference_correction
    path = dataset.path

    again = project.add_dataset(path, name="tray")
    assert again.reference_correction is stored and again.record.label == "tray"
    assert again.add_roi("new", frames=(0, 1), rows=(0, 1)).reference_correction_id \
        == stored.reference_correction_id
    assert len(project.workspace.reference_corrections) == 1

    # Another unit keeps the references; the first one is found again, not stored twice.
    absorbance = project.add_dataset(path, unit="Absorbance").reference_correction
    assert absorbance.output_signal_unit == "Absorbance"
    np.testing.assert_array_equal(absorbance.dark_ref_data, stored.dark_ref_data)
    assert absorbance.white_ref_source == stored.white_ref_source
    back = project.add_dataset(path, unit="Reflectance").reference_correction
    assert back.reference_correction_id == stored.reference_correction_id
    assert len(project.workspace.reference_corrections) == 2

    # Levels are given by name to replace the references, and stay then too.
    levels = project.add_dataset(path, black_level=90, white_level=3000).reference_correction
    assert (levels.dark_ref_data, levels.black_level, levels.white_level) == (None, 90, 3000)
    assert project.add_dataset(path).reference_correction is levels
    assert project.add_dataset(path, unit="Reflectance").reference_correction.black_level == 90
    assert Project.open(project.path).dataset(path).reference_correction.black_level == 90

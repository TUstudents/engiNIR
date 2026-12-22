"""Applicability of predictions: DModXPS and T²PS, prediction intervals and the wavelength warning (prediction-runtime contract)."""

from __future__ import annotations

import hashlib
import h5py
import numpy as np
import pytest

from scipy import stats
from enginir import PreprocessingRecipe, Project
from enginir.io import load_model_run_prediction_artifact, load_spectra
from enginir.prediction import (
    _diagnostics,
    _service,
    roi_prediction_statistics,
)
from enginir.project import transform_spectra_to_signal_domain
from tests._scans import (
    N_BANDS,
    TRAY_BANDS,
    TRAY_FRAMES,
    labelled_project,
    scan_file,
    stored_counts,
)


# -- Applicability diagnostics of predictions and in-memory results (prediction-runtime contract) ----


def _file_digest(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


@pytest.mark.parametrize("model_type", ["PLS", "PCR"])
def test_on_the_training_scan_the_statistics_are_the_training_ones(tmp_path, model_type):
    """T²PS equals the training T²; DModXPS is the training DModX without its factor v."""
    project, scan = labelled_project(tmp_path)
    model = project.fit("API", model=model_type, recipe=PreprocessingRecipe(snv=True),
                        n_components=2)
    prediction = model.predict(scan.path)
    diagnostics = model.diagnostics
    n, a = len(diagnostics["t2"]), model.record.hyperparameters["n_components"]
    v = np.sqrt(n / (n - a - 1))
    # the ROIs tile the scan frame by frame, in the order of the map
    np.testing.assert_allclose(prediction.t2_map.reshape(-1), diagnostics["t2"], rtol=1e-4)
    np.testing.assert_allclose(prediction.dmodx_map.reshape(-1), diagnostics["dmodx"] / v,
                               rtol=1e-4)
    limits = prediction.diagnostics
    assert limits["t2_crit_095"] == pytest.approx(diagnostics["t2_crit_095"])
    assert limits["dcrit_095"] == pytest.approx(diagnostics["dcrit_095"])
    assert limits["n_pixels"] == n
    assert prediction.map.shape == prediction.dmodx_map.shape == prediction.t2_map.shape


def test_chunked_diagnostics_equal_one_chunk(tmp_path, monkeypatch):
    project, scan = labelled_project(tmp_path)
    model = project.fit("API", recipe=PreprocessingRecipe(snv=True), n_components=2)
    whole = model.predict(scan.path)
    monkeypatch.setattr(_service, "DEFAULT_CHUNK_SIZE", 3)
    monkeypatch.setattr(_diagnostics, "_BLOCK_ROWS", 5)
    chunked = model.predict(scan.path)
    np.testing.assert_allclose(chunked.dmodx_map, whole.dmodx_map, rtol=1e-6)
    np.testing.assert_allclose(chunked.t2_map, whole.t2_map, rtol=1e-6)
    np.testing.assert_allclose(chunked.map, whole.map, rtol=1e-6)
    assert chunked.diagnostics == pytest.approx(whole.diagnostics, nan_ok=True)


def test_a_prediction_writes_nothing_to_the_project_and_logs_one_entry(tmp_path):
    project, scan = labelled_project(tmp_path)
    model = project.fit("API", n_components=2)
    new = scan_file(tmp_path / "new.h5", offset=5.0)
    before, digest = stored_counts(project), _file_digest(project.path)

    from loguru import logger

    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(str(message)), level="INFO")
    try:
        prediction = model.predict(new, checksum=True)
        model.predict(scan.path)
    finally:
        logger.remove(sink)
    assert stored_counts(project) == before
    assert _file_digest(project.path) == digest, "the project file is unchanged"
    assert new not in Project.open(project.path).datasets
    entries = [m for m in messages if "Prediction with model" in m]
    assert len(entries) == 2 and model.record.model_run_id in entries[0]
    record = prediction.provenance["files"][0]
    assert record["sha256"] == _file_digest(new) and record["size"] > 0
    assert "sha256" not in model.predict(new).provenance["files"][0]


def test_a_stored_model_without_a_core_member_is_refused_at_open(tmp_path):
    # The executable model is core (project-schema contract): a project whose
    # model lacks coefficients or projection data does not open, whether the
    # member is a dataset or a short vector stored as an attribute.
    project, _scan = labelled_project(tmp_path)
    model = project.fit("API", n_components=2)
    location = f"model_runs/{model.record.model_run_id}/artifact_refs/prediction_model"
    Project.open(project.path)
    for key in ("coef_", "score_variances"):
        copy = tmp_path / f"without_{key}.h5"
        copy.write_bytes(open(project.path, "rb").read())
        with h5py.File(copy, "r+") as f:
            blob = f[location]
            if key in blob:
                del blob[key]
            else:
                del blob.attrs[key]
        with pytest.raises(ValueError, match=f"missing required field.*{key}"):
            Project.open(copy)


def test_the_diagnostics_do_not_depend_on_the_scale_of_the_data(tmp_path):
    """Small-scale data (e.g. a 2nd derivative) get T² and intervals as any other: a score
    variance is compared with the data's own variance, not with an absolute 1e-10, which
    made T² NaN for every pixel (review of 1.9.1)."""
    from enginir.io import save_hdf5

    rng = np.random.default_rng(0)
    n_bands, height, frames = 40, 4, 3
    bands = np.arange(n_bands)
    peaks = np.array([np.exp(-((bands - c) / w) ** 2) for c, w in ((10, 4), (20, 6), (30, 3))])
    contents = np.linspace(1, 6, 8)
    mix = rng.uniform(0.5, 1.5, (len(contents) * frames, height, 3))
    mix[..., 0] *= np.repeat(contents, frames)[:, None] / 6
    cube = 0.4 + mix @ peaks + rng.normal(0, 1e-3, (len(contents) * frames, height, n_bands))
    results = []
    for scale in (1.0, 1e-5):
        folder = tmp_path / f"scale {scale:g}"
        folder.mkdir()
        path = folder / "scan.h5"
        save_hdf5(str(path), (cube * scale).astype(np.float32), np.linspace(1000, 1600, n_bands))
        project = Project.create(folder / "project.h5")
        project.add_target("API", unit="%")
        dataset = project.add_dataset(path, unit="Absorbance")
        for i, value in enumerate(contents):
            dataset.add_roi(f"s{i}", frames=(frames * i, frames * i + frames - 1),
                            rows=(0, height - 1), values={"API": float(value)})
        model = project.fit("API", n_components=4)
        prediction = model.predict(path)
        results.append((model.diagnostics["t2"], prediction.t2_map, prediction.interval_map()))
    for large, small in zip(*results, strict=True):
        assert np.isfinite(large).any() and np.array_equal(np.isfinite(large),
                                                           np.isfinite(small))
        np.testing.assert_allclose(small, large, rtol=1e-3)


def test_diagnostics_without_a_usable_s0_are_nan_and_not_counted():
    rng = np.random.default_rng(0)
    projection = _diagnostics.Projection(
        x_mean=np.zeros(5), x_std=np.ones(5), rotations=np.eye(5)[:, :2],
        loadings=np.eye(5)[:, :2], score_variances=np.ones(2), s0=0.0, t2_crit=1.0,
        dcrit=None)
    t2, distance = _diagnostics.chunk_diagnostics(rng.normal(size=(7, 5)).astype(np.float32),
                                                  projection)
    assert np.isnan(distance).all() and np.isfinite(t2).all()
    summary = _diagnostics.DiagnosticsSummary(t2_crit=1.0, dcrit=None)
    summary.add(np.zeros(7), t2, distance)
    values = summary.as_dict()
    assert values["n_pixels_dcrit"] == 0, "DModX is not counted"
    assert values["n_pixels"] == 7, "T² is defined and counted on its own"


def test_envi_provenance_records_the_files_the_reader_uses(tmp_path):
    # With .img and .raw next to one header the reader takes .img; the record
    # (and its checksum) must name that file, also for a "cube.img.hdr" header.
    from enginir.io import load_spectra, save_envi

    cube = np.arange(2 * 3 * 4, dtype=np.uint16).reshape(2, 3, 4)
    save_envi(str(tmp_path / "sample"), cube, np.linspace(1000, 1300, 4))
    (tmp_path / "sample.raw").write_bytes(b"not the data")
    assert np.array_equal(load_spectra(str(tmp_path / "sample.hdr")).X, cube)
    records = _diagnostics.file_records(str(tmp_path / "sample.hdr"), checksum=True)
    assert [r["path"] for r in records] == [str(tmp_path / "sample.hdr"),
                                            str(tmp_path / "sample.img")]
    assert records[1]["sha256"] == _file_digest(tmp_path / "sample.img")

    (tmp_path / "sample.hdr").rename(tmp_path / "sample.img.hdr")
    records = _diagnostics.file_records(str(tmp_path / "sample.img"))
    assert [r["path"] for r in records] == [str(tmp_path / "sample.img"),
                                            str(tmp_path / "sample.img.hdr")]


def test_a_replaced_registered_file_is_not_predicted(tmp_path, monkeypatch):
    # The file at a registered path must still be that dataset (attachment
    # contract, Mismatch validation); the stored shape and axis are not
    # trusted blindly (external review, 1.6.0).
    from enginir import _workflow
    from enginir.io import load_spectra, save_hdf5

    project, scan = labelled_project(tmp_path)
    model = project.fit("API", n_components=2)
    data = load_spectra(scan.path)
    cube, wavelengths = np.asarray(data.X), np.asarray(data.wavelengths)

    save_hdf5(scan.path, cube, wavelengths + 100.0)
    with pytest.raises(ValueError, match="Not predicted: .*wavelengths differ"):
        model.predict(scan.path)

    frames, height, bands = cube.shape
    swapped = cube.reshape(height, frames, bands)
    save_hdf5(scan.path, swapped, wavelengths)
    with pytest.raises(ValueError, match="Not predicted: .*shape"):
        model.predict(scan.path)
    # The runtime refuses it too, should a caller skip the check.
    monkeypatch.setattr(_workflow, "_header_mismatch", lambda *_args: None)
    with pytest.raises(ValueError, match="not predicted"):
        model.predict(scan.path)

    save_hdf5(scan.path, cube, wavelengths)
    assert model.predict(scan.path).map.shape == (frames, height)


def test_another_scan_at_a_moved_projects_relative_path_is_not_predicted(tmp_path):
    """A copied project finds its dataset next to it only if the pixels match (attachment
    contract, Missing and moved files); predicting a file there checks them too, so another
    scan of the same name and shape is not predicted with the dataset's correction."""
    import shutil

    from tests._scans import scan_file

    first, copy = tmp_path / "first", tmp_path / "copy"
    first.mkdir()
    copy.mkdir()
    project, _dataset = labelled_project(first)
    model_name = project.fit("API", n_components=2).name
    shutil.copy(project.path, copy / "project.h5")
    scan_file(copy / "scan.h5", offset=300.0)  # same name and header, other pixels
    moved = Project.open(copy / "project.h5")
    model = moved.model(model_name)
    assert "pixels of ROI" in model.check_file(copy / "scan.h5")
    with pytest.raises(ValueError, match="Not predicted: .*pixels of ROI"):
        model.predict(copy / "scan.h5")

    shutil.copy(first / "scan.h5", copy / "scan.h5")  # the dataset's own file, moved
    assert model.check_file(copy / "scan.h5") is None
    assert model.predict(copy / "scan.h5").map.shape[0] > 0


# -- Prediction intervals by the leverage formula (prediction-runtime contract, Prediction intervals) ----


N_TRAINING_ROIS = 7


def _scores(project, model, path) -> np.ndarray:
    """Scores of every scan pixel, from the stored projection data (independent of prediction)."""
    blob = load_model_run_prediction_artifact(project.path, model.record.model_run_id)
    dataset = project._dataset_ref(str(path))
    reference_correction = project.workspace.reference_corrections[
        project.workspace.active_reference_correction_ids[dataset.dataset_id]]
    domain = project.workspace.signal_domains[model.record.signal_domain_id]
    raw = load_spectra(path).X
    X = transform_spectra_to_signal_domain(
        raw.reshape(-1, TRAY_BANDS), dataset=dataset, reference_correction=reference_correction,
        signal_domain=domain, spatial_shape=raw.shape[:2]).astype(np.float64)
    return ((X - blob["x_mean"]) / blob["x_std"]) @ np.asarray(blob["rotations"], np.float64)


def _q(level: float, n_rois: int, a: int) -> float:
    return float(stats.t.ppf(1 - (1 - level) / 2, n_rois - a - 1))


def test_pixel_intervals_follow_the_leverage_formula_of_the_hat_matrix(tray):
    """T²PS/(N − 1) is the hat-matrix term of the training scores; with the ROIs as the samples
    h = 1/R + T²PS/(R − 1) and the half-width is q · pixel RMSEE · √(1 + h), q at R − A − 1."""
    project, _scan, path = tray
    model = project.fit("API", n_components=2, cv=3)
    prediction = model.predict(path)
    scores = _scores(project, model, path)
    height = prediction.map.shape[1]
    first, last = 2 * height, (2 + N_TRAINING_ROIS * TRAY_FRAMES) * height
    training = scores[first:last]  # the training ROIs tile these frames
    n, a = training.shape
    centred = training - training.mean(axis=0)
    hat = np.einsum("ij,jk,ik->i", scores, np.linalg.inv(centred.T @ centred), scores)
    r = N_TRAINING_ROIS
    leverage = 1 / r + hat * (n - 1) / (r - 1)
    expected = (_q(0.95, N_TRAINING_ROIS, a) * model.metrics["pixel_rmsee"]
                * np.sqrt(1 + leverage))

    half = prediction.interval_map(0.95)
    assert not hasattr(prediction, "uncertainty_map"), "renamed in 1.5 (terminology contract)"
    assert half is not None and half.shape == prediction.map.shape
    half = half.reshape(-1)
    inside = np.isfinite(half)
    assert inside[first:last].mean() > 0.9, "almost every training pixel is inside its model"
    np.testing.assert_allclose(half[inside], expected[inside], rtol=1e-5)
    wider = prediction.interval_map(0.99)
    assert wider is not None and np.all(wider.reshape(-1)[inside] > half[inside])
    with pytest.raises(ValueError, match="between 0 and 1"):
        prediction.interval_map(1.0)


def test_the_mean_interval_of_a_prediction_roi_uses_the_calibration_roi_scores(tray):
    """h̄ = 1/R′ + d²/(R′ − 1) against the stored ROI scores, s = RMSEE; it follows the pixel
    exclusion, and a ROI beyond the ROI-level T² limit has none."""
    project, _scan, _path = tray
    model = project.fit("API", n_components=2, cv=3)
    prediction = model.roi_prediction()
    roi_scores = np.asarray(model.diagnostics["roi_scores"], dtype=np.float64)
    r, a = roi_scores.shape
    centre, cov_inv = roi_scores.mean(axis=0), np.linalg.inv(np.cov(roi_scores, rowvar=False))
    q = _q(0.95, N_TRAINING_ROIS, a)

    # The ROI-level limit: T²Crit at 0.95 (SIMCA's default) with the R calibration ROIs.
    roi_t2_limit = a * (r - 1) / (r - a) * stats.f.ppf(0.95, a, r - a)

    def expected(mean_scores: np.ndarray) -> float:
        d2 = (mean_scores - centre) @ cov_inv @ (mean_scores - centre)
        if d2 > roi_t2_limit:
            return float("nan")
        return q * model.metrics["rmsee"] * np.sqrt(1 + 1 / r + d2 / (r - 1))

    assignments = project.workspace.target_assignments
    summary = roi_prediction_statistics(prediction, target_assignments=assignments)
    for row in summary.rois:
        pixels = prediction.pixels[row.roi_id]
        assert pixels.scores is not None
        np.testing.assert_allclose(row.interval, expected(pixels.scores.mean(axis=0)), rtol=1e-5)
    assert sum(np.isfinite(row.interval) for row in summary.rois) >= 2, "intervals to compare"

    # Glare in t09: three pixels far outside the model; removing them changes the interval.
    roi_id = project.roi("t09").roi_id
    pixels = prediction.pixels[roi_id]
    assert pixels.scores is not None
    scores, dmodx = pixels.scores.copy(), pixels.dmodx.copy()
    scores[:3] += 50 * np.sqrt(np.diag(np.cov(roi_scores, rowvar=False)))
    dmodx[:3] = 50.0
    prediction.pixels[roi_id] = type(pixels)(y=pixels.y, dmodx=dmodx, t2=pixels.t2,
                                             scores=scores)
    glare = next(row for row in roi_prediction_statistics(
        prediction, target_assignments=assignments).rois if row.roi_id == roi_id)
    assert np.isnan(glare.interval), "the glare moves the mean beyond the ROI-level limit"
    cleaned = next(row for row in roi_prediction_statistics(
        prediction, target_assignments=assignments, exclude_dmodx=0.99).rois
        if row.roi_id == roi_id)
    np.testing.assert_allclose(cleaned.interval, expected(scores[3:].mean(axis=0)), rtol=1e-5)


def test_the_fit_reports_how_often_held_out_predictions_fall_inside_their_intervals(tray):
    project, _scan, _path = tray
    model = project.fit("API", n_components=2, cv=3)
    metrics, diagnostics = model.metrics, model.diagnostics
    roi_scores = np.asarray(diagnostics["roi_scores"], dtype=np.float64)
    r, a = roi_scores.shape
    centred = roi_scores - roi_scores.mean(axis=0)
    d2 = np.einsum("ij,jk,ik->i", centred, np.linalg.inv(np.cov(roi_scores, rowvar=False)),
                   centred)
    half = (_q(0.95, N_TRAINING_ROIS, a) * metrics["rmsee"]
            * np.sqrt(1 + 1 / r + d2 / (r - 1)))
    crit = a * (r - 1) / (r - a) * stats.f.ppf(0.95, a, r - a)
    error = np.abs(np.asarray(diagnostics["y_pred_roi"]) - np.asarray(diagnostics["y_true_roi"]))
    counted = d2 <= crit
    assert metrics["interval_coverage_roi_n"] == int(counted.sum())
    assert metrics["interval_coverage_roi"] == pytest.approx(
        np.mean(error[counted] <= half[counted]))

    inside = ((np.asarray(diagnostics["t2"]) <= diagnostics["t2_crit_095"])
              & (np.asarray(diagnostics["dmodx"]) <= diagnostics["dcrit_095"]))
    assert metrics["interval_coverage_pixel_n"] == int(inside.sum())
    # Pixel noise is normal here, so the held-out pixels fall inside about as often as stated.
    assert 0.85 <= metrics["interval_coverage_pixel"] <= 1.0


# -- Prediction-time wavelength warning (G18: warn only, never a gate) -----------------


AXIS = np.linspace(1000, 1600, N_BANDS)




def test_pixels_above_t2crit_are_counted_when_dmodx_is_not_defined():
    """K - A < 1 (two bands, two components): DModX is NaN everywhere; the 72 pixels above
    T²Crit are still counted, over the pixels with a T², and DModX is "not defined"."""
    from enginir.prediction._diagnostics import DiagnosticsSummary

    summary = DiagnosticsSummary(t2_crit=1.0, dcrit=float("nan"))
    y = np.linspace(0.0, 1.0, 72)
    summary.add(y, t2=np.full(72, 5.0), distance=np.full(72, np.nan))
    values = summary.as_dict()
    assert (values["n_pixels"], values["n_above_t2crit"], values["share_above_t2crit"]) \
        == (72, 72, 1.0)
    assert values["n_pixels_dcrit"] == 0 and np.isnan(values["share_above_dcrit"])
    assert np.isnan(values["mean_prediction_within_limits"])
    assert values["mean_prediction_outside_limits"] == pytest.approx(y.mean())

    both = DiagnosticsSummary(t2_crit=1.0, dcrit=1.0)
    both.add(np.arange(4.0), t2=np.array([0.5, 2.0, 0.5, np.nan]),
             distance=np.array([0.5, 0.5, 2.0, 0.5]))
    values = both.as_dict()
    assert (values["n_pixels"], values["n_above_t2crit"]) == (3, 1)
    assert (values["n_pixels_dcrit"], values["n_above_dcrit"]) == (4, 1)
    assert values["mean_prediction_within_limits"] == pytest.approx((0.0 + 3.0) / 2)


def test_detector_levels_for_a_model_of_measured_references_are_warned_about(tmp_path):
    """The input contract lets scalar levels stand for references; for a model fitted on
    measured dark and white references the file is predicted, with a warning kept in the
    provenance (decided 2026-12-02)."""
    import shutil

    from enginir import Project
    from tests._scans import every_stored_object_project, warnings_during

    project = Project.open(every_stored_object_project(tmp_path))
    model = next(iter(project.models.values()))
    scan = next(d for d in project.datasets.values()
                if d.reference_correction.mode == "dark_white_reference")
    copy = tmp_path / "elsewhere" / "scan.h5"
    copy.parent.mkdir()
    shutil.copy(scan.record.source_path, copy)
    prediction, logged = warnings_during(lambda: model.predict(copy))
    warning = prediction.provenance["reference_warning"]
    assert "measured dark and white references" in warning and "(the defaults)" in warning
    assert any("detector levels" in line for line in logged)
    assert model.predict(scan.record.source_path).provenance["reference_warning"] is None


def test_input_pixels_that_are_not_finite_are_not_valid_and_the_rest_is_predicted(tmp_path):
    """A float scan with NaN no-data pixels (masked edges) is predicted: those pixels get
    no prediction and are counted, every other pixel is predicted as without them; an ROI of
    such pixels only is refused by name (prediction-runtime contract, decided 2026-12-02)."""
    from enginir import Project
    from enginir.io import save_hdf5
    from tests._scans import (CONTENT, FRAMES_PER_SAMPLE, HEIGHT, N_BANDS, scan_file,
                              warnings_during)

    project = Project.create(tmp_path / "p.h5")
    project.add_target("API", unit="%")
    clean = scan_file(tmp_path / "clean.h5", dtype=np.float32)
    dataset = project.add_dataset(clean, unit="Reflectance")
    for i, value in enumerate(CONTENT):
        first = FRAMES_PER_SAMPLE * i
        dataset.add_roi(f"s{i}", frames=(first, first + FRAMES_PER_SAMPLE - 1),
                        rows=(0, HEIGHT - 1), values={"API": value})
    model = project.fit("API", n_components=2, cv=3)
    from enginir.io import load_spectra

    cube = np.asarray(load_spectra(clean).X)
    masked = cube.copy()
    masked[0, :, 3] = np.nan  # the first frame entirely
    masked[5, 2] = np.inf  # one pixel
    path = tmp_path / "masked.h5"
    save_hdf5(str(path), masked, np.linspace(1000, 1600, N_BANDS))

    reference = model.predict(clean).map
    prediction, logged = warnings_during(lambda: model.predict(path))
    shown = prediction.map
    invalid = np.zeros(shown.shape, dtype=bool)
    invalid[0, :] = True
    invalid[5, 2] = True
    assert np.isnan(shown[invalid]).all() and np.isnan(prediction.dmodx_map[invalid]).all()
    np.testing.assert_allclose(shown[~invalid], reference[~invalid], rtol=1e-5)
    assert prediction.provenance["invalid_input_pixels"] == HEIGHT + 1
    assert any("not finite" in line for line in logged)

    masked_dataset = project.add_dataset(path, unit="Reflectance")
    masked_dataset.add_roi("edge", frames=(0, 0), rows=(0, HEIGHT - 1), job="prediction")
    masked_dataset.add_roi("part", frames=(5, 6), rows=(0, HEIGHT - 1), job="prediction")
    rois = model.roi_prediction()
    assert "has no valid pixel" in rois.refused[project.roi("edge").roi_id]
    part = rois.pixels[project.roi("part").roi_id]
    assert np.isnan(part.y).sum() == 1 and np.isfinite(part.y).sum() == 2 * HEIGHT - 1


def test_pixels_that_are_not_finite_are_not_counted_as_clipped(tmp_path):
    """Review of 1.9.1: a pixel that is not finite is converted as a stand-in (the first
    valid pixel of its chunk) and then dropped; a stand-in with a value to raise or clip
    was counted once more for every such pixel (contract: left out of every count)."""
    from enginir import Project
    from enginir.io import load_spectra, save_hdf5
    from tests._scans import CONTENT, FRAMES_PER_SAMPLE, HEIGHT, N_BANDS, scan_file

    project = Project.create(tmp_path / "p.h5")
    project.add_target("API", unit="%")
    clean = scan_file(tmp_path / "clean.h5", dtype=np.float32)
    dataset = project.add_dataset(clean, unit="Reflectance")
    for i, value in enumerate(CONTENT):
        first = FRAMES_PER_SAMPLE * i
        dataset.add_roi(f"s{i}", frames=(first, first + FRAMES_PER_SAMPLE - 1),
                        rows=(0, HEIGHT - 1), values={"API": value})
    model = project.fit("API", n_components=2, cv=3, unit="Absorbance")
    masked = np.asarray(load_spectra(clean).X).copy()
    masked[0, :, 3] = np.nan  # the first frame
    masked[5, 2] = np.inf  # one pixel
    masked[1, 0, 5] = -0.1  # the first valid pixel, the stand-in: one value raised to 1e-6
    path = tmp_path / "masked.h5"
    save_hdf5(str(path), masked, np.linspace(1000, 1600, N_BANDS))
    prediction = model.predict(path)
    assert prediction.provenance["invalid_input_pixels"] == HEIGHT + 1
    assert prediction.provenance["clip_low_count"] == 1


@pytest.mark.parametrize("binning", [1, 2])
def test_pixels_with_the_ignore_value_get_no_prediction(tmp_path, binning):
    """ENVI ``data ignore value``: up to 1.9.6 such a pixel was predicted like a measurement."""
    from enginir import Project
    from enginir.io import load_spectra, save_envi
    from tests._scans import CONTENT, HEIGHT, N_BANDS, scan_file

    counts = np.asarray(load_spectra(scan_file(tmp_path / "s.h5")).X).astype(np.int16)
    counts = counts.repeat(2, axis=0)  # six frames per sample
    axis = np.linspace(1000, 1600, N_BANDS)
    marked = counts.copy()
    marked[0, 1] = -9999
    marked[4, 2, 0] = -9999  # one band only: the pixel has data
    save_envi(tmp_path / "clean", counts, axis)
    save_envi(tmp_path / "marked", marked, axis, {"data ignore value": "-9999"})
    project = Project.create(tmp_path / "p.h5")
    project.add_target("API", unit="%")
    dataset = project.add_dataset(tmp_path / "clean.hdr", binning=binning)
    n = 6 // binning
    for i, value in enumerate(CONTENT):
        dataset.add_roi(f"s{i}", frames=(n * i, n * i + n - 1), rows=(0, HEIGHT // binning - 1),
                        values={"API": value})
    model = project.fit("API", n_components=2, cv=3)
    prediction = model.predict(tmp_path / "marked.hdr")
    invalid = np.zeros(prediction.map.shape, dtype=bool)
    invalid[0, 1 // binning] = True
    np.testing.assert_array_equal(np.isnan(prediction.map), invalid)
    assert prediction.provenance["invalid_input_pixels"] == 1
    valid = ~invalid
    valid[4 // binning, 2 // binning] = False
    np.testing.assert_allclose(prediction.map[valid],
                               model.predict(tmp_path / "clean.hdr").map[valid], rtol=1e-5)

"""DModX and pixel exclusion (sample-set-model-run contract §6, §7.2)."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from tests._tables import check_all

from enginir import Project
from enginir.modeling import _exclusion, _service
from enginir.validation import dmodx, dmodx_level, dmodx_limit, modelling_power
from tests._scans import EXCLUSION, project_with_an_odd_pixel, warnings_during

N_BANDS = 30


# -- the formulas -----------------------------------------------------------------------


def test_dcrit_equals_simca_18():
    def check(case):
        n, k, a, level, simca = case
        """DCrit of the SIMCA reference models M1 and M4 (exported from SIMCA 18.1)."""
        assert dmodx_limit(n, k, a, level) == pytest.approx(simca, rel=1e-5)

    check_all([
    (140, 100, 4, 0.95, 1.1757993698120117),
    (140, 100, 4, 0.99, 1.2577115297317505),
    (14, 100, 2, 0.95, 1.3428428173065186),
    (14, 100, 2, 0.99, 1.5213791131973267),
], check)


def test_modelling_power_is_the_explained_sd_clipped_at_zero():
    """MPow_k = max(0, 1 - SV_k / SV0_k), SV with N - A - A0 and SV0 with N - 1 (dmodx-2)."""
    rng = np.random.default_rng(2)
    centred = rng.normal(size=(12, 4))
    centred -= centred.mean(axis=0)
    residuals = centred * np.array([0.1, 0.5, 1.0, 0.0])
    mpow = modelling_power(residuals, centred, 2)
    ratio = np.sqrt((residuals ** 2).sum(0) / (12 - 2 - 1)) / np.sqrt((centred ** 2).sum(0) / 11)
    np.testing.assert_allclose(mpow, np.clip(1 - ratio, 0, None))
    assert mpow[2] == 0.0, "a residual SD above the initial SD (few observations) is clipped"
    assert mpow[3] == 1.0 and mpow[0] > mpow[1] > 0


def test_dmodx_needs_degrees_of_freedom():
    with pytest.raises(ValueError, match="N - A - A0 >= 1"):
        dmodx(np.ones((5, 10)), 4)
    with pytest.raises(ValueError, match="K - A >= 1"):
        dmodx_limit(50, 4, 4, 0.99)


def test_the_level_of_a_dmodx_is_the_inverse_of_its_limit():
    """A DModX on the limit at a level has that level (SIMCA's models M1 and M4, a small one)."""
    for n, k, a in ((140, 100, 4), (14, 100, 2), (20, 8, 3)):
        for level in (0.5, 0.9, 0.95, 0.99):
            assert dmodx_level(dmodx_limit(n, k, a, level), n, k, a) == pytest.approx(level)
    uncentred = dmodx_limit(20, 8, 3, 0.9, centred=False)
    assert dmodx_level(uncentred, 20, 8, 3, centred=False) == pytest.approx(0.9)
    assert dmodx_level(uncentred, 20, 8, 3) != pytest.approx(0.9)

    values = np.array([[0.0, 1.0], [np.nan, 5.0]], dtype=np.float32)
    levels = dmodx_level(values, 20, 8, 3)
    assert levels.shape == (2, 2) and np.isnan(levels[1, 0])
    assert levels[0, 0] == 0.0 < levels[0, 1] < levels[1, 1] <= 1.0
    assert isinstance(dmodx_level(1.0, 20, 8, 3), float)
    with pytest.raises(ValueError, match="never negative"):
        dmodx_level(np.array([0.5, -0.1]), 20, 8, 3)
    with pytest.raises(ValueError, match="K - A >= 1"):
        dmodx_level(1.0, 50, 4, 4)


# -- exclusion in a fit -----------------------------------------------------------------


def test_an_exclusion_without_a_level_uses_simcas_095(tmp_path):
    """The default level is 0.95: DCrit of the fit before the exclusion, at 0.95, is stored."""
    project = project_with_an_odd_pixel(tmp_path)
    model = project.fit("API", n_components=2, cv=4, fit_spec={"exclusion": {"method": "dmodx"}})
    assert model.record.fit_specification.exclusion_level == 0.95
    assert model.metrics["n_excluded_pixels"] > 0
    n_drawn = int(model.metrics["n_pixels"])  # every drawn pixel, the excluded ones included
    k = int(np.asarray(model.diagnostics["mean_spectrum"]).size)
    with h5py.File(project.path, "r") as f:
        dcrit = float(f[f"model_runs/{model.record.model_run_id}/artifact_refs/exclusion"]
                      .attrs["dcrit"])
    assert dcrit == pytest.approx(dmodx_limit(n_drawn, k, 2, 0.95), rel=1e-6)


def test_the_exclusion_sees_only_the_training_pixels_of_each_fold(tmp_path, monkeypatch):
    """Leakage rule: in every fold, the exclusion is fitted on exactly that fold's training rows."""
    project = project_with_an_odd_pixel(tmp_path)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    seen: list[np.ndarray] = []
    real_cv, real_fit = _service.cross_validate, _exclusion.DModXExclusion.fit

    def recording_cv(estimator, X, y, *, cv, groups, **kwargs):
        for train, test in cv.split(X, y, groups):
            folds.append((train, test))
        return real_cv(estimator, X, y, cv=cv, groups=groups, **kwargs)

    def recording_fit(self, X, y, sample_index=None):
        seen.append(np.arange(X.shape[0]) if sample_index is None else np.asarray(sample_index))
        return real_fit(self, X, y, sample_index=sample_index)

    monkeypatch.setattr(_service, "cross_validate", recording_cv)
    monkeypatch.setattr(_exclusion.DModXExclusion, "fit", recording_fit)
    monkeypatch.setattr("enginir.modeling._gram_fit.fits_on_statistics", lambda _recipe: False)
    project.fit("API", n_components=2, fit_spec=EXCLUSION)
    assert len(seen) == len(folds) + 1  # every fold, then the final model on all pixels
    for (train, test), rows in zip(folds, seen):
        assert np.array_equal(np.sort(rows), np.sort(train))
        assert not np.intersect1d(rows, test).size


def test_a_refit_repeats_the_exclusion_and_reports_a_different_one(tmp_path):
    project = project_with_an_odd_pixel(tmp_path)
    model = project.fit("API", n_components=2, fit_spec=EXCLUSION)
    refitted, messages = warnings_during(model.refit)
    assert refitted.metrics["rmsecv"] == pytest.approx(model.metrics["rmsecv"], rel=1e-9)
    assert not any("excluded other pixels" in message for message in messages)
    with h5py.File(project.path, "r+") as f:  # pretend the stored model excluded another pixel
        group = f[f"model_runs/{model.record.model_run_id}/artifact_refs/exclusion"]
        indices = np.array(group["pixel_indices"]) if "pixel_indices" in group \
            else np.array(group.attrs["pixel_indices"])
        indices[0] = (indices[0] + 1) % 12
        if "pixel_indices" in group:
            del group["pixel_indices"]
        group.attrs["pixel_indices"] = indices.astype(np.uint32)
    reopened = Project.open(project.path).model(model_run_id=model.record.model_run_id)
    _refitted, messages = warnings_during(reopened.refit)
    assert any("excluded other pixels" in message for message in messages)




@pytest.mark.parametrize("formula", ["dmodx-1", "dmodx-2"])
def test_exclusion_distances_come_from_row_blocks_without_a_copy_of_the_pixels(
        monkeypatch, formula):
    """Review of 1.9.1: each round of the DModX exclusion made 4–5 float64 copies of the
    pixels (about 4–5 GB at 500 000 × 224); the distances are now summed in row blocks."""
    import tracemalloc

    from enginir.models import PLSRegression

    rng = np.random.default_rng(0)
    X = rng.normal(size=(60_000, 50)).astype(np.float32)  # 12 MB
    X[:, :5] += 3 * rng.normal(size=(60_000, 1)).astype(np.float32)
    y = 2 * X[:, 0] + 0.1 * rng.normal(size=60_000).astype(np.float32)
    model = PLSRegression(n_components=3).fit(X, y)
    rows = np.flatnonzero(rng.random(60_000) > 0.1)  # the pixels kept so far
    residuals, a, centred = _exclusion.x_residuals(model, X[rows])
    weights = modelling_power(residuals, centred, a) if formula == "dmodx-2" else None
    expected, _s0 = dmodx(residuals, a, weights=weights)
    del residuals, centred

    monkeypatch.setattr(_exclusion, "CHUNK_ROWS", 4096)
    tracemalloc.start()
    try:
        distance, n_components, n_bands = _exclusion.residual_distances(model, X, rows, formula)
        _size, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    np.testing.assert_allclose(distance, expected, rtol=1e-10)
    assert (n_components, n_bands) == (3, 50)
    assert peak < X.nbytes, f"{peak / 1e6:.0f} MB for {X.nbytes / 1e6:.0f} MB of pixels"

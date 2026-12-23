"""Contributions of the bands to score, T², DModX and prediction (diagnostics contract)."""

from __future__ import annotations

import numpy as np
import pytest

from enginir import PreprocessingRecipe, Project
from enginir.io import save_hdf5

AXIS = np.linspace(1000, 1580, 30)
ODD_BAND = 21


@pytest.fixture(scope="module", params=["PLS", "PCR"])
def fitted(request, tmp_path_factory):
    """Eight ROIs of two varying peaks; the ninth (a prediction ROI) has a peak of its own."""
    rng = np.random.default_rng(5)
    folder = tmp_path_factory.mktemp("contributions")
    api, water = np.linspace(1, 5, 9), rng.uniform(0, 3, 9)
    peaks = [np.exp(-((np.arange(30) - center) / width) ** 2)
             for center, width in ((8, 3), (15, 4))]
    absorbance = (0.5 + 0.03 * np.outer(api, peaks[0]) + 0.05 * np.outer(water, peaks[1]))
    absorbance[8, ODD_BAND] += 0.03
    cube = np.repeat(absorbance, 4, axis=0)[:, None, :].repeat(6, axis=1)
    counts = 128 + (3100 - 128) * 10 ** -(cube + rng.normal(0, 5e-4, cube.shape))
    path = folder / "scan.h5"
    save_hdf5(str(path), counts.round().astype(np.uint16), AXIS)
    project = Project.create(folder / "p.h5")
    project.add_target("API", unit="%")
    scan = project.add_dataset(path)
    for index, value in enumerate(api):
        scan.add_roi(f"T{index}", frames=(4 * index, 4 * index + 3), rows=(0, 5),
                     values={"API": value}, job="prediction" if index == 8 else "calibration")
    model = project.fit("API", model=request.param, n_components=2,
                        recipe=PreprocessingRecipe(snv=True, bands_exclude=((1100.0, 1110.0),)))
    return model, path


def test_the_bands_add_up_to_the_figures_of_the_model(fitted):
    model, _path = fitted
    explanation = model.explain_rois(model.project.roi("T8"), model.project.roi("T1"))
    for component in (1, 2):
        score = explanation.contribution("score", component)
        signs = np.sign(explanation.projection.rotations[:, component - 1])
        length = np.linalg.norm(explanation.projection.rotations[:, component - 1])
        assert np.sum(score.values * signs) * length == pytest.approx(
            score.amount - score.compared_amount, rel=1e-6)
    prediction = explanation.contribution("prediction")
    assert np.sum(prediction.values) * np.linalg.norm(explanation.coefficients) == pytest.approx(
        prediction.amount - prediction.compared_amount, rel=1e-6)
    assert prediction.wavelengths.shape == prediction.values.shape == (29,), "one band left out"
    average = model.explain_rois(model.project.roi("T8"), dmodx=False)
    np.testing.assert_allclose(average.compared, 0)
    with pytest.raises(ValueError, match="no component 3"):
        model.contributions("T8", component=3)


def test_the_explained_share_of_each_band_is_that_of_the_calibration_spectra(fitted):
    model, _path = fitted
    explanation = model.explain_rois(model.project.roi("T8"))
    rows = []
    ws = model.project.workspace
    for pixels in model._model_pixels([ws.rois[i] for i in ws.sample_sets[
            model.record.sample_set_id].roi_ids], {}):
        rows.append(pixels.X)
    z = np.concatenate(rows).astype(float)
    z -= z.mean(axis=0)
    p = explanation.projection
    residual = z - z @ p.rotations @ p.loadings.T
    np.testing.assert_allclose(explanation.explained,
                               1 - (residual ** 2).sum(axis=0) / (z ** 2).sum(axis=0), atol=1e-4)


def test_the_odd_band_of_a_sample_stands_out_in_dmodx(fitted):
    model, _path = fitted
    why = model.contributions("T8", of="dmodx")
    usual = model.contributions("T4", of="dmodx")
    assert why.amount > 3 * usual.amount
    assert why.wavelengths[np.abs(why.difference).argmax()] == pytest.approx(AXIS[ODD_BAND])


def test_a_pixel_of_the_map_is_explained_with_the_figures_the_map_shows(fitted):
    model, path = fitted
    predicted = model.predict(path)
    for of, layer in (("prediction", predicted.map), ("t2", predicted.t2_map),
                      ("dmodx", predicted.dmodx_map)):
        assert predicted.contributions(33, 2, of).amount == pytest.approx(
            float(layer[33, 2]), rel=1e-3), of
    with pytest.raises(ValueError, match="frames 0..35"):
        predicted.contributions(36, 0)

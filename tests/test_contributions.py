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
                     values={"API": value}, role="prediction" if index == 8 else "calibration")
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
    for pixels in model._model_pixels([ws.rois[i] for i in ws.calibration_sets[
            model.record.calibration_set_id].roi_ids], {}):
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


def test_the_window_explains_rois_and_pixels_and_compares_models(qapp, fitted):
    from types import SimpleNamespace

    from enginir.viewer import open_project
    from tests._qt import wait_for_jobs

    model, path = fitted
    project = model.project
    other = project.fit("API", n_components=1, cv="logo")
    window = open_project(project.path)
    try:
        window.show()
        window.select_model(model.id)
        window._refresh_model_workspace_content()
        widget = window._model_diagnostics_widget
        odd = project.roi("T8").roi_id
        window._on_canvas_roi_selected(odd)
        assert widget._contributions is None, "nothing is read before the page is shown"
        widget.grid.set_current_page("Contributions")
        wait_for_jobs(qapp)
        assert widget._contributions.name == "T8"
        widget.contribution_bar._component.setValue(2)
        score = widget.grid.panel("contributions.score").table()
        np.testing.assert_allclose(score.columns[1].values,
                                   model.contributions("T8", component=2).values)

        panel = window._models_panel
        panel.table.selectRow(0)
        assert not panel._compare.isEnabled()
        panel.table.selectAll()
        assert panel._compare.isEnabled()
        panel._compare.click()
        wait_for_jobs(qapp)
        assert widget.grid.current_page == "Compare"
        assert "different folds" in widget._comparison_notes.text()
        errors = widget.grid.panel("compare.errors").table()
        assert set(errors.columns[0].values) == {model.name, other.name}

        result = model.predict(path).result
        window._ensure_predict_content_page()
        shown = window._predict_map_widget
        shown.show_maps(result.spatial_map)
        shown._on_click(SimpleNamespace(button=1, inaxes=shown._ax, xdata=33.2, ydata=2.1))
        assert shown.marked_pixel == (33, 2)
        window._prediction_view.shown_prediction = lambda: result
        shown._why_button.click()
        wait_for_jobs(qapp)
        view = window._why_window.grid.panel("contributions.prediction").payload
        assert view.explanation.contribution("prediction").amount == pytest.approx(
            float(result.spatial_map[33, 2]), rel=1e-3)
    finally:
        window.close()


def test_a_comparison_says_what_the_models_do_not_share(fitted):
    model, _path = fitted
    project = model.project
    logo = project.fit("API", n_components=1, cv="logo")
    project.set_role("T0", "prediction")
    fewer = project.fit("API", n_components=1)
    project.set_role("T0", "calibration")
    try:
        comparison = project.compare_models([model, logo, fewer])
        assert [len(m.roi_ids) for m in comparison.models] == [8, 8, 7]
        assert "different ROIs" in comparison.notes[0] and "7 are in all" in comparison.notes[0]
        assert "different folds" in comparison.notes[1]
        first = comparison.models[0]
        assert first.rmsecv[first.components - 1] == pytest.approx(model.metrics["rmsecv"])
        np.testing.assert_allclose(first.wavelengths, np.delete(AXIS, 5), atol=1e-3)
        assert first.coef_cs.shape == (29,)
        with pytest.raises(ValueError, match="2 to 5 different"):
            project.compare_models([model, model])
    finally:
        for extra in (logo, fewer):
            extra.retire("only for this test")

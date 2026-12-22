"""Images of a scan: a band or a band area, from scripts and in the Spatial Image."""

from __future__ import annotations

import numpy as np
import pytest

from enginir import PreprocessingRecipe, Project
from enginir._image_maps import area_weights
from enginir.io import save_hdf5
from tests._qt import wait_until

WAVELENGTHS = np.linspace(1000.0, 1700.0, 36)
BLACK, WHITE = 128.0, 3100.0


@pytest.fixture()
def scan(tmp_path):
    """300 frames x 6 rows (more than one block); a band at 1210 nm in frames 100 to 199."""
    rng = np.random.default_rng(4)
    band = np.exp(-0.5 * ((WAVELENGTHS - 1210.0) / 25.0) ** 2)
    counts = 2000.0 * rng.uniform(0.8, 1.0, (300, 6, 1)) + 200.0 * np.sin(WAVELENGTHS / 90.0)
    counts[100:200] -= 700.0 * band
    cube = (counts + rng.normal(0.0, 5.0, counts.shape)).astype(np.uint16)
    path = tmp_path / "scan.h5"
    save_hdf5(str(path), cube, WAVELENGTHS)
    absorbance = -np.log10((cube - BLACK) / (WHITE - BLACK))
    return Project.create(tmp_path / "p.h5").add_dataset(path), absorbance


def test_a_band_image_is_the_preprocessed_signal_at_that_band(scan):
    dataset, absorbance = scan
    band = int(np.argmin(np.abs(WAVELENGTHS - 1210.0)))
    np.testing.assert_allclose(dataset.image(wavelength=1210.0), absorbance[..., band].T,
                               atol=1e-5)
    # MSC learns one reference from the whole scan, not one per block.
    recipe = PreprocessingRecipe(filter="sg_d1", sg_window=5, msc=True)
    expected = absorbance.reshape(-1, WAVELENGTHS.size).astype(np.float32)
    for _name, step in recipe.build_steps(WAVELENGTHS):
        expected = step.fit_transform(expected)
    column = list(recipe.output_band_indices(WAVELENGTHS)).index(band)
    np.testing.assert_allclose(dataset.image(wavelength=1210.0, recipe=recipe),
                               expected[:, column].reshape(300, 6).T, rtol=1e-3, atol=1e-6)


def test_a_band_area_lies_above_the_line_between_its_ends(scan):
    dataset, absorbance = scan
    image = dataset.image(area=(1140.0, 1280.0))
    bands = np.flatnonzero((WAVELENGTHS >= 1140.0) & (WAVELENGTHS <= 1280.0))
    x, y = WAVELENGTHS[bands], absorbance[..., bands]
    line = y[..., :1] + (y[..., -1:] - y[..., :1]) * (x - x[0]) / (x[-1] - x[0])
    np.testing.assert_allclose(image, np.trapezoid(y - line, x, axis=-1).T, atol=1e-3)
    assert image[:, 100:200].min() > 3 * np.abs(image[:, :100]).max(), "it shows where the band is"
    with pytest.raises(ValueError, match="at least 3 bands"):
        dataset.image(area=(1200.0, 1210.0))


def test_similarity_is_the_correlation_with_the_mean_spectrum_of_an_roi(scan):
    dataset, absorbance = scan
    dataset.add_roi("coated", frames=(120, 140), rows=(1, 3))
    reference = absorbance[120:141, 1:4].reshape(-1, WAVELENGTHS.size).mean(axis=0)
    spectra = absorbance.reshape(-1, WAVELENGTHS.size)
    expected = np.array([np.corrcoef(spectrum, reference)[0, 1] for spectrum in spectra])
    image = dataset.image(similar_to="coated")
    np.testing.assert_allclose(image, expected.reshape(300, 6).T, atol=1e-4)
    assert image[:, 100:200].min() > image[:, :100].max(), "the coated frames are the similar ones"


def test_a_component_image_is_the_score_of_a_pca_of_the_roi_pixels(scan):
    from sklearn.decomposition import PCA

    dataset, absorbance = scan
    dataset.add_roi("coated", frames=(120, 140), rows=(1, 3))
    dataset.add_roi("bare", frames=(20, 40), rows=(1, 3))
    learned = np.concatenate([absorbance[120:141, 1:4], absorbance[20:41, 1:4]])
    recipe = PreprocessingRecipe(snv=True)

    def snv(spectra):
        spectra = spectra.reshape(-1, WAVELENGTHS.size)
        return ((spectra - spectra.mean(axis=1, keepdims=True))
                / spectra.std(axis=1, ddof=1, keepdims=True))

    expected = PCA(2, svd_solver="full").fit(snv(learned)).transform(snv(absorbance))[:, 0]
    image = dataset.image(component=1, rois=["coated", "bare"], recipe=recipe)
    np.testing.assert_allclose(image, expected.reshape(300, 6).T, atol=2e-3)
    with pytest.raises(ValueError, match="Give one of"):
        dataset.image(component=1, wavelength=1210.0)


def test_a_decreasing_axis_gives_the_same_area():
    spectrum = np.exp(-0.5 * ((WAVELENGTHS - 1210.0) / 25.0) ** 2)
    bands, weights = area_weights(WAVELENGTHS, 1140.0, 1280.0)
    reversed_bands, reversed_weights = area_weights(WAVELENGTHS[::-1], 1140.0, 1280.0)
    assert spectrum[bands] @ weights == pytest.approx(
        spectrum[::-1][reversed_bands] @ reversed_weights)


def test_pixels_without_data_have_no_value(tmp_path):
    cube = np.random.default_rng(1).uniform(0.2, 0.8, (10, 4, 36)).astype(np.float32)
    cube[3, 2, 5] = np.nan
    save_hdf5(str(tmp_path / "s.h5"), cube, WAVELENGTHS)
    dataset = Project.create(tmp_path / "p.h5").add_dataset(tmp_path / "s.h5", unit="Reflectance")
    image = dataset.image(wavelength=1210.0, recipe=PreprocessingRecipe(snv=True))
    assert np.argwhere(np.isnan(image)).tolist() == [[2, 3]]


def test_the_spatial_image_shows_what_a_script_calculates(qapp, scan):
    from PyQt6.QtCore import Qt

    from enginir.viewer import open_project
    from enginir.viewer._spatial_image import ImageSettings

    dataset, _absorbance = scan
    roi_id = dataset.add_roi("coated", frames=(120, 140), rows=(1, 3)).roi_id
    window = open_project(dataset.project.path)
    try:
        window.show_dataset(dataset.record.dataset_id)
        window.wait_for_data_file()
        settings, canvas = window.findChild(ImageSettings), window._canvas

        def shown(label):
            wait_until(qapp, lambda: canvas.plot_table() is not None
                       and canvas.plot_table().metadata.get("values") == label)
            return canvas.plot_table().matrix

        settings.kind.setCurrentText("Band area")
        settings.first.setValue(1140)
        settings.last.setValue(1280)
        np.testing.assert_allclose(shown("Absorbance, area 1140–1280 nm"),
                                   dataset.image(area=(1140, 1280)), rtol=1e-4, atol=1e-4)

        # The ROI table gives each ROI's values in the shown image.
        roi = dataset.project.workspace.rois[roi_id]
        f0, f1, r0, r1 = roi.spatial_bounds
        inside = dataset.image(area=(1140, 1280))[r0:r1 + 1, f0:f1 + 1]
        model = window._roi_table.model
        cells = {model.headerData(column, Qt.Orientation.Horizontal):
                 model.data(model.index(model.row_of(roi_id), column))
                 for column in range(model.columnCount())}
        assert cells["Image: mean"] == format(inside.mean(), ".3g")
        assert cells["Image: max"] == format(inside.max(), ".3g")

        canvas.view_box.setRange(xRange=(100, 150), yRange=(1, 3), padding=0)
        zoomed = canvas.view_box.viewRange()
        window.state.set_band(10)
        window.state.set_preprocess_snv(True)
        settings.kind.setCurrentText("Band")
        np.testing.assert_allclose(
            shown("Absorbance at 1200 nm, SNV"),
            dataset.image(wavelength=1200.0, recipe=PreprocessingRecipe(snv=True)),
            rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(canvas.view_box.viewRange(), zoomed, rtol=1e-6)

        window.state.set_preprocess_snv(False)
        settings.kind.setCurrentText("Similarity to ROI")
        np.testing.assert_allclose(shown("Similarity to coated (Absorbance)"),
                                   dataset.image(similar_to="coated"), atol=1e-4)
        assert "Mean spectrum of coated" in [
            column.header for column in window._spectrum.plot_table().columns]
        settings.kind.setCurrentText("PCA score")
        np.testing.assert_allclose(shown("PC 1 score (Absorbance)"),
                                   dataset.image(component=1, rois=["coated"]), atol=1e-3)
        assert "of the spectral variance" in settings._note.text()

        settings.kind.setCurrentText("Band")
        window.state.set_preprocess_filter("sg_d1")
        window.state.set_band(0)  # the filter drops the first bands
        wait_until(qapp, lambda: "leaves out the band" in settings._note.text())
        settings.kind.setCurrentText("False color")
        assert canvas.plot_table().matrix is None
        assert model.columnCount() == 5, "no image columns with the false colors"
    finally:
        window.close()


# -- Pixel size: images in mm and true proportions (attachment contract, Pixel size) -----------


def _pixels_per_mm(view_box, size) -> tuple[float, float]:
    (x0, x1), (y0, y1) = view_box.viewRange()
    screen = view_box.screenGeometry()
    return screen.width() / ((x1 - x0) * size[0]), screen.height() / ((y1 - y0) * size[1])


def test_the_pixel_size_is_stored_with_the_dataset_and_removed_again(scan):
    dataset, _absorbance = scan
    path, dataset_id = dataset.project.path, dataset.record.dataset_id

    def stored():
        record = Project.open(path).workspace.datasets[dataset_id]
        return record.frame_size_mm, record.row_size_mm

    dataset.set_pixel_size(frame_mm=0.0548, row_mm=0.2)
    assert stored() == (0.0548, 0.2)
    with pytest.raises(ValueError, match="two lengths above 0"):
        dataset.set_pixel_size(frame_mm=0.1, row_mm=None)
    assert stored() == (0.0548, 0.2)
    dataset.set_pixel_size(frame_mm=None, row_mm=None)
    assert stored() == (0.0, 0.0)


def test_images_have_true_proportions_with_the_entered_pixel_size(qapp, scan):
    from enginir.viewer import open_project

    dataset, _absorbance = scan
    path, dataset_id, size = dataset.project.path, dataset.record.dataset_id, (0.05, 0.4)

    def shown():
        window = open_project(path)
        window.resize(1200, 800)
        window.show_dataset(dataset_id)
        window.wait_for_data_file()
        for _ in range(5):
            qapp.processEvents()
        return window

    window = shown()
    try:
        settings = window._eda_view
        settings._rb_mm.click()
        for spin, value in zip(settings._pixel_spins, size):
            spin.setValue(value)
        qapp.processEvents()
        along, across = _pixels_per_mm(window._canvas.view_box, size)
        assert along == pytest.approx(across, rel=0.02)
        window.project_state.wait_for_writes()
    finally:
        window.close()

    window = shown()  # opened again: in mm, without entering the size again
    try:
        assert window._eda_view._rb_mm.isChecked()
        along, across = _pixels_per_mm(window._canvas.view_box, size)
        assert along == pytest.approx(across, rel=0.02)
        window._eda_view._rb_px.click()  # stretched to the panel again
        along, across = _pixels_per_mm(window._canvas.view_box, size)
        assert along != pytest.approx(across, rel=0.02)
    finally:
        window.close()


def test_the_roi_tiles_have_the_proportions_of_their_dataset(scan):
    from enginir.viewer._project_rois import GRID, SCAN, mosaic_layout

    dataset, _absorbance = scan
    dataset.add_roi("a", frames=(0, 39), rows=(0, 3))
    dataset.add_roi("b", frames=(100, 139), rows=(0, 3))
    rois = {roi.name: roi for roi in dataset.project.workspace.rois.values()}
    for mode in (GRID, SCAN):
        layout = mosaic_layout(list(rois.values()), {}, mode,
                               frame_widths={dataset.record.dataset_id: 0.25})
        x, _y, width, height = layout.places[rois["b"].roi_id]
        assert (width, height) == (10.0, 4.0), "40 frames of a quarter of a row each"
    assert x == 25.0, "at its place in the scan"


def test_a_prediction_map_has_the_proportions_of_its_dataset(qapp):
    from enginir.viewer import PredictionMapWidget

    widget = PredictionMapWidget()
    size = (0.5, 1.0)
    widget.update_data({"spatial_map": np.ones((80, 30), np.float32), "pixel_size": size})
    widget._fig.canvas.draw()
    box, (x0, x1), (y0, y1) = (widget._ax.get_window_extent(), widget._ax.get_xlim(),
                               widget._ax.get_ylim())
    assert box.width / ((x1 - x0) * size[0]) == pytest.approx(
        box.height / (abs(y1 - y0) * size[1]), rel=0.01)
    assert widget._ax.get_xlabel() == "Frame (mm)"

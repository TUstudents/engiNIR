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

        window.state.set_preprocess_filter("sg_d1")
        window.state.set_band(0)  # the filter drops the first bands
        wait_until(qapp, lambda: "leaves out the band" in settings._note.text())
        settings.kind.setCurrentText("False color")
        assert canvas.plot_table().matrix is None
        assert model.columnCount() == 5, "no image columns with the false colors"
    finally:
        window.close()

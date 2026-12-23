"""The public widgets of ``enginir.viewer`` and ``enginir.false_color_image`` for other
applications (viewer contract, Public widgets)."""

from __future__ import annotations

import h5py
import numpy as np
import pytest
from PyQt6.QtCore import QPointF

from enginir import GridCell, false_color_image, roi_grid
from enginir.io import save_hdf5
from enginir.prediction import ModelLimits
from enginir.viewer import (
    FalseColorCanvas,
    PredictionMapWidget,
    ViewerState,
    apply_theme,
    heat_colormap,
    theme_tokens,
    value_colormap,
)

from ._scans import framed_scan


def _limits(**values) -> ModelLimits:
    return ModelLimits(model_id="m", model_name="PLS", target_id="t", **values)


def _long_scan(path, *, wavelengths=True) -> tuple[str, np.ndarray, np.ndarray]:
    """300 frames (more than one read block) x 7 rows x 12 bands of uint16 counts."""
    cube = np.random.default_rng(5).integers(1000, 3000, (300, 7, 12)).astype(np.uint16)
    axis = np.linspace(1000, 1700, 12) if wavelengths else np.arange(12, dtype=float)
    save_hdf5(str(path), cube, axis)
    return str(path), cube, axis


# -- false_color_image -----------------------------------------------------------------

def test_reflectance_uses_the_whole_range_of_the_false_color_image():
    """A smallest range of 1, made for counts, left images of reflectance nearly black."""
    from enginir._false_color import stretch_rgb

    counts = np.random.default_rng(0).integers(500, 3500, (30, 40, 3)).astype(np.float32)
    image = stretch_rgb(counts)
    np.testing.assert_allclose(stretch_rgb(counts / 10_000), image, atol=1e-4)
    assert image.min() == 0 and image.max() == 1
    assert not stretch_rgb(np.full((4, 4, 3), 0.4)).any(), "one value everywhere: black"


def test_the_false_color_image_is_the_viewers_image_of_the_scan(tmp_path):
    path, cube, axis = _long_scan(tmp_path / "scan.h5")
    image = false_color_image(path)
    assert image.shape == (7, 300, 3) and image.dtype == np.float32
    np.testing.assert_array_equal(image, ViewerState(cube, axis).raw_false_colour_rgb())


def test_a_scan_without_wavelengths_needs_its_bands(tmp_path):
    path, cube, _axis = _long_scan(tmp_path / "stream_hsi.h5", wavelengths=False)
    with pytest.raises(ValueError, match="no wavelengths"):
        false_color_image(path)
    with pytest.raises(ValueError, match="three band indices"):
        false_color_image(path, bands=(1, 2, 12))
    image = false_color_image(path, bands=(10, 6, 1))
    by_wavelength = ViewerState(cube, np.array([0, 1050, 0, 0, 0, 0, 1300, 0, 0, 0, 1650, 0.]))
    np.testing.assert_array_equal(image, by_wavelength.raw_false_colour_rgb())


def test_a_scan_without_wavelengths_takes_its_axis_instead_of_bands(tmp_path):
    """A caller with the camera's wavelengths gives them, not the three band indices: the
    bands nearest 1650, 1300 and 1050 nm on that axis, as for a file with wavelengths."""
    from enginir.io import WavelengthTable

    path, _cube, _axis = _long_scan(tmp_path / "stream_hsi.h5", wavelengths=False)
    axis = np.linspace(1000.0, 1700.0, 12)
    nearest = [int(np.argmin(np.abs(axis - nm))) for nm in (1650.0, 1300.0, 1050.0)]
    expected = false_color_image(path, bands=nearest)
    np.testing.assert_array_equal(false_color_image(path, wavelengths=axis), expected)
    table = WavelengthTable(name="camera", wavelengths=axis)
    np.testing.assert_array_equal(false_color_image(path, wavelengths=table), expected)

    with pytest.raises(ValueError, match="not both"):
        false_color_image(path, bands=nearest, wavelengths=axis)
    with pytest.raises(ValueError, match="has 176 bands"):
        false_color_image(path, wavelengths="Kestreleye 176 bands")
    own, _cube, _axis = _long_scan(tmp_path / "scan.h5")
    with pytest.raises(ValueError, match="has its own wavelengths"):
        false_color_image(own, wavelengths=axis)


def test_the_scan_is_opened_read_only(tmp_path, monkeypatch):
    path = framed_scan(tmp_path / "scan.h5")
    modes = []
    real_file = h5py.File

    def recording(name, mode="r", *args, **kwargs):
        modes.append(mode)
        return real_file(name, mode, *args, **kwargs)

    monkeypatch.setattr(h5py, "File", recording)
    false_color_image(path)
    assert modes and set(modes) == {"r"}


# -- Theme ------------------------------------------------------------------------------

def test_a_chosen_theme_keeps_the_users_saved_choice(qapp):
    from enginir.viewer._theme import _save_preference, is_dark, load_preference

    _save_preference(False)
    apply_theme(qapp, dark=True)
    assert is_dark() and load_preference() is False
    apply_theme(qapp)
    assert not is_dark()
    assert theme_tokens()["accent"].startswith("#")
    assert value_colormap().N == 256 and heat_colormap() is not None


# -- PredictionMapWidget.show_maps --------------------------------------------------------

def test_maps_given_as_arrays_show_each_layer_with_its_limit(qapp):
    rng = np.random.default_rng(2)
    prediction = rng.normal(5, 1, (30, 8)).astype(np.float32)   # (frames, rows)
    dmodx = rng.random((30, 8)).astype(np.float32)
    widget = PredictionMapWidget()
    widget.show_maps(prediction, dmodx=dmodx, limits=_limits(unit="%", dcrit_095=0.9), color_range=(3.0, 7.0))

    table = widget.plot_table()
    assert table is not None
    np.testing.assert_array_equal(table.matrix, prediction.T)
    assert table.metadata["colour_scale"].startswith("3 .. 7")

    widget.set_layer("DModXPS")
    table = widget.plot_table()
    assert table is not None
    np.testing.assert_array_equal(table.matrix, dmodx.T)
    assert table.metadata["limit_095"] == "0.9"
    assert f"above DCrit 0.9: {int((dmodx > 0.9).sum())} pixels" in widget._stats_label.text()

    widget.set_layer("T²PS")   # not given: the layer says why, no map
    assert widget.plot_table() is None

    widget.set_layer("Prediction")
    widget.clear(empty_reason="No layer yet")
    assert widget.plot_table() is None
    with pytest.raises(ValueError, match="T²PS map has shape"):
        widget.show_maps(prediction, t2=np.zeros((8, 30)))


def _bed() -> tuple[np.ndarray, np.ndarray, list[GridCell]]:
    """A print bed: two tablets of values about 5 on a background far outside the model."""
    rng = np.random.default_rng(4)
    prediction = rng.normal(-40, 5, (60, 20)).astype(np.float32)   # (frames, rows)
    dmodx = rng.uniform(20, 30, (60, 20)).astype(np.float32)
    cells = [GridCell(row=0, column=0, frames=(5, 14), rows=(3, 9), name="A1"),
             GridCell(row=0, column=1, frames=(30, 39), rows=(3, 9), name="A2")]
    for cell in cells:
        window = (slice(cell.frames[0], cell.frames[1] + 1), slice(cell.rows[0], cell.rows[1] + 1))
        prediction[window] = rng.normal(5, 0.5, prediction[window].shape)
        dmodx[window] = rng.uniform(0.2, 1.4, dmodx[window].shape)
    return prediction, dmodx, cells


def test_excluded_pixels_are_grayed_on_the_prediction_layer_and_counted(qapp):
    from enginir.viewer._theme import GUIDE_COLOR

    prediction, dmodx, _cells = _bed()
    excluded = dmodx > 1.0
    widget = PredictionMapWidget()
    widget.show_maps(prediction, dmodx=dmodx, limits=_limits(dcrit_095=1.2), color_range=(3.0, 7.0),
                     excluded=excluded)
    def is_gray(image) -> bool:
        colors = getattr(image.get_cmap(), "colors", None)
        return isinstance(colors, list) and colors == [GUIDE_COLOR]

    gray = [image for image in widget._ax.images if is_gray(image)]
    assert len(gray) == 1
    np.testing.assert_array_equal(~np.ma.getmaskarray(gray[0].get_array()), excluded.T)
    n = int(excluded.sum())
    assert f"excluded: {n} pixels ({100 * n / excluded.size:.1f} %)" in widget._stats_label.text()

    widget.set_layer("DModXPS")  # only the Prediction layer
    assert not [image for image in widget._ax.images if is_gray(image)]
    with pytest.raises(ValueError, match="bool image"):
        widget.show_maps(prediction, excluded=excluded[:, :5])
    with pytest.raises(ValueError, match="bool image"):
        widget.show_maps(prediction, excluded=excluded.astype(np.uint8))


def test_regions_fade_the_rest_and_the_numbers_come_from_inside_them(qapp):
    prediction, dmodx, cells = _bed()
    widget = PredictionMapWidget()
    widget.show_maps(prediction, dmodx=dmodx, limits=_limits(dcrit_095=1.2), color_range=(3.0, 7.0), regions=cells)
    inside = np.zeros(prediction.shape, dtype=bool)
    for cell in cells:
        inside[cell.frames[0]:cell.frames[1] + 1, cell.rows[0]:cell.rows[1] + 1] = True

    def faded() -> np.ndarray:
        dim = [image for image in widget._ax.images if image.get_alpha() == pytest.approx(0.7)]
        assert len(dim) == 1
        return ~np.ma.getmaskarray(dim[0].get_array())

    np.testing.assert_array_equal(faded(), ~inside.T)
    assert widget._ax.images[0].get_clim() == (3.0, 7.0), "the given range stays"
    assert "Map stats inside 2 regions" in widget._stats_label.text()
    assert f"mean={float(prediction[inside].mean()):.4g}" in widget._stats_label.text()

    widget.set_layer("DModXPS")
    np.testing.assert_array_equal(faded(), ~inside.T)
    low, high = widget._ax.images[0].get_clim()
    assert (low, high) == pytest.approx((float(dmodx[inside].min()), float(dmodx[inside].max())))
    n_above = int((dmodx[inside] > 1.2).sum())
    assert f"above DCrit 1.2: {n_above} pixels" in widget._stats_label.text()

    outside = GridCell(row=1, column=0, frames=(50, 60), rows=(0, 3), name="B1")
    with pytest.raises(ValueError, match="Cell 'B1' .* is outside the map"):
        widget.show_maps(prediction, regions=[outside])


def test_the_map_keeps_its_size_and_place_across_layers(qapp):
    """The axes and the color bar stay where they are when the layer changes."""
    prediction, dmodx, _cells = _bed()
    widget = PredictionMapWidget()
    # A fixed canvas size, no window: a window manager may resize a shown window later
    # (Windows scaling), and a new size rightly fits the margins anew.
    widget._canvas.resize(900, 450)
    widget.show_maps(prediction, dmodx=dmodx * 1000, t2=dmodx, color_range=(3.0, 7.0),
                     limits=_limits(unit="%", dcrit_095=1200.0, t2_crit_095=1.2))
    places = {}
    for layer in ("Prediction", "DModXPS", "T²PS", "Prediction"):
        widget.set_layer(layer)
        qapp.processEvents()
        places.setdefault(layer, []).append(
            (tuple(widget._ax.get_position().bounds),
             tuple(widget._colorbar.ax.get_position().bounds)))
    shown = {place for entries in places.values() for place in entries}
    assert len(shown) == 1, places


def _ticks(axis) -> tuple[list[float], list[str]]:
    return (list(axis.get_yticks()), [label.get_text() for label in axis.get_yticklabels()])


def test_the_dmodx_bar_has_a_level_scale_at_the_limits(qapp):
    """With (N, K, A), the DModXPS bar shows the levels at their DCrit on its map side;
    the map keeps its place across layers, and without them all is as before."""
    from enginir.validation import dmodx_level, dmodx_limit
    from enginir.viewer._prediction import percent_text

    prediction, _dmodx, _cells = _bed()
    dmodx = np.random.default_rng(5).uniform(0.0, 4.0, prediction.shape).astype(np.float32)
    args = (20, 8, 3)
    dcrit = dmodx_limit(*args, 0.95)
    plain = PredictionMapWidget()
    plain._canvas.resize(900, 450)
    # Twice: a figure's first fit differs from a refit by about 1e-4 (tight_layout).
    for _ in range(2):
        plain.show_maps(prediction, dmodx=dmodx, limits=_limits(dcrit_095=dcrit))
    plain.set_layer("DModXPS")
    before = tuple(plain._ax.get_position().bounds)
    assert not plain._level_axis.get_visible()

    widget = PredictionMapWidget()
    widget._canvas.resize(900, 450)
    widget.show_maps(prediction, dmodx=dmodx, limits=_limits(dcrit_095=dcrit, limit_args=args))
    places = set()
    for layer in ("Prediction", "DModXPS", "Prediction"):
        widget.set_layer(layer)
        places.add(tuple(widget._ax.get_position().bounds))
        assert widget._level_axis.get_visible() == (layer == "DModXPS")
    assert len(places) == 1, "the map stays in place"
    widget.set_layer("DModXPS")
    values, labels = _ticks(widget._level_axis)
    assert labels == ["50 %", "90 %", "95 %", "99 %"]
    assert values == pytest.approx([dmodx_limit(*args, 0.5), dmodx_limit(*args, 0.9), dcrit,
                                    dmodx_limit(*args, 0.99)])
    assert widget._level_axis.get_ylabel() == "level"
    value = float(dmodx[3, 2])
    assert (f"DModXPS {value:.3g} (level {percent_text(dmodx_level(value, *args))}"
            in widget.describe_pixel(3, 2))

    # The same widget without (N, K, A): no level scale, the map where it was before.
    widget.show_maps(prediction, dmodx=dmodx, limits=_limits(dcrit_095=dcrit))
    widget.set_layer("DModXPS")
    assert not widget._level_axis.get_visible()
    assert tuple(widget._ax.get_position().bounds) == pytest.approx(before, abs=1e-6)
    assert "level" not in widget.describe_pixel(3, 2)
    # As many components as bands: a model without a DModX limit has no levels.
    widget.show_maps(prediction, dmodx=dmodx, limits=_limits(limit_args=(50, 4, 4)))
    assert not widget._level_axis.get_visible()


def test_levels_outside_the_bar_or_too_near_another_are_left_out():
    from enginir.validation import dmodx_limit
    from enginir.viewer._prediction import level_ticks

    # A large K: DCrit 1.00 (50 %) to 1.27 (99 %); 95 % is always kept.
    ticks = level_ticks((60, 176, 3), 0.0, 4.0)
    assert 0.95 in [level for level, _value in ticks]
    assert all(b[1] - a[1] >= 0.04 * 4.0 for a, b in zip(ticks, ticks[1:]))
    assert len(ticks) < 4
    assert level_ticks((20, 8, 3), 2.0, 4.0) == [(0.99, pytest.approx(dmodx_limit(20, 8, 3,
                                                                               0.99)))]


@pytest.mark.parametrize(("share", "text"), [
    (0.0, "0 %"), (1.0, "100 %"), (0.998, "99.8 %"), (0.9996, "> 99.9 %"),
    (0.0004, "< 0.1 %"), (0.031, "3.1 %"), (float("nan"), "n/a")])
def test_shares_read_as_percent_with_one_decimal(share, text):
    from enginir.viewer._prediction import percent_text

    assert percent_text(share) == text


def test_every_pixel_excluded_reads_100_percent(qapp):
    prediction, dmodx, _cells = _bed()
    widget = PredictionMapWidget()
    widget.show_maps(prediction, dmodx=dmodx, excluded=np.ones(prediction.shape, dtype=bool))
    assert f"excluded: {prediction.size} pixels (100 %)" in widget._stats_label.text()


# -- FalseColorCanvas.show_cells ---------------------------------------------------------

def test_cells_are_outlined_named_and_hovered(qapp):
    cells = roi_grid(n_rows=2, n_columns=3, size=(10, 4), origin=(5, 2), spacing=(5, 2))
    canvas = FalseColorCanvas()
    canvas.resize(900, 400)
    canvas.show()
    hovered: list[str] = []
    canvas.cell_hovered.connect(hovered.append)
    try:
        canvas.set_image(np.random.default_rng(0).random((20, 60, 3)).astype(np.float32))
        qapp.processEvents()
        canvas.show_cells(cells, colors={"A01": "#ff0000"})
        assert [canvas.cell_at(c.frames[0], c.rows[1]) for c in cells] == [c.name for c in cells]
        assert canvas.cell_at(cells[0].frames[1] + 1, cells[0].rows[0]) == ""   # the gap

        def move_to(frame: float, row: float) -> None:
            canvas._scene.sigMouseMoved.emit(canvas.view_box.mapViewToScene(QPointF(frame, row)))

        move_to(cells[4].frames[0] + 0.5, cells[4].rows[0] + 0.5)
        assert hovered == [cells[4].name]
        move_to(cells[4].frames[1] + 0.9, cells[4].rows[1] + 0.9)   # its last pixel
        assert hovered == [cells[4].name]
        move_to(0.5, 0.5)
        assert hovered == [cells[4].name, ""]

        canvas.show_cells([GridCell(row=0, column=0, frames=(0, 3), rows=(0, 3), name="only")],
                          labels=False)
        assert canvas.cell_at(cells[0].frames[0], cells[0].rows[0]) == ""
        canvas.clear_cells()
        assert canvas.cell_at(1, 1) == ""
    finally:
        canvas.close()


@pytest.mark.parametrize("marked", [np.nan, -9999.0])
def test_pixels_without_data_do_not_change_the_image_of_the_others(tmp_path, marked):
    """One NaN pixel made the whole image black (its percentiles are NaN)."""
    from enginir.io import save_envi

    cube = np.random.default_rng(0).uniform(500, 3000, (10, 20, 12)).astype(np.float32)
    axis = np.linspace(1000, 1700, 12)
    save_envi(tmp_path / "clean", cube, axis)
    cube[3, 4] = marked
    save_envi(tmp_path / "marked", cube, axis, {"data ignore value": "-9999"})
    image = false_color_image(tmp_path / "marked.hdr")
    assert (image[4, 3] == 0).all() and np.isfinite(image).all()
    clean = false_color_image(tmp_path / "clean.hdr")
    np.testing.assert_allclose(np.delete(image.reshape(-1, 3), 4 * 10 + 3, axis=0),
                               np.delete(clean.reshape(-1, 3), 4 * 10 + 3, axis=0), atol=0.02)

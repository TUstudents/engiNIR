"""The four plot panels of the Explore page.

The histogram and the spectrum are matplotlib figures, the sensor frame and the
spatial profile pyqtgraph plots. All are driven by ``ViewerState``.

Each panel is a :class:`~enginir.viewer._plot_panel.PlotSource`: the viewer
shows it in a plot frame whose header carries the title (``plot_title``) and
exports the panel's current view (Plot panel policy). Panels update their
artists in place, so the CSV is read from the drawn artists.
"""

from __future__ import annotations

from collections.abc import Callable

from typing import Any

import numpy as np
import pyqtgraph as pg
from pyqtgraph.GraphicsScene import GraphicsScene
from pyqtgraph.graphicsItems.ViewBox.ViewBox import ViewBox
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt6.QtCore import QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QShowEvent
from PyQt6.QtWidgets import QLabel, QSizePolicy, QStackedLayout, QVBoxLayout, QWidget

from .._checks import log_and_raise
from .._logging import get_logger
from ._plot_panel import axis_in_mm, PlotColumn, PlotTable, print_copy
from ._state import ViewerState, signal_label
from ._theme import GUIDE_COLOR, HEAT_STOPS, heat_colormap, panel_colors, print_colors, tokens
from ._ui_helpers import LayoutState, axis_head, maybe_tight_layout, style_axes

logger = get_logger(__name__)

__all__ = [
    "HistogramPanel",
    "SensorPanel",
    "SpatialProfilePanel",
    "SpectrumPanel",
]


# ------------------------------------------------------------------
# Base panel
# ------------------------------------------------------------------


def _finite_histogram(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """256-bin histogram of the finite values (bands a recipe drops are NaN)."""
    finite = values[np.isfinite(values)]
    return np.histogram(finite if finite.size else np.zeros(1), bins=256)


class _PanelBase(QWidget):
    """Shared behaviour of the Explore panels: header title, CSV provenance, deferral.

    Hidden dock panels defer expensive rebuilds until they are shown again.
    Panels that are visible by default in the Explore workspace can opt out of
    deferring their very first hidden build so guide lines and labels exist
    immediately after viewer construction.
    """

    #: The header title changed (e.g. the map's unit).
    title_changed = pyqtSignal(str)
    plot_title = ""

    def __init__(self, state: ViewerState, *, defer_initial_hidden_refresh: bool = True) -> None:
        super().__init__()
        self._state = state
        self._pending_visible_refresh: Callable[[], None] | None = None
        self._defer_initial_hidden_refresh = defer_initial_hidden_refresh
        self._has_drawn_once = False
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(200, 150)

    def plot_table(self) -> PlotTable | None:
        """The values drawn now, or ``None`` when the panel shows no data."""
        return None

    def print_figure(self) -> Figure:
        """The current view in the print colors."""
        raise NotImplementedError

    def restyle_theme(self) -> None:
        """Apply the current theme."""

    def _set_title(self, title: str) -> None:
        if title != self.plot_title:
            self.plot_title = title
            self.title_changed.emit(title)

    def _metadata(self, *keys: str) -> dict[str, object]:
        """CSV provenance of the current cursor position and signal unit."""
        state = self._state
        values: dict[str, object] = {"signal_unit": state.y_unit_effective}
        if "frame" in keys:
            values["frame"] = state.frame
        if "row" in keys:
            values["row"] = state.row
        if "band" in keys:
            values["band"] = state.band
            name, unit = axis_head(state.axis)
            if name != "band":
                values[f"{name}_{unit}" if unit else name] = \
                    f"{float(state.wavelengths[state.band]):.6g}"
        return values

    def _defer_until_visible(self, callback: Callable[[], None]) -> bool:
        """Return True when the caller should defer work until the panel is shown."""
        if self.isVisible():
            return False
        if not self._defer_initial_hidden_refresh and not self._has_drawn_once:
            return False
        self._pending_visible_refresh = callback
        return True

    def showEvent(self, a0: QShowEvent | None) -> None:
        super().showEvent(a0)
        pending = self._pending_visible_refresh
        self._pending_visible_refresh = None
        if pending is not None:
            pending()


class _BasePanelWidget(_PanelBase):
    """Explore panel drawn with matplotlib (line plots and the histogram)."""

    def __init__(self, state: ViewerState, *, defer_initial_hidden_refresh: bool = True) -> None:
        super().__init__(state, defer_initial_hidden_refresh=defer_initial_hidden_refresh)
        self._fig = Figure(figsize=(4, 3), facecolor=panel_colors()["bg"])
        self._canvas = FigureCanvas(self._fig)
        self._ax = self._fig.add_subplot(111)
        self._last_layout_size: LayoutState | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._canvas)
        self._canvas.mpl_connect("resize_event", self._on_canvas_resize)

    def _style_ax(self) -> None:
        """Apply the current theme styling to the current axes."""
        style_axes(self._ax)

    def _on_canvas_resize(self, _event: object) -> None:
        # Margins follow the new size (e.g. a maximized dock); the canvas redraws itself.
        if self._has_drawn_once:
            self._last_layout_size = maybe_tight_layout(
                self._fig, self._canvas, pad=1.2, last_size=self._last_layout_size)

    @property
    def figure(self) -> Figure:
        return self._fig

    def print_figure(self) -> Figure:
        """The current view in the print colors."""
        return print_copy(self._fig)

    def _show_empty(self, message: str) -> None:
        colors = panel_colors()
        self._ax.clear()
        self._style_ax()
        self._ax.set_axis_off()  # no frame: it looks like a plot without data
        self._ax.text(
            0.5,
            0.5,
            message,
            color=colors["fg"],
            ha="center",
            va="center",
            transform=self._ax.transAxes,
            fontsize=9,
        )
        self._draw_idle()

    def restyle_theme(self) -> None:
        """Update the panel figure background for the current theme."""
        self._fig.set_facecolor(panel_colors()["bg"])
        self._last_layout_size = None

    def _draw_idle(self) -> None:
        """Draw only when visible; otherwise defer one refresh until show."""
        self._last_layout_size = maybe_tight_layout(
            self._fig,
            self._canvas,
            pad=1.2,
            last_size=self._last_layout_size,
        )
        self._has_drawn_once = True
        if self.isVisible():
            self._canvas.draw_idle()
        else:
            self._pending_visible_refresh = self._draw_idle


class _ImagePanel(_PanelBase):
    """Explore image panel drawn with pyqtgraph, for fast frame/band scrubbing.

    Pixel ``(row, column)`` is centred on integer coordinates, as in the
    matplotlib panels it replaces; the crosshair marks the selected pixel
    centres and a click picks the nearest pixel. Exports redraw the shown view
    with matplotlib in the print colors.
    """

    def __init__(self, state: ViewerState, *, x_label: str, y_label: str,
                 defer_initial_hidden_refresh: bool = True) -> None:
        super().__init__(state, defer_initial_hidden_refresh=defer_initial_hidden_refresh)
        self._x_label, self._y_label = x_label, y_label
        self._data: np.ndarray | None = None
        #: The x value of each column (wavelengths), or ``None`` for column numbers.
        self._x_values: np.ndarray | None = None
        #: The rows follow another view (the Spatial image): no own vertical range.
        self._rows_linked = False
        self._crosshair = (0.0, 0.0)
        self._levels: tuple[float, float] = (0.0, 1.0)

        self._plot_widget = pg.PlotWidget()
        plot = self._plot_widget.getPlotItem()
        if plot is None:
            log_and_raise("PyQtGraph plot item unavailable for the image panel",
                          error=RuntimeError)
        self._plot = plot
        self._plot.setMenuEnabled(False)
        self._plot.hideButtons()
        self._view = self._plot.getViewBox()
        self._view.invertY(True)
        self._view.setMouseEnabled(x=False, y=False)
        self._image = pg.ImageItem(axisOrder="row-major")
        self._image.setColorMap(pg.ColorMap(np.linspace(0.0, 1.0, len(HEAT_STOPS)),
                                            list(HEAT_STOPS)))
        self._plot.addItem(self._image)
        pen = pg.mkPen(tokens()["accent"], width=1)
        self._vline = pg.InfiniteLine(angle=90, movable=False, pen=pen)
        self._hline = pg.InfiniteLine(angle=0, movable=False, pen=pen)
        self._plot.addItem(self._vline)
        self._plot.addItem(self._hline)
        scene = self._plot_widget.scene()
        if not isinstance(scene, GraphicsScene):
            log_and_raise("PyQtGraph scene unavailable for the image panel", error=RuntimeError)
        scene.sigMouseClicked.connect(self._on_scene_click)

        self._message = QLabel("")
        self._message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._stack = QStackedLayout(self)
        self._stack.setContentsMargins(0, 0, 0, 0)
        self._stack.addWidget(self._plot_widget)
        self._stack.addWidget(self._message)
        self.restyle_theme()

    # -- drawing --------------------------------------------------------

    def _set_image(self, data: np.ndarray, crosshair: tuple[float, float],
                   x_values: np.ndarray | None = None) -> None:
        """Show ``data`` (rows x columns) with its own value range and the crosshair.

        ``crosshair`` is ``(column, row)``. With ``x_values`` (one per column, e.g.
        wavelengths) the columns are drawn at those values (evenly spaced from the
        first to the last) instead of at their numbers.
        """
        if x_values is not None and (x_values.size != data.shape[1] or x_values.size < 2):
            x_values = None
        new_shape = (self._data is None or self._data.shape != data.shape
                     or (x_values is None) != (self._x_values is None)
                     or (x_values is not None and self._x_values is not None
                         and not np.array_equal(x_values, self._x_values)))
        self._data = data
        self._x_values = None if x_values is None else np.asarray(x_values, dtype=float)
        finite = data[np.isfinite(data)] if data.size else data
        self._levels = ((float(finite.min()), float(finite.max())) if finite.size
                        else (0.0, 1.0))
        self._image.setImage(data, levels=self._levels, autoLevels=False)
        left, width = self._column_span()
        self._image.setRect(QRectF(left, self._first_row_edge(), width, data.shape[0]))
        self._set_crosshair(*crosshair)
        if new_shape:
            if self._rows_linked:
                self._view.setXRange(left, left + width, padding=0.02)
            else:
                self._view.autoRange(padding=0.02)
        self._stack.setCurrentWidget(self._plot_widget)
        self._has_drawn_once = True

    def _first_row_edge(self) -> float:
        """Where row 0 starts: at 0 as in the linked image, else at -0.5 (rows on the ticks)."""
        return 0.0 if self._rows_linked else -0.5

    def _column_span(self) -> tuple[float, float]:
        """Left edge and width of the image along x (columns or their x values)."""
        columns = 0 if self._data is None else self._data.shape[1]
        if self._x_values is None:
            return -0.5, float(columns)
        first, last = float(self._x_values[0]), float(self._x_values[-1])
        step = (last - first) / (columns - 1)
        return first - step / 2, step * columns

    def _x_of(self, column: float) -> float:
        if self._x_values is None:
            return float(column)
        index = int(np.clip(round(column), 0, self._x_values.size - 1))
        return float(self._x_values[index])

    def _column_at(self, x: float) -> int:
        columns = 0 if self._data is None else self._data.shape[1]
        if self._x_values is None:
            return int(np.clip(round(x), 0, max(columns - 1, 0)))
        return int(np.argmin(np.abs(self._x_values - x)))

    def link_rows(self, view: ViewBox) -> None:
        """Show the rows of ``view`` (zoom and pan follow it), e.g. the Spatial image's,
        running the same way (rows bottom to top on a dataset shown flipped)."""
        self._rows_linked = True
        self._view.setYLink(view)
        self._follow_row_direction(view)
        view.sigStateChanged.connect(self._follow_row_direction)

    def _follow_row_direction(self, view: ViewBox) -> None:
        if self._view.yInverted() != view.yInverted():
            self._view.invertY(view.yInverted())

    @property
    def view_box(self) -> ViewBox:
        return self._view

    def _set_crosshair(self, column: float, row: float) -> None:
        x = self._x_of(column)
        self._crosshair = (x, self._first_row_edge() + 0.5 + row)
        self._vline.setPos(x)
        self._hline.setPos(self._crosshair[1])

    def _set_labels(self, x_label: str, y_label: str) -> None:
        if (x_label, y_label) != (self._x_label, self._y_label):
            self._x_label, self._y_label = x_label, y_label
            self.restyle_theme()

    def _show_empty(self, message: str) -> None:
        self._data = None
        self._image.clear()
        self._message.setText(message)
        self._stack.setCurrentWidget(self._message)
        self._has_drawn_once = True

    def restyle_theme(self) -> None:
        colors = panel_colors()
        self._plot_widget.setBackground(colors["bg"])
        self._message.setStyleSheet(f"color: {colors['fg']}; background: {colors['bg']};")
        axis_color = QColor(colors["fg"])
        axis_color.setAlpha(160)
        for name, label in (("bottom", self._x_label), ("left", self._y_label)):
            axis = self._plot.getAxis(name)
            axis.setPen(pg.mkPen(axis_color))
            axis.setTextPen(pg.mkPen(colors["fg"]))
            self._plot.setLabel(name, label, color=colors["fg"])

    # -- picking --------------------------------------------------------

    def _on_scene_click(self, event: object) -> None:
        if self._data is None or not self._state.has_dataset:
            return
        scene_pos = getattr(event, "scenePos", None)
        if scene_pos is None or not self._view.sceneBoundingRect().contains(scene_pos()):
            return
        point = self._view.mapSceneToView(scene_pos())
        rows = self._data.shape[0]
        column = self._column_at(point.x())
        row = int(np.clip(np.floor(point.y() - self._first_row_edge()), 0, rows - 1))
        self._picked(column, row)

    def _picked(self, column: int, row: int) -> None:
        """A pixel was clicked; subclasses emit their pick signals."""

    # -- export ---------------------------------------------------------

    def print_figure(self) -> Figure:
        """The shown view (image, crosshair, zoom) redrawn in the print colors."""
        colors = print_colors()
        fig = Figure(figsize=(max(self.width(), 200) / 100, max(self.height(), 150) / 100),
                     facecolor=colors["bg"])
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        style_axes(ax, colors)
        if self._data is not None:
            left, width = self._column_span()
            rows, top = self._data.shape[0], self._first_row_edge()
            ax.imshow(self._data, aspect="auto", origin="upper", interpolation="nearest",
                      cmap=heat_colormap(), vmin=self._levels[0], vmax=self._levels[1],
                      extent=(left, left + width, top + rows, top))
            ax.axvline(self._crosshair[0], color="yellow", linewidth=0.8)
            ax.axhline(self._crosshair[1], color="yellow", linewidth=0.8)
            (x0, x1), (y0, y1) = self._view.viewRange()
            ax.set_xlim(x0, x1)
            # The rows as on screen: down, or up on a dataset shown flipped (linked rows).
            ax.set_ylim((y1, y0) if self._view.yInverted() else (y0, y1))
        ax.set_xlabel(self._x_label, color=colors["fg"])
        ax.set_ylabel(self._y_label, color=colors["fg"])
        if self._state.x_spatial_unit == "mm":
            axis_in_mm(ax.yaxis, "Row", self._state.pixel_size_mm[1])
        fig.tight_layout()
        return fig


# ------------------------------------------------------------------
# Histogram panel
# ------------------------------------------------------------------


class HistogramPanel(_BasePanelWidget):
    """256-bin histogram of the current frame image (top-left dock)."""

    plot_title = "Histogram"

    def __init__(self, state: ViewerState) -> None:
        super().__init__(state)
        self._stairs = None
        self._build()
        state.frame_changed.connect(self._on_update)
        state.units_changed.connect(self._on_update)

    def _build(self) -> None:
        if self._defer_until_visible(self._build):
            return
        if not self._state.has_dataset:
            self._stairs = None
            self._show_empty("No dataset attached")
            return
        colors = panel_colors()
        counts, edges = _finite_histogram(self._state.current_frame_image())
        self._ax.clear()
        self._style_ax()
        # One filled step artist, updated in place on every frame change (a bar per bin
        # was four times slower to redraw while scrubbing through frames).
        self._stairs = self._ax.stairs(counts, edges, fill=True, color=colors["accent"])
        unit = self._state.y_unit_effective
        self._ax.set_xlabel(signal_label(unit), color=colors["fg"], fontsize=8)
        self._ax.set_ylabel("Count", color=colors["fg"], fontsize=8)
        self._draw_idle()

    def _on_update(self, *_) -> None:
        if self._defer_until_visible(self._on_update):
            return
        if not self._state.has_dataset:
            self._build()
            return
        if self._stairs is None:
            self._build()
            return
        colors = panel_colors()
        counts, edges = _finite_histogram(self._state.current_frame_image())
        self._stairs.set_data(counts, edges)
        unit = self._state.y_unit_effective
        self._ax.set_xlabel(signal_label(unit), color=colors["fg"], fontsize=8)
        # Limits straight from the bins: relim() walks the 256-step path and
        # cost more than half of this update.
        span = float(edges[-1] - edges[0]) or 1.0
        self._ax.set_xlim(float(edges[0]) - 0.05 * span, float(edges[-1]) + 0.05 * span)
        self._ax.set_ylim(0.0, 1.05 * max(float(counts.max()), 1.0))
        self._draw_idle()

    def restyle_theme(self) -> None:
        super().restyle_theme()
        self._build()

    def plot_table(self) -> PlotTable | None:
        if self._stairs is None:
            return None
        values, edges, _baseline = self._stairs.get_data()
        unit = self._state.y_unit_effective
        return PlotTable(columns=(PlotColumn("bin_start", edges[:-1], unit),
                                  PlotColumn("bin_end", edges[1:], unit),
                                  PlotColumn("count", values)),
                         metadata=self._metadata("frame"))


# ------------------------------------------------------------------
# Raw panel
# ------------------------------------------------------------------


class SensorPanel(_ImagePanel):
    """Sensor view: current_frame_image() — height × n_bands with crosshairs.

    Emits
    -----
    row_pick(int):  user clicked a new row
    band_pick(int): user clicked a new band
    """

    row_pick = pyqtSignal(int)
    band_pick = pyqtSignal(int)
    plot_title = "Sensor frame"

    def __init__(self, state: ViewerState) -> None:
        super().__init__(state, x_label="Band", y_label="Row",
                         defer_initial_hidden_refresh=False)
        self._build()
        state.frame_changed.connect(self._build)
        state.units_changed.connect(self._build)
        state.row_changed.connect(self._on_cursor_changed)
        state.band_changed.connect(self._on_cursor_changed)

    def _build(self, *_) -> None:
        """Show the processed current frame; a frame or unit change only swaps the image."""
        if self._defer_until_visible(self._build):
            return
        if not self._state.has_dataset:
            self._show_empty("No dataset attached")
            return
        # Wavelengths or wavenumbers along x when chosen, as in the Spectral profile.
        label = self._state.spectral_axis_label()
        in_mm = self._state.x_spatial_unit == "mm"
        # Rows stay in pixels (shared with the image); in mm only the labels scale.
        self._plot.getAxis("left").setScale(self._state.pixel_size_mm[1] if in_mm else 1.0)
        self._set_labels(label, "Row (mm)" if in_mm else "Row")
        x_values = self._state.spectral_x_axis() if self._state.draws_wavelengths else None
        self._set_image(self._state.current_frame_image(), (self._state.band, self._state.row),
                        x_values)

    def _on_cursor_changed(self, *_) -> None:
        if self._data is not None:
            self._set_crosshair(self._state.band, self._state.row)

    def _picked(self, column: int, row: int) -> None:
        self.band_pick.emit(column)
        self.row_pick.emit(row)

    def plot_table(self) -> PlotTable | None:
        if self._data is None:
            return None
        return PlotTable(matrix=self._data, row_label="row", column_label="band",
                         metadata=self._metadata("frame"))


# ------------------------------------------------------------------
# Spatial profile panel
# ------------------------------------------------------------------


class SpatialProfilePanel(_PanelBase):
    """Spatial profile: the shown frame's values per row at the band, upright.

    Rows run down, as in the Spatial image and the Sensor frame, so one row
    reads across all three (``link_rows``); the value runs along x. The red line
    marks the row and can be dragged.

    Emits
    -----
    row_pick(int): user dragged the row line to a new row
    """

    row_pick = pyqtSignal(int)
    plot_title = "Spatial profile"

    def __init__(self, state: ViewerState) -> None:
        super().__init__(state, defer_initial_hidden_refresh=False)
        self._rows_linked = False
        self._values: np.ndarray | None = None
        self._plot_widget = pg.PlotWidget()
        plot = self._plot_widget.getPlotItem()
        if plot is None:
            log_and_raise("PyQtGraph plot item unavailable for the spatial profile",
                          error=RuntimeError)
        self._plot = plot
        self._plot.setMenuEnabled(False)
        self._plot.hideButtons()
        self._view = self._plot.getViewBox()
        self._view.invertY(True)
        self._view.setMouseEnabled(x=False, y=False)
        for name in ("bottom", "left"):  # values as they are, not "(x0.001)"
            self._plot.getAxis(name).enableAutoSIPrefix(False)
        self._curve = pg.PlotDataItem()
        self._plot.addItem(self._curve)
        self._marker = pg.InfiniteLine(angle=0, movable=True)
        self._marker.sigPositionChanged.connect(self._on_marker_moved)
        self._plot.addItem(self._marker)
        self._message = QLabel("")
        self._message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._stack = QStackedLayout(self)
        self._stack.setContentsMargins(0, 0, 0, 0)
        self._stack.addWidget(self._plot_widget)
        self._stack.addWidget(self._message)
        self.restyle_theme()
        self._build()
        state.frame_changed.connect(self._build)
        state.band_changed.connect(self._build)
        state.units_changed.connect(self._build)
        state.row_changed.connect(self._on_row_changed)

    def link_rows(self, view: ViewBox) -> None:
        """Show the rows of ``view`` (zoom and pan follow it), e.g. the Spatial image's,
        running the same way (rows bottom to top on a dataset shown flipped)."""
        self._rows_linked = True
        self._view.setYLink(view)
        self._follow_row_direction(view)
        view.sigStateChanged.connect(self._follow_row_direction)

    def _follow_row_direction(self, view: ViewBox) -> None:
        if self._view.yInverted() != view.yInverted():
            self._view.invertY(view.yInverted())

    @property
    def view_box(self) -> ViewBox:
        return self._view

    def _row_middle(self) -> float:
        """Added to a row for its place on the axis: the middle of the linked image's pixel."""
        return 0.5 if self._rows_linked else 0.0

    def _row_label(self) -> str:
        return "Row (mm)" if self._state.x_spatial_unit == "mm" else "Row (pixel)"

    def _build(self, *_: object) -> None:
        if not self._state.has_dataset:
            self._values = None
            self._message.setText("No dataset attached")
            self._stack.setCurrentWidget(self._message)
            self._has_drawn_once = True
            return
        values = np.asarray(self._state.get_spatial_profile(self._state.band), dtype=float)
        rows = np.arange(values.size, dtype=float)
        self._values = values
        self._curve.setData(values, rows + self._row_middle())
        self._marker.blockSignals(True)
        self._marker.setPos(self._state.row + self._row_middle())
        self._marker.blockSignals(False)
        # Rows stay in pixels (shared with the images); in mm only the labels scale.
        left = self._plot.getAxis("left")
        left.setScale(self._state.pixel_size_mm[1] if self._state.x_spatial_unit == "mm" else 1.0)
        self.restyle_theme()
        finite = values[np.isfinite(values)]
        if finite.size:
            low, high = float(finite.min()), float(finite.max())
            pad = 0.05 * (high - low) if high > low else 1.0
            self._view.setXRange(low - pad, high + pad, padding=0)
        if not self._rows_linked:
            self._view.setYRange(-0.5, values.size - 0.5, padding=0.02)
        self._stack.setCurrentWidget(self._plot_widget)
        self._has_drawn_once = True

    def _on_row_changed(self, row: int) -> None:
        self._marker.blockSignals(True)
        self._marker.setPos(row + self._row_middle())
        self._marker.blockSignals(False)

    def _on_marker_moved(self, *_: object) -> None:
        if self._values is None:
            return
        position = self._marker.value()
        if not isinstance(position, (int, float)):
            return
        row = int(np.clip(round(float(position) - self._row_middle()), 0,
                          self._values.size - 1))
        if row != self._state.row:
            self.row_pick.emit(row)

    def restyle_theme(self) -> None:
        colors = panel_colors()
        self._plot_widget.setBackground(colors["bg"])
        self._message.setStyleSheet(f"color: {colors['fg']}; background: {colors['bg']};")
        self._curve.setPen(pg.mkPen(colors["accent"], width=1))
        self._marker.setPen(pg.mkPen(tokens()["error"], width=1.5))
        axis_color = QColor(colors["fg"])
        axis_color.setAlpha(160)
        labels = {"bottom": signal_label(self._state.y_unit_effective),
                  "left": self._row_label()}
        for name, label in labels.items():
            axis = self._plot.getAxis(name)
            axis.setPen(pg.mkPen(axis_color))
            axis.setTextPen(pg.mkPen(colors["fg"]))
            self._plot.setLabel(name, label, color=colors["fg"])

    def axis_labels(self) -> tuple[str, str]:
        """``(value label, row label)`` as shown."""
        return signal_label(self._state.y_unit_effective), self._row_label()

    def plot_table(self) -> PlotTable | None:
        if self._values is None:
            return None
        x = self._state.spatial_x_axis()
        position = ("row_mm", "mm") if self._state.x_spatial_unit == "mm" else ("row", "")
        return PlotTable(columns=(PlotColumn(position[0], np.asarray(x), position[1]),
                                  PlotColumn("value", self._values,
                                             self._state.y_unit_effective)),
                         metadata=self._metadata("frame", "band"))

    def print_figure(self) -> Figure:
        """The shown profile (upright, rows as on screen) redrawn in the print colors."""
        colors = print_colors()
        fig = Figure(figsize=(max(self.width(), 200) / 100, max(self.height(), 150) / 100),
                     facecolor=colors["bg"])
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        style_axes(ax, colors)
        if self._values is not None:
            rows = self._state.spatial_x_axis()
            middle = self._row_middle()
            ax.plot(self._values, rows, color=colors["accent"], linewidth=1)
            scale = rows[1] if rows.size > 1 else 1.0
            ax.axhline(self._state.row * scale, color="red", linewidth=1.2)
            (_x0, _x1), (y0, y1) = self._view.viewRange()
            # The rows as on screen: down, or up on a dataset shown flipped (linked rows).
            low, high = (y0 - middle) * scale, (y1 - middle) * scale
            ax.set_ylim((high, low) if self._view.yInverted() else (low, high))
        value_label, row_label = self.axis_labels()
        ax.set_xlabel(value_label, color=colors["fg"])
        ax.set_ylabel(row_label, color=colors["fg"])
        fig.tight_layout()
        return fig


# ------------------------------------------------------------------
# Spectrum panel
# ------------------------------------------------------------------


class SpectrumPanel(_BasePanelWidget):
    """Spectrum: get_spectrum(row) with a draggable band marker.

    Emits
    -----
    band_pick(int): user dragged or clicked the marker to a new band
    """

    band_pick = pyqtSignal(int)
    plot_title = "Spectral profile"

    def __init__(self, state: ViewerState) -> None:
        super().__init__(state, defer_initial_hidden_refresh=False)
        self._line = None
        self._marker = None
        #: The curve of the shown Spatial Image (:meth:`set_reference`), on its own axis.
        self._reference: np.ndarray | None = None
        self._reference_label = ""
        self._reference_ax: Any = None
        self._drag_cid: int | None = None

        self._build()

        state.frame_changed.connect(self._refresh_spectrum)
        state.row_changed.connect(self._refresh_spectrum)
        state.units_changed.connect(self._refresh_spectrum)
        state.band_changed.connect(self._on_band_changed)

        self._canvas.mpl_connect("button_press_event", self._on_press)
        self._canvas.mpl_connect("button_release_event", self._on_release)

    def _build(self, *_) -> None:
        if self._defer_until_visible(self._build):
            return
        if not self._state.has_dataset:
            self._line = None
            self._marker = None
            self._show_empty("No dataset attached")
            return
        colors = panel_colors()
        self._ax.clear()
        self._style_ax()
        self._draw_reference()

        x = self._state.spectral_x_axis()
        y = self._state.get_spectrum(self._state.row)
        (self._line,) = self._ax.plot(x, y, color=colors["accent"], linewidth=1)

        xb = x[self._state.band]
        self._marker = self._ax.axvline(xb, color="red", linewidth=1.5)

        xlabel = self._state.spectral_axis_label()
        self._ax.set_xlabel(xlabel, color=colors["fg"], fontsize=8)
        self._ax.set_ylabel(signal_label(self._state.y_unit_effective), color=colors["fg"], fontsize=8)
        self._draw_idle()

    def set_reference(self, curve: np.ndarray | None, label: str = "") -> None:
        """Draw a second curve, one value per band, with its own scale at the right: the
        spectrum the Spatial Image compares with, or a loading; ``None`` removes it."""
        if curve is not None or self._reference is not None:
            self._reference, self._reference_label = curve, label
            self._build()

    def _draw_reference(self) -> None:
        if self._reference_ax is not None:
            self._reference_ax.remove()
            self._reference_ax = None
        x = self._state.spectral_x_axis()
        shown = self._reference is not None and self._reference.shape == x.shape
        self._ax.patch.set_visible(not shown)
        if self._reference is None or not shown:
            return
        colors = panel_colors()
        self._reference_ax = self._ax.twinx()
        style_axes(self._reference_ax, colors)
        # Behind the spectrum, so a click on the plot still reaches it.
        self._ax.set_zorder(self._reference_ax.get_zorder() + 1)
        self._reference_ax.plot(x, self._reference, color=GUIDE_COLOR, linestyle="--",
                                linewidth=1.2)
        self._reference_ax.set_ylabel(self._reference_label, color=colors["fg"], fontsize=8)

    def _refresh_spectrum(self, *_) -> None:
        if self._defer_until_visible(self._refresh_spectrum):
            return
        if self._line is None or self._marker is None:
            self._build()
            return
        colors = panel_colors()
        x = self._state.spectral_x_axis()
        y = self._state.get_spectrum(self._state.row)
        self._line.set_data(x, y)
        self._line.set_color(colors["accent"])
        self._marker.set_xdata([x[self._state.band], x[self._state.band]])
        xlabel = self._state.spectral_axis_label()
        self._ax.set_xlabel(xlabel, color=colors["fg"], fontsize=8)
        self._ax.set_ylabel(signal_label(self._state.y_unit_effective), color=colors["fg"], fontsize=8)
        self._ax.relim()
        self._ax.autoscale_view()
        self._draw_idle()

    def restyle_theme(self) -> None:
        super().restyle_theme()
        self._refresh_spectrum()

    def plot_table(self) -> PlotTable | None:
        if self._line is None:
            return None
        x, y = self._line.get_data()
        position = axis_head(self._state.axis) if self._state.draws_wavelengths else ("band", "")
        return PlotTable(columns=(PlotColumn(position[0], np.asarray(x), position[1]),
                                  PlotColumn("value", np.asarray(y),
                                             self._state.y_unit_effective),
                                  *(() if self._reference_ax is None or self._reference is None
                                    else (PlotColumn(self._reference_label, self._reference),))),
                         metadata=self._metadata("frame", "row"))

    def _on_band_changed(self, b: int) -> None:
        if self._marker is not None:
            x = self._state.spectral_x_axis()
            self._marker.set_xdata([x[b], x[b]])
            self._draw_idle()

    def _on_press(self, event) -> None:
        if not self._state.has_dataset:
            return
        if event.inaxes != self._ax:
            return
        if self._drag_cid is not None:
            self._canvas.mpl_disconnect(self._drag_cid)
        self._drag_cid = self._canvas.mpl_connect("motion_notify_event", self._on_drag)

    def _on_drag(self, event) -> None:
        if event.inaxes != self._ax or event.xdata is None:
            return
        x = self._state.spectral_x_axis()
        b = int(np.argmin(np.abs(x - event.xdata)))
        b = int(np.clip(b, 0, self._state.n_bands - 1))
        self.band_pick.emit(b)

    def _on_release(self, _event) -> None:
        if self._drag_cid is not None:
            self._canvas.mpl_disconnect(self._drag_cid)
            self._drag_cid = None

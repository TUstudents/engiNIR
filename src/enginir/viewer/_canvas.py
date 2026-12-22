"""FalseColorCanvas — pyqtgraph-based central image widget.

Wraps a pyqtgraph ``ImageItem`` in a plot with visible axes.
Provides pan/zoom, crosshair overlay, ROI interaction, and click-to-navigate.
It is a :class:`~enginir.viewer._plot_panel.PlotSource`: exports redraw the
current view (image, ROIs, crosshair) with matplotlib in the print colors.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pyqtgraph as pg
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from pyqtgraph.GraphicsScene import GraphicsScene
from pyqtgraph.graphicsItems.PlotItem import PlotItem
from pyqtgraph.graphicsItems.ViewBox.ViewBox import ViewBox
from PyQt6.QtWidgets import QLabel, QWidget, QVBoxLayout
from PyQt6.QtCore import QEvent, QObject, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QKeyEvent
from PyQt6.QtWidgets import QGraphicsRectItem, QGraphicsSceneMouseEvent

from .._checks import log_and_raise
from .._logging import get_logger
from ._plot_panel import PlotColumn, PlotTable, show_in_mm
from ._theme import panel_colors, print_colors, series_colors, tokens, value_colormap
from ._ui_helpers import style_axes

# Use numpy (row, col) axis convention for ImageItem data.
pg.setConfigOption("imageAxisOrder", "row-major")

__all__ = ["FalseColorCanvas"]
logger = get_logger(__name__)


@dataclass(slots=True)
class _RoiOverlay:
    rect: pg.RectROI
    text: pg.TextItem
    bounds: tuple[int, int, int, int]
    label: str


class FalseColorCanvas(QWidget):
    """Central image widget showing a false-colour RGB composite.

    Signals
    -------
    clicked(int, int)
        Emitted on left-click inside the image.  Arguments: ``(frame, row)``,
        i.e. ``(column_index, row_index)`` in image coordinates.
    """

    clicked = pyqtSignal(int, int)
    roi_draw_finished = pyqtSignal(int, int, int, int)
    roi_draw_canceled = pyqtSignal()
    roi_selected = pyqtSignal(str)
    roi_selection_cleared = pyqtSignal()
    #: The name of the cell (:meth:`show_cells`) under the cursor; ``""`` when none.
    cell_hovered = pyqtSignal(str)
    #: The value under the cursor of an image shown by :meth:`set_values`, e.g.
    #: ``"Frame 12 | Row 3 | Absorbance at 1210 nm: 0.42"``; ``""`` when none.
    value_hovered = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._gw = pg.PlotWidget()
        plot = self._gw.getPlotItem()
        if not isinstance(plot, PlotItem):
            log_and_raise("PyQtGraph plot item unavailable for false-color canvas",
                          error=RuntimeError)
        self._plot = plot
        self._plot.setMenuEnabled(False)
        self._plot.hideButtons()
        self._plot.showAxis("bottom")
        self._plot.showAxis("left")
        self._plot.hideAxis("top")
        self._plot.hideAxis("right")

        self._view: ViewBox = self._plot.getViewBox()
        self._view.invertY(True)
        self._view.setAspectLocked(False)

        self._image_item = pg.ImageItem()
        self._plot.addItem(self._image_item)

        # Crosshair: vertical line marks frame (x), horizontal marks row (y).
        pen_y = pg.mkPen(tokens()["accent"], width=1)
        self._vline = pg.InfiniteLine(angle=90, movable=False, pen=pen_y)
        self._hline = pg.InfiniteLine(angle=0, movable=False, pen=pen_y)
        self._plot.addItem(self._vline)
        self._plot.addItem(self._hline)
        self._vline.setVisible(False)
        self._hline.setVisible(False)

        self._roi_items: list[pg.GraphicsObject] = []
        self._roi_item_map: dict[str, _RoiOverlay] = {}
        # Stored as (height, width) to match the row-major ImageItem convention.
        self._image_shape: tuple[int, int] | None = None
        self._rgb: np.ndarray | None = None  # the shown image, (height, width, 3) in [0, 1]
        #: The values behind the colors (rows, frames), what they are and the colored range.
        self._values: np.ndarray | None = None
        self._values_label = ""
        self._values_range = (0.0, 1.0)
        self._color_bar: pg.ColorBarItem | None = None
        self._crosshair: tuple[int, int] | None = None
        self._interaction_mode = "navigate"
        self._roi_draw_start: tuple[int, int] | None = None
        self._roi_preview_item: pg.RectROI | None = None
        self._grid_preview_items: list[Any] = []
        self._cell_items: list[Any] = []
        self._cell_bounds: list[tuple[str, int, int, int, int]] = []
        self._hovered_cell = ""
        self._selected_roi_id: str | None = None
        #: The display orientation (a dataset's flip_frames, flip_rows): axes run reversed,
        #: coordinates stay recorded frame and row.
        self._flips = (False, False)
        #: Size of a pixel in mm (frame to frame, row to row), or ``None`` for pixels.
        self._pixel_size: tuple[float, float] | None = None
        #: Every label with the bounds it names, placed at the shown top-left corner.
        self._labels: list[tuple[pg.TextItem, tuple[int, int, int, int]]] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._gw)
        #: Shown instead of axes while there is no image.
        self._empty = QLabel("No image", self._gw)
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        over = QVBoxLayout(self._gw)
        over.addWidget(self._empty)
        self._show_axes(False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.restyle_theme()

        # Connect scene click (after layout so scene exists).
        scene = self._gw.scene()
        if not isinstance(scene, GraphicsScene):
            log_and_raise("PyQtGraph scene unavailable for false-color canvas", error=RuntimeError)
        self._scene = scene
        self._scene.sigMouseClicked.connect(self._on_click)
        self._scene.sigMouseMoved.connect(self._on_mouse_moved)
        self._scene.installEventFilter(self)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_values(self, values: np.ndarray, label: str,
                   frames: np.ndarray | None = None) -> None:
        """Show one value per pixel in colors, with a color bar, keeping zoom and orientation.

        Parameters
        ----------
        values : ndarray, shape (height, width)
            Rows by frames, in recorded order (as :meth:`enginir.Dataset.image`). NaN is
            shown as background. The colors span the 2nd to the 98th percentile.
        label : str
            What the values are, for the color bar and the readout.
        frames : ndarray of bool, optional
            The frames that count for the colors, e.g. all but the reference frames.
        """
        values = np.asarray(values, dtype=np.float32)
        counted = values if frames is None or not frames.any() else values[:, frames]
        finite = counted[np.isfinite(counted)]
        low, high = np.percentile(finite, [2, 98]) if finite.size else (0.0, 1.0)
        self._values_range = (float(low), float(max(high, low + 1e-9)))
        self.set_image(self._colored(values, panel_colors()), keep_view=True)
        self._values, self._values_label = values, label
        colors = (value_colormap()(np.linspace(0.0, 1.0, 64)) * 255).astype(np.uint8)
        self._color_bar = pg.ColorBarItem(
            values=self._values_range, interactive=False, width=12, label=label,
            colorMap=pg.ColorMap(np.linspace(0.0, 1.0, 64), colors))
        self._color_bar.setImageItem([], insert_in=self._plot)

    def _colored(self, values: np.ndarray, colors: Mapping[str, str]) -> np.ndarray:
        """``values`` as RGB for the screen or print ``colors``; NaN as their background."""
        low, high = self._values_range
        rgb = value_colormap(colors)(np.clip(np.nan_to_num((values - low) / (high - low)),
                                             0.0, 1.0))[..., :3]
        rgb[~np.isfinite(values)] = to_rgb(colors["bg"])
        return rgb

    def _remove_color_bar(self) -> None:
        if self._color_bar is not None:
            layout: Any = self._plot.layout
            layout.removeItem(self._color_bar)
            self._color_bar.setParentItem(None)
            self._scene.removeItem(self._color_bar)
            self._color_bar = None

    def set_image(self, rgb: np.ndarray, *, flip_frames: bool | None = None,
                  flip_rows: bool | None = None, keep_view: bool = False) -> None:
        """Display an RGB image.

        Parameters
        ----------
        rgb : ndarray, shape (height, width, 3), float32 in [0, 1]
            Rows by frames, in recorded order (as :func:`enginir.false_color_image`).
        flip_frames, flip_rows : bool, optional
            Show the frames right to left, the rows bottom to top (see
            :meth:`set_orientation`); ``None`` keeps the current orientation.
        keep_view : bool, optional
            Keep the zoom when the image has the size of the one it replaces.
        """
        if flip_frames is not None or flip_rows is not None:
            self.set_orientation(
                flip_frames=self._flips[0] if flip_frames is None else bool(flip_frames),
                flip_rows=self._flips[1] if flip_rows is None else bool(flip_rows))
        rgb_arr = np.asarray(rgb)
        if rgb_arr.size == 0:
            self.clear_image()
            return
        if rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3:
            log_and_raise("FalseColorCanvas.set_image expects RGB shape (height, width, 3), "
                          "got {}", rgb_arr.shape)
        self._rgb = np.clip(rgb_arr, 0.0, 1.0)
        self._forget_values()
        img = (self._rgb * 255).astype(np.uint8)
        same_size = self._image_shape == img.shape[:2]
        self._image_item.setImage(img)
        self._image_shape = (int(img.shape[0]), int(img.shape[1]))
        self._show_axes(True)
        if not (keep_view and same_size):
            self.reset_view()

    def _forget_values(self) -> None:
        self._values = None
        self._remove_color_bar()

    def clear_image(self) -> None:
        """Clear the current image and disable image-space interaction."""
        self._show_axes(False)
        self._forget_values()
        self._image_item.clear()
        self._image_shape = None
        self._rgb = None
        self._vline.setVisible(False)
        self._hline.setVisible(False)
        self._clear_roi_preview()

    def _show_axes(self, shown: bool) -> None:
        """Axes without an image run from -0.5 to 0.5 and look like data."""
        self._plot.showAxis("bottom", shown)
        self._plot.showAxis("left", shown)
        self._empty.setVisible(not shown)

    def set_crosshair(self, frame: int, row: int) -> None:
        """Move crosshair to *(frame, row)* and make it visible."""
        self._crosshair = (frame, row)
        self._vline.setPos(frame + 0.5)  # the middle of the pixel
        self._hline.setPos(row + 0.5)
        self._vline.setVisible(True)
        self._hline.setVisible(True)

    def set_orientation(self, *, flip_frames: bool, flip_rows: bool) -> None:
        """Show the image mirrored, as the samples look to the operator.

        ``flip_frames`` runs the frames right to left, ``flip_rows`` the rows
        bottom to top (both: turned 180°); a dataset's
        :attr:`~enginir.project.DatasetRecord.flip_frames` and ``flip_rows``.
        Only the axes run reversed: the image, ROIs and cells keep their
        recorded frames and rows, and so do the clicks, the drawn ROIs and
        ``cell_hovered``. Labels stay at each outline's shown top-left corner.
        """
        flips = (bool(flip_frames), bool(flip_rows))
        if flips == self._flips:
            return
        self._flips = flips
        self._view.invertX(flips[0])
        self._view.invertY(not flips[1])  # rows run down unless flipped
        self._place_labels()

    def set_pixel_size(self, size: tuple[float, float] | None) -> None:
        """Show the image in true proportions with axes in mm (``size``: frame to frame,
        row to row), or stretched to the view with axes in pixels (``None``)."""
        if size == self._pixel_size:
            return
        self._pixel_size = size
        frame, row = size or (1.0, 1.0)
        view: Any = self._view  # its stub takes whole ratios only
        view.setAspectLocked(size is not None, ratio=frame / row)
        self._plot.getAxis("bottom").setScale(frame)
        self._plot.getAxis("left").setScale(row)
        self.restyle_theme()  # the axis labels
        self.reset_view()

    @property
    def orientation(self) -> tuple[bool, bool]:
        """``(flip_frames, flip_rows)`` of the shown image."""
        return self._flips

    def _label_corner(self, f0: int, f1: int, r0: int, r1: int) -> tuple[float, float]:
        """The shown top-left corner of an outline (pixel ``i`` covers ``[i, i + 1]``)."""
        return (f1 + 1 if self._flips[0] else f0), (r1 + 1 if self._flips[1] else r0)

    def _add_label(self, text: pg.TextItem, bounds: tuple[int, int, int, int]) -> None:
        text.setPos(*self._label_corner(*bounds))
        self._labels.append((text, bounds))

    def _place_labels(self) -> None:
        for text, bounds in self._labels:
            text.setPos(*self._label_corner(*bounds))

    def _remove_items(self, items: Sequence[Any]) -> None:
        """Take items off the image, and forget the labels among them."""
        removed = {id(item) for item in items}
        for item in items:
            self._plot.removeItem(item)
        self._labels = [(text, bounds) for text, bounds in self._labels
                        if id(text) not in removed]

    @property
    def view_box(self) -> ViewBox:
        """The image's pyqtgraph :class:`~pyqtgraph.ViewBox`.

        For the mouse mode (``setMouseMode(view_box.PanMode)`` or ``RectMode``
        to zoom into a drawn rectangle) and to read the shown direction
        (``xInverted()``, ``yInverted()``). Change the orientation with
        :meth:`set_orientation`, not by inverting the box, and fit the image
        with :meth:`reset_view`. The viewer's Sensor frame and Spatial profile
        follow its rows.
        """
        return self._view

    def reset_view(self) -> None:
        """Fit the whole image to the view, with a 2 % margin.

        Also how a new image is shown: pyqtgraph's own padding depends on the
        view's size at that moment (up to 10 % while the page is small or not
        laid out yet), so an image used to open smaller than Reset View shows it.
        """
        self._view.autoRange(padding=0.02)

    def enter_roi_draw_mode(self) -> None:
        """Enter one-shot ROI drawing mode on the spatial image."""
        self._interaction_mode = "draw_roi"
        self._roi_draw_start = None
        self._clear_roi_preview()
        self._view.setMouseEnabled(x=False, y=False)
        self.setFocus(Qt.FocusReason.OtherFocusReason)

    def cancel_roi_draw_mode(self) -> None:
        """Cancel the current ROI drawing gesture and restore navigation."""
        if self._interaction_mode != "draw_roi":
            return
        self._roi_draw_start = None
        self._clear_roi_preview()
        self._interaction_mode = "navigate"
        self._view.setMouseEnabled(x=True, y=True)
        self.roi_draw_canceled.emit()

    def add_roi_rect(
        self,
        f0: int,
        f1: int,
        r0: int,
        r1: int,
        label: str,
        roi_id: str | None = None,
    ) -> None:
        """Draw a non-interactive magenta rectangle with a text label."""
        is_selected = roi_id is not None and roi_id == self._selected_roi_id
        pen = self._roi_pen(selected=is_selected)
        rect = pg.RectROI(
            pos=(f0, r0),
            size=(f1 - f0 + 1, r1 - r0 + 1),
            movable=False,
            resizable=False,
            pen=pen,
        )
        for handle in rect.getHandles():
            rect.removeHandle(handle)
        text = pg.TextItem(text=label, color=self._roi_color(selected=is_selected),
                           anchor=(0, 0), fill=self._label_fill())
        self._plot.addItem(rect)
        self._plot.addItem(text)
        self._add_label(text, (f0, f1, r0, r1))
        items = [rect, text]
        self._roi_items.extend(items)
        if roi_id is not None:
            self._roi_item_map[roi_id] = _RoiOverlay(
                rect=rect,
                text=text,
                bounds=(f0, f1, r0, r1),
                label=label,
            )

    def show_cells(self, cells: Sequence[Any], *, colors: Mapping[str, str] | None = None,
                   labels: bool = True) -> None:
        """Outline the cells of a layout on the image, replacing those shown before.

        Parameters
        ----------
        cells:
            :class:`enginir.GridCell` (or anything with ``name``, inclusive
            ``frames`` and ``rows``), in the image's pixels.
        colors:
            A color (``"#rrggbb"`` or a Qt color name) per cell name, e.g. a
            verdict per tablet; cells without one get the theme's cell color.
        labels:
            Write each cell's name at its top-left corner.
        """
        self.clear_cells()
        default = series_colors()[1]
        for cell in cells:
            color = (colors or {}).get(cell.name, default)
            self._cell_items.extend(
                self._draw_cell(cell, color, Qt.PenStyle.SolidLine, label=labels))
            (f0, f1), (r0, r1) = cell.frames, cell.rows
            self._cell_bounds.append((str(cell.name), int(f0), int(f1), int(r0), int(r1)))

    def clear_cells(self) -> None:
        """Remove the cells of :meth:`show_cells`."""
        self._remove_items(self._cell_items)
        self._cell_items = []
        self._cell_bounds = []
        self._set_hovered_cell("")

    def cell_at(self, frame: int, row: int) -> str:
        """The name of the shown cell holding pixel (``frame``, ``row``), ``""`` for none."""
        for name, f0, f1, r0, r1 in self._cell_bounds:
            if f0 <= frame <= f1 and r0 <= row <= r1:
                return name
        return ""

    def set_grid_preview(self, cells: Sequence[Any], skipped: Sequence[Any],
                         outside: Sequence[Any] = ()) -> None:
        """Show planned ROI grid cells (with their names), empty cells (grey, dashed) and
        cells outside the image (red)."""
        self.clear_grid_preview()
        t = tokens()
        for cell, color, style in [*((c, series_colors()[1], Qt.PenStyle.SolidLine)
                                     for c in cells),
                                   *((c, t["guide"], Qt.PenStyle.DashLine) for c in skipped),
                                   *((c, t["error"], Qt.PenStyle.SolidLine) for c in outside)]:
            self._grid_preview_items.extend(
                self._draw_cell(cell, color, style, label=style == Qt.PenStyle.SolidLine))

    def _draw_cell(self, cell: Any, color: str, style: Qt.PenStyle, *,
                   label: bool) -> list[Any]:
        """Add one cell's outline (and name) to the plot; returns the added items."""
        (f0, f1), (r0, r1) = cell.frames, cell.rows
        rect = QGraphicsRectItem(f0, r0, f1 - f0 + 1, r1 - r0 + 1)
        pen = pg.mkPen(color=color, width=1.2, style=style)
        pen.setCosmetic(True)
        rect.setPen(pen)
        self._plot.addItem(rect)
        items: list[Any] = [rect]
        if label:
            text = pg.TextItem(text=cell.name, color=color, anchor=(0, 0),
                               fill=self._label_fill())
            self._plot.addItem(text)
            self._add_label(text, (f0, f1, r0, r1))
            items.append(text)
        return items

    def clear_grid_preview(self) -> None:
        """Remove the preview of an ROI grid."""
        self._remove_items(self._grid_preview_items)
        self._grid_preview_items = []

    @property
    def grid_preview_count(self) -> int:
        """Number of drawn grid preview items (cells and labels)."""
        return len(self._grid_preview_items)

    def clear_roi_rects(self) -> None:
        """Remove all ROI overlays."""
        self._remove_items(self._roi_items)
        self._roi_items = []
        self._roi_item_map = {}

    def select_roi(self, roi_id: str | None) -> None:
        """Select one persisted ROI overlay by id."""
        self._selected_roi_id = roi_id if roi_id in self._roi_item_map else None
        for existing_roi_id, entry in self._roi_item_map.items():
            selected = existing_roi_id == self._selected_roi_id
            rect = entry.rect
            text = entry.text
            rect.setPen(self._roi_pen(selected=selected))
            text.setColor(self._roi_color(selected=selected))

    @property
    def is_drawing_roi(self) -> bool:
        """Whether the next drag draws an ROI."""
        return self._interaction_mode == "draw_roi"

    def plot_table(self) -> PlotTable | None:
        """The shown image: its values as a matrix (row x frame), or the false colors, one
        row per pixel (frame, row, RGB in [0, 1])."""
        if self._rgb is None:
            return None
        if self._values is not None:
            return PlotTable(matrix=self._values, row_label="row", column_label="frame",
                             metadata={"values": self._values_label})
        height, width = self._rgb.shape[:2]
        rows, frames = np.indices((height, width))
        return PlotTable(columns=(
            PlotColumn("frame", frames.ravel()),
            PlotColumn("row", rows.ravel()),
            *(PlotColumn(name, self._rgb[:, :, channel].ravel())
              for channel, name in enumerate(("red", "green", "blue"))),
        ), metadata={"rgb": "raw bands nearest 1650/1300/1050 nm, 2-98 % stretch"})

    def print_figure(self) -> Figure:
        """The current view (zoom, ROIs, crosshair) in the print colors."""
        colors = print_colors()
        fig = Figure(figsize=(max(self.width(), 200) / 100, max(self.height(), 150) / 100),
                     facecolor=colors["bg"])
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        style_axes(ax, colors)
        if self._rgb is not None:
            height, width = self._rgb.shape[:2]
            # pyqtgraph puts pixel (row, frame) on [frame, frame + 1] x [row, row + 1].
            image = self._rgb if self._values is None else self._colored(self._values, colors)
            ax.imshow(image, aspect="auto", origin="upper", interpolation="nearest",
                      extent=(0, width, height, 0))
        if self._values is not None:
            bar = fig.colorbar(ScalarMappable(Normalize(*self._values_range), value_colormap(colors)),
                               ax=ax)
            bar.set_label(self._values_label, color=colors["fg"])
            bar.ax.tick_params(colors=colors["fg"])
        for roi_id, entry in self._roi_item_map.items():
            f0, f1, r0, r1 = entry.bounds
            color = self._roi_color(selected=roi_id == self._selected_roi_id)
            ax.add_patch(Rectangle((f0, r0), f1 - f0 + 1, r1 - r0 + 1, fill=False,
                                   edgecolor=color, linewidth=1.2))
            ax.text(*self._label_corner(f0, f1, r0, r1), entry.label, color=color,
                    fontsize=7, va="top")
        if self._crosshair is not None and self._vline.isVisible():
            ax.axvline(self._crosshair[0] + 0.5, color="yellow", linewidth=0.8)
            ax.axhline(self._crosshair[1] + 0.5, color="yellow", linewidth=0.8)
        (x0, x1), (y0, y1) = self._view.viewRange()
        # As on screen: rows grow downwards and frames to the right, unless flipped.
        ax.set_xlim((x1, x0) if self._flips[0] else (x0, x1))
        ax.set_ylim((y0, y1) if self._flips[1] else (y1, y0))
        ax.set_xlabel("Frame", color=colors["fg"])
        ax.set_ylabel("Row", color=colors["fg"])
        if self._pixel_size is not None:
            show_in_mm(ax, self._pixel_size)
        fig.tight_layout()
        return fig

    def restyle_theme(self) -> None:
        """Apply the current app theme to the pyqtgraph canvas chrome."""
        colors = panel_colors()
        for roi_id, entry in self._roi_item_map.items():
            entry.text.fill = pg.mkBrush(self._label_fill())
            entry.text.setColor(self._roi_color(selected=roi_id == self._selected_roi_id))
        self._gw.setBackground(colors["bg"])
        self._empty.setStyleSheet(f"color: {colors['fg']}; background: transparent;")
        unit = "" if self._pixel_size is None else " (mm)"
        self._plot.getAxis("bottom").setLabel(f"Frame{unit}", color=colors["fg"])
        self._plot.getAxis("left").setLabel(f"Row{unit}", color=colors["fg"])  # PlotItem.setLabel shows the axis
        axis_color = QColor(colors["fg"])
        axis_color.setAlpha(160)
        axis_pen = pg.mkPen(axis_color)
        text_pen = pg.mkPen(colors["fg"])
        self._plot.getAxis("bottom").setPen(axis_pen)
        self._plot.getAxis("bottom").setTextPen(text_pen)
        self._plot.getAxis("left").setPen(axis_pen)
        self._plot.getAxis("left").setTextPen(text_pen)

    def keyPressEvent(self, a0: QKeyEvent | None) -> None:
        if (
            a0 is not None
            and self._interaction_mode == "draw_roi"
            and a0.key() == Qt.Key.Key_Escape
        ):
            self.cancel_roi_draw_mode()
            a0.accept()
            return
        super().keyPressEvent(a0)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def eventFilter(self, a0: QObject | None, a1: QEvent | None) -> bool:
        if a1 is None:
            return super().eventFilter(a0, a1)
        if a0 is self._scene and self._interaction_mode == "draw_roi":
            event_type = a1.type()
            if event_type == QEvent.Type.GraphicsSceneMousePress:
                if not isinstance(a1, QGraphicsSceneMouseEvent):
                    return False
                if a1.button() == Qt.MouseButton.RightButton:
                    self.cancel_roi_draw_mode()
                    a1.accept()
                    return True
                if a1.button() == Qt.MouseButton.LeftButton:
                    image_point = self._scene_pos_to_image(a1.scenePos())
                    if image_point is None:
                        return False
                    self._begin_roi_draw(*image_point)
                    a1.accept()
                    return True
            elif event_type == QEvent.Type.GraphicsSceneMouseMove:
                if not isinstance(a1, QGraphicsSceneMouseEvent):
                    return False
                if self._roi_draw_start is not None:
                    image_point = self._scene_pos_to_image(a1.scenePos())
                    if image_point is not None:
                        self._update_roi_draw_preview(*image_point)
                        a1.accept()
                        return True
            elif event_type == QEvent.Type.GraphicsSceneMouseRelease:
                if not isinstance(a1, QGraphicsSceneMouseEvent):
                    return False
                if a1.button() == Qt.MouseButton.LeftButton and self._roi_draw_start is not None:
                    image_point = self._scene_pos_to_image(a1.scenePos())
                    if image_point is not None:
                        self._finish_roi_draw(*image_point)
                    else:
                        self.cancel_roi_draw_mode()
                    a1.accept()
                    return True
        return super().eventFilter(a0, a1)

    def _on_click(self, event) -> None:
        if self._interaction_mode != "navigate":
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        image_point = self._scene_pos_to_image(event.scenePos())
        if image_point is None:
            return
        frame, row = image_point
        roi_id = self._roi_id_at_point(frame, row)
        if roi_id is not None:
            self.select_roi(roi_id)
            self.roi_selected.emit(roi_id)
            return
        if self._selected_roi_id is not None:
            self.select_roi(None)
            self.roi_selection_cleared.emit()
        self.clicked.emit(frame, row)

    def _on_mouse_moved(self, pos: Any) -> None:
        if self._values is not None:
            point = self._scene_pos_to_image(pos)
            self.value_hovered.emit("" if point is None else (
                f"Frame {point[0]} | Row {point[1]} | {self._values_label}: "
                f"{self._values[point[1], point[0]]:.4g}"))
        if not self._cell_bounds:
            return
        name = ""
        if self._image_shape is not None and self._view.sceneBoundingRect().contains(pos):
            point = self._view.mapSceneToView(pos)
            name = self.cell_at(int(np.floor(point.x())), int(np.floor(point.y())))
        self._set_hovered_cell(name)

    def _set_hovered_cell(self, name: str) -> None:
        if name != self._hovered_cell:
            self._hovered_cell = name
            self.cell_hovered.emit(name)

    def _scene_pos_to_image(self, pos) -> tuple[int, int] | None:
        if self._image_shape is None:
            return None
        if not self._view.sceneBoundingRect().contains(pos):
            return None
        mouse_point = self._view.mapSceneToView(pos)
        # Pixel (f, r) covers [f, f + 1) x [r, r + 1), as in the cell outlines and labels.
        return self._clamp_point(int(np.floor(mouse_point.x())), int(np.floor(mouse_point.y())))

    def _clamp_point(self, frame: int, row: int) -> tuple[int, int]:
        if self._image_shape is None:
            return 0, 0
        height, width = self._image_shape
        frame = int(np.clip(frame, 0, width - 1))
        row = int(np.clip(row, 0, height - 1))
        return frame, row

    def _begin_roi_draw(self, frame: int, row: int) -> None:
        frame, row = self._clamp_point(frame, row)
        self._roi_draw_start = (frame, row)
        self._set_roi_preview(frame, frame, row, row)

    def _update_roi_draw_preview(self, frame: int, row: int) -> None:
        if self._roi_draw_start is None:
            return
        frame, row = self._clamp_point(frame, row)
        f0, f1, r0, r1 = self._normalized_bounds(
            self._roi_draw_start[0],
            frame,
            self._roi_draw_start[1],
            row,
        )
        self._set_roi_preview(f0, f1, r0, r1)

    def _finish_roi_draw(self, frame: int, row: int) -> None:
        if self._roi_draw_start is None:
            return
        frame, row = self._clamp_point(frame, row)
        f0, f1, r0, r1 = self._normalized_bounds(
            self._roi_draw_start[0],
            frame,
            self._roi_draw_start[1],
            row,
        )
        width = f1 - f0 + 1
        height = r1 - r0 + 1
        if width < 2 or height < 2:
            self.cancel_roi_draw_mode()
            return
        self._roi_draw_start = None
        self._clear_roi_preview()
        self._interaction_mode = "navigate"
        self._view.setMouseEnabled(x=True, y=True)
        self.roi_draw_finished.emit(f0, f1, r0, r1)

    def _normalized_bounds(self, f0: int, f1: int, r0: int, r1: int) -> tuple[int, int, int, int]:
        left, right = sorted((int(f0), int(f1)))
        top, bottom = sorted((int(r0), int(r1)))
        left, top = self._clamp_point(left, top)
        right, bottom = self._clamp_point(right, bottom)
        return left, right, top, bottom

    def _set_roi_preview(self, f0: int, f1: int, r0: int, r1: int) -> None:
        left, right, top, bottom = int(f0), int(f1), int(r0), int(r1)
        width = max(1, right - left + 1)
        height = max(1, bottom - top + 1)
        if self._roi_preview_item is None:
            self._roi_preview_item = pg.RectROI(
                pos=(left, top),
                size=(width, height),
                movable=False,
                resizable=False,
                pen=pg.mkPen(color=tokens()["attention"], width=1.5),
            )
            for handle in self._roi_preview_item.getHandles():
                self._roi_preview_item.removeHandle(handle)
            self._plot.addItem(self._roi_preview_item)
            return
        self._roi_preview_item.setPos((left, top))
        self._roi_preview_item.setSize((width, height))

    def _clear_roi_preview(self) -> None:
        if self._roi_preview_item is None:
            return
        self._plot.removeItem(self._roi_preview_item)
        self._roi_preview_item = None

    def _roi_id_at_point(self, frame: int, row: int) -> str | None:
        for roi_id, entry in reversed(list(self._roi_item_map.items())):
            f0, f1, r0, r1 = entry.bounds
            if f0 <= frame <= f1 and r0 <= row <= r1:
                return roi_id
        return None

    def _roi_pen(self, *, selected: bool) -> pg.QtGui.QPen:
        return pg.mkPen(color=self._roi_color(selected=selected), width=2.0 if selected else 1.5)

    @staticmethod
    def _label_fill() -> QColor:
        """The plate behind an ROI name: readable on any image (bright trays, false colour)."""
        fill = QColor(tokens()["window"])
        fill.setAlpha(215)
        return fill

    def _roi_color(self, *, selected: bool) -> str:
        """ROI outlines in the accent, the selected one in the attention colour."""
        return tokens()["attention" if selected else "accent"]

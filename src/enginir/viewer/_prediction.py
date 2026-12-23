"""Prediction view widgets for project-backed model inference."""

from __future__ import annotations

import textwrap
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from functools import partial
from threading import Event
from typing import Any

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt import NavigationToolbar2QT as NavigationToolbar
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PyQt6.QtCore import QObject, QThread, pyqtSignal
from PyQt6.QtGui import QStandardItemModel
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .._checks import log_and_raise
from .._logging import get_logger
from .._workflow import reference_levels_warning
from ..prediction import (
    PredictionProgressEvent, PredictionResult, RoiPrediction, RoiPredictionSummary, predict_rois,
    predict_with_model, preflight_prediction,
)
from ..project import ReferenceCorrection
from ..prediction._limits import ModelLimits, excluded_mask, model_limits
from ..prediction._rois import outside_model, pixel_classes, reference_values
from ..validation.outliers import LIMIT_LEVEL, dmodx_level, dmodx_limit
from ._predict_dialogs import ModelChoice, PredictMapDialog, PredictRoisDialog
from ._jobs import BackgroundWorker, BusyStatusWidget, start_background_job
from ._loading import LoadingProgressEvent
from ._state import ProjectState
from ._theme import (GUIDE_COLOR, SERIES, heat_colormap, panel_colors, secondary_text_style,
                     value_colormap)
from ._plot_panel import PlotColumn, PlotSpec, PlotTable, show_in_mm, draw_placeholder, print_copy
from ._plot_registry import register_plot
from ._ui_helpers import (FlowLayout, LayoutState, NumberSpin, maybe_tight_layout, style_axes,
                          wrap_tooltip)
from ._ui_helpers import recipe_text as describe_recipe

logger = get_logger(__name__)


#: Shown names of prediction phases whose id is not a term (terminology contract:
#: the ``correcting`` phase applies the reference correction).
_PHASE_LABELS = {"correcting": "Reference correction"}


def _phase_label(phase: str) -> str:
    """The user-visible name of a prediction progress phase."""
    return _PHASE_LABELS.get(phase, phase.replace("_", " ").capitalize())


def shown_unit(unit: str) -> str:
    """The unit as shown in labels: "1" (dimensionless) and "" are not shown."""
    return "" if unit in ("", "1") else unit


def _ordinal(number: int) -> str:
    """1st, 2nd, 3rd, 4th, 11th, 12th, 13th, 21st ..."""
    if 10 <= number % 100 <= 20:
        return f"{number}th"
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def describe_reference_correction(reference_correction: ReferenceCorrection) -> str:
    """A reference correction in words, e.g. "detector levels 128 / 3100" or "dark/white references"."""
    if reference_correction.mode == "raw_dn":
        return "raw counts"
    if reference_correction.mode == "already_corrected":
        return f"already corrected {reference_correction.output_signal_unit.lower()} values"
    if reference_correction.dark_ref_data is not None or reference_correction.dark_ref_source is not None:
        return "dark/white references"
    if reference_correction.black_level is not None and reference_correction.white_level is not None:
        return f"detector levels {reference_correction.black_level:g} / {reference_correction.white_level:g}"
    return "references"


class _PredictionProgressRelay(QObject):
    progressed = pyqtSignal(object)


#: Pixels of the prediction-map preview (subsampled with one step on both axes).
_MAP_PREVIEW_PIXELS = 512 * 512


#: Map layers of the Predict workspace; the diagnostics come with the saved model's
#: projection data (prediction-runtime contract, Applicability diagnostics).
#: "Class" is that of a PLS-DA model.
MAP_LAYERS = ("Prediction", "DModXPS", "T²PS", "Prediction interval", "Class")
_LAYER_LIMITS = {"DModXPS": ("dcrit_095", "n_above_dcrit", "share_above_dcrit", "DCrit"),
                 "T²PS": ("t2_crit_095", "n_above_t2crit", "share_above_t2crit", "T²Crit")}
_NO_DIAGNOSTICS = "No {} map: this model's projection data is not available."
_NO_INTERVAL = ("No prediction interval map: this model has no prediction-interval inputs "
                "(a PLS or PCR model with one target, its RMSEE (per pixel) and at least "
                "A + 2 calibration ROIs).")
#: Level of the prediction intervals the viewer shows (prediction-runtime contract).
INTERVAL_LEVEL = 0.95


def percent_text(share: float) -> str:
    """A share as ``"3.1 %"``: one decimal, ``"0 %"`` and ``"100 %"`` only when exact,
    ``"< 0.1 %"`` and ``"> 99.9 %"`` next to them (never ``1e+02 %``)."""
    if not np.isfinite(share):
        return "n/a"
    percent = 100.0 * float(share)
    if percent <= 0.0:
        return "0 %"
    if percent >= 100.0:
        return "100 %"
    if percent < 0.05:
        return "< 0.1 %"
    if percent >= 99.95:
        return "> 99.9 %"
    return f"{percent:.1f} %"


#: Levels marked on the DModXPS color bar, most wanted first: each where its DCrit lies,
#: left out outside the bar's range or too near a level already marked.
LEVEL_TICKS = (0.95, 0.5, 0.99, 0.9)
#: The least distance of two level ticks, as a share of the color bar's range.
_LEVEL_MIN_GAP = 0.04
#: The gap between the map and its color bar (a share of the map's width); wider when the
#: bar has the level scale on its map side, for every layer of that map.
_BAR_PAD, _BAR_PAD_LEVELS = 0.04, 0.075


def level_ticks(limit_args: tuple[int, int, int], low: float, high: float, *,
                dcrit_095: float | None = None) -> list[tuple[float, float]]:
    """``(level, DCrit)`` of the :data:`LEVEL_TICKS` to mark on a DModXPS scale from
    ``low`` to ``high`` (0.95 at ``dcrit_095`` when given, the model's stored limit)."""
    ticks: list[tuple[float, float]] = []
    gap = _LEVEL_MIN_GAP * (high - low)
    for level in LEVEL_TICKS:
        value = (dcrit_095 if level == 0.95 and dcrit_095 is not None
                 else dmodx_limit(*limit_args, level))
        if low <= value <= high and all(abs(value - v) >= gap for _l, v in ticks):
            ticks.append((level, float(value)))
    return sorted(ticks, key=lambda tick: tick[1])


def interval_summary(result: PredictionResult) -> dict[str, Any] | None:
    """Median half-width and the pixels without an interval over the whole map, or ``None``."""
    half = result.half_width(INTERVAL_LEVEL)
    if half is None or result.y_pred is None:
        return None
    predicted = np.isfinite(np.asarray(result.y_pred, dtype=np.float64))
    with_interval = predicted & np.isfinite(half)
    n_predicted, n_without = int(predicted.sum()), int((predicted & ~with_interval).sum())
    return {"level": INTERVAL_LEVEL,
            "median": float(np.median(half[with_interval])) if with_interval.any() else None,
            "n_without": n_without,
            "share_without": n_without / n_predicted if n_predicted else 0.0}


def interval_text(summary: dict[str, Any] | None) -> str:
    """``95 % interval: median ± 0.42; no interval for 120 pixels (3.1 %), outside the model``."""
    if summary is None:
        return ""
    level = f"{100 * summary['level']:.0f} %"
    median = summary.get("median")
    text = (f"{level} interval: median ± {median:.3g}" if median is not None
            else f"{level} interval: none")
    if summary["n_without"]:
        count = f"{summary['n_without']:,}".replace(",", " ")
        text += (f"; no interval for {count} pixels ({percent_text(summary['share_without'])}), "
                 "outside the model (whole map, background included)")
    return text


#: Opacity of the panel background over the pixels outside the regions (they show at 30 %).
_DIM_ALPHA = 0.7


@dataclass(frozen=True)
class _LayerView:
    """How one map layer is drawn: colormap, scale and color-bar label."""

    cmap: Any
    vmin: float
    vmax: float
    #: The Prediction layer's given range (calibration range or user limits), or ``None``.
    given: tuple[float, float] | None
    label: str
    #: ``(level, DCrit)`` marked on the bar's level scale (DModXPS with ``limit_args``).
    levels: tuple[tuple[float, float], ...] = ()
    #: The classes of the Class layer, at 0, 1, ... on the bar.
    classes: tuple[str, ...] = ()


def _class_layer(payload: Mapping[str, Any]) -> np.ndarray | None:
    """The class of every shown pixel as 0, 1, ..., NaN outside the model or without data."""
    values = np.asarray(payload.get("spatial_map", np.zeros(0)))
    if values.ndim != 3:
        return None
    layers, limits = payload.get("layers") or {}, payload.get("diagnostics") or {}
    outside = outside_model(layers.get("DModXPS"), layers.get("T²PS"), limits.get("dcrit_095"),
                            limits.get("t2_crit_095"), values.shape[:2])
    given = pixel_classes(values, outside).astype(np.float32)
    given[given < 0] = np.nan
    return given


def _region_scope(payload: dict[str, Any]) -> str:
    """`` inside 5 regions`` when the payload has regions, else ``""``."""
    n = len(payload.get("regions") or ())
    return f" inside {n} region{'' if n == 1 else 's'}" if n else ""


def _cell_bounds(regions: Sequence[Any], shape: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    """``(f0, f1, r0, r1)`` of each cell (inclusive ranges); a cell outside the map is
    refused, as ``roi_statistics`` refuses it."""
    bounds = []
    for cell in regions:
        f0, f1 = (int(v) for v in cell.frames)
        r0, r1 = (int(v) for v in cell.rows)
        if not (0 <= f0 <= f1 < shape[0] and 0 <= r0 <= r1 < shape[1]):
            log_and_raise("Cell '{}' (frames {}-{}, rows {}-{}) is outside the map of {} frames "
                          "x {} rows", getattr(cell, "name", ""), f0, f1, r0, r1, *shape)
        bounds.append((f0, f1, r0, r1))
    return bounds


def _missing_layer_reason(layer: str) -> str:
    if layer == "Class":
        return "Only a PLS-DA model gives classes."
    return _NO_INTERVAL if layer == "Prediction interval" else _NO_DIAGNOSTICS.format(layer)


def _right_classes(summary: RoiPredictionSummary) -> str:
    """How many ROIs with a known class were given it."""
    known = [row for row in summary.rois if row.reference_class]
    right = sum(row.assigned_class == row.reference_class for row in known)
    return (f"{right} of {len(known)} ROIs with a known class are right" if known
            else "no known classes")


def _map_previews(result: PredictionResult) -> dict[str, Any]:
    """Subsampled map layers of an in-memory prediction, with the step and full shape."""
    from ..io.project_store import _preview_step

    spatial_map = result.spatial_map
    if spatial_map is None or spatial_map.ndim < 2:
        return {}
    full = tuple(int(n) for n in spatial_map.shape[:2])
    step = _preview_step(full, _MAP_PREVIEW_PIXELS)
    layers = {"DModXPS": result.diagnostic_map(result.dmodx), "T²PS": result.diagnostic_map(result.t2),
              "Prediction interval": result.diagnostic_map(result.half_width(INTERVAL_LEVEL))}
    layers = {name: values for name, values in layers.items() if values is not None}
    return {"spatial_map": np.ascontiguousarray(spatial_map[::step, ::step, ...]),
            "layers": {name: np.ascontiguousarray(values[::step, ::step])
                       for name, values in layers.items()},
            "complete": {"spatial_map": spatial_map, "layers": layers},
            "interval": interval_summary(result),
            "map_step": step, "full_map_shape": full}


class PredictionMapWidget(QWidget):
    """Read-only spatial prediction map surface for the Predict workspace.

    A :class:`~enginir.viewer._plot_panel.PlotSource`: the viewer shows it in a
    plot frame and puts :meth:`header_widgets` (layer and output selectors,
    pan, zoom, reset view) into the frame header. The layer is the prediction
    or one of the applicability diagnostics (DModXPS, T²PS), whose pixels above
    the 0.95 limit are overlaid, or the half-width of the 95 % prediction
    interval (Prediction interval; pixels outside the model marked). Large maps are shown as a subsampled
    preview; the axes, the hover readout and the CSV use the true frame and
    row of each shown pixel (``map_step`` in the payload).
    """

    #: The header title changed (it carries the target unit).
    title_changed = pyqtSignal(str)
    #: The shown map changed: a payload for the prediction histogram, or ``None``.
    displayed_map_changed = pyqtSignal(object)
    #: The pixel under the cursor, as one status-line text (``""``: the cursor left the map).
    hovered = pyqtSignal(str)
    #: "Why?" was pressed for the marked pixel (frame, row).
    why_requested = pyqtSignal(int, int)
    plot_title = "Prediction map"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._fig = Figure(figsize=(8, 5), facecolor=panel_colors()["bg"])
        self._canvas = FigureCanvas(self._fig)
        self._ax = self._fig.add_subplot(111)
        #: The map's own grid cell: a color bar splits it, and its removal does not undo that.
        self._ax_spec = self._ax.get_subplotspec()
        self._colorbar: Colorbar | None = None
        #: The level scale on the color bar's map side (DModXPS), made with the bar.
        self._level_axis: Any = None
        self._bar_pad = self._colorbar_pad = _BAR_PAD
        self._image: Any = None
        self._view: _LayerView | None = None
        #: The payload and (canvas size, output) the margins were fitted for.
        self._layout_payload: dict[str, Any] | None = None
        self._layout_key: tuple[Any, ...] | None = None
        self._last_payload: dict[str, Any] | None = None
        self._last_empty_reason: str | None = None
        self._last_layout_size: LayoutState | None = None
        self._current_display_map: np.ndarray | None = None
        self._step = 1
        self._rendered_output_index = 0
        self._rendered_layer = "Prediction"
        self._stats_label = QLabel("")
        self._stats_label.setStyleSheet(secondary_text_style())
        #: The last hover text (the window's status line shows it).
        self.hover_text = ""
        self._hover: dict[str, Any] = {}
        self._output_combo = QComboBox()
        self._output_combo.setToolTip(wrap_tooltip("Prediction output shown in the map"))
        self._output_combo.currentIndexChanged.connect(self._on_output_changed)
        self._output_combo.setVisible(False)
        self._layer_combo = QComboBox()
        self._layer_combo.addItems(list(MAP_LAYERS))
        self._layer_combo.setToolTip(wrap_tooltip("Map layer: the prediction; the distance to the model "
                                     "(DModXPS) or within it (T²PS) with the pixels above the "
                                     "0.95 limit marked; or the ± half-width of the 95 % "
                                     "prediction interval, none outside the model"))
        self._layer_combo.currentIndexChanged.connect(self._on_output_changed)
        self._overlay: Any = None
        #: Colour limits the user set (⋯ menu); ``None``: the calibration range of the target.
        self.user_limits: tuple[float, float] | None = None
        self._shown_limits: tuple[float, float] | None = None
        # Drives pan and zoom from the plot header; the toolbar itself is not shown.
        self._toolbar = NavigationToolbar(self._canvas, self)
        self._toolbar.hide()
        self._pan_button = self._mode_button("Pan", "Pan the map (drag)", self._toolbar.pan)
        self._zoom_button = self._mode_button("Zoom", "Zoom to a rectangle (drag)",
                                              self._toolbar.zoom)
        self._reset_button = QToolButton()
        self._reset_button.setText("Reset View")
        self._reset_button.setAutoRaise(True)
        self._reset_button.setToolTip(wrap_tooltip("Show the whole map"))
        self._reset_button.clicked.connect(self.reset_view)
        self._why_button = QToolButton()
        self._why_button.setText("Why?")
        self._why_button.setAutoRaise(True)
        self._why_button.setEnabled(False)
        self._why_button.setToolTip(wrap_tooltip(
            "Click a pixel of the map, then press Why? to see which bands make it "
            "different from the calibration"))
        self._why_button.clicked.connect(self._ask_why)
        #: The marked pixel (frame, row) and its mark.
        self.marked_pixel: tuple[int, int] | None = None
        self._mark: Any = None
        self._canvas.mpl_connect("button_press_event", self._on_click)
        self._canvas.mpl_connect("motion_notify_event", self._on_motion)
        self._canvas.mpl_connect("resize_event", self._on_canvas_resize)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self._canvas, 1)
        info = QHBoxLayout()
        info.setContentsMargins(6, 0, 6, 2)
        info.addWidget(self._stats_label, 1)
        layout.addLayout(info)

        self.clear()

    def header_widgets(self) -> list[QWidget]:
        """Controls for the plot header: layer and output selectors, pan, zoom, reset view."""
        return [self._layer_combo, self._output_combo, self._why_button, self._pan_button,
                self._zoom_button, self._reset_button]

    def _on_click(self, event: Any) -> None:
        """Mark the clicked pixel, unless the click pans or zooms."""
        if event.button != 1 or event.inaxes is not self._ax or event.xdata is None \
                or event.ydata is None or str(self._toolbar.mode):
            return
        pixel = self._pixel_at(float(event.xdata), float(event.ydata))
        if pixel is not None:
            self.mark_pixel((pixel[1] * self._step, pixel[0] * self._step))

    def mark_pixel(self, pixel: tuple[int, int] | None) -> None:
        """Mark a pixel (true frame and row) for "Why?"; ``None`` removes the mark."""
        self.marked_pixel = pixel
        self._why_button.setEnabled(pixel is not None)
        self._draw_mark()
        self._canvas.draw_idle()

    def _draw_mark(self) -> None:
        if self._mark is not None and self._mark.axes is not None:
            self._mark.remove()
        self._mark = None
        if self.marked_pixel is not None:
            limits = self._ax.get_xlim(), self._ax.get_ylim()
            frame, row = self.marked_pixel
            self._mark = self._ax.plot([frame], [row], marker="+", markersize=14,
                                       markeredgewidth=2.0, color=panel_colors()["highlight"],
                                       zorder=6)[0]
            self._ax.set_xlim(limits[0])
            self._ax.set_ylim(limits[1])

    def _ask_why(self) -> None:
        if self.marked_pixel is not None:
            self.why_requested.emit(*self.marked_pixel)

    @property
    def layer(self) -> str:
        """The shown layer, one of :data:`MAP_LAYERS`."""
        return self._layer_combo.currentText()

    def set_layer(self, layer: str) -> None:
        """Show ``layer`` (one of :data:`MAP_LAYERS`)."""
        self._layer_combo.setCurrentIndex(MAP_LAYERS.index(layer))

    def _sync_layer_items(self, payload: dict[str, Any]) -> None:
        """Disable the diagnostics layers a prediction does not have."""
        layers = payload.get("layers") or {}
        model = self._layer_combo.model()
        if not isinstance(model, QStandardItemModel):
            return
        for index, name in enumerate(MAP_LAYERS):
            item = model.item(index)
            if item is None or index == 0:
                continue
            available = name in layers
            item.setEnabled(available)
            item.setToolTip(wrap_tooltip("" if available else _missing_layer_reason(name)))

    def _mode_button(self, text: str, tip: str, toggle: Any) -> QToolButton:
        button = QToolButton()
        button.setText(text)
        button.setToolTip(wrap_tooltip(tip))
        button.setAutoRaise(True)
        button.setCheckable(True)
        button.clicked.connect(lambda _checked=False: (toggle(), self._sync_mode_buttons()))
        return button

    def _sync_mode_buttons(self) -> None:
        mode = getattr(getattr(self._toolbar, "mode", None), "name", "")  # NONE, PAN or ZOOM
        self._pan_button.setChecked(mode == "PAN")
        self._zoom_button.setChecked(mode == "ZOOM")

    def reset_view(self) -> None:
        """Show the whole map again after pan or zoom."""
        self._toolbar.home()

    @property
    def figure(self) -> Figure:
        """The matplotlib figure of the map."""
        return self._fig

    def update_data(self, payload: dict[str, Any] | None, *, empty_reason: str = "") -> None:
        """Render the selected layer of one prediction (``None`` clears the map)."""
        if payload is None:
            self.clear(empty_reason=empty_reason)
            return
        layer = self.layer
        output_index = self._selected_output_index(payload.get("spatial_map"))
        if (
            payload is self._last_payload
            and empty_reason == self._last_empty_reason
            and output_index == self._rendered_output_index
            and layer == self._rendered_layer
        ):
            return

        spatial_map = payload.get("spatial_map")
        if spatial_map is None:
            self.clear(empty_reason=empty_reason or "No spatial prediction map for this run.")
            return

        self._sync_layer_items(payload)
        if "Class" in (payload.get("layers") or {}) and layer == "Prediction" \
                and payload.get("spatial_map") is not (self._last_payload or {}).get("spatial_map"):
            self._layer_combo.blockSignals(True)
            self.set_layer("Class")  # a new class map opens on its classes
            self._layer_combo.blockSignals(False)
            layer = "Class"
        if layer == "Prediction":
            self._configure_output_selector(spatial_map, payload=payload)
            output_index = self._selected_output_index(spatial_map)
            arr = self._display_spatial_map(spatial_map, output_index=output_index)
        else:
            self._output_combo.setVisible(False)
            values = (payload.get("layers") or {}).get(layer)
            arr = None if values is None else self._display_spatial_map(values)
            if values is None:
                self._show_missing_layer(payload, _missing_layer_reason(layer))
                return
        if arr is None:
            self.clear(empty_reason=empty_reason or "No spatial prediction map for this run.")
            return

        colors = panel_colors()
        step = max(1, int(payload.get("map_step", 1)))
        inside = self._region_mask(payload, arr.shape, step)
        view = self._layer_view(payload, layer, arr, inside)
        # One gap for every layer of this map, so the map does not move between them.
        self._bar_pad = (_BAR_PAD_LEVELS if payload.get("limit_args") is not None
                         and "DModXPS" in (payload.get("layers") or {}) else _BAR_PAD)
        self._fig.set_facecolor(colors["bg"])
        self._ax.clear()
        style_axes(self._ax)
        # Each shown pixel covers ``step`` true frames and rows, starting at its index * step.
        extent = (-0.5, arr.shape[1] * step - 0.5, arr.shape[0] * step - 0.5, -0.5)
        flip_frames, flip_rows = (bool(flag) for flag in payload.get("flips") or (False, False))
        self._shown_limits = view.given
        image = self._ax.imshow(
            arr, cmap=view.cmap, origin="upper", aspect="auto", interpolation="nearest",
            extent=extent, vmin=view.vmin, vmax=view.vmax)
        excluded = self._excluded_mask(payload, output_index, arr.shape)
        if layer == "Prediction" and excluded is not None and payload.get("grey_removed", True):
            self._ax.imshow(np.ma.masked_where(~excluded, np.ones_like(arr)),
                            cmap=ListedColormap([GUIDE_COLOR]), alpha=0.85, origin="upper",
                            aspect="auto", interpolation="nearest", extent=extent)
        self._current_display_map = arr
        self._step = step
        self._rendered_output_index = output_index
        self._rendered_layer = layer
        units = (str(payload.get("target_unit", "")) if layer in ("Prediction", "Prediction interval")
                 else "")
        unit_suffix = f" ({units})" if units else ""
        limit = self._layer_limit(payload, layer)
        if limit is not None:
            above = np.ma.masked_where(~(arr > limit), np.ones_like(arr))
            self._overlay = self._ax.imshow(
                above, cmap=ListedColormap([colors["highlight"]]), alpha=0.9,
                origin="upper", aspect="auto", interpolation="nearest", extent=extent)
        if inside is not None:
            # Outside the regions: covered with the panel background, so they show faded.
            self._ax.imshow(np.ma.masked_where(inside, np.ones_like(arr)),
                            cmap=ListedColormap([colors["bg"]]), alpha=_DIM_ALPHA,
                            origin="upper", aspect="auto", interpolation="nearest",
                            extent=extent)
        outlines = payload.get("roi_overlays") if payload.get("show_roi_outlines", True) else ()
        for (f0, f1, r0, r1), label, *_name in outlines or ():
            self._ax.add_patch(Rectangle((f0 - 0.5, r0 - 0.5), f1 - f0 + 1, r1 - r0 + 1,
                                         fill=False, edgecolor=colors["fg"], linewidth=1.0,
                                         linestyle="--"))
            # At the outline's shown top-left corner, above it.
            self._ax.text(f1 if flip_frames else f0, r1 + 1 if flip_rows else r0 - 1, label,
                          fontsize=7, color=colors["fg"], va="bottom", clip_on=True)
        # The dataset's display orientation: the axes run reversed, the data and the
        # readout stay in recorded frames and rows.
        x_low, x_high, y_bottom, y_top = extent
        self._ax.set_xlim((x_high, x_low) if flip_frames else (x_low, x_high))
        self._ax.set_ylim((y_top, y_bottom) if flip_rows else (y_bottom, y_top))
        self._set_title(f"± {100 * INTERVAL_LEVEL:.0f} % prediction interval{unit_suffix}"
                        if layer == "Prediction interval" else f"{layer} map{unit_suffix}")
        self._ax.set_xlabel("Frame", color=colors["fg"])
        self._ax.set_ylabel("Row", color=colors["fg"])
        if payload.get("pixel_size"):
            show_in_mm(self._ax, payload["pixel_size"])
        self._show_colorbar(view)

        shown = arr if inside is None else arr[inside]
        finite = shown[np.isfinite(shown)]
        preview = f" | preview: every {_ordinal(step)} frame and row" if step > 1 else ""
        scope = _region_scope(payload)
        if view.classes:
            counts = [int(np.count_nonzero(finite == index)) for index in range(len(view.classes))]
            none = max(shown.size - finite.size, 0)
            self._stats_label.setText(f"Pixels{scope}: " + ", ".join(
                f"{name} {100 * count / max(shown.size, 1):.0f} %"
                for name, count in zip((*view.classes, "no class"), (*counts, none), strict=True))
                + preview)
        elif finite.size == 0:
            self._stats_label.setText(f"Map stats{scope}: no finite values.{preview}")
        else:
            self._stats_label.setText(
                ("Map stats (preview)" if step > 1 else "Map stats") + f"{scope}: "
                + f"{arr.shape[1]} frames x {arr.shape[0]} rows shown | "
                f"min={float(np.min(finite)):.4g} | "
                f"mean={float(np.mean(finite)):.4g} | "
                f"max={float(np.max(finite)):.4g}"
                f"{self._limit_text(payload, layer, arr, inside)}"
                f"{self._excluded_text(payload, layer, arr, excluded, inside)}{preview}"
            )
        self._hover = self._hover_layers(payload, output_index, arr.shape)
        self._hover["excluded"] = excluded
        self._set_hover("")
        self._image = image
        self._view = view
        if self._last_payload is None or payload.get("spatial_map") is not \
                self._last_payload.get("spatial_map"):
            self.marked_pixel = None  # another prediction
            self._why_button.setEnabled(False)
        self._draw_mark()
        self._fit_layout(payload, output_index)
        self._canvas.draw_idle()
        self._toolbar.update()
        self._toolbar.push_current()  # the whole new map is the home view
        self._last_payload = payload
        self._last_empty_reason = empty_reason
        self.displayed_map_changed.emit({
            "values": arr, "target_unit": units, "output": self._output_name(),
            "quantity": layer, "limit": limit, "classes": view.classes,
            "map_step": step, "provenance": self.plot_table_metadata()})

    def _layer_array(self, payload: dict[str, Any], layer: str,
                     output_index: int) -> np.ndarray | None:
        """A layer of ``payload`` as shown (rows x frames), or ``None`` without it."""
        if layer == "Prediction":
            return self._display_spatial_map(payload.get("spatial_map"),
                                             output_index=output_index)
        values = (payload.get("layers") or {}).get(layer)
        return None if values is None else self._display_spatial_map(values)

    def _layer_view(self, payload: dict[str, Any], layer: str, arr: np.ndarray,
                    inside: np.ndarray | None) -> _LayerView:
        """Colormap, scale and color-bar label of ``layer`` showing ``arr``.

        Every scale has explicit limits: the Prediction layer the calibration range
        or the user's limits (values outside get their own colors), the others the
        range of their values, inside the regions when there are regions (a print
        bed's background would squeeze the regions into one end of the scale). The
        color bar's arrows are the panel background where nothing is outside."""
        colors = panel_colors()
        if layer == "Class":
            names = tuple(str(name) for name in payload.get("output_names") or ())
            palette = [colors[f"series{i % len(SERIES[False])}"] for i in range(len(names))]
            return _LayerView(ListedColormap(palette).with_extremes(
                bad=colors["ax_bg"], under=colors["bg"], over=colors["bg"]), -0.5,
                              len(names) - 0.5, None, "Class (empty: outside the model)",
                              classes=names)
        empty = {"under": colors["bg"], "over": colors["bg"]}
        units = (str(payload.get("target_unit", ""))
                 if layer in ("Prediction", "Prediction interval") else "")
        label = f"{layer} ({units})" if units else layer
        given = None
        if layer == "Prediction":
            given = self.user_limits or payload.get("colour_range")
            if given is not None and given[1] > given[0]:
                # Values outside the range: violet below, pink above (not in the scale).
                cmap = value_colormap(colors).with_extremes(under=colors["series3"],
                                                             over=colors["series4"])
                low, high = float(given[0]), float(given[1])
                return _LayerView(cmap, low, high, (low, high), label)
            given = None
            cmap = value_colormap(colors).with_extremes(**empty)
        elif layer == "Prediction interval":
            # Pixels outside the model have no interval: marked.
            cmap = heat_colormap().with_extremes(bad=colors["series0"], **empty)
        else:
            cmap = heat_colormap().with_extremes(**empty)
        values = arr if inside is None else arr[inside]
        finite = values[np.isfinite(values)]
        low, high = ((float(finite.min()), float(finite.max())) if finite.size
                     else (0.0, 1.0))
        if not high > low:  # one value: a scale around it
            half = 0.05 * abs(low) or 0.5
            low, high = low - half, high + half
        levels: tuple[tuple[float, float], ...] = ()
        limit_args = payload.get("limit_args")
        if layer == "DModXPS" and limit_args is not None:
            levels = tuple(level_ticks(tuple(limit_args), low, high,
                                       dcrit_095=self._layer_limit(payload, "DModXPS")))
        return _LayerView(cmap, low, high, given, label, levels)

    @staticmethod
    def _region_mask(payload: dict[str, Any], shape: tuple[int, ...],
                     step: int) -> np.ndarray | None:
        """True for the shown pixels inside a region (``None``: no regions)."""
        regions = payload.get("regions")
        if not regions:
            return None
        mask = np.zeros(shape[:2], dtype=bool)
        for f0, f1, r0, r1 in regions:
            # Shown pixel (i, j) is the true row i * step and frame j * step.
            mask[-(-int(r0) // step):int(r1) // step + 1,
                 -(-int(f0) // step):int(f1) // step + 1] = True
        return mask

    def _excluded_mask(self, payload: dict[str, Any], output_index: int,
                       shape: tuple[int, ...]) -> np.ndarray | None:
        """The shown pixels left out of the statistics (rows x frames), or ``None``: the
        caller's mask, or the exclusion rule on the shown maps at the payload's limit."""
        given = payload.get("excluded")
        if given is not None:
            mask = np.asarray(given, dtype=bool).T
        else:
            limit = payload.get("removed_limit")
            dmodx = self._layer_array(payload, "DModXPS", output_index)
            prediction = self._layer_array(payload, "Prediction", output_index)
            if limit is None or dmodx is None or prediction is None:
                return None
            mask = excluded_mask(prediction, dmodx, float(limit))
        return mask if mask.shape == shape[:2] else None

    def _show_colorbar(self, view: _LayerView) -> None:
        """The color bar of ``view``: made once, then redrawn in place (its own mappable
        takes the layer's colormap and scale), so the map keeps its size and place when
        the layer changes."""
        if self._colorbar is not None and self._colorbar_pad != self._bar_pad:
            self._remove_colorbar()  # another map, with or without the level scale
        if self._colorbar is None:
            self._colorbar = self._fig.colorbar(
                ScalarMappable(norm=Normalize(view.vmin, view.vmax), cmap=view.cmap),
                ax=self._ax, fraction=0.046, pad=self._bar_pad, extend="both")
            self._colorbar_pad = self._bar_pad
            self._level_axis = self._colorbar.ax.secondary_yaxis("left")
        else:
            mappable = self._colorbar.mappable
            mappable.set_cmap(view.cmap)
            mappable.set_norm(Normalize(view.vmin, view.vmax))
        self._style_colorbar(view.label)
        self._show_levels(view)
        if view.classes:
            self._colorbar.set_ticks(list(range(len(view.classes))), labels=list(view.classes))
        else:
            from matplotlib.ticker import AutoLocator, ScalarFormatter

            self._colorbar.ax.yaxis.set_major_locator(AutoLocator())
            self._colorbar.ax.yaxis.set_major_formatter(ScalarFormatter())

    def _show_levels(self, view: _LayerView) -> None:
        """The level scale on the bar's map side: each level's tick at its DCrit."""
        axis = self._level_axis
        if axis is None:
            return
        axis.set_visible(bool(view.levels))
        colors = panel_colors()
        axis.set_yticks([value for _level, value in view.levels],
                        labels=[f"{100 * level:g} %" for level, _value in view.levels])
        axis.set_ylabel("level" if view.levels else "", color=colors["fg"], fontsize=8,
                        labelpad=1)
        axis.tick_params(colors=colors["fg"], labelsize=7, length=3, pad=1)

    def _fit_layout(self, payload: dict[str, Any], output_index: int) -> None:
        """Fit the margins once per payload (and canvas size) over every layer it has, the
        widest labels winning: a layer change then moves neither the map nor its bar."""
        size = (int(self._canvas.width()), int(self._canvas.height()))
        key = (size, output_index)
        if size == (0, 0) or self._colorbar is None or self._image is None \
                or self._view is None:
            return
        if payload is self._layout_payload and key == self._layout_key:
            return
        inside = self._region_mask(payload, self._image.get_array().shape,
                                   max(1, int(payload.get("map_step", 1))))
        boxes = []
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Tight layout not applied.*",
                                    category=UserWarning)
            for layer in MAP_LAYERS:
                arr = self._layer_array(payload, layer, output_index)
                if arr is None:
                    continue
                self._show_colorbar(self._layer_view(payload, layer, arr, inside))
                self._fig.tight_layout(pad=1.0)
                params = self._fig.subplotpars
                boxes.append((params.left, params.bottom, params.right, params.top))
        self._show_colorbar(self._view)
        if boxes:
            self._fig.subplots_adjust(left=max(b[0] for b in boxes),
                                      bottom=max(b[1] for b in boxes),
                                      right=min(b[2] for b in boxes),
                                      top=min(b[3] for b in boxes))
        self._layout_payload = payload
        self._layout_key = key

    @staticmethod
    def _layer_limit(payload: dict[str, Any], layer: str) -> float | None:
        """The 0.95 limit of a diagnostics layer, or ``None``."""
        if layer not in _LAYER_LIMITS:
            return None
        value = (payload.get("diagnostics") or {}).get(_LAYER_LIMITS[layer][0])
        return None if value is None or not np.isfinite(value) else float(value)

    @staticmethod
    def _limit_text(payload: dict[str, Any], layer: str, arr: np.ndarray,
                    inside: np.ndarray | None) -> str:
        """`` | above DCrit 2.1: 40 pixels (1.3 %)`` over the whole scan, or over the
        regions when there are regions; ``""`` without a limit."""
        if layer == "Prediction interval":
            text = interval_text(payload.get("interval"))
            return f" | {text}" if text else ""
        summary = payload.get("diagnostics") or {}
        if layer not in _LAYER_LIMITS or summary.get(_LAYER_LIMITS[layer][0]) is None:
            return ""
        key, count, share, name = _LAYER_LIMITS[layer]
        n_above, fraction = int(summary[count]), float(summary[share])
        if inside is not None and not payload.get("region_counts"):
            # Counted on the shown pixels inside the regions (the stats say "preview").
            finite = arr[inside & np.isfinite(arr)]
            n_above = int(np.count_nonzero(finite > float(summary[key])))
            fraction = n_above / finite.size if finite.size else 0.0
        return (f" | above {name} {float(summary[key]):.3g}: {n_above} pixels "
                f"({percent_text(fraction)})")

    @staticmethod
    def _excluded_text(payload: dict[str, Any], layer: str, arr: np.ndarray,
                       excluded: np.ndarray | None, inside: np.ndarray | None) -> str:
        """`` | excluded: 120 pixels (3.1 %)`` on the Prediction layer, or ``""``."""
        if layer != "Prediction" or excluded is None:
            return ""
        counted = payload.get("excluded_count")
        if counted is not None:
            n, fraction = int(counted[0]), float(counted[1])
        else:
            predicted = np.isfinite(arr) if inside is None else np.isfinite(arr) & inside
            n = int(np.count_nonzero(excluded & predicted))
            fraction = n / int(predicted.sum()) if predicted.any() else 0.0
        return f" | excluded: {n} pixels ({percent_text(fraction)})"

    def _show_missing_layer(self, payload: dict[str, Any], reason: str) -> None:
        """Placeholder for a diagnostics layer the prediction does not have."""
        self._last_payload = None
        self.clear(empty_reason=reason)
        self._layer_combo.setVisible(True)
        self._last_payload = payload
        self._rendered_layer = self.layer

    def show_maps(self, prediction: np.ndarray, *, dmodx: np.ndarray | None = None,
                  t2: np.ndarray | None = None, limits: ModelLimits | None = None,
                  color_range: tuple[float, float] | None = None,
                  excluded: np.ndarray | None = None,
                  regions: Sequence[Any] | None = None,
                  flip_frames: bool = False, flip_rows: bool = False) -> None:
        """Show maps given as arrays, e.g. read back from a caller's own records.

        The map and its color bar keep their size and place when the layer
        changes.

        Parameters
        ----------
        prediction:
            The predictions as an image ``(frames, rows)``, as
            :attr:`enginir.Prediction.map` (with a last axis for several outputs).
        dmodx, t2:
            DModXPS and T²PS as images of the same frames and rows
            (``Prediction.dmodx_map``, ``t2_map``); a layer without its map
            shows why.
        limits:
            What the predictions are judged by (:attr:`enginir.Prediction.limits`, or read
            back with :meth:`enginir.prediction.ModelLimits.from_dict`): the unit of the
            Prediction layer; DCrit and T²Crit at 0.95, above which pixels are marked; and
            the level scale on the map side of the DModXPS color bar, ticks at 50, 90, 95
            and 99 %, each at its DCrit, the levels outside the bar's range or too near
            another left out. The hover readout then gives a pixel's level. ``None``: a plain
            map.
        color_range:
            ``(low, high)`` of the color scale of the Prediction layer, e.g. the
            calibration range, so that maps of several scans compare; values
            outside get their own colors. ``None`` scales to the map.
        excluded:
            The pixels left out of the statistics, a bool image of the
            prediction's frames and rows (:meth:`enginir.Prediction.excluded_pixels`).
            Drawn gray on the Prediction layer, as the viewer draws its excluded
            pixels, and counted in the stats line.
        regions:
            Cells with inclusive ``frames`` and ``rows`` ranges
            (:class:`enginir.GridCell`, e.g. the layout given to
            ``roi_statistics``). The pixels outside every cell are faded on every
            layer; the stats line, the counts above the limits and of excluded
            pixels, and the scales of the layers without a given range are
            computed inside the cells. A cell outside the map is refused.
        flip_frames, flip_rows:
            Show the maps with the frames running right to left and the rows
            bottom to top (a dataset's display orientation,
            :meth:`enginir.Dataset.set_orientation`), as the samples look to the
            operator. Only the axes run reversed: the arrays, the regions, the
            hover readout and the CSV keep recorded frames and rows.
        """
        from ..io.project_store import _preview_step

        values = np.asarray(prediction, dtype=np.float32)
        if values.ndim < 2:
            log_and_raise("show_maps needs a prediction image (frames, rows), got shape {}",
                          values.shape)
        full = (int(values.shape[0]), int(values.shape[1]))
        step = _preview_step(full, _MAP_PREVIEW_PIXELS)
        cells = None if regions is None else _cell_bounds(regions, full)
        inside: np.ndarray | None = None
        if cells:
            inside = np.zeros(full, dtype=bool)
            for f0, f1, r0, r1 in cells:
                inside[f0:f1 + 1, r0:r1 + 1] = True
        mask = None
        excluded_count = None
        if excluded is not None:
            mask = np.asarray(excluded)
            if mask.dtype != bool or mask.shape != full:
                log_and_raise("The excluded pixels must be a bool image of the prediction's "
                              "frames and rows {}, got {} of shape {}", full, mask.dtype,
                              mask.shape)
            predicted = np.isfinite(values) if values.ndim == 2 else \
                np.isfinite(values).all(axis=-1)
            if inside is not None:
                predicted &= inside
            n_excluded = int(np.count_nonzero(mask & predicted))
            n_predicted = int(predicted.sum())
            excluded_count = (n_excluded, n_excluded / n_predicted if n_predicted else 0.0)
        layers: dict[str, np.ndarray] = {}
        complete: dict[str, np.ndarray] = {}
        diagnostics: dict[str, Any] = {}
        for name, layer_values, crit in (
                ("DModXPS", dmodx, None if limits is None else limits.dcrit_095),
                ("T²PS", t2, None if limits is None else limits.t2_crit_095)):
            if layer_values is None:
                continue
            layer_values = np.asarray(layer_values, dtype=np.float32)
            if layer_values.shape != full:
                log_and_raise("The {} map has shape {}, the prediction {}", name,
                              layer_values.shape, full)
            complete[name] = layer_values
            layers[name] = np.ascontiguousarray(layer_values[::step, ::step])
            if crit is not None and np.isfinite(crit):
                key, count, share, _label = _LAYER_LIMITS[name]
                counted = np.isfinite(layer_values)
                if inside is not None:
                    counted &= inside
                finite = layer_values[counted]
                n_above = int(np.count_nonzero(finite > crit))
                diagnostics.update({key: float(crit), count: n_above,
                                    share: n_above / finite.size if finite.size else 0.0})
        self.update_data({
            "spatial_map": np.ascontiguousarray(values[::step, ::step, ...]),
            "layers": layers, "diagnostics": diagnostics, "interval": None,
            "complete": {"spatial_map": values, "layers": complete},
            "target_unit": "" if limits is None else limits.unit, "map_step": step, "full_map_shape": full,
            "colour_range": None if color_range is None else tuple(map(float, color_range)),
            "excluded": None if mask is None else np.ascontiguousarray(mask[::step, ::step]),
            "excluded_count": excluded_count,
            "regions": cells, "region_counts": True,
            "limit_args": limits.limit_args if limits is not None and limits.has_dmodx_limit
            else None,
            "flips": (bool(flip_frames), bool(flip_rows)),
        })

    def clear(self, *, empty_reason: str = "") -> None:
        """Show an empty prediction-map placeholder."""
        if self._last_payload is None and empty_reason == self._last_empty_reason:
            return
        colors = panel_colors()
        self._fig.set_facecolor(colors["bg"])
        self._remove_colorbar()
        self._ax.clear()
        self._current_display_map = None
        self._overlay = None
        self._image = self._view = None
        self._layout_payload = self._layout_key = None
        self._output_combo.setVisible(False)
        style_axes(self._ax)
        self._set_title(f"{self.layer} map")
        self._ax.set_xlabel("Frame", color=colors["fg"])
        self._ax.set_ylabel("Row", color=colors["fg"])
        draw_placeholder(self._ax, empty_reason or "No prediction in this session yet.", colors)
        self._stats_label.setText("")
        self.marked_pixel = self._mark = None
        self._why_button.setEnabled(False)
        self._hover = {}
        self._set_hover("")
        self._last_layout_size = maybe_tight_layout(
            self._fig,
            self._canvas,
            pad=1.0,
            last_size=self._last_layout_size,
        )
        self._canvas.draw_idle()
        self._last_payload = None
        self._last_empty_reason = empty_reason
        self.displayed_map_changed.emit(None)

    # ------------------------------------------------------------------
    # Plot source
    # ------------------------------------------------------------------

    def plot_table(self) -> PlotTable | None:
        """The shown layer as a row x frame matrix with every row and frame of the scan, also
        where the screen shows a subsampled preview."""
        shown, payload = self._current_display_map, self._last_payload
        if shown is None or payload is None:
            return None
        arr = self._layer_array(payload.get("complete") or payload, self.layer,
                                self._rendered_output_index)
        return PlotTable(matrix=shown if arr is None else arr, row_label="row",
                         column_label="frame", metadata=self.plot_table_metadata())

    def plot_table_metadata(self) -> dict[str, Any]:
        """What the shown map holds (layer, output, unit, limits), for the header of its CSV file."""
        payload = self._last_payload or {}
        metadata: dict[str, Any] = {"layer": self.layer, "output": self._output_name(),
                                    "target_unit": str(payload.get("target_unit", ""))}
        limit = self._layer_limit(payload, self.layer)
        if limit is not None:
            metadata["limit_095"] = f"{limit:.6g}"
        if self.layer == "Prediction" and self._shown_limits is not None:
            low, high = self._shown_limits
            metadata["colour_scale"] = (f"{low:.6g} .. {high:.6g} "
                                        f"({'user limits' if self.user_limits else 'calibration range'})")
        return metadata

    def print_figure(self) -> Figure:
        """The current view in the print colors."""
        return print_copy(self._fig)

    def _output_name(self) -> str:
        if self._output_combo.count() > 1:
            return self._output_combo.currentText()
        return "prediction"

    def _set_title(self, title: str) -> None:
        if title != self.plot_title:
            self.plot_title = title
            self.title_changed.emit(title)

    def _on_canvas_resize(self, _event: Any) -> None:
        if self._last_payload is not None and self._image is not None:
            self._fit_layout(self._last_payload, self._rendered_output_index)
            return
        self._last_layout_size = maybe_tight_layout(
            self._fig, self._canvas, pad=1.0, last_size=self._last_layout_size)

    @staticmethod
    def _display_spatial_map(spatial_map: Any, *, output_index: int = 0) -> np.ndarray | None:
        """Return a prediction map in the same row/frame orientation as the canvas."""
        arr = np.asarray(spatial_map, dtype=np.float32)
        if arr.ndim < 2:
            return None
        if arr.ndim > 2:
            if output_index < 0 or output_index >= arr.shape[-1]:
                return None
            arr = arr[..., output_index]
        return arr.T

    def _selected_output_index(self, spatial_map: Any) -> int:
        arr = np.asarray(spatial_map)
        if arr.ndim <= 2:
            return 0
        return max(0, min(self._output_combo.currentIndex(), int(arr.shape[-1]) - 1))

    def _configure_output_selector(self, spatial_map: Any, *, payload: dict[str, Any]) -> None:
        arr = np.asarray(spatial_map)
        n_outputs = int(arr.shape[-1]) if arr.ndim > 2 else 1
        show_selector = n_outputs > 1
        self._output_combo.setVisible(show_selector)
        if not show_selector:
            return
        names = payload.get("output_names")
        if not isinstance(names, (list, tuple)) or len(names) != n_outputs:
            names = [f"Output {idx + 1}" for idx in range(n_outputs)]
        current = self._selected_output_index(spatial_map)
        self._output_combo.blockSignals(True)
        try:
            self._output_combo.clear()
            self._output_combo.addItems([str(name) for name in names])
            self._output_combo.setCurrentIndex(current)
        finally:
            self._output_combo.blockSignals(False)

    def _on_output_changed(self, _index: int) -> None:
        payload = self._last_payload
        empty_reason = self._last_empty_reason or ""
        if payload is None:
            return
        self._last_payload = None
        self.update_data(payload, empty_reason=empty_reason)

    def _pixel_at(self, x: float, y: float) -> tuple[int, int] | None:
        """(row, column) of the shown pixel under data coordinates ``x``, ``y``."""
        arr = self._current_display_map
        if arr is None:
            return None
        column = int(np.floor((x + 0.5) / self._step))
        row = int(np.floor((y + 0.5) / self._step))
        if row < 0 or column < 0 or row >= arr.shape[0] or column >= arr.shape[1]:
            return None
        return row, column

    def _hover_layers(self, payload: dict[str, Any], output_index: int,
                      shape: tuple[int, ...]) -> dict[str, Any]:
        """What the hover readout needs, shaped like the shown map."""
        layers: dict[str, Any] = {}
        prediction = self._display_spatial_map(payload.get("spatial_map"),
                                               output_index=output_index)
        if prediction is not None and prediction.shape == shape:
            layers["Prediction"] = prediction
        for name in ("DModXPS", "T²PS", "Prediction interval", "Class"):
            values = (payload.get("layers") or {}).get(name)
            shown = None if values is None else self._display_spatial_map(values)
            if shown is not None and shown.shape == shape:
                layers[name] = shown
        limits = self.user_limits or payload.get("colour_range")
        return {"layers": layers, "limits": limits,
                "dcrit": self._layer_limit(payload, "DModXPS"),
                "removed": payload.get("removed_limit"),
                "limit_args": payload.get("limit_args"),
                "classes": list(payload.get("output_names") or ()),
                "rois": [(entry[0], entry[2] if len(entry) > 2 else str(entry[1]).split()[0])
                         for entry in payload.get("roi_overlays") or ()]}

    def describe_pixel(self, frame: int, row: int) -> str:
        """``Frame f | Row r | Prediction 6.12 | DModXPS 1.8 (level 99.2 %, DCrit 0.95 1.4:
        above) | T²PS 3.2 | ROI 03`` for the shown pixel at a true frame and row (``""`` outside the map)."""
        layers = self._hover.get("layers") or {}
        shown_row, shown_column = row // self._step, frame // self._step
        first = next(iter(layers.values()), None)
        if first is None or not (0 <= shown_row < first.shape[0]
                                 and 0 <= shown_column < first.shape[1]):
            return ""
        frame, row = shown_column * self._step, shown_row * self._step
        parts = [f"Frame {frame}", f"Row {row}"]
        if "Class" in layers:
            given = float(layers["Class"][shown_row, shown_column])
            parts.append(f"Class {self._hover['classes'][int(given)]}" if np.isfinite(given)
                         else "no class (outside the model)")
        if "Prediction" in layers:
            value = float(layers["Prediction"][shown_row, shown_column])
            text = f"Prediction {value:.4g}"
            limits = self._hover.get("limits")
            if limits is not None and np.isfinite(value):
                if value < limits[0]:
                    text += " (below the color range)"
                elif value > limits[1]:
                    text += " (above the color range)"
            excluded = self._hover.get("excluded")
            if excluded is not None and bool(excluded[shown_row, shown_column]):
                text += " (excluded)"
            parts.append(text)
        if "Prediction interval" in layers:
            half = float(layers["Prediction interval"][shown_row, shown_column])
            text = (f"± {half:.3g} ({100 * INTERVAL_LEVEL:.0f} %)" if np.isfinite(half)
                    else "no interval (outside the model)")
            if parts[-1].startswith("Prediction"):
                parts[-1] += f" {text}" if np.isfinite(half) else f", {text}"
            else:
                parts.append(text)
        if "DModXPS" in layers:
            value = float(layers["DModXPS"][shown_row, shown_column])
            text = f"DModXPS {value:.3g}"
            dcrit, removed = self._hover.get("dcrit"), self._hover.get("removed")
            notes = []
            limit_args = self._hover.get("limit_args")
            if limit_args is not None and np.isfinite(value):
                notes.append(f"level {percent_text(dmodx_level(value, *limit_args))}")
            if dcrit is not None:
                notes.append(f"DCrit 0.95 {dcrit:.3g}" + (": above" if value > dcrit else ""))
            if removed is not None:
                notes.append(f"exclusion limit {removed:.3g}"
                             + (": excluded" if value > removed else ""))
            parts.append(text + (f" ({', '.join(notes)})" if notes else ""))
        if "T²PS" in layers:
            parts.append(f"T²PS {float(layers['T²PS'][shown_row, shown_column]):.3g}")
        for (f0, f1, r0, r1), name in self._hover.get("rois") or ():
            if f0 <= frame <= f1 and r0 <= row <= r1:
                parts.append(f"ROI {name}")
                break
        return " | ".join(parts)

    def _set_hover(self, text: str) -> None:
        if text != self.hover_text:
            self.hover_text = text
            self.hovered.emit(text)

    def _on_motion(self, event: Any) -> None:
        if self._current_display_map is None or event.inaxes is not self._ax \
                or event.xdata is None or event.ydata is None:
            self._set_hover("")
            return
        pixel = self._pixel_at(float(event.xdata), float(event.ydata))
        self._set_hover("" if pixel is None else
                        self.describe_pixel(pixel[1] * self._step, pixel[0] * self._step))

    def _remove_colorbar(self) -> None:
        if self._colorbar is None:
            return
        self._colorbar.remove()
        self._colorbar = None
        self._level_axis = None
        if self._ax_spec is not None:  # a new bar splits the map's cell, not the old split
            self._ax.set_subplotspec(self._ax_spec)

    def _style_colorbar(self, label: str) -> None:
        if self._colorbar is None:
            return
        colors = panel_colors()
        self._colorbar.set_label(label, color=colors["fg"], fontsize=8)
        self._colorbar.ax.tick_params(colors=colors["fg"], labelsize=8)

    def restyle_theme(self) -> None:
        """Repaint the widget for the current theme."""
        self._last_layout_size = None
        self._layout_payload = None
        payload = self._last_payload
        empty_reason = self._last_empty_reason or ""
        if payload is None:
            self._last_empty_reason = None
            self.clear(empty_reason=empty_reason)
            return
        self._last_payload = None
        self.update_data(payload, empty_reason=empty_reason)


def _histogram_series(payload: Any) -> list[tuple[str, np.ndarray]]:
    """The value sets of the histogram: per model the kept ROI pixels, or the shown map."""
    if payload.get("series"):
        return [(str(name), np.asarray(values, dtype=float))
                for name, values in payload["series"]]
    values = np.asarray(payload.get("values", []), dtype=float)
    return [("shown map", values[np.isfinite(values)])]


def _class_counts(payload: Any) -> tuple[tuple[str, ...], list[tuple[str, np.ndarray]]] | None:
    """The classes and per model how many pixels were given each, the last without a class;
    ``None`` when the histogram shows numbers."""
    names: tuple[str, ...] = tuple(payload.get("classes") or ())
    if not names:
        return None
    if payload.get("class_series"):
        return (*names, "no class"), payload["class_series"]
    given = np.nan_to_num(np.asarray(payload["values"], dtype=float), nan=len(names))
    return (*names, "no class"), [("shown map", np.bincount(given.astype(int).reshape(-1),
                                                            minlength=len(names) + 1))]


def _histogram_render(fig: Figure, payload: Any, colors: Any) -> None:
    ax = fig.add_subplot(111)
    style_axes(ax, colors)
    counted = _class_counts(payload)
    if counted is not None:
        names, models = counted
        width = 0.8 / len(models)
        x = np.arange(len(names), dtype=float)
        for index, (name, counts) in enumerate(models):
            ax.bar(x + (index - (len(models) - 1) / 2) * width, counts, width=0.92 * width,
                   color=colors[f"series{index % len(SERIES[False])}"], label=name)
        ax.set_xticks(x, names)
        ax.set_xlabel("Class", color=colors["fg"])
        ax.set_ylabel("Pixels", color=colors["fg"])
        if len(models) > 1:
            ax.legend(fontsize=7, labelcolor=colors["fg"], frameon=False)
        return
    series = _histogram_series(payload)
    edges = _histogram_edges(series)
    if edges is None:
        draw_placeholder(ax, "No finite prediction values.", colors)
        return
    rois = bool(payload.get("series"))
    for index, (name, values) in enumerate(series):
        counts, _ = np.histogram(values, bins=edges)
        color = colors[f"series{index % len(SERIES[False])}"] if rois else colors["accent"]
        ax.stairs(counts, edges, fill=len(series) == 1, color=color,
                  alpha=0.85 if len(series) == 1 else 1.0, label=name)
    unit = str(payload.get("target_unit", ""))
    quantity = str(payload.get("quantity", "Prediction"))
    if payload.get("limit") is not None:
        ax.axvline(float(payload["limit"]), color=colors["fg"], linestyle="--", linewidth=1.0)
    ax.set_xlabel(f"{quantity} ({unit})" if unit else quantity, color=colors["fg"])
    ax.set_ylabel("Pixels", color=colors["fg"])
    outside = sum(int(np.sum((values < edges[0]) | (values > edges[-1])))
                  for _name, values in series)
    title = str(payload.get("pixels", "shown map"))
    title += f"; {outside} outside the axis" if outside else ""
    # Lines of its own: the margins leave room for them, not for matplotlib's wrapping.
    ax.set_title(textwrap.fill(title, max(24, int(fig.get_figwidth() * 13))), fontsize=7,
                 color=colors["fg"], loc="left")
    if len(series) > 1:
        ax.legend(fontsize=7, labelcolor=colors["fg"], frameon=False)


def _histogram_edges(series: list[tuple[str, np.ndarray]]) -> np.ndarray | None:
    finite = [values[np.isfinite(values)] for _name, values in series]
    finite = [values for values in finite if values.size]
    if not finite:
        return None
    pooled = np.concatenate(finite)
    # A few far-off pixels (glare, edges) must not squeeze the bulk into a few bins: the
    # axis then spans the central 99 % and the title counts the pixels outside it.
    low, high = (float(v) for v in np.percentile(pooled, [0.5, 99.5]))
    full = float(pooled.max() - pooled.min())
    if not (high > low and (high - low) < full / 3):
        low, high = float(pooled.min()), float(pooled.max())
    return np.histogram_bin_edges(pooled, bins=50, range=(low, high) if high > low else None)


def _histogram_table(payload: Any) -> PlotTable:
    counted = _class_counts(payload)
    if counted is not None:
        names, models = counted
        return PlotTable(
            columns=(PlotColumn("class", list(names)), *(
                PlotColumn("pixel_count" if len(models) == 1 else f"pixel_count {name}", counts)
                for name, counts in models)),
            metadata={**payload.get("provenance", {}),
                      "pixels": str(payload.get("pixels", "shown map"))})
    series = _histogram_series(payload)
    edges = _histogram_edges(series)
    if edges is None:
        return PlotTable()
    unit = str(payload.get("target_unit", ""))
    metadata = dict(payload.get("provenance", {}))
    metadata["pixels"] = str(payload.get("pixels", "shown map")) + (
        f", every {payload['map_step']}th frame and row" if payload.get("map_step", 1) > 1
        else "")
    outside = sum(int(np.sum((values < edges[0]) | (values > edges[-1])))
                  for _name, values in series)
    if outside:
        metadata["pixels outside the bins"] = str(outside)
    columns = [PlotColumn("bin_start", edges[:-1], unit), PlotColumn("bin_end", edges[1:], unit)]
    columns += [PlotColumn("pixel_count" if len(series) == 1 else f"pixel_count {name}",
                           np.histogram(values, bins=edges)[0]) for name, values in series]
    return PlotTable(columns=tuple(columns), metadata=metadata)


#: Distribution of the predictions: the kept pixels of the prediction ROIs when
#: there are ROI results, else the shown map (:meth:`PredictionView.histogram_payload`).
PREDICTION_HISTOGRAM = register_plot(PlotSpec(
    "predict.histogram", "Prediction distribution", _histogram_render, _histogram_table,
    empty_text="No prediction in this session yet."))


class PredictionView(QWidget):
    """Predict ROIs and Predict map: saved models on prediction ROIs and project data files."""

    #: The ROI results changed (a prediction, or another exclusion).
    results_changed = pyqtSignal()
    #: A display setting changed (colour scale, overlays, histogram source).
    display_changed = pyqtSignal()

    def __init__(
        self,
        project_state: ProjectState,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.project_state = project_state
        self._selected_prediction_run_id: str | None = None
        self._job_thread: QThread | None = None
        self._job_worker: BackgroundWorker | None = None
        self._job_relay: object | None = None
        self._job_progress_relay: _PredictionProgressRelay | None = None
        self._job_cancel_event: Event | None = None
        self._job_project_path: str | None = None
        #: The project a job was started in: its result is shown only while that project
        #: object is open (a new project at the same path is another one).
        self._job_project: Any = None
        self._last_prediction_phase: str | None = None
        self._cached_workspace_visual_token: Any = None
        self._cached_workspace_visual_payload: dict[str, Any] | None = None
        self._roi_predictions: list[RoiPrediction] = []
        self._roi_summaries: list[RoiPredictionSummary] = []
        self._roi_scope = ""
        self._roi_note: str | None = None
        self._results_revision = 0
        self._display_revision = 0
        self._roi_payload_cache: tuple[Any, dict[str, Any]] | None = None
        self._histogram_cache: tuple[Any, dict[str, Any] | None] | None = None
        self._data_file_adder: Callable[[str], str | None] | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._build_group())

        self.project_state.active_model_changed.connect(self._update_status)
        self.project_state.models_changed.connect(self._update_status)
        self.project_state.predictions_changed.connect(self._update_status)
        self.project_state.predictions_changed.connect(self._invalidate_prediction_workspace_cache)
        self.project_state.prediction_completed.connect(self._on_prediction_completed)
        # A changed reference value changes residuals and RMSEP.
        self.project_state.target_assignments_changed.connect(self._recompute_if_results)
        self._results_project = project_state.project_path
        self.project_state.project_loaded.connect(self._on_project_loaded)
        # A dataset's orientation (or name) is display data of the shown map.
        self.project_state.datasets_changed.connect(self._on_display_changed)
        self._update_status()

    def _build_group(self) -> QGroupBox:
        box = QGroupBox("Prediction")
        layout = QVBoxLayout(box)
        layout.setSpacing(2)

        # Status texts for the summary headline; the dock shows only controls and progress.
        self._prediction_status = QLabel("Prediction: none")
        self._readiness_status = QLabel("Ready: fit or load a model.")

        button_row = FlowLayout()
        self._btn_predict_rois = QToolButton()
        self._btn_predict_rois.setText("Predict ROIs...")
        self._btn_predict_rois.setToolTip(
            wrap_tooltip("Predict the prediction ROIs (tablets) with one or more models, from the project "
            "file alone; one result per ROI"))
        self._btn_predict_rois.clicked.connect(self.predict_rois_clicked)
        button_row.addWidget(self._btn_predict_rois)
        self._btn_predict = QToolButton()
        self._btn_predict.setText("Predict Map...")
        self._btn_predict.setToolTip(wrap_tooltip("Predict every pixel of a project dataset with one model, "
                                     "with the results of its prediction ROIs"))
        self._btn_predict.clicked.connect(self.predict_btn_clicked)
        button_row.addWidget(self._btn_predict)
        self._btn_cancel = QToolButton()
        self._btn_cancel.setText("Cancel")
        self._btn_cancel.setEnabled(False)
        self._btn_cancel.clicked.connect(self._cancel_prediction_clicked)
        button_row.addWidget(self._btn_cancel)
        button_row.addStretch(1)
        layout.addLayout(button_row)

        exclusion_row = FlowLayout()
        # Two lines: one line is wider than the Settings column on a laptop screen.
        self._exclusion_check = QCheckBox("Exclude pixels above the\nDModXPS limit")
        self._exclusion_check.setToolTip(
            wrap_tooltip("Leave pixels outside the model (glare, exposed substrate, direct reflections) "
            "out of every ROI statistic; recalculated without predicting again"))
        self._exclusion_level = NumberSpin(step_range=(0.5, 0.999))
        self._exclusion_level.setRange(0.5, 0.999999)
        self._exclusion_level.setSingleStep(0.01)
        self._exclusion_level.setValue(LIMIT_LEVEL)
        self._exclusion_level.setPrefix("level ")
        self._exclusion_check.toggled.connect(self._recompute_roi_results)
        self._exclusion_level.valueChanged.connect(self._recompute_roi_results)
        exclusion_row.addWidget(self._exclusion_check)
        exclusion_row.addWidget(self._exclusion_level)
        self._dcrit_label = QLabel("")
        self._dcrit_label.setStyleSheet(secondary_text_style())
        self._dcrit_label.setToolTip(wrap_tooltip("The DModXPS limit at this level, per model: pixels above "
                                     "it are excluded"))
        exclusion_row.addWidget(self._dcrit_label)
        exclusion_row.addStretch(1)
        layout.addLayout(exclusion_row)
        layout.addLayout(self._build_display_rows())

        self._service_status = BusyStatusWidget(idle_text="Service: idle", parent=self)
        self._service_status.label.setWordWrap(True)
        layout.addWidget(self._service_status)
        layout.addStretch(1)
        return box

    def _build_display_rows(self) -> QGridLayout:
        """Colour scale, map overlays and histogram source (session settings, not stored)."""
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(2)
        self._colour_mode = QComboBox()
        self._colour_mode.addItem("Calibration range", "training")
        self._colour_mode.addItem("Own limits", "own")
        self._colour_mode.setToolTip(wrap_tooltip("Map colors: the calibration range (the target values of "
                                     "the calibration set), or your own limits (one scale over "
                                     "a series of trays); values outside get their own colors"))
        self._colour_low, self._colour_high = NumberSpin(), NumberSpin()
        for spin in (self._colour_low, self._colour_high):
            spin.setRange(-1e6, 1e6)
            spin.setDecimals(9)  # limits of 0.0001 are not 0
            spin.setEnabled(False)
            spin.valueChanged.connect(self._on_display_changed)
        self._colour_mode.currentIndexChanged.connect(self._on_colour_mode_changed)
        grid.addWidget(QLabel("Color scale"), 0, 0)
        grid.addWidget(self._colour_mode, 0, 1, 1, 2)
        # One field per row: both in one row cut their numbers in the narrow column.
        grid.addWidget(QLabel("Low limit"), 1, 0)
        grid.addWidget(self._colour_low, 1, 1, 1, 2)
        grid.addWidget(QLabel("High limit"), 2, 0)
        grid.addWidget(self._colour_high, 2, 1, 1, 2)
        self._show_outlines = QCheckBox("ROI outlines")
        self._show_outlines.setToolTip(wrap_tooltip("Outline the prediction ROIs on the map, with their mean"))
        self._grey_removed = QCheckBox("Gray excluded pixels")
        self._grey_removed.setToolTip(wrap_tooltip("Gray the pixels above the DModXPS limit when pixels are "
                                      "excluded"))
        self._dim_outside = QCheckBox("Dim outside ROIs")
        self._dim_outside.setToolTip(wrap_tooltip(
            "Fade the pixels outside the prediction ROIs (e.g. a print bed's background); the "
            "stats, the counts and the diagnostics scales are then computed inside the ROIs"))
        for check in (self._show_outlines, self._grey_removed):
            check.setChecked(True)
            check.toggled.connect(self._on_display_changed)
        self._dim_outside.toggled.connect(self._on_display_changed)
        grid.addWidget(QLabel("Map"), 3, 0)
        grid.addWidget(self._show_outlines, 3, 1, 1, 2)
        grid.addWidget(self._grey_removed, 4, 1, 1, 2)
        grid.addWidget(self._dim_outside, 5, 1, 1, 2)
        self._histogram_source = QComboBox()
        self._histogram_source.addItem("ROI pixels", "rois")
        self._histogram_source.addItem("Whole map", "map")
        self._histogram_source.setToolTip(wrap_tooltip("The histogram's pixels: the kept pixels of the "
                                          "prediction ROIs (when there are ROI results), or "
                                          "every pixel of the shown map"))
        self._histogram_source.currentIndexChanged.connect(self._on_display_changed)
        grid.addWidget(QLabel("Histogram"), 6, 0)
        grid.addWidget(self._histogram_source, 6, 1, 1, 2)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)
        return grid

    @property
    def colour_limits(self) -> tuple[float, float] | None:
        """The user's colour limits, or ``None`` for the calibration range."""
        if self._colour_mode.currentData() != "own":
            return None
        low, high = self._colour_low.value(), self._colour_high.value()
        return (low, high) if high > low else None

    def set_colour_limits(self, limits: tuple[float, float] | None) -> None:
        """Set own colour limits (``None``: the calibration range), e.g. from the map's menu."""
        for widget in (self._colour_mode, self._colour_low, self._colour_high):
            widget.blockSignals(True)
        if limits is not None:
            self._colour_low.setValue(limits[0])
            self._colour_high.setValue(limits[1])
        self._colour_mode.setCurrentIndex(0 if limits is None else 1)
        for spin in (self._colour_low, self._colour_high):
            spin.setEnabled(limits is not None)
        for widget in (self._colour_mode, self._colour_low, self._colour_high):
            widget.blockSignals(False)
        self._on_display_changed()

    def _on_colour_mode_changed(self, *_args: Any) -> None:
        own = self._colour_mode.currentData() == "own"
        if own and not self._colour_high.value() > self._colour_low.value():
            # Start from the calibration range, so the map does not jump.
            payload = self.workspace_visual_payload() or {}
            low, high = payload.get("colour_range") or (0.0, 1.0)
            for spin, value in ((self._colour_low, low), (self._colour_high, high)):
                spin.blockSignals(True)
                spin.setValue(float(value))
                spin.blockSignals(False)
        for spin in (self._colour_low, self._colour_high):
            spin.setEnabled(own)
        self._on_display_changed()

    @property
    def show_roi_outlines(self) -> bool:
        return self._show_outlines.isChecked()

    @property
    def histogram_source(self) -> str:
        """``"rois"`` or ``"map"``."""
        return str(self._histogram_source.currentData())

    def _on_display_changed(self, *_args: Any) -> None:
        self._display_revision += 1
        self.display_changed.emit()

    def _update_dcrit_label(self) -> None:
        """The DModXPS limit at the chosen level, per model (empty without results)."""
        level = self._exclusion_level.value()
        limits = [(p.limits.model_name, p.limits.dmodx_limit(level)) for p in self._roi_predictions]
        limits = [(name, limit) for name, limit in limits if limit is not None]
        if not limits:
            self._dcrit_label.setText("")
        elif len(limits) == 1:
            self._dcrit_label.setText(f"DCrit at {level:g}: {limits[0][1]:.3g}")
        else:
            self._dcrit_label.setText(f"DCrit at {level:g}: " + ", ".join(
                f"{name} {limit:.3g}" for name, limit in limits))

    # -- choices ----------------------------------------------------------

    def _model_choices(self) -> list[ModelChoice]:
        """The project's models by name, each with the chain a prediction applies."""
        state = self.project_state
        choices = []
        for model_id, run in state.models.items():
            if run.retired_at:  # a retired model predicts nothing
                continue
            name = run.name or f"{run.model_type} model"
            calibration_set = state.calibration_sets.get(run.calibration_set_id)
            domain = state.input_contracts.get(run.input_contract_id)
            recipe = describe_recipe(None if calibration_set is None else
                                     state.recipes.get(calibration_set.preprocessing_recipe_id))
            unit = "?" if domain is None else domain.required_signal_unit
            chain = (f"the dataset's reference correction → {unit} → {recipe} → {name}; "
                     f"fitted with {self._training_reference_correction(run)}")
            choices.append(ModelChoice(model_id, name, chain))
        return choices

    def _training_reference_correction(self, run: Any) -> str:
        """The reference correction of the model's calibration ROIs, in words."""
        state = self.project_state
        calibration_set = state.calibration_sets.get(run.calibration_set_id)
        texts = {describe_reference_correction(state.reference_corrections[state.rois[roi_id].reference_correction_id])
                 for roi_id in (calibration_set.roi_ids if calibration_set is not None else ())
                 if roi_id in state.rois
                 and state.rois[roi_id].reference_correction_id in state.reference_corrections}
        return " / ".join(sorted(texts)) or "unknown reference correction"

    def _default_model_id(self) -> str | None:
        active = self.project_state.active_model_name
        if active in self.project_state.models:
            return active
        return self.project_state.newest_model_id()

    def _require_models(self) -> bool:
        if self._job_thread is not None:
            return False
        if self.project_state.project_path is None:
            QMessageBox.warning(self, "No project open", "Open a project before predicting.")
            return False
        if not self.project_state.models:
            QMessageBox.information(self, "No models", "Fit a model before predicting.")
            return False
        if self.project_state.newest_model_id() is None:
            QMessageBox.information(self, "No models", "Every model of the project is retired. "
                                    "Fit a model before predicting.")
            return False
        return True

    # -- Predict ROIs -------------------------------------------------------

    def predict_rois_clicked(self) -> None:
        """Predict the prediction ROIs with the chosen models (contract, Prediction ROIs)."""
        if not self._require_models():
            return
        state = self.project_state
        counts: dict[str, int] = {}
        for roi in state.rois.values():
            if roi.role == "prediction":
                counts[roi.dataset_id] = counts.get(roi.dataset_id, 0) + 1
        files = sorted(((dataset_id, state.data_file_full_label(dataset_id), count)
                        for dataset_id, count in counts.items()),
                       key=lambda item: item[1].lower())
        dialog = PredictRoisDialog(self._model_choices(), files,
                                   default_model_id=self._default_model_id(), parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        model_ids, dataset_id = dialog.model_ids, dialog.dataset_id
        rois = [roi for roi in state.rois.values() if roi.role == "prediction"
                and (dataset_id is None or roi.dataset_id == dataset_id)]
        self._start_roi_job(model_ids, rois, scope=(
            "all datasets" if dataset_id is None else state.data_file_label(dataset_id)))

    def _start_roi_job(self, model_ids: list[str], rois: list[Any], *, scope: str) -> None:
        state = self.project_state
        project_path = str(state.project_path)
        cancel_event = Event()
        self._job_cancel_event = cancel_event
        snapshot = {"datasets": dict(state.datasets), "reference_corrections": dict(state.reference_corrections),
                    "input_contracts": dict(state.input_contracts),
                    "recipes": dict(state.recipes), "calibration_sets": dict(state.calibration_sets)}
        runs = [(state.models[model_id], self._limits_of(model_id)) for model_id in model_ids]

        job_project = state.project

        def job() -> list[RoiPrediction]:
            return [predict_rois(project_path=project_path, model_record=run, limits=limits(),
                                 rois=rois, cancel=cancel_event.is_set, **snapshot)
                    for run, limits in runs]

        def done(predictions: list[RoiPrediction]) -> None:
            if self._result_of_another_project(project_path, "ROI prediction",
                                               job_project=job_project):
                return
            self._set_roi_predictions(predictions, scope=scope)
            refused = sum(len(prediction.refused) for prediction in predictions)
            self._service_status.set_idle(
                f"Service: {len(rois)} ROI(s) predicted with {len(predictions)} model(s) "
                f"(not stored){f'; {refused} refused' if refused else ''}")
            for prediction in predictions:
                logger.info("Predicted {} ROI(s) of {} with model '{}' ({}); {} refused",
                            len(prediction.pixels), project_path, prediction.limits.model_name,
                            prediction.limits.model_id, len(prediction.refused))

        self._job_project_path = project_path
        self._job_project = job_project
        self._set_busy(True, f"Predicting {len(rois)} ROI(s)...")
        self._job_thread, self._job_worker, self._job_relay = start_background_job(
            owner=self, fn=job, on_success=done,
            on_error=lambda msg: self._on_prediction_error("ROI prediction failed", msg),
            on_finished=self._clear_job)

    def _set_roi_predictions(self, predictions: list[RoiPrediction], *, scope: str) -> None:
        """Keep the ROI predictions of this session; the exclusion starts at the model's own."""
        self._roi_predictions = predictions
        self._roi_scope = scope
        self._roi_note = None
        default = next((p.limits.default_exclusion for p in predictions
                        if p.limits.default_exclusion is not None), None)
        has_projection = any(p.limits.has_dmodx_limit for p in predictions)
        for widget in (self._exclusion_check, self._exclusion_level):
            widget.blockSignals(True)
        self._exclusion_check.setChecked(default is not None)
        self._exclusion_level.setValue(LIMIT_LEVEL if default is None else default)
        self._exclusion_check.setEnabled(has_projection)
        self._exclusion_check.setToolTip(
            wrap_tooltip(self._exclusion_check.toolTip() if has_projection
            else "Not available: this model's projection data is missing"))
        for widget in (self._exclusion_check, self._exclusion_level):
            widget.blockSignals(False)
        self._recompute_roi_results()

    def _recompute_roi_results(self, *_args: Any) -> None:
        """Per-ROI statistics for the current exclusion, without predicting again."""
        level = self._exclusion_level.value() if self._exclusion_check.isChecked() else False
        self._exclusion_level.setEnabled(self._exclusion_check.isChecked())
        for prediction in self._roi_predictions:  # a value may have been entered since
            prediction.reference_values = reference_values(self.project_state.target_assignments,
                                                           prediction.limits.target_id)
        self._roi_summaries = [prediction.statistics(exclude_dmodx=level)
                               for prediction in self._roi_predictions]
        self.project_state.set_roi_results(self._roi_summaries)  # the ROI table shows them
        self._update_dcrit_label()
        self._results_revision += 1
        self.results_changed.emit()

    def _on_project_loaded(self) -> None:
        """Another project: the ROI results of the last one go (they are never stored)."""
        if self.project_state.project_path == self._results_project:
            return
        self._results_project = self.project_state.project_path
        if self._roi_predictions or self._roi_note:
            self._roi_predictions, self._roi_note = [], None
            self._recompute_roi_results()

    def _recompute_if_results(self, *_args: Any) -> None:
        if self._roi_predictions:
            self._recompute_roi_results()

    def _limits_of(self, model_id: str) -> Callable[[], ModelLimits]:
        """Reads the model's limits (:func:`model_limits`), for a job: it opens the file."""
        state = self.project_state
        run, target = state.models[model_id], None
        calibration_set = state.calibration_sets.get(run.calibration_set_id)
        if calibration_set is not None:
            target = state.targets.get(calibration_set.target_id)
        return partial(model_limits, project_path=str(state.project_path), model_record=run,
                       model_name=self._model_name(model_id), target=target)

    def _model_name(self, model_id: str) -> str:
        run = self.project_state.models.get(model_id)
        return model_id if run is None else (run.name or f"{run.model_type} model")

    def roi_results_payload(self) -> dict[str, Any]:
        """The per-ROI plot's payload: one row per ROI and model (contract, Prediction ROIs).

        The same object until the results, the exclusion or names change, so a refresh
        of the workspace does not redraw the plot.
        """
        state = self.project_state
        token = (self._results_revision, tuple((roi_id, roi.name)
                                               for roi_id, roi in state.rois.items()))
        if self._roi_payload_cache is not None and self._roi_payload_cache[0] == token:
            return self._roi_payload_cache[1]
        payload = self._build_roi_results_payload()
        self._roi_payload_cache = (token, payload)
        return payload

    def _build_roi_results_payload(self) -> dict[str, Any]:
        state = self.project_state
        rows: list[dict[str, Any]] = []
        rmsep: dict[str, str] = {}
        for prediction, summary in zip(self._roi_predictions, self._roi_summaries, strict=True):
            for row in summary.rois:
                roi = state.rois.get(row.roi_id)
                rows.append({
                    "roi": row.name if roi is None else roi.name, "roi_id": row.roi_id,
                    "data_file": "" if roi is None else state.data_file_label(roi.dataset_id),
                    "model": summary.model_name, "model_id": summary.model_id,
                    "pixels": row.n_pixels, "removed": row.n_removed, "mean": row.mean,
                    "median": row.median, "sd": row.sd, "p05": row.p05, "p95": row.p95,
                    "mean_dmodx": row.mean_dmodx, "mean_t2": row.mean_t2,
                    "share_above_dcrit": row.share_above_dcrit,
                    "share_above_t2crit": row.share_above_t2crit,
                    # The library's one rule (the ring of the per-ROI plot).
                    "unusual": bool(row.outside_model),
                    "reference": row.reference, "residual": row.residual,
                    "class": None if not prediction.limits.classes else row.assigned_class or "none",
                    "classes": prediction.limits.classes, "class_shares": row.class_shares,
                    "true_class": row.reference_class})
            if prediction.limits.classes:
                rmsep[prediction.limits.model_name] = _right_classes(summary)
            if summary.rmsep is not None:
                rmsep[prediction.limits.model_name] = (f"RMSEP (per ROI) {summary.rmsep:.4g}, bias "
                                                f"{summary.bias:.4g}, n {summary.n_reference}")
        rows.sort(key=lambda row: row["roi"].lower())  # ROIs in name order, models in order
        level = self._exclusion_level.value() if self._exclusion_check.isChecked() else None
        first = self._roi_predictions[0] if self._roi_predictions else None
        unit = ""
        if first is not None and first.limits.target_id in state.targets:
            unit = shown_unit(state.targets[first.limits.target_id].unit)
        return {"roi_rows": rows, "target_unit": unit, "rmsep": rmsep,
                "exclusion_text": ("" if not rows else "all pixels kept" if level is None
                                   else f"pixels above DCrit at {level:g} excluded"),
                "message": self._roi_note or (
                    None if self._roi_predictions or not state.models else
                    "Predict ROIs to see one result per tablet.")}

    def roi_summary_lines(self) -> list[str]:
        """Plain lines for the summary panel: RMSEP and refused ROIs per model (the scope and
        the models are in the headline, the per-ROI values in the ROI table)."""
        if not self._roi_predictions:
            return []
        lines = []
        several = len(self._roi_predictions) > 1
        for prediction, summary in zip(self._roi_predictions, self._roi_summaries, strict=True):
            text = (f"RMSEP (per ROI) {summary.rmsep:.3g}, bias {summary.bias:.3g} "
                    f"(n {summary.n_reference})" if summary.rmsep is not None
                    else _right_classes(summary) if prediction.limits.classes
                    else "no target values: no RMSEP (per ROI)")
            if prediction.refused:
                text += f"; {len(prediction.refused)} ROI(s) refused"
            lines.append(f"{prediction.limits.model_name}: {text}" if several else text)
        lines.append("Values per ROI: ROI table")
        for prediction in self._roi_predictions[:1]:
            lines += [f"Wavelengths of {self.project_state.data_file_label(d)}: {w}"
                      for d, w in prediction.wavelength_warnings.items()]
        return lines

    def _rois_waiting(self) -> str:
        """Before ROI predictions: how many prediction ROIs wait, not "none"."""
        waiting = sum(1 for roi in self.project_state.rois.values() if roi.role == "prediction")
        return ("no prediction ROI" if not waiting else
                f"none predicted yet ({waiting} prediction ROI{'s' if waiting != 1 else ''})")

    def status_text(self) -> str:
        """The status line on Predict without hovering: the shown map's data file, the
        model's signal and recipe, the model and the target."""
        summary = self.workspace_summary()
        result = self._resolved_workspace_prediction()
        shown = (f"Map: {summary['dataset']}" if result is not None else
                 f"ROIs: {self._roi_scope}" if self._roi_predictions else "Map: none")
        return " | ".join((shown, f"Signal: {summary['signal']}",
                           f"Model: {summary['model']}", f"Target: {summary['target']}"))

    def roi_hover_text(self, roi_id: str) -> str:
        """``ROI 03 | <model> 6.05 ± 0.93, 6 % removed, 12 % above DCrit | ref 4`` (or "")."""
        if not roi_id:
            return ""
        roi = self.project_state.rois.get(roi_id)
        parts = [f"ROI {roi_id if roi is None else roi.name}"]
        reference = None
        for summary in self._roi_summaries:
            row = next((r for r in summary.rois if r.roi_id == roi_id), None)
            if row is None:
                continue
            reference = row.reference
            text = f"{summary.model_name} {row.mean:.4g}"
            if row.assigned_class is not None or row.reference_class is not None:
                text = (f"{summary.model_name}: class {row.assigned_class or 'none'}"
                        + (f" (known: {row.reference_class})" if row.reference_class else ""))
            elif np.isfinite(row.sd):
                text += f" ± {row.sd:.2g}"
            text += f", {100 * row.n_removed / max(row.n_pixels, 1):.0f} % excluded"
            if np.isfinite(row.share_above_dcrit):
                text += f", {100 * row.share_above_dcrit:.0f} % above DCrit"
            parts.append(text)
        if reference is not None:
            parts.append(f"ref {reference:.4g}")
        return " | ".join(parts) if len(parts) > 1 else ""

    def histogram_payload(self, shown: dict[str, Any] | None) -> dict[str, Any] | None:
        """The histogram's payload: per model the kept pixels of the prediction ROIs (the
        pixels behind the per-ROI statistics), or ``shown`` (the shown map) without ROI
        results. Follows the DModXPS exclusion; the same object while nothing changed."""
        token = (self._results_revision, self._display_revision, id(shown))
        if self._histogram_cache is not None and self._histogram_cache[0] == token:
            return self._histogram_cache[1]
        payload = self._build_histogram_payload(shown)
        self._histogram_cache = (token, payload)
        return payload

    def _build_histogram_payload(self, shown: dict[str, Any] | None) -> dict[str, Any] | None:
        if self.histogram_source == "map":
            return shown
        level = self._exclusion_level.value() if self._exclusion_check.isChecked() else None
        series = []
        for prediction in self._roi_predictions:
            limit = None if level is None else prediction.limits.dmodx_limit(level)
            kept = []
            for pixels in prediction.pixels.values():
                keep = np.isfinite(pixels.y)
                if limit is not None:
                    keep &= ~(np.nan_to_num(pixels.dmodx, nan=-np.inf) > limit)
                kept.append(pixels.y[keep])
            if kept:
                series.append((prediction.limits.model_name, np.concatenate(kept)))
        if self._roi_predictions and all(p.limits.classes for p in self._roi_predictions):
            return self._class_histogram(shown)
        if not any(values.size for _name, values in series):
            return shown
        payload = self.roi_results_payload()
        n_rois = len({row["roi_id"] for row in payload["roi_rows"]})
        return {"series": series, "target_unit": payload["target_unit"],
                "quantity": "Prediction",
                "pixels": f"{n_rois} prediction ROI(s), {payload['exclusion_text']}",
                "provenance": {} if shown is None else shown.get("provenance", {})}

    def _class_histogram(self, shown: dict[str, Any] | None) -> dict[str, Any]:
        """The histogram's payload of PLS-DA models: the pixels of the prediction ROIs per
        class. Models of other classes than the first are left to the ROI table."""
        rows = [row for row in self.roi_results_payload()["roi_rows"]
                if row["classes"] == self._roi_predictions[0].limits.classes]
        counts: dict[str, np.ndarray] = {}
        for row in rows:
            given = np.round(np.asarray(row["class_shares"]) * row["pixels"]).astype(int)
            counts[row["model"]] = (counts.get(row["model"], 0)
                                    + np.append(given, row["pixels"] - given.sum()))
        n_rois = len({row["roi_id"] for row in rows})
        return {"classes": self._roi_predictions[0].limits.classes, "class_series": list(counts.items()),
                "pixels": f"{n_rois} prediction ROI(s), all pixels",
                "provenance": {} if shown is None else shown.get("provenance", {})}

    # -- Predict map --------------------------------------------------------

    def set_data_file_adder(self, adder: Callable[[str], str | None]) -> None:
        """How Predict map adds a data file (the window's Add data file dialog)."""
        self._data_file_adder = adder

    def _map_check(self, model_id: str, dataset_id: str) -> str | None:
        """Why ``dataset_id`` cannot be predicted with the model, or ``None``."""
        state = self.project_state
        dataset = state.datasets.get(dataset_id)
        reference_correction = state.active_reference_correction(dataset_id)
        if dataset is None or reference_correction is None:
            return "the dataset has no reference correction in the project"
        if state.data_file(dataset_id) is None:
            return f"{dataset.source_path} was not found (Locate file... in Explore)"
        try:
            context = state.build_prediction_job_context(model_id=model_id)
            # Asked on every change of the dialog, on the UI thread: the model is not read
            # (its stored artifact was checked when the project opened).
            preflight_prediction(project_path=context.project_path, model_record=context.model_record,
                                 input_contract=context.input_contract, recipe=context.recipe,
                                 dataset=dataset, reference_correction=reference_correction,
                                 model_registry=context.model_registry, load_model=False)
        except Exception as exc:  # every refusal is shown, not raised
            return str(exc)
        return None

    def predict_btn_clicked(self) -> None:
        """Predict every pixel of a project data file, and its prediction ROIs."""
        if not self._require_models():
            return
        state = self.project_state
        files = sorted(((dataset_id, self._map_file_label(dataset_id))
                        for dataset_id in state.datasets), key=lambda item: item[1].lower())
        roi_files = [roi.dataset_id for roi in state.rois.values() if roi.role == "prediction"]
        adder = self._data_file_adder
        dialog = PredictMapDialog(
            self._model_choices(), files, check=self._map_check,
            add_data_file=None if adder is None else adder, file_label=self._map_file_label,
            default_model_id=self._default_model_id(),
            default_file=roi_files[-1] if roi_files else None, parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.dataset_id is None:
            return
        self._start_map_job(dialog.model_id, dialog.dataset_id)

    def _map_file_label(self, dataset_id: str) -> str:
        """A data file in the Predict map list: its full label and its prediction ROIs."""
        count = sum(1 for roi in self.project_state.rois.values()
                    if roi.role == "prediction" and roi.dataset_id == dataset_id)
        return (f"{self.project_state.data_file_full_label(dataset_id)}  —  "
                + (f"{count} prediction ROI(s)" if count else "no prediction ROIs"))

    def _start_map_job(self, model_id: str, dataset_id: str) -> None:
        state = self.project_state
        try:
            context = state.build_prediction_job_context(model_id=model_id)
        except Exception as exc:
            logger.error("Prediction failed while building job context: {}", exc)
            QMessageBox.warning(self, "Prediction failed", str(exc))
            return
        dataset = state.datasets[dataset_id]
        # Where the data file is this session (next to the project, via a drive mapping).
        data_path = state.data_file(dataset_id) or dataset.source_path
        reference_correction = state.active_reference_correction(dataset_id)
        if reference_correction is None:
            QMessageBox.warning(self, "Prediction failed", "The dataset has no reference correction.")
            return
        rois = [roi for roi in state.rois.values()
                if roi.role == "prediction" and roi.dataset_id == dataset_id]
        limits = self._limits_of(model_id)
        reference_warning = reference_levels_warning(
            context.model_record, state.calibration_sets, state.rois, state.reference_corrections,
            reference_correction)
        snapshot = {"datasets": dict(state.datasets), "reference_corrections": dict(state.reference_corrections),
                    "input_contracts": dict(state.input_contracts),
                    "recipes": dict(state.recipes), "calibration_sets": dict(state.calibration_sets)}
        cancel_event = Event()
        self._job_cancel_event = cancel_event
        progress_relay = _PredictionProgressRelay(self)
        progress_relay.progressed.connect(self._on_prediction_progress)
        self._job_progress_relay = progress_relay

        def emit_progress(event: PredictionProgressEvent) -> None:
            progress_relay.progressed.emit(event)

        def job() -> tuple[PredictionResult, RoiPrediction | None]:
            # Nothing is written: the prediction stays in memory (Result handling).
            # The runtime streams the file chunk by chunk; it is never loaded whole.
            result = predict_with_model(
                project_path=context.project_path, model_record=context.model_record,
                input_contract=context.input_contract, recipe=context.recipe, dataset=dataset,
                reference_correction=reference_correction, model_registry=context.model_registry,
                data_path=data_path,
                preprocessing_recipe_id=context.preprocessing_recipe_id,
                progress=emit_progress, cancel=cancel_event.is_set,
                prefer_saved_model=True, reference_warning=reference_warning)
            # The ROI results come from the ROIs' stored pixels, as with Predict ROIs.
            roi_prediction = None if not rois else predict_rois(
                project_path=context.project_path, model_record=context.model_record,
                limits=limits(), rois=rois, cancel=cancel_event.is_set, **snapshot)
            return result, roi_prediction

        def done(outcome: tuple[PredictionResult, RoiPrediction | None]) -> None:
            result, roi_prediction = outcome
            if not self._on_prediction_success(result):
                return  # another project is open now: neither its map nor its ROI results
            if roi_prediction is not None:
                self._set_roi_predictions([roi_prediction],
                                          scope=state.data_file_label(dataset_id))
            else:
                # Map and ROI results always describe the same data file.
                self._set_roi_predictions([], scope="")
                self._roi_note = (
                    f"No prediction ROIs on {state.data_file_label(dataset_id)}: mark its "
                    "tablets (Set column of the ROI table, or Prediction only) and predict "
                    "again.")
                self._recompute_roi_results()

        self._job_project_path = context.project_path
        self._job_project = state.project
        self._set_busy(True, "Running prediction...")
        self._job_thread, self._job_worker, self._job_relay = start_background_job(
            owner=self, fn=job, on_success=done,
            on_error=lambda msg: self._on_prediction_error("Prediction failed", msg),
            on_finished=self._clear_job)

    def _update_status(self, _value: str | None = None) -> None:
        active_model = self._default_model_id()
        if active_model is None:
            self._prediction_status.setText("Prediction: none")
            self._readiness_status.setText("Ready: fit or load a model.")
            return
        run = self.project_state.models.get(str(active_model))
        name = active_model if run is None else (run.name or f"{run.model_type} model")
        self._prediction_status.setText(f"Ready: model {name}")
        self._readiness_status.setText("Ready: choose a dataset and run prediction.")

    def select_prediction_run(self, prediction_run_id: str | None) -> None:
        selected_prediction_run_id = None if prediction_run_id is None else str(prediction_run_id)
        if selected_prediction_run_id not in self.project_state.predictions:
            selected_prediction_run_id = None
        self._selected_prediction_run_id = selected_prediction_run_id

    def workspace_summary(self) -> dict[str, str]:
        result = self._resolved_workspace_prediction()
        run = None if result is None else result.prediction_run
        # The chain is the map's, or else the (first) model of the ROI results.
        # Before any prediction, the model a prediction would use ("Model: none"
        # while the project has one).
        model_id = (run.model_id if run is not None else
                        self._roi_predictions[0].limits.model_id if self._roi_predictions else
                        self._default_model_id())
        model_record = (None if model_id is None
                     else self.project_state.models.get(model_id))
        input_contract = (None if model_record is None
                         else self.project_state.input_contracts.get(model_record.input_contract_id))

        target_text = "none"
        if model_record is not None:
            calibration_set = self.project_state.calibration_sets.get(model_record.calibration_set_id)
            if calibration_set is not None:
                target = self.project_state.targets.get(calibration_set.target_id)
                if target is not None:
                    unit = shown_unit(target.unit)
                    target_text = target.name if not unit else f"{target.name} ({unit})"

        model_text = "none"
        recipe_text = "-"
        if model_record is not None:
            model_text = self._model_name(model_record.model_id)
            calibration_set = self.project_state.calibration_sets.get(model_record.calibration_set_id)
            if calibration_set is not None:
                recipe_text = describe_recipe(
                    self.project_state.recipes.get(calibration_set.preprocessing_recipe_id))

        dataset_text = "none"
        reference_correction_text = "none"
        if result is not None:
            dataset_text = (self.project_state.data_file_label(result.dataset.dataset_id)
                            if result.dataset.dataset_id in self.project_state.datasets
                            else Path(result.dataset.source_path).name or "none")
            reference_correction_text = describe_reference_correction(result.reference_correction)
            if result.provenance.get("reference_warning"):
                reference_correction_text += f"\nWarning: {result.provenance['reference_warning']}"

        format_text = "-"
        signal_text = "-"
        bands_text = "-"
        if input_contract is not None:
            format_text = f"{input_contract.input_format} | {input_contract.source_modality}"
            signal_text = f"{input_contract.required_signal_unit}, {recipe_text}"
            bands_text = str(input_contract.n_bands)

        map_shape_text = "-"
        map_range_text = "-"
        clipping_text = "-"
        diagnostics_text = "-"
        wavelengths_text = "-"
        if result is not None:
            warning = result.provenance.get("wavelength_warning")
            wavelengths_text = f"Warning: {warning}" if warning else "match the model"
            map_shape_text, map_range_text = self._prediction_map_summary_fields(result)
            if model_record is not None and model_record.model_type == "PLS-DA":
                map_range_text = "classes"
            clipping_text = self._prediction_clipping_summary(result)
            diagnostics_text = self._diagnostics_summary(result)

        status_text = self._prediction_status.text()
        readiness_text = self._readiness_status.text()
        headline = readiness_text
        if self._roi_predictions:
            n_rois = len({roi_id for p in self._roi_predictions for roi_id in p.pixels})
            headline = (f"{n_rois} prediction ROI(s) of {self._roi_scope} with "
                        f"{', '.join(p.limits.model_name for p in self._roi_predictions)} "
                        "(not stored)")
        if result is not None:
            status_text = f"Prediction: {dataset_text} (this session, not stored)"
            readiness_text = "Ready: run another prediction or inspect results."
            headline = f"Map of {dataset_text} with {model_text} (not stored)"

        return {
            "title": "Prediction results",
            "headline": headline,
            "status": status_text,
            "readiness": readiness_text,
            "service": self._service_status.label.text(),
            "prediction": "none" if result is None else f"map of {dataset_text}",
            "rois": "\n".join(self.roi_summary_lines()) or self._roi_note or self._rois_waiting(),
            "model": model_text,
            "dataset": dataset_text,
            "reference_correction": reference_correction_text,
            "target": target_text,
            "format": format_text,
            "signal": signal_text,
            "bands": bands_text,
            "map_shape": map_shape_text,
            "map_range": map_range_text,
            "clipping": clipping_text,
            "diagnostics": diagnostics_text,
            "wavelengths": wavelengths_text,
        }

    def workspace_provenance(self) -> dict[str, str]:
        """Provenance lines for exported prediction plots (Plot panel policy)."""
        provenance = {"project_id": str(self.project_state.project_meta.get("project_id", ""))}
        result = self._resolved_workspace_prediction()
        if result is None:
            return provenance
        run = result.prediction_run
        provenance.update(model_id=run.model_id,
                          input_contract_id=run.input_contract_id,
                          signal_unit=result.reference_correction.output_signal_unit,
                          correction_mode=result.reference_correction.mode,
                          data_file=result.dataset.source_path,
                          predicted_at=str(result.provenance.get("created_at", "")))
        model_record = self.project_state.models.get(run.model_id)
        if model_record is not None and model_record.name:
            provenance["model_name"] = model_record.name
        return provenance

    def workspace_visual_payload(self) -> dict[str, Any] | None:
        """Return one stable visual payload for the selected prediction of this session.

        The returned object is cached so repeated shell refreshes do not rebuild
        identical prediction-map payloads or trigger redundant redraws.
        """
        result = self._resolved_workspace_prediction()
        if result is None:
            self._cached_workspace_visual_token = None
            self._cached_workspace_visual_payload = None
            return None
        run = result.prediction_run
        token = (run.prediction_run_id, self._results_revision, self._display_revision)
        if self._cached_workspace_visual_token == token:
            return self._cached_workspace_visual_payload
        model_record = self.project_state.models.get(run.model_id)
        target_unit = ""
        if model_record is not None:
            calibration_set = self.project_state.calibration_sets.get(model_record.calibration_set_id)
            if calibration_set is not None:
                target = self.project_state.targets.get(calibration_set.target_id)
                if target is not None:
                    target_unit = shown_unit(target.unit)
        payload: dict[str, Any] = {"target_unit": target_unit,
                                   "diagnostics": result.diagnostics or {},
                                   "limit_args": result.limit_args}
        for key in ("output_names", "output_axis", "output_index", "n_outputs"):
            if key in run.artifact_refs:
                payload[key] = run.artifact_refs[key]
        payload.update(_map_previews(result))
        if model_record is not None and model_record.model_type == "PLS-DA":
            classes = _class_layer(payload)
            if classes is not None:
                payload["layers"] = {**payload["layers"], "Class": classes}
        payload.update(self._map_extras(run.model_id, result.dataset.dataset_id))
        self._cached_workspace_visual_token = token
        self._cached_workspace_visual_payload = payload
        return payload

    def _map_extras(self, model_id: str, dataset_id: str) -> dict[str, Any]:
        """Colour range (the calibration values), ROI outlines with their means, removal limit."""
        state = self.project_state
        extras: dict[str, Any] = {}
        dataset = state.datasets.get(dataset_id)
        if dataset is not None:  # shown as the dataset is (display orientation)
            extras["flips"] = (dataset.flip_frames, dataset.flip_rows)
            if dataset.frame_size_mm:
                extras["pixel_size"] = (dataset.frame_size_mm, dataset.row_size_mm)
        run = state.models.get(model_id)
        if run is not None and state.project is not None:
            from .._workflow import Model

            # The values the model was fitted on, not today's: an edited value does not
            # change a fitted model's range (read once per model and session).
            try:
                fitted = Model(state.project, run).calibration_range
            except (KeyError, OSError) as exc:  # a model not (or no longer) in the file
                logger.warning("No calibration range for model '{}': {}", model_id, exc)
                fitted = None
            if fitted is not None:
                extras["colour_range"] = fitted
        means: dict[str, str] = {}
        for prediction, summary in zip(self._roi_predictions, self._roi_summaries, strict=True):
            if prediction.limits.model_id == model_id:
                means = {row.roi_id: (row.assigned_class or "no class") if prediction.limits.classes
                         else f"{row.mean:.3g}" for row in summary.rois}
                if self._exclusion_check.isChecked():
                    extras["grey_removed"] = self._grey_removed.isChecked()
                    extras["removed_limit"] = prediction.limits.dmodx_limit(
                        self._exclusion_level.value())
        from ._project_rois import _short_names

        rois = [roi for roi in state.rois.values()
                if roi.dataset_id == dataset_id and roi.role == "prediction"]
        short = _short_names({roi.roi_id: roi.name for roi in rois}, {})
        extras["show_roi_outlines"] = self.show_roi_outlines
        if self._dim_outside.isChecked() and rois:
            extras["regions"] = [roi.spatial_bounds for roi in rois]
        extras["roi_overlays"] = [
            (roi.spatial_bounds, short[roi.roi_id] if roi.roi_id not in means
             else f"{short[roi.roi_id]}  {means[roi.roi_id]}", short[roi.roi_id])
            for roi in rois]
        return extras

    @staticmethod
    def _prediction_map_summary_fields(result: PredictionResult) -> tuple[str, str]:
        """Map shape and value range of one prediction."""
        refs = result.prediction_run.artifact_refs
        shape = refs.get("spatial_shape", refs.get("spatial_map_shape"))
        shape_text = "-"
        if shape is not None:
            dims = tuple(int(dim) for dim in np.asarray(shape).tolist())
            if len(dims) >= 2:
                shape_text = f"{dims[1]} x {dims[0]}"
        low, high = refs.get("prediction_min"), refs.get("prediction_max")
        range_text = "-" if low is None or high is None else f"{float(low):.4g} .. {float(high):.4g}"
        return shape_text, range_text

    @staticmethod
    def _prediction_clipping_summary(result: PredictionResult) -> str:
        """Return reflectance clipping telemetry of one prediction."""
        artifact_refs = result.prediction_run.artifact_refs
        keys = ("clip_low_count", "clip_high_count", "near_zero_denominator_count")
        if not any(key in artifact_refs for key in keys):
            return "-"
        low = int(artifact_refs.get("clip_low_count", 0) or 0)
        high = int(artifact_refs.get("clip_high_count", 0) or 0)
        near_zero = int(artifact_refs.get("near_zero_denominator_count", 0) or 0)
        if not (low or high or near_zero):
            return "none"
        parts = [f"{count:,} {what}".replace(",", " ") for count, what in (
            (low, "below 1e-6"), (high, "above 1"), (near_zero, "with white ≈ dark"))
            if count]
        return "reflectance clipped: " + ", ".join(parts)

    @staticmethod
    def _diagnostics_summary(result: PredictionResult) -> str:
        """Shares above the 0.95 limits and the mean prediction within and outside them."""
        summary = result.diagnostics
        if not summary:
            return "not available"
        parts = []
        for key, share, name in (("dcrit_095", "share_above_dcrit", "DCrit"),
                                 ("t2_crit_095", "share_above_t2crit", "T²Crit")):
            if summary.get(key) is not None:
                parts.append(f"{100 * float(summary[share]):.2g} % above {name}")
        lines = [", ".join(parts) + " (whole map, background included)"] if parts else []
        inside = summary.get("mean_prediction_within_limits")
        outside = summary.get("mean_prediction_outside_limits")
        means = []
        if inside is not None and np.isfinite(inside):
            means.append(f"{float(inside):.4g} within the limits")
        if outside is not None and np.isfinite(outside):
            means.append(f"{float(outside):.4g} outside")
        if means:
            lines.append("Mean prediction: " + ", ".join(means))
        interval = interval_text(interval_summary(result))
        if interval:
            lines.append(interval[0].upper() + interval[1:])
        return "\n".join(lines) or "-"

    def _invalidate_prediction_workspace_cache(self, *_args) -> None:
        """Drop cached Predict workspace payloads after prediction-state changes."""
        self._cached_workspace_visual_token = None
        self._cached_workspace_visual_payload = None

    def _on_prediction_completed(self, prediction_run_id: str) -> None:
        logger.info("Prediction completed -> {}", prediction_run_id)
        self._selected_prediction_run_id = prediction_run_id
        result = self.project_state.predictions.get(prediction_run_id)
        name = "" if result is None else Path(result.dataset.source_path).name
        self._prediction_status.setText(f"Prediction: {name or prediction_run_id}")
        self._readiness_status.setText("Ready: run another prediction or inspect results.")

    def _result_of_another_project(self, job_path: str | None, what: str, *,
                                   job_project: Any) -> bool:
        """Whether a job of the project at ``job_path`` ended after another project was opened
        here; then its result is dropped with a message (it would show one project's results
        in another). Projects are compared as objects: a new project created at the same
        path is another project."""
        current = self.project_state.project_path
        if job_project is self.project_state.project:
            return False
        msg = ("{} finished for project '{}', but project '{}' is now open. The result is not "
               "shown; predict again in this project.")
        logger.warning(msg, what, job_path, current)
        self._service_status.set_idle("Service: idle")
        QMessageBox.information(self, "Prediction discarded", msg.format(what, job_path, current))
        return True

    def _on_prediction_success(self, result: PredictionResult) -> bool:
        """Show a map prediction; ``False`` when it belongs to a project no longer open."""
        if self._result_of_another_project(self._job_project_path, "Prediction",
                                           job_project=self._job_project):
            return False
        self.project_state.add_prediction(result)
        self._service_status.set_idle(
            f"Service: prediction of {Path(result.dataset.source_path).name} done (not stored)")
        return True

    def _on_prediction_progress(self, event: object) -> None:
        if not isinstance(event, PredictionProgressEvent):
            return
        self._last_prediction_phase = event.phase
        phase = _phase_label(event.phase)
        if event.total > 0 and not event.indeterminate:
            text = f"Service: {phase} {event.completed}/{event.total} {event.unit}".rstrip()
        elif event.total > 0:
            text = f"Service: {phase} {event.completed}/{event.total} {event.unit}".rstrip()
        else:
            text = f"Service: {phase}"
        if event.message:
            text = f"{text} | {event.message}"
        # A bar that fills when the totals are known, busy otherwise.
        self._service_status.set_progress(LoadingProgressEvent(
            text, completed=event.completed, total=event.total,
            indeterminate=event.indeterminate or event.total <= 0))

    def _on_prediction_error(self, title: str, message: str) -> None:
        logger.error(
            "{} during phase '{}': {}",
            title,
            self._last_prediction_phase or "unknown",
            message,
        )
        if "canceled" in message.lower():
            self._service_status.set_idle("Service: prediction canceled")
            self._update_status()
            return
        if self._last_prediction_phase:
            phase = _phase_label(self._last_prediction_phase)
            self._service_status.set_idle(f"Service: failed during {phase}")
        else:
            self._service_status.set_idle("Service: idle")
        self._update_status()
        QMessageBox.warning(self, title, message)

    def _set_busy(self, busy: bool, text: str | None = None) -> None:
        self._btn_predict.setEnabled(not busy)
        self._btn_predict_rois.setEnabled(not busy)
        self._btn_cancel.setEnabled(busy)
        if busy:
            self._service_status.set_busy(text or "Working...")
        elif text is not None:
            self._service_status.set_idle(text)
        else:
            self._service_status.set_idle()

    def _cancel_prediction_clicked(self) -> None:
        if self._job_cancel_event is None:
            return
        self._job_cancel_event.set()
        self._btn_cancel.setEnabled(False)
        self._service_status.set_busy("Service: canceling after current chunk...")

    def running_job(self) -> str | None:
        """What runs that closing the window would stop (a prediction), or ``None``."""
        return None if self._job_cancel_event is None else "A prediction is running"

    def cancel_running_job(self) -> None:
        """Stop the running prediction after its current chunk; nothing is stored."""
        if self._job_cancel_event is not None:
            self._job_cancel_event.set()

    def _clear_job(self) -> None:
        self._job_thread = None
        self._job_worker = None
        self._job_relay = None
        self._job_progress_relay = None
        self._job_cancel_event = None
        self._last_prediction_phase = None
        self._btn_predict.setEnabled(True)
        self._btn_predict_rois.setEnabled(True)
        self._btn_cancel.setEnabled(False)

    def shown_prediction(self) -> PredictionResult | None:
        """The prediction the map shows."""
        return self._resolved_workspace_prediction()

    def _resolved_workspace_prediction(self) -> PredictionResult | None:
        """The selected prediction of this session, or the latest one."""
        predictions = self.project_state.predictions
        selected = self._selected_prediction_run_id
        if selected is not None and selected in predictions:
            return predictions[selected]
        self._selected_prediction_run_id = None
        return predictions[next(reversed(predictions))] if predictions else None


__all__ = ["PredictionMapWidget", "PredictionView", "describe_reference_correction"]

"""What the Spatial Image shows: the false-color image, one band, or a band area.

:class:`SpatialImage` calculates the chosen image (:mod:`enginir._image_maps`) and gives
it to the canvas; :class:`ImageSettings` is its group in the View settings.
"""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QObject, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from .._image_maps import ImageCancelledError, scan_image
from .._logging import get_logger
from .._workflow import _recipe_label
from ..preprocessing import PreprocessingRecipe
from ._canvas import FalseColorCanvas
from ._jobs import start_background_job
from ._state import ViewerState, signal_label
from ._theme import secondary_text_style
from ._ui_helpers import wrap_tooltip

logger = get_logger(__name__)

FALSE_COLOR = "false_color"
BAND = "band"
BAND_AREA = "area"


class SpatialImage(QObject):
    """Keeps the canvas on the chosen image while the settings and the dataset change."""

    #: The note below the choice changed (what is calculated, or why it cannot be shown).
    note_changed = pyqtSignal(str)
    #: Other values are shown (:attr:`values`), or none any more.
    values_changed = pyqtSignal()

    def __init__(self, state: ViewerState, canvas: FalseColorCanvas,
                 parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self._canvas = canvas
        self.kind = FALSE_COLOR
        #: The shown band or band area ``(rows, frames)``; ``None`` for the false colors.
        self.values: np.ndarray | None = None
        self.values_label = ""
        #: The limits of the band area in nm (band numbers without wavelengths).
        self.area = (0.0, 0.0)
        #: Counts the images asked for: an older calculation stops and is not shown.
        self._asked = 0
        self._timer = QTimer(self)  # one image for several changes at once
        self._timer.setSingleShot(True)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._calculate)
        state.units_changed.connect(self._settings_changed)
        state.band_changed.connect(self._band_changed)

    def choose(self, kind: str, area: tuple[float, float] | None = None) -> None:
        """Show another image: ``FALSE_COLOR``, ``BAND`` (the selected one) or ``BAND_AREA``."""
        self.kind = kind
        if area is not None:
            self.area = area
        if kind == FALSE_COLOR:
            self.stop()
            if self.state.has_dataset:
                self._canvas.set_image(self.state.raw_false_colour_rgb(), keep_view=True)
            self._set_values(None)
            self.note_changed.emit("")
        else:
            self._settings_changed()

    def show_dataset(self) -> None:
        """A dataset was loaded: its false-color image at once, then the chosen one."""
        self.stop()
        self._canvas.set_image(self.state.raw_false_colour_rgb())
        self._set_values(None)
        self._settings_changed()

    def stop(self) -> None:
        """Drop the image being calculated."""
        self._timer.stop()
        self._asked += 1

    def _set_values(self, values: np.ndarray | None, label: str = "") -> None:
        if values is not None or self.values is not None:
            self.values, self.values_label = values, label
            self.values_changed.emit()

    def label(self) -> str:
        """What the chosen image shows, e.g. ``"Absorbance at 1210 nm, SNV"``."""
        signal, unit = signal_label(self.state.y_unit), " nm" if self.state.has_wavelengths else ""
        if self.kind == BAND_AREA:
            return f"{signal}, area {self.area[0]:g}–{self.area[1]:g}{unit}"
        where = (f"at {float(self.state.wavelengths[self.state.band]):.0f} nm" if unit
                 else f"in band {self.state.band}")
        recipe = self.state.recipe
        return f"{signal} {where}" + ("" if recipe == PreprocessingRecipe()
                                      else f", {_recipe_label(recipe)}")

    def _settings_changed(self) -> None:
        if self.kind != FALSE_COLOR and self.state.has_dataset:
            self.stop()
            self._timer.start()

    def _band_changed(self, _band: int) -> None:
        if self.kind == BAND:
            self._settings_changed()

    def _calculate(self) -> None:
        state, asked = self.state, self._asked
        recipe, unit = state.recipe, state.y_unit
        reader, label = state.shown_signal().read, self.label()
        n_frames, height, axis = state.n_frames, state.height, state.wavelengths
        band = state.band if self.kind == BAND else None
        area = self.area if self.kind == BAND_AREA else None

        def calculate() -> np.ndarray | None:
            try:
                return scan_image(reader, n_frames, height, axis, band=band, area=area,
                                  recipe=recipe, signal_unit=unit,
                                  cancelled=lambda: self._asked != asked)
            except ImageCancelledError:
                return None

        def show(values: np.ndarray | None) -> None:
            if values is not None and self._asked == asked:
                self._canvas.set_values(values, label)
                self._set_values(values, label)
                self.note_changed.emit("")

        def failed(message: str) -> None:
            if self._asked == asked:
                self._canvas.set_image(state.raw_false_colour_rgb(), keep_view=True)
                self._set_values(None)
                self.note_changed.emit(message)

        self.note_changed.emit("Calculating…")
        start_background_job(owner=self, fn=calculate, on_success=show, on_error=failed,
                             on_finished=lambda: None)


class ImageSettings(QGroupBox):
    """The choice of the image in the View settings."""

    def __init__(self, image: SpatialImage, parent: QWidget | None = None) -> None:
        super().__init__("Image", parent)
        self._image = image
        layout = QVBoxLayout(self)
        layout.setSpacing(2)
        self.kind = QComboBox()
        for text, kind in (("False color", FALSE_COLOR), ("Band", BAND), ("Band area", BAND_AREA)):
            self.kind.addItem(text, kind)
        self.kind.setToolTip(wrap_tooltip(
            "What the Spatial Image shows. Band: the band selected in the spectral profile, in "
            "the chosen signal and preprocessing. Band area: the area of the signal between two "
            "wavelengths above the straight line that joins them, without preprocessing."))
        layout.addWidget(self.kind)
        self._range = QWidget()
        row = QHBoxLayout(self._range)
        row.setContentsMargins(0, 0, 0, 0)
        self.first, self.last = QDoubleSpinBox(), QDoubleSpinBox()
        for text, spin in (("From", self.first), ("to", self.last)):
            spin.setDecimals(0)
            spin.setKeyboardTracking(False)  # the image follows a finished number
            spin.valueChanged.connect(self._choose)
            row.addWidget(QLabel(text))
            row.addWidget(spin, 1)
        layout.addWidget(self._range)
        self._range.hide()
        self._note = QLabel()
        self._note.setWordWrap(True)
        self._note.setStyleSheet(secondary_text_style())
        self._note.hide()
        layout.addWidget(self._note)
        self.kind.currentIndexChanged.connect(self._choose)
        image.note_changed.connect(self._show_note)
        image.state.units_changed.connect(self._fit_limits)

    def _fit_limits(self) -> None:
        """Limits within the axis of the shown dataset; the first time around the selected band."""
        axis = self._image.state.wavelengths
        if not axis.size:
            return
        low, high = float(np.min(axis)), float(np.max(axis))
        values = (self.first.value(), self.last.value())
        if values == (0.0, 0.0):
            middle, half = float(axis[self._image.state.band]), max((high - low) / 20, 3.0)
            values = (middle - half, middle + half)
        for spin, value in zip((self.first, self.last), values):
            spin.blockSignals(True)
            spin.setRange(np.floor(low), np.ceil(high))
            spin.setSuffix(" nm" if self._image.state.has_wavelengths else "")
            spin.setValue(value)
            spin.blockSignals(False)
        self._image.area = (self.first.value(), self.last.value())

    def _choose(self, *_args: object) -> None:
        kind = str(self.kind.currentData())
        self._range.setVisible(kind == BAND_AREA)
        if kind == BAND_AREA:
            self._fit_limits()
        self._image.choose(kind, (self.first.value(), self.last.value()))

    def _show_note(self, text: str) -> None:
        self._note.setText(text)
        self._note.setVisible(bool(text))


__all__ = ["BAND", "BAND_AREA", "FALSE_COLOR", "ImageSettings", "SpatialImage"]

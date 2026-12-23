"""What the Spatial Image shows: the false colors, a band, a band area, the similarity to
an ROI, or a PCA score.

:class:`SpatialImage` calculates the chosen image (:mod:`enginir._image_maps`) and gives
it to the canvas; :class:`ImageSettings` is its group in the View settings.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PyQt6.QtCore import QObject, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .._image_maps import (
    Band,
    BandArea,
    ImageCancelledError,
    PcaScore,
    ScanImage,
    Similarity,
    scan_image,
)
from .._logging import get_logger
from .._workflow import _recipe_label, roi_mean_spectrum
from ..preprocessing import PreprocessingRecipe
from ._canvas import FalseColorCanvas
from ._jobs import start_background_job
from ._state import ProjectState, ViewerState, signal_label
from ._theme import secondary_text_style
from ._ui_helpers import natural_key, wrap_tooltip

logger = get_logger(__name__)

FALSE_COLOR = "false_color"
BAND = "band"
BAND_AREA = "area"
SIMILARITY = "similarity"
PCA_SCORE = "pca"


class SpatialImage(QObject):
    """Keeps the canvas on the chosen image while the settings and the dataset change."""

    #: The note below the choice changed (what is calculated, or why it cannot be shown).
    note_changed = pyqtSignal(str)
    #: Another image is shown (:attr:`shown`), or the false colors.
    values_changed = pyqtSignal()

    def __init__(self, state: ViewerState, project_state: ProjectState,
                 canvas: FalseColorCanvas, shown_dataset_id: Callable[[], str | None],
                 parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self.project_state = project_state
        self._canvas = canvas
        self._shown_dataset_id = shown_dataset_id
        self.kind = FALSE_COLOR
        #: The limits of the band area on the axis of the shown file.
        self.area = (0.0, 0.0)
        #: The ROI whose mean spectrum the pixels are compared with.
        self.roi_id: str | None = None
        #: The PCA's component (from 1), and whether it learns from the dataset's ROIs or
        #: from the whole scan.
        self.component, self.learn_from_rois = 1, True
        #: The shown image, what it is, and what its curve is; ``None`` for the false colors.
        self.shown: ScanImage | None = None
        self.label = self.curve_label = ""
        #: Counts the images asked for: an older calculation stops and is not shown.
        self._asked = 0
        self._timer = QTimer(self)  # one image for several changes at once
        self._timer.setSingleShot(True)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._calculate)
        state.units_changed.connect(self.refresh)
        state.band_changed.connect(self._band_changed)
        project_state.rois_changed.connect(self._rois_changed)

    def choose(self, kind: str) -> None:
        """Show another kind of image, with the settings above."""
        self.kind = kind
        if kind == FALSE_COLOR:
            self.stop()
            self._show_false_colors("")
        else:
            self.refresh()

    def show_dataset(self) -> None:
        """A dataset was loaded: its false-color image at once, then the chosen one."""
        self.stop()
        self._canvas.set_image(self.state.raw_false_colour_rgb())
        self._set_shown(None)
        self.refresh()

    def refresh(self) -> None:
        """Calculate the chosen image again, a moment after the last change."""
        if self.kind != FALSE_COLOR and self.state.has_dataset:
            self.stop()
            self._timer.start()

    def stop(self) -> None:
        """Drop the image being calculated."""
        self._timer.stop()
        self._asked += 1

    def _band_changed(self, _band: int) -> None:
        if self.kind == BAND:
            self.refresh()

    def _rois_changed(self) -> None:
        if self.kind == SIMILARITY or (self.kind == PCA_SCORE and self.learn_from_rois):
            self.refresh()

    def _set_shown(self, image: ScanImage | None, label: str = "", curve_label: str = "") -> None:
        if image is not None or self.shown is not None:
            self.shown, self.label, self.curve_label = image, label, curve_label
            self.values_changed.emit()

    def _show_false_colors(self, note: str) -> None:
        if self.state.has_dataset:
            self._canvas.set_image(self.state.raw_false_colour_rgb(), keep_view=True)
        self._set_shown(None)
        self.note_changed.emit(note)

    def _plan(self) -> tuple[Callable[[], Band | BandArea | Similarity | PcaScore], str, str]:
        """What to calculate (called in the job), its label and that of its curve."""
        state, project = self.state, self.project_state.project
        signal, unit = signal_label(state.y_unit), state.axis.symbol and f" {state.axis.symbol}"
        recipe = "" if state.recipe == PreprocessingRecipe() else f", {_recipe_label(state.recipe)}"
        if self.kind == BAND_AREA:
            area = BandArea(*self.area)
            return lambda: area, f"{signal}, area {area.first:g}–{area.last:g}{unit}", ""
        if self.kind == BAND:
            band = Band(state.band)
            where = (f"at {float(state.wavelengths[state.band]):.0f}{unit}" if unit
                     else f"in band {state.band}")
            return lambda: band, f"{signal} {where}{recipe}", ""
        if self.kind == SIMILARITY:
            roi = self.project_state.rois.get(self.roi_id or "")
            if roi is None or project is None:
                raise ValueError("Choose the ROI to compare the pixels with.")
            signal_unit, axis = state.y_unit, state.axis
            return (lambda: Similarity(roi_mean_spectrum(project, roi, signal_unit, axis)),
                    f"Similarity to {roi.name} ({signal}{recipe})", f"Mean spectrum of {roi.name}")
        shown = self._shown_dataset_id()
        regions = tuple(roi.spatial_bounds for roi in self.project_state.rois.values()
                        if roi.dataset_id == shown) if self.learn_from_rois else ()
        if self.learn_from_rois and not regions:
            raise ValueError("This dataset has no ROIs; choose the whole scan for the PCA.")
        score = PcaScore(self.component, regions)
        return (lambda: score, f"PC {self.component} score ({signal}{recipe})",
                f"PC {self.component} loading")

    def _calculate(self) -> None:
        state, asked = self.state, self._asked
        try:
            what, label, curve_label = self._plan()
        except ValueError as exc:
            self._show_false_colors(str(exc))
            return
        recipe, unit, reader = state.recipe, state.y_unit, state.shown_signal().read
        n_frames, height, axis = state.n_frames, state.height, state.wavelengths

        def calculate() -> ScanImage | None:
            try:
                return scan_image(reader, n_frames, height, axis, what(), recipe=recipe,
                                  signal_unit=unit, cancelled=lambda: self._asked != asked)
            except ImageCancelledError:
                return None

        def show(image: ScanImage | None) -> None:
            if image is None or self._asked != asked:
                return
            self._canvas.set_values(image.values, label, state.sample_frames())
            self._set_shown(image, label, curve_label)
            self.note_changed.emit("" if image.r2x is None else (
                f"PC {self.component} explains {100 * image.r2x:.3g} % of the spectral "
                "variance (R²X)."))

        def failed(message: str) -> None:
            if self._asked == asked:
                self._show_false_colors(message)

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
        for text, kind in (("False color", FALSE_COLOR), ("Band", BAND), ("Band area", BAND_AREA),
                           ("Similarity to ROI", SIMILARITY), ("PCA score", PCA_SCORE)):
            self.kind.addItem(text, kind)
        self.kind.setToolTip(wrap_tooltip(
            "What the Spatial Image shows. Band: the band selected in the spectral profile, in "
            "the chosen signal and preprocessing. Band area: the area of the signal between two "
            "wavelengths above the straight line that joins them, without preprocessing. "
            "Similarity to ROI: how much the shape of a pixel's spectrum is like the mean "
            "spectrum of an ROI, from -1 to 1. PCA score: the pixels' scores of one component "
            "of a PCA."))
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
        self._roi = QComboBox()
        self._roi.setToolTip(wrap_tooltip("Any ROI of the project whose dataset has the same "
                                          "wavelengths, e.g. one of the pure substance"))
        self._roi.currentIndexChanged.connect(self._choose)
        layout.addWidget(self._roi)
        self._pca = QWidget()
        row = QHBoxLayout(self._pca)
        row.setContentsMargins(0, 0, 0, 0)
        self.component = QSpinBox()
        self.component.setRange(1, 10)
        self.component.setPrefix("PC ")
        self.component.valueChanged.connect(self._choose)
        self.learn_from = QComboBox()
        self.learn_from.addItem("of the ROIs", True)
        self.learn_from.addItem("of the whole scan", False)
        self.learn_from.setToolTip(wrap_tooltip(
            "The pixels the PCA learns from: those in the ROIs of this dataset, or all. The ROIs leave out the background, whose "
            "difference to the samples would otherwise fill the first component."))
        self.learn_from.currentIndexChanged.connect(self._choose)
        row.addWidget(self.component)
        row.addWidget(self.learn_from, 1)
        layout.addWidget(self._pca)
        self._settings = {BAND_AREA: self._range, SIMILARITY: self._roi, PCA_SCORE: self._pca}
        for widget in self._settings.values():
            widget.hide()
        self._note = QLabel()
        self._note.setWordWrap(True)
        self._note.setStyleSheet(secondary_text_style())
        self._note.hide()
        layout.addWidget(self._note)
        self.kind.currentIndexChanged.connect(self._choose)
        image.note_changed.connect(self._show_note)
        image.state.units_changed.connect(self._fit_limits)
        image.project_state.rois_changed.connect(self._fill_rois)
        image.project_state.project_loaded.connect(self._fill_rois)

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
            symbol = self._image.state.axis.symbol
            spin.setSuffix(f" {symbol}" if symbol else "")
            spin.setValue(value)
            spin.blockSignals(False)
        self._image.area = (self.first.value(), self.last.value())

    def _fill_rois(self, *_args: object) -> None:
        """The ROIs to choose from; the chosen one stays chosen."""
        state, chosen = self._image.project_state, self._roi.currentData()
        rois = sorted(state.rois.values(), key=lambda roi: natural_key(roi.name))
        self._roi.blockSignals(True)
        self._roi.clear()
        for roi in rois:
            self._roi.addItem(f"{roi.name} ({state.data_file_label(roi.dataset_id)})", roi.roi_id)
        self._roi.setCurrentIndex(max(self._roi.findData(chosen), 0) if rois else -1)
        self._roi.blockSignals(False)
        self._image.roi_id = self._roi.currentData()

    def _choose(self, *_args: object) -> None:
        kind = str(self.kind.currentData())
        for of_kind, widget in self._settings.items():
            widget.setVisible(of_kind == kind)
        self._fit_limits()
        self._image.roi_id = self._roi.currentData()
        self._image.component = self.component.value()
        self._image.learn_from_rois = bool(self.learn_from.currentData())
        self._image.choose(kind)

    def _show_note(self, text: str) -> None:
        self._note.setText(text)
        self._note.setVisible(bool(text))


__all__ = ["BAND", "BAND_AREA", "FALSE_COLOR", "PCA_SCORE", "SIMILARITY", "ImageSettings",
           "SpatialImage"]

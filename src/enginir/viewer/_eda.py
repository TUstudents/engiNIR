"""EDA view widgets for dataset controls, reference correction, and ROI persistence."""

from __future__ import annotations

import pathlib
from collections.abc import Callable, Sequence
from typing import Any, Protocol

import numpy as np
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QFileDialog,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QLabel,
    QMessageBox,
    QRadioButton,
    QSizePolicy,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .._checks import log_and_raise
from .._logging import get_logger
from .._workflow import make_reference_correction, make_roi, resolve_reference_correction, resolve_dataset
from ..io import SpectralData, save_csv
from ..io.project_store import load_project_store, load_roi_spectra_batch
from ..project import ReferenceCorrection, DatasetRecord, TargetDefinition
from ._attachment import confirm_project_dataset_binding
from ._data_helpers import wavelength_axes_match
from ..io import file_format
from ._loading import ViewerBusyContext
from ._modeling import NewROIDialog
from ._grid_settings import load_grid_defaults
from ._project_settings import load_prediction_default, save_prediction_default
from ._roi_grid import RoiGridDialog
from ._preferences import start_folder
from ._state import DEFAULT_SOURCE_MODALITY, ProjectState, ViewerState
from ._theme import secondary_text_style
from ._ui_helpers import PROJECT_OPEN_FILTER, PROJECT_SAVE_FILTER, ask_save_path, wrap_tooltip
from ..project._ids import now_iso

logger = get_logger(__name__)


class _CanvasLike(Protocol):
    roi_draw_finished: Any
    roi_draw_canceled: Any
    roi_selected: Any

    def clear_roi_rects(self) -> None: ...
    def add_roi_rect(self, f0: int, f1: int, r0: int, r1: int, label: str, roi_id: str) -> None: ...
    def enter_roi_draw_mode(self) -> None: ...
    def cancel_roi_draw_mode(self) -> None: ...
    def select_roi(self, roi_id: str | None) -> None: ...
    def set_grid_preview(self, cells: Sequence[Any], skipped: Sequence[Any],
                         outside: Sequence[Any] = ...) -> None: ...
    def clear_grid_preview(self) -> None: ...


class EDAView(QWidget):
    """EDA controls for signal configuration, project files, and ROI drawing."""

    #: Show the ROI table (target values of all ROIs).
    roi_table_requested = pyqtSignal()
    #: Add ROI or Add ROI Grid was pressed with no dataset shown ("add_roi" or
    #: "add_roi_grid"): the window shows one, then starts it.
    dataset_needed = pyqtSignal(str)

    def __init__(
        self,
        viewer_state: ViewerState,
        project_state: ProjectState,
        *,
        canvas: _CanvasLike,
        cube_path_provider: Callable[[], str | None],
        dataset_attached_provider: Callable[[], bool],
        current_target_provider: Callable[[], TargetDefinition | None],
        selected_roi_id_provider: Callable[[], str | None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.state = viewer_state
        self.project_state = project_state
        self._canvas = canvas
        self._cube_path_provider = cube_path_provider
        self._dataset_attached_provider = dataset_attached_provider
        self._current_target_provider = current_target_provider
        self._selected_roi_id_provider = selected_roi_id_provider
        #: Asked before another project replaces the open one; ``False`` keeps it (the
        #: window asks to stop its running fit or prediction).
        self.before_project_change: Callable[[], bool] = lambda: True

        # One column of groups for the Settings dock.
        layout = self._groups = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self._signal_group())
        layout.addWidget(self._filtering_group())
        layout.addWidget(self._normalisation_group())
        layout.addWidget(self._baseline_group())
        layout.addWidget(self._axis_group())
        layout.addWidget(self._roi_group())
        layout.addStretch(1)

        self.project_state.project_loaded.connect(self.refresh_roi_overlays)
        self.project_state.project_loaded.connect(self.refresh_attachment_state)
        self.project_state.rois_changed.connect(self.refresh_roi_overlays)
        self.project_state.rois_changed.connect(self.refresh_attachment_state)
        self._canvas.roi_draw_finished.connect(self._on_canvas_roi_draw_finished)
        self._canvas.roi_draw_canceled.connect(self._on_canvas_roi_draw_canceled)
        self.refresh_attachment_state()

    def add_settings(self, group: QGroupBox, position: int) -> None:
        """Put another group into the settings column."""
        self._groups.insertWidget(position, group)

    def _signal_group(self) -> QGroupBox:
        box = QGroupBox("Signal")
        layout = QVBoxLayout(box)
        layout.setSpacing(2)

        self._rb_dn = QRadioButton("Raw counts (DN)")
        self._rb_ref = QRadioButton("Reflectance")
        self._rb_abs = QRadioButton("Absorbance")
        self._rb_dn.setChecked(True)

        self._signal_bg = QButtonGroup()
        for rb in (self._rb_dn, self._rb_ref, self._rb_abs):
            self._signal_bg.addButton(rb)
            layout.addWidget(rb)

        self._signal_info = QLabel()
        self._signal_info.setStyleSheet(secondary_text_style())
        layout.addWidget(self._signal_info)

        self._signal_bg.buttonClicked.connect(self._on_signal_changed)
        #: The signal the user picked in this window, kept when the shown file changes.
        self.chosen_signal: str | None = None
        self.state.units_changed.connect(self._sync_signal_buttons)
        return box

    def _filtering_group(self) -> QGroupBox:
        box = QGroupBox("Smoothing and derivatives")
        layout = QGridLayout(box)
        layout.setSpacing(2)

        self._rb_filt_none = QRadioButton("None")
        self._rb_filt_sg0 = QRadioButton("SG smooth")
        self._rb_filt_sg1 = QRadioButton("SG 1st derivative")
        self._rb_filt_sg2 = QRadioButton("SG 2nd derivative")
        self._rb_filt_none.setChecked(True)

        self._filt_bg = QButtonGroup()
        for index, rb in enumerate(
            (
                self._rb_filt_none,
                self._rb_filt_sg0,
                self._rb_filt_sg1,
                self._rb_filt_sg2,
            )
        ):
            self._filt_bg.addButton(rb)
            layout.addWidget(rb, index // 2, 2 * (index % 2), 1, 2)

        layout.addWidget(QLabel("Window:"), 2, 0)
        self._spin_win = QSpinBox()
        self._spin_win.setRange(3, 101)
        self._spin_win.setSingleStep(2)
        self._spin_win.setValue(11)
        self._spin_win.setEnabled(False)
        layout.addWidget(self._spin_win, 2, 1)

        layout.addWidget(QLabel("Order:"), 2, 2)
        self._spin_pol = QSpinBox()
        self._spin_pol.setRange(1, 9)
        self._spin_pol.setToolTip("Polynomial order")
        self._spin_pol.setValue(2)
        self._spin_pol.setEnabled(False)
        layout.addWidget(self._spin_pol, 2, 3)

        # Shown when the recipe does not fit the shown dataset (the frame is then drawn
        # without it): a band selection outside its axis, for example.
        self._recipe_problem = QLabel()
        self._recipe_problem.setWordWrap(True)
        self._recipe_problem.setVisible(False)
        layout.addWidget(self._recipe_problem, 3, 0, 1, 4)

        self._filt_bg.buttonClicked.connect(self._on_filter_changed)
        self._spin_win.valueChanged.connect(self.state.set_sg_window)
        self._spin_pol.valueChanged.connect(self.state.set_sg_polyorder)
        self.state.units_changed.connect(self._sync_recipe_limits)
        self.state.frame_changed.connect(self._sync_recipe_limits)
        self._sync_recipe_limits()
        return box

    def _sync_recipe_limits(self, *_args: Any) -> None:
        """Offer Savitzky-Golay windows up to the shown dataset's band count, and say why
        the frame is drawn without the recipe if it does not fit the dataset."""
        n_bands = self.state.n_bands if self.state.has_dataset else 0
        largest = 101 if n_bands < 3 else max(3, min(101, n_bands if n_bands % 2 else n_bands - 1))
        if self._spin_win.maximum() != largest:
            self._spin_win.setMaximum(largest)  # a larger value comes down to it
        if self.state.has_dataset:
            self.state.current_frame_image()  # cached; sets recipe_problem for this recipe
        problem = self.state.recipe_problem if self.state.has_dataset else ""
        self._recipe_problem.setText(f"⚠ Shown without preprocessing: {problem}" if problem else "")
        self._recipe_problem.setVisible(bool(problem))

    def _normalisation_group(self) -> QGroupBox:
        box = QGroupBox("Scatter correction")
        layout = QGridLayout(box)
        layout.setSpacing(2)

        self._cb_snv = QCheckBox("SNV")
        self._cb_msc = QCheckBox("MSC")
        self._cb_emsc = QCheckBox("EMSC")
        for column, check in enumerate((self._cb_snv, self._cb_msc, self._cb_emsc)):
            layout.addWidget(check, 0, column)

        self._cb_snv.toggled.connect(self.state.set_preprocess_snv)
        self._cb_msc.toggled.connect(self.state.set_preprocess_msc)
        self._cb_emsc.toggled.connect(self.state.set_preprocess_emsc)
        return box

    def _baseline_group(self) -> QGroupBox:
        """Detrend, in a group of its own as in the Fit settings."""
        box = QGroupBox("Baseline")
        layout = QGridLayout(box)
        layout.setSpacing(2)
        self._cb_det = QCheckBox("Detrend")
        self._spin_det = QSpinBox()
        self._spin_det.setRange(1, 5)
        self._spin_det.setToolTip("Polynomial order")
        self._spin_det.setValue(1)
        self._spin_det.setEnabled(False)
        layout.addWidget(self._cb_det, 0, 0)
        layout.addWidget(QLabel("Order:"), 0, 1)
        layout.addWidget(self._spin_det, 0, 2)
        layout.setColumnStretch(2, 1)
        self._cb_det.toggled.connect(self._on_detrend_toggled)
        self._spin_det.valueChanged.connect(self.state.set_detrend_order)
        return box

    def _axis_group(self) -> QGroupBox:
        box = QGroupBox("Axis")
        layout = QGridLayout(box)
        layout.setSpacing(2)

        layout.addWidget(QLabel("Spectral:"), 0, 0)
        self._rb_nm = QRadioButton("nm")
        self._rb_band = QRadioButton("band")
        self._rb_nm.setChecked(True)
        self._spectral_bg = QButtonGroup()
        self._spectral_bg.addButton(self._rb_nm)
        self._spectral_bg.addButton(self._rb_band)
        layout.addWidget(self._rb_nm, 0, 1)
        layout.addWidget(self._rb_band, 0, 2)

        layout.addWidget(QLabel("Spatial:"), 1, 0)
        self._rb_px = QRadioButton("pixel")
        self._rb_mm = QRadioButton("mm")
        self._rb_px.setChecked(True)
        self._spatial_bg = QButtonGroup()
        self._spatial_bg.addButton(self._rb_px)
        self._spatial_bg.addButton(self._rb_mm)
        layout.addWidget(self._rb_px, 1, 1)
        layout.addWidget(self._rb_mm, 1, 2)

        #: Size of a pixel in mm: from frame to frame, and from row to row.
        self._pixel_spins = (QDoubleSpinBox(), QDoubleSpinBox())
        for row, (text, spin, tip) in enumerate(zip(
                ("Frame size:", "Row size:"), self._pixel_spins,
                ("Distance from frame to frame, along the scan: the belt speed over the frame "
                 "rate.", "Distance from row to row, across the scan: the width seen by the "
                 "camera over its number of rows.")), start=2):
            layout.addWidget(QLabel(text), row, 0)
            spin.setRange(0.0001, 100.0)
            spin.setSingleStep(0.01)
            spin.setDecimals(4)
            spin.setSuffix(" mm")
            spin.setValue(1.0)
            spin.setKeyboardTracking(False)  # stored once the number is finished
            spin.setEnabled(False)
            spin.setToolTip(wrap_tooltip(f"{tip} The images show true proportions; the size is "
                                         "stored with the dataset."))
            spin.valueChanged.connect(self._on_pixel_size_changed)
            layout.addWidget(spin, row, 1, 1, 2)
        #: The dataset and size last taken over (:meth:`follow_pixel_size`).
        self._followed_size: tuple[str, float, float] | None = None

        self._spectral_bg.buttonClicked.connect(self._on_spectral_axis_changed)
        self.state.units_changed.connect(self._sync_spectral_axis)
        self._sync_spectral_axis()
        self._spatial_bg.buttonClicked.connect(self._on_spatial_axis_changed)
        return box

    def _roi_group(self) -> QGroupBox:
        box = QGroupBox("ROI")
        outer = QVBoxLayout(box)
        outer.setSpacing(2)
        buttons = QGridLayout()
        buttons.setSpacing(4)
        outer.addLayout(buttons)

        def place(widget: QWidget) -> None:
            """The ROI buttons two per row."""
            index = buttons.count()
            widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            buttons.addWidget(widget, index // 2, index % 2)

        self._btn_roi_training = QToolButton()
        self._btn_roi_training.setText("Add ROI")
        self._btn_roi_training.setCheckable(True)
        self._btn_roi_training.toggled.connect(self._on_add_roi_toggled)
        place(self._btn_roi_training)

        self._btn_roi_grid = QToolButton()
        self._btn_roi_grid.setText("Add ROI Grid")
        self._btn_roi_grid.setToolTip(wrap_tooltip("Lay out a tray of equal ROIs by number, size, origin "
                                      "and spacing (defaults in ROI > ROI Grid Defaults)"))
        self._btn_roi_grid.clicked.connect(self.open_roi_grid_dialog)
        place(self._btn_roi_grid)

        self._btn_roi_delete = QToolButton()
        self._btn_roi_delete.setText("Delete ROI")
        self._btn_roi_delete.clicked.connect(self._delete_roi_btn_clicked)
        place(self._btn_roi_delete)

        btn_table = QToolButton()
        btn_table.setText("ROI Table")
        btn_table.setToolTip(wrap_tooltip("Target values of all ROIs of the project"))
        btn_table.clicked.connect(self.roi_table_requested.emit)
        place(btn_table)

        btn_export = QToolButton()
        btn_export.setText("Export ROI Spectra (CSV)...")
        btn_export.clicked.connect(self.export_csv_btn_clicked)
        btn_export.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        buttons.addWidget(btn_export, buttons.rowCount(), 0, 1, 2)  # its text needs both columns

        self._roi_hint_label = QLabel()
        self._roi_hint_label.setStyleSheet(secondary_text_style())
        self._roi_hint_label.setWordWrap(True)
        outer.addWidget(self._roi_hint_label)
        return box

    def _signal_buttons(self) -> dict[str, QRadioButton]:
        return {"DN": self._rb_dn, "Reflectance": self._rb_ref, "Absorbance": self._rb_abs}

    def _on_signal_changed(self, button) -> None:
        unit = next((u for u, rb in self._signal_buttons().items() if rb is button), "DN")
        self.chosen_signal = unit
        self.state.set_y_unit(unit)

    def _sync_signal_buttons(self) -> None:
        """Check the button of the signal in use, which may also be set by the shown data file."""
        state = self.state
        button = self._signal_buttons().get(state.y_unit)
        if button is not None and not button.isChecked():
            button.setChecked(True)
        if state.y_unit == "DN" or state.calibrated:
            msg = ""
        elif not state.has_dataset:
            msg = "each ROI with its own reference correction"
        elif state.dark_ref is not None and state.white_ref is not None:
            msg = "from the dark/white references"
        else:
            msg = f"levels: black={state.black_level:g}  white={state.white_level:g}"
        share = None if state.y_unit == "DN" else state.reflectance_clip_share()
        if share is not None and share >= 0.001:
            msg += (f"\n⚠ {share:.1%} of the values are above white and clipped to "
                    "reflectance 1; check the white reference").replace("%", " %", 1)
            self._signal_info.setToolTip(wrap_tooltip("Values above the white reference become reflectance "
                                         "1 (absorbance 0); many of them point to a white "
                                         "reference that is too dark or saturated pixels."))
        self._signal_info.setWordWrap(True)
        self._signal_info.setText(msg)

    def set_signal_choices(self, units: tuple[str, ...]) -> None:
        """Enable only the signals the shown data file can give (see ``viewable_signal_units``)."""
        reasons = {"DN": "Already corrected data hold no raw counts (DN).",
                   "Reflectance": "This dataset has no reference correction (raw counts, "
                                  "no references or detector levels).",
                   "Absorbance": "This dataset has no reference correction (raw counts, "
                                 "no references or detector levels)."}
        for unit, button in self._signal_buttons().items():
            button.setEnabled(unit in units)
            button.setToolTip(wrap_tooltip("" if unit in units else reasons[unit]))

    def _on_filter_changed(self, button) -> None:
        mode_map = {
            self._rb_filt_none: "none",
            self._rb_filt_sg0: "sg_smooth",
            self._rb_filt_sg1: "sg_d1",
            self._rb_filt_sg2: "sg_d2",
        }
        mode = mode_map.get(button, "none")
        sg_active = mode != "none"
        self._spin_win.setEnabled(sg_active)
        self._spin_pol.setEnabled(sg_active)
        self.state.set_preprocess_filter(mode)

    def _on_detrend_toggled(self, checked: bool) -> None:
        self._spin_det.setEnabled(checked)
        self.state.set_preprocess_detrend(checked)

    def _sync_spectral_axis(self, *_args: Any) -> None:
        """Check the axis that is drawn: a file without wavelengths offers band numbers
        only; the next one with wavelengths is drawn as chosen again."""
        has = self.state.has_wavelengths
        self._rb_nm.setEnabled(has)
        self._rb_nm.setToolTip(wrap_tooltip("" if has else "This file has no wavelengths; bands are "
                               "numbered from 0."))
        nm = has and self.state.x_spectral_unit == "nm"
        (self._rb_nm if nm else self._rb_band).setChecked(True)

    def _on_spectral_axis_changed(self, button) -> None:
        unit = "nm" if button is self._rb_nm else "band"
        self.state.set_x_spectral_unit(unit)

    def _on_spatial_axis_changed(self, button) -> None:
        self._use_mm(button is self._rb_mm)

    def _use_mm(self, mm: bool) -> None:
        (self._rb_mm if mm else self._rb_px).setChecked(True)
        for spin in self._pixel_spins:
            spin.setEnabled(mm)
        self.state.set_x_spatial_unit("mm" if mm else "pixel")

    def _on_pixel_size_changed(self, *_args: Any) -> None:
        """Show the entered size and keep it with the shown dataset."""
        size = (self._pixel_spins[0].value(), self._pixel_spins[1].value())
        self.state.set_pixel_size_mm(*size)
        dataset_id = self.shown_dataset_id()
        if dataset_id is not None:
            self._followed_size = (dataset_id, *size)
            self.project_state.set_dataset_pixel_size(dataset_id, *size)

    def follow_pixel_size(self) -> None:
        """Show a dataset that has a pixel size in mm with it; one without keeps the entries.

        Only when the dataset or its size is another one, so "pixel" stays chosen.
        """
        dataset = self.project_state.datasets.get(self.shown_dataset_id() or "")
        if dataset is None:
            return
        size = (dataset.frame_size_mm, dataset.row_size_mm)
        followed = (dataset.dataset_id, *size)
        if followed == self._followed_size:
            return
        self._followed_size = followed
        if not all(size):
            return
        for spin, value in zip(self._pixel_spins, size):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        self.state.set_pixel_size_mm(*size)
        self._use_mm(True)

    def export_csv_btn_clicked(self) -> None:
        path = ask_save_path(self, "Export ROI spectra (CSV)", "CSV (*.csv)", ".csv")
        if not path:
            return
        try:
            self.export_csv(path)
        except ValueError as exc:
            message = str(exc)
            if message == "No ROIs defined yet.":
                QMessageBox.information(self, "Export ROI spectra", message)
                return
            QMessageBox.warning(self, "Export of ROI spectra failed", message)

    def export_csv(self, path: str) -> None:
        if self.project_state.project_path is None:
            log_and_raise("Open a project before exporting CSV.")
        rois = list(self.project_state.rois.values())
        if not rois:
            log_and_raise("No ROIs defined yet.")
        wavelengths = np.asarray(rois[0].wavelengths, dtype=np.float32)
        for roi in rois:
            roi_wavelengths = np.asarray(roi.wavelengths, dtype=np.float32)
            if not wavelength_axes_match(roi_wavelengths, wavelengths):
                log_and_raise(
                    "Export csv requires all persisted ROIs to share the same wavelength axis.",
                )

        spectra_by_key = load_roi_spectra_batch(
            self.project_state.project_path,
            [roi.spectra_storage_key for roi in rois],
        )
        total_rows = sum(
            int(np.asarray(spectra_by_key[roi.spectra_storage_key]).shape[0]) for roi in rois
        )
        X = np.empty((total_rows, int(wavelengths.shape[0])), dtype=np.float64)
        ids: list[str] = []
        names: list[str] = []
        files: list[str] = []
        start = 0
        for roi in rois:
            spectra = np.asarray(spectra_by_key[roi.spectra_storage_key], dtype=np.float64)
            stop = start + spectra.shape[0]
            X[start:stop] = spectra
            n = spectra.shape[0]
            # The id identifies the ROI; name and data file are labels (they may repeat).
            ids.extend([roi.roi_id] * n)
            names.extend([roi.name] * n)
            files.extend([self.project_state.data_file_label(roi.dataset_id)] * n)
            start = stop
        save_csv(path, X, wavelengths, sample_names=ids,
                 columns={"roi_name": names, "data_file": files})

    def new_project_btn_clicked(self) -> None:
        # The dialog (or ask_save_path, for an added extension) confirms replacing a file.
        path = ask_save_path(self, "New Project", PROJECT_SAVE_FILTER, ".h5", (".hdf5",),
                             directory=start_folder("project"))
        if not path or not self.before_project_change():
            return
        try:
            self.project_state.new_project(path)
        except OSError as exc:
            # The store logged the reason; the open project, if any, stays active.
            QMessageBox.warning(self, "Cannot create project", str(exc))
            return
        self._set_project_active()

    def open_project_btn_clicked(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open project", start_folder("project"),
                                              PROJECT_OPEN_FILTER)
        if not path:
            return
        self.open_project_btn_clicked_with_path(path)

    def open_project_btn_clicked_with_path(self, path: str) -> None:
        if not self.before_project_change():
            return
        cube_path = self._cube_path_provider() if self._dataset_attached_provider() else None
        busy = ViewerBusyContext(f"Opening project: {path}")
        busy.begin()
        try:
            store = load_project_store(path)
        except (ValueError, OSError) as exc:
            busy.end()
            logger.error("Invalid project file '{}': {}", path, exc)
            QMessageBox.warning(self, "Invalid project file", str(exc))
            return
        finally:
            busy.end()
        try:
            if not confirm_project_dataset_binding(
                self,
                project_path=path,
                store=store,
                dataset_path=cube_path,
                source_format=None if not cube_path else file_format(cube_path),
                source_modality=str(self.state.meta.get("source_modality") or DEFAULT_SOURCE_MODALITY),
                cube_shape=(
                    int(self.state.cube.shape[0]),
                    int(self.state.cube.shape[1]),
                    int(self.state.cube.shape[2]),
                ),
                wavelengths=self.state.wavelengths,
            ):
                return
            self.project_state.open_project(path, store=store)
        except ValueError as exc:
            logger.error("Invalid project file '{}': {}", path, exc)
            QMessageBox.warning(self, "Invalid project file", str(exc))
            return
        self._set_project_active()

    def _set_project_active(self) -> None:
        self.refresh_attachment_state()

    def refresh_attachment_state(self) -> None:
        project_open = self.project_state.project_path is not None
        dataset_attached = self._dataset_attached_provider()
        selected_roi_id = self._selected_roi_id_provider()
        # Also without a shown image: pressing them shows a dataset first.
        self._btn_roi_training.setEnabled(project_open)
        self._btn_roi_grid.setEnabled(project_open)
        self._btn_roi_delete.setEnabled(project_open and selected_roi_id is not None)
        tooltip = ""
        hint = "Open or create a project to draw ROIs."
        if project_open and not dataset_attached:
            tooltip = "Shows a dataset of the project, then draws an ROI on it."
            hint = "Add ROI and Add ROI Grid show a dataset of the project first."
        elif project_open and dataset_attached:
            if selected_roi_id is not None:
                roi = self.project_state.rois.get(selected_roi_id)
                roi_name = roi.name if roi is not None and roi.name else selected_roi_id
                hint = f"Selected ROI: {roi_name}. Delete ROI removes it from the project."
            else:
                hint = "Click an ROI to inspect it, or Add ROI to draw one on Spatial Image."
        self._btn_roi_training.setToolTip(wrap_tooltip(tooltip))
        self._roi_hint_label.setText(hint)

    def refresh_roi_overlays(self) -> None:
        """Draw the ROIs of the shown data file only (attachment contract).

        ROIs of the project's other data files have no place on this image.
        """
        self._canvas.clear_roi_rects()
        dataset_id = self.shown_dataset_id()
        if dataset_id is not None:
            for roi in self.project_state.rois.values():
                if roi.dataset_id != dataset_id:
                    continue
                f0, f1, r0, r1 = roi.spatial_bounds
                self._canvas.add_roi_rect(f0, f1, r0, r1, roi.name, roi.roi_id)

    def shown_dataset_id(self) -> str | None:
        """The project dataset of the shown data file, or ``None`` if it is not registered."""
        cube_path = self._cube_path_provider()
        if not cube_path or not self._dataset_attached_provider():
            return None
        return self.project_state.dataset_id_of(cube_path)

    def _on_add_roi_toggled(self, enabled: bool) -> None:
        if enabled and not self._dataset_attached_provider():
            self._set_add_roi_checked(False)
            self.dataset_needed.emit("add_roi")
            return
        if enabled:
            self._canvas.enter_roi_draw_mode()
            self._roi_hint_label.setText("Drag on Spatial Image to define an ROI. Esc cancels.")
            return
        self._canvas.cancel_roi_draw_mode()
        self.refresh_attachment_state()

    def _set_add_roi_checked(self, checked: bool) -> None:
        self._btn_roi_training.blockSignals(True)
        self._btn_roi_training.setChecked(checked)
        self._btn_roi_training.blockSignals(False)

    def _on_canvas_roi_draw_finished(self, f0: int, f1: int, r0: int, r1: int) -> None:
        self._set_add_roi_checked(False)
        self.refresh_attachment_state()
        self.on_training_roi_selected(f0, f1, r0, r1)

    def _on_canvas_roi_draw_canceled(self) -> None:
        self._set_add_roi_checked(False)
        self.refresh_attachment_state()

    def open_roi_grid_dialog(self) -> None:
        """Lay out an ROI grid on the shown image and store its ROIs, all or none.

        The dialog starts from ROI > ROI Grid Defaults every time; its
        changes apply to this grid only (ROI/target contract).
        """
        if self.project_state.project_path is None:
            QMessageBox.warning(self, "No project", "Open a project to add ROIs.")
            return
        if not self._dataset_attached_provider():
            self.dataset_needed.emit("add_roi_grid")  # the window shows one first
            return
        cube_path = self._cube_path_provider() or ""
        n_frames, height = (int(n) for n in self.state.cube.shape[:2])
        dataset = self.project_state.datasets.get(self.shown_dataset_id() or "")
        dialog = RoiGridDialog((n_frames, height), file=pathlib.Path(cube_path).stem,
                               name="" if dataset is None else dataset.label,
                               folder=pathlib.Path(cube_path).parent.name,
                               flip_frames=dataset is not None and dataset.flip_frames,
                               flip_rows=dataset is not None and dataset.flip_rows,
                               defaults=load_grid_defaults(),
                               taken_names={roi.name
                                            for roi in self.project_state.rois.values()},
                               prediction=load_prediction_default(cube_path),
                               parent=self.window())
        dialog.preview_changed.connect(self._canvas.set_grid_preview)
        dialog.redraw_preview()  # the image shows the grid before any change
        try:
            accepted = dialog.exec() == QDialog.DialogCode.Accepted
            cells = list(dialog.cells)
            job = dialog.job
        finally:
            self._canvas.clear_grid_preview()
            dialog.deleteLater()
        if not accepted or not cells:
            return
        save_prediction_default(cube_path, job == "prediction")
        try:
            context = self._ensure_current_dataset_context()
        except Exception as exc:
            logger.error("Dataset context error while creating an ROI grid: {}", exc)
            QMessageBox.warning(self, "Dataset context error", str(exc))
            return
        if context is None:
            return
        dataset, reference_correction = context
        try:
            built = [make_roi(dataset, reference_correction, name=cell.name, frames=cell.frames,
                              rows=cell.rows,
                              pixels=self.state.cube[cell.frames[0]:cell.frames[1] + 1],
                              preview_recipe=self.state.recipe, grid_cell=cell, job=job)
                     for cell in cells]
        except (OSError, ValueError, KeyError) as exc:
            logger.error("ROI grid not stored: {}", exc)
            QMessageBox.warning(self.window(), "ROI grid not stored", str(exc))
            return

        def failed(message: str) -> None:
            logger.error("ROI grid not stored: {}", message)
            QMessageBox.warning(self.window(), "ROI grid not stored", message)

        # Seconds per ROI on a network drive: written in a job.
        self.project_state.write_in_background(
            window=self.window(), text=f"Storing {len(built)} ROIs in the project…",
            write=lambda: self.project_state.add_rois(built),
            on_done=lambda _result: self._canvas.select_roi(built[0][0].roi_id),
            on_error=failed)

    def _delete_roi_btn_clicked(self) -> None:
        roi_id = self._selected_roi_id_provider()
        if self.project_state.project_path is None or roi_id is None:
            return
        name = roi_id
        roi = self.project_state.rois.get(roi_id)
        if roi is not None and roi.name:
            name = roi.name
        message = f"Delete ROI '{name}'?"
        affected_sample_set_ids = self.project_state.sample_sets_referencing_roi(roi_id)
        if affected_sample_set_ids:
            runs = self.project_state.model_runs
            models = [f"'{runs[run_id].name or runs[run_id].model_type + ' model'}'"
                      for run_id in self.project_state.model_runs_for_sample_sets(
                          affected_sample_set_ids)]
            shown = ", ".join(models[:5]) + (
                f" and {len(models) - 5} more" if len(models) > 5 else "")
            n_sets = len(affected_sample_set_ids)
            message += (f"\n\nIt is used by {n_sets} calibration set{'' if n_sets == 1 else 's'}"
                        + (f" and by the model{'' if len(models) == 1 else 's'} {shown}. Saved models "
                           "still predict, but cannot be refitted without this ROI."
                           if models else ", which cannot be fitted without this ROI."))
        result = QMessageBox.question(
            self,
            "Delete ROI",
            message,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
        )
        if result != QMessageBox.StandardButton.Yes:
            return
        self.project_state.remove_roi(roi_id)

    def on_training_roi_selected(self, f0: int, f1: int, r0: int, r1: int) -> None:
        if self.project_state.project_path is None:
            QMessageBox.warning(
                self,
                "No project open",
                "No project open. Use File > New Project or File > Open Project first.",
            )
            return
        if not self._dataset_attached_provider():
            QMessageBox.warning(
                self,
                "No dataset attached",
                "Attach a real dataset to this project before drawing ROIs.",
            )
            return
        try:
            context = self._ensure_current_dataset_context()
        except Exception as exc:
            logger.error("Dataset context error while creating ROI: {}", exc)
            QMessageBox.warning(self, "Dataset context error", str(exc))
            return
        if context is None:  # the user declined a reference correction change
            return
        dataset, reference_correction = context

        dlg = NewROIDialog(
            f0,
            f1,
            r0,
            r1,
            self.state,
            self._current_target_provider(),
            parent=self,
            prediction=load_prediction_default(self._cube_path_provider() or ""),
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        save_prediction_default(self._cube_path_provider() or "", dlg.job == "prediction")

        left, right, top, bottom = self.state._normalized_roi_bounds(f0, f1, r0, r1)
        roi, spectra, refs = make_roi(
            dataset, reference_correction, name=dlg.roi_name, frames=(left, right), rows=(top, bottom),
            pixels=self.state.cube[left:right + 1], preview_recipe=self.state.recipe,
            job=dlg.job)
        target_value = dlg.target_value

        def stored(_result: Any) -> None:
            self._canvas.select_roi(roi.roi_id)
            self._canvas.roi_selected.emit(roi.roi_id)
            current_target = self._current_target_provider()
            if current_target is not None and target_value is not None:
                from ..project import TargetAssignment

                self.project_state.assign_target_to_roi(
                    TargetAssignment(
                        roi_id=roi.roi_id,
                        target_id=current_target.target_id,
                        value=target_value,
                        assigned_at=now_iso(),
                    )
                )

        def failed(message: str) -> None:
            logger.error("ROI not stored: {}", message)
            QMessageBox.warning(self.window(), "ROI not stored", message)

        # Seconds on a network drive: written in a job.
        self.project_state.write_in_background(
            window=self.window(), text=f"Storing ROI '{roi.name}' in the project…",
            write=lambda: self.project_state.add_roi(
                roi, spectra, dark_ref_spectra=None if refs is None else refs[0],
                white_ref_spectra=None if refs is None else refs[1]),
            on_done=stored, on_error=failed)

    def _ensure_current_dataset_context(self) -> tuple[DatasetRecord, ReferenceCorrection] | None:
        """Register the attached dataset and its current reference correction (or reuse them).

        ``None`` when the user declines replacing the reference correction of a data file
        that has ROIs (dataset-reference-correction contract).
        """
        cube_path = self._cube_path_provider()
        if not self._dataset_attached_provider() or not cube_path:
            log_and_raise("A real dataset must be attached before creating project-backed ROIs.")
        state, project_state = self.state, self.project_state
        dataset, is_new = resolve_dataset(
            project_state.datasets, cube_path, SpectralData(state.cube, state.wavelengths, state.meta),
            project_path=project_state.project_path)
        active = None if is_new else project_state.active_reference_correction(dataset.dataset_id)
        if active is not None and _shows_reference_correction(state, active):
            # The image shows the data file's own reference correction (restored when it was
            # shown): keep it, with its reference sources. The signal unit in
            # Explore is only a preview and does not replace it.
            return dataset, active
        has_refs = state.dark_ref is not None and state.white_ref is not None
        candidate = make_reference_correction(
            dataset, unit=str(state.y_unit_effective), already_corrected=state.calibrated,
            dark=state.dark_ref if has_refs else None, white=state.white_ref if has_refs else None,
            black_level=state.black_level, white_level=state.white_level)
        reference_correction, is_new_reference_correction = resolve_reference_correction(dataset, project_state.reference_corrections,
                                                              candidate)
        if active is not None and reference_correction.reference_correction_id != active.reference_correction_id:
            n_rois = sum(roi.dataset_id == dataset.dataset_id for roi in project_state.rois.values())
            if n_rois and QMessageBox.question(
                    self, "New reference correction",
                    f"The image uses other references or levels than the reference correction of "
                    f"{self.project_state.data_file_label(dataset.dataset_id)}. New ROIs will "
                    "use them; the "
                    f"{n_rois} ROI(s) drawn before keep their own reference correction. Continue?",
            ) != QMessageBox.StandardButton.Yes:
                logger.info("ROI not created: new reference correction of {} declined",
                            dataset.source_path)
                return None
        if is_new:
            project_state.register_dataset(dataset)
        if is_new_reference_correction or active is None or reference_correction.reference_correction_id != \
                active.reference_correction_id:
            project_state.set_active_reference_correction(reference_correction)
        return project_state.datasets[dataset.dataset_id], reference_correction


def _shows_reference_correction(state: ViewerState, reference_correction: ReferenceCorrection) -> bool:
    """Whether the viewer converts with exactly the reference context of ``reference_correction``."""
    if reference_correction.mode == "already_corrected":
        return bool(state.calibrated)
    has_refs = state.dark_ref is not None and state.white_ref is not None
    if reference_correction.dark_ref_data is not None and reference_correction.white_ref_data is not None:
        return has_refs and np.array_equal(
            np.asarray(state.dark_ref, dtype=np.float32), reference_correction.dark_ref_data
        ) and np.array_equal(np.asarray(state.white_ref, dtype=np.float32),
                             reference_correction.white_ref_data)
    if reference_correction.black_level is not None and reference_correction.white_level is not None:
        return not has_refs and float(state.black_level) == float(reference_correction.black_level) \
            and float(state.white_level) == float(reference_correction.white_level)
    return not has_refs and state.y_unit_effective == "DN"  # raw_dn


__all__ = ["EDAView"]

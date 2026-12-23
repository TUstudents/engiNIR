"""Modeling view widgets for target editing and model workflows."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import fields, replace
from types import SimpleNamespace
from typing import Any

import numpy as np
from PyQt6.QtCore import QRegularExpression, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QRegularExpressionValidator
from PyQt6.QtWidgets import (
    QCheckBox,
    QMenu,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .._axis import SpectralAxis, convert_range
from .._checks import log_and_raise
from .._logging import get_logger
from ..io.project_store import load_model_artifact_refs
from .._workflow import (
    ComputedFit,
    Model,
    preview_calibration_set,
    recipe_id_for,
    resolve_calibration_set,
    resolve_input_contract,
    training_input_contract,
    training_input_contract_problem,
)
from ..modeling import fold_warning_text, stored_hyperparameters
from ..preprocessing import PreprocessingRecipe
from ..preprocessing.recipe import format_ranges, parse_ranges
from ..project import (
    FitSpec,
    ModelRecord,
    CalibrationSet,
    InputContract,
    TargetDefinition,
)
from ._band_ranges import (
    WATER_BANDS,
    BandRangeDialog,
    BandSource,
    ProposalRun,
    ProposeBandsDialog,
)
from ._jobs import BusyStatusWidget, BackgroundWorker, start_background_job
from ._state import ProjectState, signal_label, ViewerState
from ._theme import secondary_text_style
from ._ui_helpers import (CollapsibleSection, FlowLayout, IntegerSpin, NumberSpin,
                          recipe_text, with_unit, wrap_tooltip)
from ..project._ids import now_iso
from ..project._models import MODEL_TYPE_NAMES
from ..validation.outliers import LIMIT_LEVEL

logger = get_logger(__name__)


def _finite_float_from_text(text: str) -> float | None:
    """Return one finite float from dialog text, or ``None`` when invalid."""
    try:
        value = float(text)
    except ValueError:
        return None
    if not np.isfinite(value):
        return None
    return value


class NewROIDialog(QDialog):
    """Dialog for naming a new calibration ROI and optionally assigning one target value."""

    def __init__(
        self,
        f0: int,
        f1: int,
        r0: int,
        r1: int,
        viewer_state: ViewerState,
        selected_target: TargetDefinition | None,
        parent: QWidget | None = None,
        *,
        prediction: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("New ROI")
        self._selected_target = selected_target

        n_pixels = (f1 - f0 + 1) * (r1 - r0 + 1)
        layout = QFormLayout(self)

        self._name_edit = QLineEdit()
        layout.addRow("Name:", self._name_edit)

        self._target_value_edit: QLineEdit | None = None
        self._class_combo: QComboBox | None = None
        if selected_target is not None and selected_target.is_class:
            self._class_combo = QComboBox()
            self._class_combo.addItems(["", *(selected_target.classes or [])])
            layout.addRow(f"{selected_target.name}:", self._class_combo)
        elif selected_target is not None:
            self._target_value_edit = QLineEdit()
            self._target_value_edit.setPlaceholderText("leave blank = unlabelled")
            layout.addRow(f"{selected_target.name}:", self._target_value_edit)
        else:
            layout.addRow("Target:", QLabel("none selected"))

        layout.addRow("Pixels:", QLabel(str(n_pixels)))

        s = viewer_state
        layout.addRow("Signal:", QLabel(signal_label(s.y_unit)))

        filt = s.preprocess_filter
        if filt != "none":
            filt = f"{filt}  w={s.sg_window}  p={s.sg_polyorder}"
        layout.addRow("Smoothing and derivatives:", QLabel(filt))

        norm_parts = []
        if s.preprocess_snv:
            norm_parts.append("SNV")
        if s.preprocess_msc:
            norm_parts.append("MSC")
        if s.preprocess_emsc:
            norm_parts.append("EMSC")
        layout.addRow("Scatter correction:", QLabel(", ".join(norm_parts) or "none"))
        layout.addRow("Baseline:", QLabel(f"Detrend (order {s.detrend_order})"
                                          if s.preprocess_detrend else "none"))
        from ._roi_grid import prediction_only_check

        self.prediction_check = prediction_only_check(prediction)
        layout.addRow(self.prediction_check)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def _on_accept(self) -> None:
        name = self._name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "Validation", "Name cannot be empty.")
            return
        target_text = ""
        if self._target_value_edit is not None:
            target_text = self._target_value_edit.text().strip()
        if target_text:
            if _finite_float_from_text(target_text) is None:
                label = self._selected_target.name if self._selected_target is not None else "Value"
                QMessageBox.warning(
                    self,
                    "Validation",
                    f"'{target_text}' is not a finite numeric value for {label}.",
                )
                return
        self.accept()

    @property
    def roi_name(self) -> str:
        return self._name_edit.text().strip()

    @property
    def role(self) -> str:
        """``"prediction"`` when Prediction only is ticked, else ``"calibration"``."""
        return "prediction" if self.prediction_check.isChecked() else "calibration"

    @property
    def target_value(self) -> float | None:
        """The value entered for the new ROI, for a class its position; ``None`` without one."""
        if self._class_combo is not None:
            position = self._class_combo.currentIndex() - 1
            return None if position < 0 else float(position)
        if self._target_value_edit is None:
            return None
        text = self._target_value_edit.text().strip()
        if not text:
            return None
        value = _finite_float_from_text(text)
        if value is None:
            log_and_raise("NewROIDialog target_value requires finite numeric text")
        return value


#: Units offered for a new target; any other text can be typed.
TARGET_UNITS = ("% w/w", "% w/v", "% v/v", "mg/g", "mg/tablet", "g/L", "ppm")


class NewTargetDialog(QDialog):
    """Define a new target: a name and a unit (e.g. ``API`` in ``% w/w``).

    A name that repeats an existing target's is a label, not an error
    (roi-target contract §2), but OK asks first, so it is never repeated by
    accident: scripts address targets by name.
    """

    def __init__(self, existing_names: list[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("New target")
        self._existing = {name.strip() for name in existing_names}
        layout = QFormLayout(self)
        hint = QLabel("The property to model; the ROI table gets a column for its values.")
        hint.setWordWrap(True)
        hint.setStyleSheet(secondary_text_style())
        layout.addRow(hint)
        self._name_edit = QLineEdit()
        self._name_edit.setPlaceholderText("e.g. API")
        layout.addRow("Name:", self._name_edit)
        self._unit_combo = QComboBox()
        self._unit_combo.setEditable(True)
        self._unit_combo.addItems(TARGET_UNITS)
        self._unit_combo.setCurrentIndex(-1)
        line = self._unit_combo.lineEdit()
        if line is not None:
            line.setPlaceholderText("choose or type, e.g. % w/w")
        self._kind = QComboBox()
        self._kind.addItem("Numbers", "float")
        self._kind.addItem("Classes", "class")
        self._kind.setToolTip(wrap_tooltip(
            "Numbers for a content or another quantity; classes for names such as a supplier or "
            "a polymorph, which a PLS-DA model tells apart"))
        layout.addRow("Values:", self._kind)
        layout.addRow("Unit:", self._unit_combo)
        self._classes_edit = QLineEdit()
        self._classes_edit.setPlaceholderText("e.g. Supplier A, Supplier B")
        layout.addRow("Classes:", self._classes_edit)
        self._kind.currentIndexChanged.connect(self._on_kind_changed)
        self._on_kind_changed()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)
        self._name_edit.setFocus()

    def validation_error(self) -> str | None:
        """Why the entered target cannot be defined, or ``None``."""
        if not self.target_name:
            return "Enter a name for the target."
        if self.classes is not None:
            if len(self.classes) < 2:
                return "Enter at least two classes, separated by commas."
            if len(set(self.classes)) != len(self.classes):
                return "A class is entered twice."
        elif not self.target_unit:
            return "Enter the unit of the target values, e.g. % w/w."
        return None

    def _on_kind_changed(self, *_args: Any) -> None:
        classes = self._kind.currentData() == "class"
        self._unit_combo.setEnabled(not classes)
        self._classes_edit.setEnabled(classes)

    @property
    def classes(self) -> list[str] | None:
        """The entered classes; ``None`` for a target with numbers."""
        if self._kind.currentData() != "class":
            return None
        return [name.strip() for name in self._classes_edit.text().split(",") if name.strip()]

    def _on_accept(self) -> None:
        error = self.validation_error()
        if error is not None:
            QMessageBox.warning(self, "New target", error)
            return
        if self.repeats_name:
            answer = QMessageBox.question(
                self, "New target",
                f"A target called '{self.target_name}' already exists; select it in "
                "Target... to type its values. Define another target with the same name?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.accept()

    @property
    def repeats_name(self) -> bool:
        """Whether the entered name is an existing target's."""
        return self.target_name in self._existing

    @property
    def target_name(self) -> str:
        """The entered name, stripped."""
        return self._name_edit.text().strip()

    @property
    def target_unit(self) -> str:
        """The entered unit, stripped."""
        return self._unit_combo.currentText().strip()


class TargetSelectionDialog(QDialog):
    """Select the active target, or define a new one with **New Target...**."""

    def __init__(
        self,
        targets: list[TargetDefinition],
        current_target_id: str | None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Target")
        self._targets = targets
        self._new: tuple[str, str] | None = None
        name_counts: dict[str, int] = {}
        for target in targets:
            name_counts[target.name] = name_counts.get(target.name, 0) + 1

        layout = QFormLayout(self)
        self._target_combo = QComboBox()
        self._target_combo.addItem("(none)", None)
        for target in targets:
            label = with_unit(target.name, target.unit)
            if name_counts[target.name] > 1:
                label = f"{label} [{target.target_id}]"
            self._target_combo.addItem(label, target.target_id)
        index = self._target_combo.findData(current_target_id) if current_target_id else -1
        self._target_combo.setCurrentIndex(max(0, index))
        row = QHBoxLayout()
        row.addWidget(self._target_combo, 1)
        self._new_button = QPushButton("New Target...")
        self._new_button.setToolTip(wrap_tooltip("Define a new target with its unit, "
                                                 "e.g. API in % w/w"))
        self._new_button.clicked.connect(self._new_target)
        row.addWidget(self._new_button)
        layout.addRow("Target:", row)
        if not targets:
            hint = QLabel("The project has no target yet: click New Target... to define one.")
            hint.setWordWrap(True)
            hint.setStyleSheet(secondary_text_style())
            layout.addRow(hint)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def _new_target(self) -> None:
        dialog = NewTargetDialog([target.name for target in self._targets], parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._new = (dialog.target_name, dialog.target_unit)
        self.accept()

    @property
    def target_name(self) -> str:
        """The selected or new target's name; empty for none."""
        if self._new is not None:
            return self._new[0]
        target = self._selected_target()
        return "" if target is None else target.name

    @property
    def target_unit(self) -> str:
        """The selected or new target's unit; empty for none."""
        if self._new is not None:
            return self._new[1]
        target = self._selected_target()
        return "" if target is None else target.unit

    @property
    def selected_target_id(self) -> str | None:
        """The selected existing target's id, or ``None`` (none, or a new target)."""
        if self._new is not None:
            return None
        target_id = self._target_combo.currentData()
        return None if target_id is None else str(target_id)

    def _selected_target(self) -> TargetDefinition | None:
        target_id = self.selected_target_id
        return next((t for t in self._targets if t.target_id == target_id), None)


#: No limit of its own in the Fit settings: what does not fit the data is refused by the fit,
#: with the reason. A smaller limit would change a scripted model's settings on showing them.
_LARGEST = 99_999


class _SeedEdit(QLineEdit):
    """The pixel-subsample seed, 0 <= seed < 2**63 (fit specification §7).

    A spin box is 32-bit; a stored seed above 2**31 - 1 would be clamped, and a
    refit would draw other pixels.
    """

    def __init__(self) -> None:
        super().__init__("0")
        self.setValidator(QRegularExpressionValidator(QRegularExpression(r"\d{1,19}"), self))
        self.setToolTip(wrap_tooltip("Seed of the pixel subsample: an integer from 0 to 2⁶³ − 1"))

    def value(self) -> int:
        """The seed; an empty field is 0. A value of 2**63 or more is left to the fit's check."""
        return int(self.text() or 0)

    def setValue(self, value: int) -> None:  # noqa: N802 (QSpinBox-like API)
        self.setText(str(int(value)))


def _together(*widgets: QWidget) -> QWidget:
    """Widgets on one line with a common centre line, kept together when a row wraps."""
    holder = QWidget()
    layout = QHBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)
    for widget in widgets:
        layout.addWidget(widget, 0, Qt.AlignmentFlag.AlignVCenter)
    return holder


def _pair(label: str, widget: QWidget) -> QWidget:
    """A short label with its field."""
    return _together(QLabel(label), widget)


def _flow(*widgets: QWidget) -> FlowLayout:
    row = FlowLayout()
    for widget in widgets:
        row.addWidget(widget)
    return row


#: The model types of the Fit settings, with what each is for.
MODEL_TYPE_TIPS = {
    "PLS": "Partial least squares: the usual model of a target with numbers.",
    "PCR": "Principal component regression.",
    "OPLS": "Orthogonal PLS: predicts exactly as PLS with the same number of components, but "
            "its first component holds everything that follows the target, which makes scores "
            "and loadings easier to read.",
    "PCA": "Principal component analysis of the spectra alone, without a target: how the "
           "calibration ROIs group and which pixels are unlike the others.",
    "PLS-DA": "For a target with classes: which class an ROI or a pixel belongs to."}
#: The types whose target is scaled.
_SCALES_Y = ("PLS", "OPLS", "PLS-DA")


class FitModelDialog(QDialog):
    """Everything a fit needs in one place (model diagnostics contract).

    Target, signal unit, preprocessing (starting from the Explore preview,
    but shown and chosen here), model, components and cross-validation. The
    calibration set is the set of all ROIs with a value for the target, from all
    data files; ``readiness(target_id)`` describes it before the fit.
    """

    def __init__(
        self,
        targets: list[tuple[str, str]],
        *,
        default_target_id: str | None,
        recipe: PreprocessingRecipe,
        default_signal_unit: str,
        readiness: Callable[[str], tuple[str, bool]],
        smallest_roi: Callable[[str], int | None] = lambda _target_id: None,
        axis_unit: Callable[[], str] = lambda: "nm",
        band_source: Callable[[str, str, PreprocessingRecipe], BandSource | None] | None = None,
        band_proposer: Callable[..., ProposalRun | None] | None = None,
        fold_warner: Callable[[str, Any, Any], list[str]] | None = None,
        fold_counter: Callable[[str, str], int] | None = None,
        is_class: Callable[[str], bool] = lambda _target_id: False,
        pca_readiness: Callable[[], tuple[str, bool]] = lambda: ("No calibration ROI.", False),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Fit model")
        self._stored_pixels = 0  # pixels per ROI of the model whose settings are shown
        self._readiness = readiness
        self._fold_warner = fold_warner
        self._fold_counter = fold_counter
        self._smallest_roi = smallest_roi
        #: The unit of the band ranges: that of the calibration ROIs' axis now.
        self._axis_unit = axis_unit
        self._band_source = band_source
        self._band_proposer = band_proposer
        self._is_class = is_class
        self._pca_readiness = pca_readiness
        outer = QVBoxLayout(self)
        outer.setSpacing(4)
        self._outer_layout = outer
        self._sections: dict[str, CollapsibleSection] = {}
        self._embedded = False
        self._fold_warning_shown = True

        # -- Data: what is modelled, from which signal ---------------------------------
        form = self._section("data", "Data")
        self._target_combo = QComboBox()
        for target_id, label in targets:
            self._target_combo.addItem(label, target_id)
        if default_target_id is not None:
            self._target_combo.setCurrentIndex(max(0, self._target_combo.findData(
                default_target_id)))
        self._target_combo.currentIndexChanged.connect(self._update_readiness)
        form.addRow("Target:", self._target_combo)

        self._signal_unit_combo = QComboBox()
        for label, unit in (("Raw counts (DN)", "DN"), ("Reflectance", "Reflectance"),
                            ("Absorbance", "Absorbance")):
            self._signal_unit_combo.addItem(label, unit)
        current_signal_index = self._signal_unit_combo.findData(default_signal_unit)
        if current_signal_index >= 0:
            self._signal_unit_combo.setCurrentIndex(current_signal_index)
        form.addRow("Signal:", self._signal_unit_combo)
        self._readiness_label = QLabel("")
        self._readiness_label.setWordWrap(True)
        self._readiness_label.setStyleSheet(secondary_text_style())
        form.addRow(self._readiness_label)

        # -- Preprocessing ---------------------------------------------------------------
        form = self._section("preprocessing", "Preprocessing")
        self._filter_combo = QComboBox()
        for label, value in (("None", "none"), ("SG smooth", "sg_smooth"),
                             ("SG 1st derivative", "sg_d1"), ("SG 2nd derivative", "sg_d2")):
            self._filter_combo.addItem(label, value)
        self._filter_combo.setCurrentIndex(max(0, self._filter_combo.findData(recipe.filter)))
        self._window_spin = IntegerSpin(usual=(3, 101))
        self._window_spin.setRange(3, _LARGEST)
        self._window_spin.setSingleStep(2)
        self._window_spin.setValue(recipe.sg_window)
        self._poly_spin = IntegerSpin(usual=(1, 10))
        self._poly_spin.setRange(1, _LARGEST)
        self._poly_spin.setValue(recipe.sg_polyorder)
        form.addRow("Smoothing:", self._filter_combo)
        form.addRow(_flow(_pair("window", self._window_spin),
                          _pair("order", self._poly_spin)))
        self._snv = QCheckBox("SNV")
        self._msc = QCheckBox("MSC")
        self._emsc = QCheckBox("EMSC")
        self._detrend = QCheckBox("Detrend")
        self._detrend_order = IntegerSpin(usual=(1, 3))
        self._detrend_order.setRange(0, _LARGEST)
        self._detrend_order.setValue(recipe.detrend_order)
        for spin in (self._poly_spin, self._detrend_order):
            spin.setToolTip("Polynomial order")
        for box, value in ((self._snv, recipe.snv), (self._msc, recipe.msc),
                           (self._emsc, recipe.emsc), (self._detrend, recipe.detrend)):
            box.setChecked(value)
        form.addRow("Scatter:", _flow(self._snv, self._msc, self._emsc))
        form.addRow("Baseline:", _together(self._detrend, QLabel("order"),
                                           self._detrend_order))
        # AsLS and the Savitzky-Golay edge handling have no controls here (scripts
        # only); a preset recipe keeps them (viewer contract, Fit again).
        self._kept_recipe = recipe
        self._asls_label = QLabel("")
        self._asls_label.setWordWrap(True)
        self._asls_label.setStyleSheet(secondary_text_style())
        form.addRow(self._asls_label)
        self._show_kept_recipe()
        self._filter_combo.currentIndexChanged.connect(self._update_enabled)
        self._detrend.toggled.connect(self._update_enabled)
        self._update_enabled()
        hint = QLabel("Starts from the Explore preview; the model is fitted with this.")
        hint.setWordWrap(True)
        hint.setStyleSheet(secondary_text_style())
        form.addRow(hint)

        # -- Bands -----------------------------------------------------------------------
        self._bands_rows(self._section("bands", "Bands"), recipe)

        # -- Model -----------------------------------------------------------------------
        form = self._section("model", "Model")
        self._model_type_combo = QComboBox()
        for model_type, tip in MODEL_TYPE_TIPS.items():
            self._model_type_combo.addItem(MODEL_TYPE_NAMES[model_type], model_type)
            self._model_type_combo.setItemData(self._model_type_combo.count() - 1,
                                               wrap_tooltip(tip), Qt.ItemDataRole.ToolTipRole)
        self._model_type_combo.currentIndexChanged.connect(self._on_model_type_changed)
        self._target_combo.currentIndexChanged.connect(self._offer_model_types)
        form.addRow("Type:", self._model_type_combo)

        self._components_spin = IntegerSpin(usual=(1, 128))
        self._components_spin.setRange(1, _LARGEST)
        self._components_spin.setValue(6)
        self._auto_check = QCheckBox("Auto")
        self._auto_check.setToolTip(
            wrap_tooltip("Choose the number from the component curve (RMSECV (per ROI) and Q² against the "
             "number "
            "of components) by the rule; the curve is shown on the Components page."))
        self._rule_combo = QComboBox()
        for label, value, tip in (
                ("one SE (recommended)", "one_se",
                 "The fewest components whose RMSECV (per ROI) is within one standard "
                 "error of the "
                 "lowest."),
                ("lowest RMSECV (per ROI)", "min_rmsecv", "The number with the lowest RMSECV "
                 "(per ROI); tends to "
                 "choose too many."),
                ("Q² limit", "q2_limit", "SIMCA's rule R1: add components while each one's Q² "
                 "exceeds 0.05; stops at a scatter component that predicts nothing alone."),
                ("F-test", "f_test", "Haaland and Thomas: the fewest components whose PRESS "
                 "is not significantly larger than the lowest (F test over the samples)."),
                ("Q² with look-ahead", "q2_lookahead", "As Q² limit, but a component that "
                 "fails is kept when the next one passes.")):
            self._rule_combo.addItem(label, value)
            self._rule_combo.setItemData(self._rule_combo.count() - 1, tip,
                                         Qt.ItemDataRole.ToolTipRole)
        self._guard_check = QCheckBox("Drop noise components")
        self._guard_check.setChecked(True)
        self._guard_check.setToolTip(
            wrap_tooltip("Noise guard: at most one component more than those explaining at least 0.5 % of "
            "the spectra, and no trailing component that explains under 1 % of the spectra "
            "and does not improve the prediction (Q²ₐ ≤ 0.05)."))
        self._max_spin = IntegerSpin(usual=(0, 128))
        self._max_spin.setRange(0, _LARGEST)
        self._max_spin.setSpecialValueText("default")
        self._max_spin.setToolTip(wrap_tooltip("The largest number of components Auto tries."))
        form.addRow("Components:", _together(self._components_spin, self._auto_check))
        form.addRow("Auto rule:", self._rule_combo)
        form.addRow("At most:", self._max_spin)
        form.addRow("", self._guard_check)
        self._auto_check.toggled.connect(self._update_components)
        self._update_components()

        # -- Validation ------------------------------------------------------------------
        form = self._section("validation", "Validation")
        self._cv_combo = QComboBox()
        self._cv_combo.addItem(_auto_folds_label(0), "auto")
        self._cv_combo.setItemData(0, "7 round-robin folds, or leave one out when there are "
                                   "fewer than 7 groups.", Qt.ItemDataRole.ToolTipRole)
        self._cv_combo.addItem("Leave one out", "logo")
        self._cv_combo.addItem("7 folds", 7)
        form.addRow("Folds:", self._cv_combo)

        self._group_by_combo = QComboBox()
        self._group_by_combo.addItem("Each ROI", "roi")
        self._group_by_combo.addItem("ROIs with the same Sample label", "sample")
        self._group_by_combo.addItem("ROIs with the same target value", "target")
        self._group_by_combo.setToolTip(
            wrap_tooltip("Which ROIs a validation fold holds out together. Choose the Sample label when "
            "several ROIs come from one physical sample (set it in the ROI table), so that "
            "no sample is on both sides of a fold."))
        form.addRow("Hold out:", self._group_by_combo)
        self._fold_warning_label = QLabel("")
        self._fold_warning_label.setObjectName("ChangedMark")
        self._fold_warning_label.setWordWrap(True)
        self._fold_warning_label.hide()
        form.addRow(self._fold_warning_label)

        # -- Fitting ---------------------------------------------------------------------
        self._fitting_rows(self._section("fitting", "Fitting"))
        # The fold warnings follow the grouping and the folds (contract §7.4).
        for combo in (self._group_by_combo, self._cv_combo):
            combo.currentIndexChanged.connect(self._update_readiness)

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self._buttons.accepted.connect(self._on_accept)
        self._buttons.rejected.connect(self.reject)
        outer.addStretch(1)
        outer.addWidget(self._buttons)
        self._update_readiness()
        self._on_change(self._update_summaries)
        self._update_summaries()

    def _section(self, key: str, title: str) -> QFormLayout:
        """A foldable part of the form; returns the form layout of its content."""
        content = QWidget()
        form = QFormLayout(content)
        form.setContentsMargins(4, 2, 2, 6)
        form.setVerticalSpacing(5)
        section = CollapsibleSection(title, content)
        self._sections[key] = section
        self._outer_layout.addWidget(section)
        return form

    def section(self, key: str) -> CollapsibleSection:
        """A part of the form: ``data``, ``preprocessing``, ``bands``, ``model``,
        ``validation`` or ``fitting``."""
        return self._sections[key]

    def _update_summaries(self, *_args: Any) -> None:
        """What every section holds, for its header when it is folded."""
        from .._workflow import _recipe_label

        sections = self._sections
        sections["data"].set_summary(
            f"{self._target_combo.currentText() or 'no target'}, "
            f"{self._signal_unit_combo.currentText()}")
        try:
            recipe = self.recipe
        except ValueError:
            sections["preprocessing"].set_summary("not valid")
            sections["bands"].set_summary("not valid")
        else:
            sections["preprocessing"].set_summary(
                _recipe_label(replace(recipe, bands_keep=(), bands_exclude=())))
            bands = [f"{name} {format_ranges(ranges)}" for name, ranges in
                     (("keep", recipe.bands_keep), ("exclude", recipe.bands_exclude)) if ranges]
            sections["bands"].set_summary("; ".join(bands) or "all bands")
        components = ("components by its own rule" if self._auto_check.isChecked()
                      and self.model_type in ("PCA", "PLS-DA") else
                      f"components by {self._rule_combo.currentText()}"
                      if self._auto_check.isChecked()
                      else f"{self._components_spin.value()} components")
        sections["model"].set_summary(f"{self._model_type_combo.currentText()}, {components}")
        sections["validation"].set_summary(
            f"{self._cv_combo.currentText()}; hold out: "
            f"{self._group_by_combo.currentText()[:1].lower()}"
            f"{self._group_by_combo.currentText()[1:]}")
        fitting = [f"{self._pixels_spin.value()} pixels per ROI"
                   if self._draw_check.isChecked() else "all pixels",
                   f"X {self._x_scaling_combo.currentText().lower()}"]
        if self.model_type in _SCALES_Y:
            fitting.append(f"Y {self._y_scaling_combo.currentText().lower()}")
        if self._exclude_check.isChecked():
            fitting.append(f"DModX exclusion at {self._level_spin.value():g}")
        sections["fitting"].set_summary(", ".join(fitting))

    def _bands_rows(self, form: QFormLayout, recipe: PreprocessingRecipe) -> None:
        """Keep and exclude ranges (project-schema contract §4; viewer contract), in the unit
        of the calibration ROIs' axis."""
        recipe = self._in_axis_unit(recipe)
        self._keep_edit = QLineEdit(format_ranges(recipe.bands_keep))
        self._keep_edit.setPlaceholderText("all bands")
        self._keep_edit.setToolTip(wrap_tooltip(
            "Ranges to keep, e.g. 1100-1350, 1500-2300, in the unit of the spectra: nm or cm⁻¹, "
            "or band numbers for data with neither. Empty: every band."))
        self._exclude_edit = QLineEdit(format_ranges(recipe.bands_exclude))
        self._exclude_edit.setPlaceholderText("none")
        self._exclude_edit.setToolTip(wrap_tooltip("Ranges to leave out, e.g. 1400-1500. Applied after "
                                      "every other step, so normalization sees all bands."))
        water = QToolButton()
        water.setText("Water bands")
        water.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(water)
        menu.aboutToShow.connect(lambda: self._fill_water_bands(menu))
        self._fill_water_bands(menu)
        water.setMenu(menu)
        water.setToolTip(wrap_tooltip("Common NIR water bands; added to Exclude only when chosen."))
        self._select_bands = QPushButton("Select on Plot...")
        self._select_bands.clicked.connect(self._select_bands_on_plot)
        self._select_bands.setEnabled(self._band_source is not None)
        self._propose_bands = QPushButton("Propose...")
        self._propose_bands.setToolTip(
            wrap_tooltip("Propose keep ranges by forward interval PLS with nested validation, using this "
            "dialog's target, preprocessing, model and fitting choices."))
        self._propose_bands.clicked.connect(self._propose_bands_clicked)
        self._propose_bands.setEnabled(self._band_proposer is not None)
        form.addRow("Keep:", self._keep_edit)
        form.addRow("Exclude:", self._exclude_edit)
        form.addRow(_flow(water, self._select_bands, self._propose_bands))

    def _fill_water_bands(self, menu: QMenu) -> None:
        """The water bands in the unit of the spectra."""
        menu.clear()
        unit = self._axis_unit()
        for band in WATER_BANDS:
            low, high = convert_range(band, "nm", unit) or band
            symbol = SpectralAxis(np.empty(0), unit).symbol or "nm"
            action = menu.addAction(f"Exclude {low:.0f}-{high:.0f} {symbol}")
            if action is not None:
                action.triggered.connect(
                    lambda _checked=False, r=(low, high): self._add_exclude(r))

    def _propose_bands_clicked(self) -> None:
        if self._band_proposer is None:
            return
        try:
            base = replace(self.recipe, bands_keep=(), bands_exclude=())
            run = self._band_proposer(self.target_id, base, self.model_type,
                                      self.hyperparameters, self.fit_spec)
        except ValueError as exc:
            QMessageBox.warning(self, "Propose bands", str(exc))
            return
        if run is None:
            QMessageBox.information(self, "Propose bands", "Open a project first.")
            return
        dialog = ProposeBandsDialog(run, parent=self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.proposal is not None:
            self._keep_edit.setText(format_ranges(dialog.proposal.ranges))
            self._exclude_edit.setText("")
            if dialog.proposal.n_components:
                self._auto_check.setChecked(False)
                self._components_spin.setValue(dialog.proposal.n_components)

    def _add_exclude(self, bounds: tuple[float, float]) -> None:
        try:
            current = parse_ranges(self._exclude_edit.text(), "Exclude")
        except ValueError as exc:
            QMessageBox.warning(self, "Bands", str(exc))
            return
        self._exclude_edit.setText(format_ranges(current + (bounds,)))

    def _select_bands_on_plot(self) -> None:
        if self._band_source is None:
            return
        try:
            keep = parse_ranges(self._keep_edit.text(), "Keep")
            exclude = parse_ranges(self._exclude_edit.text(), "Exclude")
            base = replace(self.recipe, bands_keep=(), bands_exclude=())
        except ValueError as exc:
            QMessageBox.warning(self, "Bands", str(exc))
            return
        source = self._band_source(self.target_id, self.signal_unit, base)
        if source is None:
            QMessageBox.information(self, "Bands", "No calibration ROI has a value for this target.")
            return
        dialog = BandRangeDialog(source, keep=keep, exclude=exclude, parent=self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._keep_edit.setText(format_ranges(dialog.ranges("keep")))
            self._exclude_edit.setText(format_ranges(dialog.ranges("exclude")))

    def _update_components(self, *_args: Any) -> None:
        auto = self._auto_check.isChecked()
        self._components_spin.setEnabled(not auto)
        # A PCA and a PLS-DA have a rule of their own (contract §8, §9).
        rules = auto and self.model_type not in ("PCA", "PLS-DA")
        for widget in (self._rule_combo, self._guard_check, self._max_spin):
            widget.setEnabled(rules)

    def _offer_model_types(self, *_args: Any) -> None:
        """Which types fit the target: PLS-DA for classes, the others for numbers."""
        target_id = self._target_combo.currentData()
        classes = target_id is not None and self._is_class(str(target_id))
        items: Any = self._model_type_combo.model()
        for index in range(self._model_type_combo.count()):
            kind = str(self._model_type_combo.itemData(index))
            fits = kind == "PCA" or (target_id is not None and classes == (kind == "PLS-DA"))
            items.item(index).setEnabled(fits)
        current = self._model_type_combo.currentIndex()
        if not items.item(current).isEnabled():
            wanted = "PCA" if target_id is None else "PLS-DA" if classes else "PLS"
            self._model_type_combo.setCurrentIndex(self._model_type_combo.findData(wanted))

    def _on_model_type_changed(self, *_args: Any) -> None:
        kind = self.model_type
        self._target_combo.setEnabled(kind != "PCA")
        self._update_components()
        if hasattr(self, "_group_by_combo"):
            for widget in (self._cv_combo, self._group_by_combo):
                widget.setEnabled(kind != "PCA")  # a PCA has no cross-validation
            self._exclude_check.setEnabled(kind not in ("PCA", "PLS-DA"))
            self._update_readiness()

    def apply_model(self, model_record: ModelRecord, *, signal_unit: str | None = None) -> None:
        """Preset every choice from a stored model (for "Fit again...").

        ``signal_unit`` is the run's input contract's signal unit: the fit
        repeats it, whatever Explore shows (viewer-workspace-ui contract).
        """
        self._offer_model_types()
        self._model_type_combo.setCurrentIndex(max(0, self._model_type_combo.findData(
            model_record.model_type)))
        if signal_unit is not None:
            index = self._signal_unit_combo.findData(signal_unit)
            if index >= 0:
                self._signal_unit_combo.setCurrentIndex(index)
        hyper = stored_hyperparameters(model_record.model_type, model_record.hyperparameters)
        self._components_spin.setValue(int(hyper.get("n_components", 6)))
        self._auto_check.setChecked(False)
        for combo, key in ((self._x_scaling_combo, "x_scaling"),
                           (self._y_scaling_combo, "y_scaling")):
            if key in hyper and combo.findData(hyper[key]) >= 0:
                combo.setCurrentIndex(combo.findData(hyper[key]))
        spec = model_record.fit_specification
        cv: int | str = ("logo" if spec.fold_rule == "leave_one_group_out"
                         else "auto" if spec.n_folds == 7 else spec.n_folds)
        if self._cv_combo.findData(cv) < 0:
            self._cv_combo.addItem(f"{cv} folds", cv)
        self._cv_combo.setCurrentIndex(self._cv_combo.findData(cv))
        self._group_by_combo.setCurrentIndex(max(0, self._group_by_combo.findData(spec.group_by)))
        self._draw_check.setChecked(spec.pixels_per_roi is not None)
        self._stored_pixels = spec.pixels_per_roi or 0
        if spec.pixels_per_roi is not None:
            self._pixels_spin.setMaximum(max(self._pixels_spin.maximum(), spec.pixels_per_roi))
            self._pixels_spin.setValue(spec.pixels_per_roi)
            self._seed_spin.setValue(spec.seed)
        self._exclude_check.setChecked(spec.exclusion == "dmodx")
        self._level_spin.setValue(spec.exclusion_level)
        self._rounds_spin.setValue(spec.exclusion_rounds)
        self._share_spin.setValue(spec.exclusion_max_fraction * 100)
        self._formula_combo.setCurrentIndex(max(0, self._formula_combo.findData(
            spec.exclusion_formula)))
        self._update_fitting()

    def _fitting_rows(self, form: QFormLayout) -> None:
        """Pixel subsample, scaling and DModX exclusion (calibration-set-model contract §7)."""
        self._draw_check = QCheckBox("Same number from every ROI")
        self._draw_check.setToolTip(wrap_tooltip("Draw this many pixels from each ROI, so every ROI has "
                                    "the same weight; at most the smallest ROI's pixel count."))
        self._pixels_spin = QSpinBox()
        self._pixels_spin.setRange(1, 1_000_000)
        self._pixels_spin.setValue(50)
        self._seed_spin = _SeedEdit()
        self._smallest_label = QLabel("")
        self._smallest_label.setStyleSheet(secondary_text_style())
        form.addRow("Pixels per ROI:", self._draw_check)
        form.addRow(_flow(_pair("number", self._pixels_spin),
                          _pair("seed", self._seed_spin), self._smallest_label))

        self._x_scaling_combo = QComboBox()
        self._y_scaling_combo = QComboBox()
        for combo in (self._x_scaling_combo, self._y_scaling_combo):
            for label, value in (("Center", "center"), ("Unit variance", "uv"),
                                 ("Pareto", "pareto")):
                combo.addItem(label, value)
        self._y_scaling_combo.setCurrentIndex(self._y_scaling_combo.findData("uv"))
        form.addRow("X scaling:", self._x_scaling_combo)
        form.addRow("Y scaling:", self._y_scaling_combo)

        self._exclude_check = QCheckBox("Exclude pixels above DCrit (DModX)")
        self._exclude_check.setToolTip(
            wrap_tooltip("Leave out pixels above the critical distance to the model, inside every "
            "validation fold from its calibration pixels only; held-out pixels are never "
            "excluded and ROIs are never left out."))
        # The ranges are those of the fit specification: a model fitted by a script shows its
        # own settings, and Fit Model repeats them.
        self._level_spin = NumberSpin(step_range=(0.9, 0.999))
        self._level_spin.setRange(0.500001, 0.999999)
        self._level_spin.setSingleStep(0.005)
        self._level_spin.setValue(LIMIT_LEVEL)
        self._rounds_spin = QSpinBox()
        self._rounds_spin.setRange(1, 2)
        self._share_spin = NumberSpin(step_range=(1.0, 50.0))
        self._share_spin.setRange(0.000001, 99.999999)
        self._share_spin.setValue(20)
        self._share_spin.setSuffix(" %")
        self._share_spin.setToolTip(wrap_tooltip("The largest share of an ROI's pixels left out."))
        self._formula_combo = QComboBox()
        self._formula_combo.addItem("Unweighted", "dmodx-1")
        self._formula_combo.addItem("Weighted by modeling power (SIMCA)", "dmodx-2")
        form.addRow(self._exclude_check)
        form.addRow(_flow(_pair("level", self._level_spin),
                          _pair("rounds", self._rounds_spin),
                          _together(QLabel("at most"), self._share_spin, QLabel("per ROI"))))
        form.addRow("Residuals:", self._formula_combo)

        for signal in (self._draw_check.toggled, self._exclude_check.toggled,
                       self._model_type_combo.currentIndexChanged,
                       self._target_combo.currentIndexChanged):
            signal.connect(self._update_fitting)
        self._update_fitting()

    def _update_fitting(self, *_args: Any) -> None:
        target_id = self._target_combo.currentData()
        smallest = None if target_id is None else self._smallest_roi(str(target_id))
        if smallest is not None:
            # A model's own number stays, although a smaller ROI came since: the fit then says
            # that the ROI is too small.
            self._pixels_spin.setMaximum(max(1, smallest, self._stored_pixels))
            self._smallest_label.setText(f"(smallest ROI: {smallest})")
        else:
            self._smallest_label.setText("")
        for widget in (self._pixels_spin, self._seed_spin):
            widget.setEnabled(self._draw_check.isChecked())
        self._y_scaling_combo.setEnabled(self.model_type in _SCALES_Y)
        for widget in (self._level_spin, self._rounds_spin, self._share_spin,
                       self._formula_combo):
            widget.setEnabled(self._exclude_check.isChecked())

    def _update_enabled(self, *_args: Any) -> None:
        smoothing = self._filter_combo.currentData() != "none"
        self._window_spin.setEnabled(smoothing)
        self._poly_spin.setEnabled(smoothing)
        self._detrend_order.setEnabled(self._detrend.isChecked())

    def _update_readiness(self, *_args: Any) -> None:
        target_id = self._target_combo.currentData()
        pca = hasattr(self, "_model_type_combo") and self.model_type == "PCA"
        text, ready = self._pca_readiness() if pca else \
            ("Define a target first, or fit a PCA.", False) if target_id is None \
            else self._readiness(str(target_id))
        warning = ""
        if hasattr(self, "_group_by_combo"):  # what Auto does for this calibration set
            count = 0 if target_id is None or self._fold_counter is None \
                else self._fold_counter(str(target_id), self.group_by)
            self._cv_combo.setItemText(0, _auto_folds_label(count))
        if target_id is not None and not pca and self._fold_warner is not None \
                and hasattr(self, "_group_by_combo"):
            try:
                spec, cv = self.fit_spec, self.cv
            except ValueError:
                spec, cv = None, None
            warnings = self._fold_warner(str(target_id), spec, None if spec else cv)
            if warnings:
                warning = "⚠ Validation likely optimistic: " + "; ".join(warnings) + "."
        self._readiness_text = text
        # In the dock the last line says it (the ROIs the model uses, or why it cannot
        # be fitted); the count per dataset is the tooltip.
        self._readiness_label.setText(text.rsplit("\n", 1)[-1] if self._embedded else text)
        self._readiness_label.setToolTip(wrap_tooltip(text if self._embedded else ""))
        if hasattr(self, "_fold_warning_label"):
            self._fold_warning_label.setText(warning)
            self._fold_warning_label.setVisible(bool(warning) and self._fold_warning_shown)
        ok = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok is not None:
            ok.setEnabled(ready)

    @property
    def readiness_text(self) -> str:
        """The calibration set of the chosen target, with the fold warnings of the settings."""
        warning = self._fold_warning_label.text()
        return self._readiness_text + (f"\n{warning}" if warning else "")

    def apply_recipe(self, recipe: PreprocessingRecipe, signal_unit: str | None = None) -> None:
        """Show ``recipe`` (and ``signal_unit``) in the preprocessing fields (Explore preview)."""
        recipe = self._in_axis_unit(recipe)
        self._filter_combo.setCurrentIndex(max(0, self._filter_combo.findData(recipe.filter)))
        self._window_spin.setValue(recipe.sg_window)
        self._poly_spin.setValue(recipe.sg_polyorder)
        for box, value in ((self._snv, recipe.snv), (self._msc, recipe.msc),
                           (self._emsc, recipe.emsc), (self._detrend, recipe.detrend)):
            box.setChecked(value)
        self._detrend_order.setValue(recipe.detrend_order)
        self._keep_edit.setText(format_ranges(recipe.bands_keep))
        self._exclude_edit.setText(format_ranges(recipe.bands_exclude))
        self._kept_recipe = recipe
        self._show_kept_recipe()
        if signal_unit is not None and self._signal_unit_combo.findData(signal_unit) >= 0:
            self._signal_unit_combo.setCurrentIndex(self._signal_unit_combo.findData(signal_unit))
        self._update_enabled()

    def set_fold_warning_shown(self, shown: bool) -> None:
        """Show the fold warning of the settings (before a fit), or leave it to the checks.

        Settings that equal those of the model shown need no second warning:
        the model's check says it (guide bar, Checks tab).
        """
        self._fold_warning_shown = shown
        self._fold_warning_label.setVisible(shown and bool(self._fold_warning_label.text()))

    def embed(self) -> None:
        """Turn the dialog into the Fit settings panel of the main window.

        No window frame and no OK/Cancel: the dock's Fit Model button runs the
        fit with these settings. Bands and Fitting start folded (their headers
        say what they hold), so the usual choices fit a laptop screen.
        """
        self._embedded = True
        self.setWindowFlags(Qt.WindowType.Widget)
        self._buttons.hide()
        self._outer_layout.setContentsMargins(0, 0, 0, 0)
        for form in self.findChildren(QFormLayout):
            # A field too wide for the column goes under its label instead of out of the dock.
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        for key in ("bands", "fitting"):
            self._sections[key].set_expanded(False)
        self._update_readiness()
        self.show()  # a new window flag hides a widget

    @property
    def embedded(self) -> bool:
        """Whether the form is the Fit settings panel (no dialog)."""
        return self._embedded

    @property
    def ready(self) -> bool:
        """Whether a fit with these settings can run (the OK button of the dialog)."""
        ok = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        return ok is not None and ok.isEnabled()

    def set_targets(self, targets: list[tuple[str, str]], current: str | None) -> None:
        """Replace the target choices (the project's targets changed), keeping ``current``."""
        self._target_combo.blockSignals(True)
        self._target_combo.clear()
        for target_id, label in targets:
            self._target_combo.addItem(label, target_id)
        if current is not None and self._target_combo.findData(current) >= 0:
            self._target_combo.setCurrentIndex(self._target_combo.findData(current))
        self._target_combo.blockSignals(False)
        self._update_readiness()
        self._update_fitting()

    def watch_changes(self, callback: Callable[[], None]) -> None:
        """Call ``callback`` whenever any setting changes (the "changed" mark of the dock)."""
        self._on_change(lambda *_: callback())

    def _on_change(self, callback: Callable[..., None]) -> None:
        for combo in self.findChildren(QComboBox):
            combo.currentIndexChanged.connect(callback)
        for spin in (*self.findChildren(QSpinBox), *self.findChildren(QDoubleSpinBox)):
            spin.valueChanged.connect(callback)
        for check in self.findChildren(QCheckBox):
            check.toggled.connect(callback)
        for edit in self.findChildren(QLineEdit):
            edit.textChanged.connect(callback)

    def settings_key(self) -> tuple[Any, ...]:
        """Everything a fit takes from the form, comparable (for the "changed" mark)."""
        try:
            recipe = repr(sorted(self.recipe.to_dict().items(), key=lambda item: item[0]))
            spec = repr(self.fit_spec)
            hyper = repr(sorted(self.hyperparameters.items()))
            cv = repr(self.cv)
        except (ValueError, TypeError):
            recipe = spec = hyper = cv = "invalid"
        return (self._target_combo.currentData(), self.signal_unit, self.model_type,
                hyper, cv, spec, recipe)

    def _on_accept(self) -> None:
        try:
            self.recipe  # noqa: B018 (validates the preprocessing)
        except ValueError as exc:
            QMessageBox.warning(self, "Preprocessing", str(exc))
            return
        self.accept()

    @property
    def target_id(self) -> str:
        """Return the selected target id."""
        return str(self._target_combo.currentData())

    @property
    def recipe(self) -> PreprocessingRecipe:
        """The chosen preprocessing (raises ``ValueError`` if it is not valid)."""
        kept = self._kept_recipe
        return PreprocessingRecipe(
            filter=str(self._filter_combo.currentData()), sg_window=self._window_spin.value(),
            sg_polyorder=self._poly_spin.value(), snv=self._snv.isChecked(),
            msc=self._msc.isChecked(), emsc=self._emsc.isChecked(),
            detrend=self._detrend.isChecked(), detrend_order=self._detrend_order.value(),
            sg_edges=kept.sg_edges, asls=kept.asls, asls_lambda=kept.asls_lambda,
            asls_p=kept.asls_p, asls_iterations=kept.asls_iterations,
            bands_keep=parse_ranges(self._keep_edit.text(), "Keep"),
            bands_exclude=parse_ranges(self._exclude_edit.text(), "Exclude"),
            bands_unit=self._axis_unit())

    def _in_axis_unit(self, recipe: PreprocessingRecipe) -> PreprocessingRecipe:
        """``recipe`` for the calibration ROIs: without its ranges when they do not convert."""
        try:
            return recipe.in_unit(self._axis_unit())
        except ValueError:
            return replace(recipe, bands_keep=(), bands_exclude=())

    def _show_kept_recipe(self) -> None:
        kept = self._kept_recipe
        notes = []
        if kept.asls:
            notes.append(f"AsLS baseline correction first (λ={kept.asls_lambda:g}, "
                         f"p={kept.asls_p:g}), kept from the recipe")
        if kept.filter != "none" and kept.sg_edges == "interp":
            notes.append("Savitzky-Golay edges kept (extrapolated), as in the recipe")
        self._asls_label.setText("; ".join(notes))
        self._asls_label.setVisible(bool(notes))

    def set_recipe(self, recipe: PreprocessingRecipe) -> None:
        """Choose a preprocessing (for scripts and tests)."""
        self.apply_recipe(recipe)

    @property
    def model_type(self) -> str:
        """Return the selected model family."""
        return str(self._model_type_combo.currentData())

    @property
    def n_components(self) -> int | str:
        """The number of components, or ``"auto"`` to choose it from the component curve."""
        return "auto" if self._auto_check.isChecked() else int(self._components_spin.value())

    def set_components(self, n_components: int) -> None:
        """Ask for ``n_components`` components (not Auto), e.g. a check's fix."""
        self._auto_check.setChecked(False)
        self._components_spin.setValue(int(n_components))

    @property
    def signal_unit(self) -> str:
        """Return the signal unit requested for fitting."""
        return str(self._signal_unit_combo.currentData())

    @property
    def cv(self) -> int | str:
        """Return the selected grouped-validation policy."""
        return self._cv_combo.currentData()

    @property
    def group_by(self) -> str:
        """Return ``"roi"``, ``"sample"`` or ``"target"``, by which ROIs are held out together."""
        return str(self._group_by_combo.currentData())

    @property
    def hyperparameters(self) -> dict[str, Any]:
        """Components and the X (and, for PLS, Y) scaling of the model."""
        values: dict[str, Any] = {"n_components": self.n_components,
                                  "x_scaling": str(self._x_scaling_combo.currentData())}
        if self.model_type in _SCALES_Y:
            values["y_scaling"] = str(self._y_scaling_combo.currentData())
        return values

    @property
    def fit_spec(self) -> FitSpec | None:
        """The fit specification of the choices, or ``None`` for the defaults (then ``cv``)."""
        draw = self._draw_check.isChecked()
        exclude = self._exclude_check.isChecked()
        auto = self._auto_check.isChecked()
        if self.group_by == "roi" and not draw and not exclude and not auto:
            return None
        return replace(
            FitSpec.from_cv(self.cv),
            components_rule=str(self._rule_combo.currentData()) if auto else "fixed",
            components_max=(self._max_spin.value() or None) if auto else None,
            components_noise_guard=("on" if self._guard_check.isChecked() else "off")
            if auto else "default",
            group_by=self.group_by,
            pixels_per_roi=self._pixels_spin.value() if draw else None,
            seed=self._seed_spin.value() if draw else 0,
            exclusion="dmodx" if exclude else "none",
            exclusion_level=round(self._level_spin.value(), 6),
            exclusion_rounds=self._rounds_spin.value(),
            exclusion_max_fraction=round(self._share_spin.value() / 100.0, 8),
            exclusion_formula=str(self._formula_combo.currentData()),
        )


def _component_payload(model_record: ModelRecord, artifact: dict[str, Any]) -> dict[str, Any]:
    """Curve, loadings of the first components, CoeffCS and calibration distances (§7.4, §7.5).

    Presentation only: every value comes from the stored run.
    """
    payload: dict[str, Any] = {"n_components": model_record.hyperparameters.get("n_components"),
                               # LV for PLS, PC for PCR (terminology contract, LV, PC)
                               "component_prefix": "PC" if model_record.model_type in ("PCR", "PCA")
                               else "LV",
                               "fit_statistics": {key: model_record.metrics[key] for key in
                                                  ("rmsee", "r2_adj", "pixel_rmsee")
                                                  if key in model_record.metrics}}
    curve = artifact.get("component_curve")
    if isinstance(curve, dict) and ("rmsecv" in curve
                                    or model_record.model_type in ("PCA", "PLS-DA")):
        payload["component_curve"] = curve
        spec = model_record.fit_specification
        selected = model_record.hyperparameters.get("n_components")
        payload["components_choice"] = {
            "rule": spec.components_rule, "noise_guard": spec.components_noise_guard,
            "rule_choice": spec.components_rule_choice or selected,
            "n_groups": model_record.cv_spec.get("n_groups")}
    loadings = artifact.get("x_loadings_", artifact.get("loadings_"))
    if loadings is not None:
        matrix = np.asarray(loadings, dtype=np.float32)
        if matrix.ndim == 2:
            payload["loadings_matrix"] = matrix[:, :3]
    coef_cs = artifact.get("coef_cs")
    if coef_cs is not None:
        values = np.asarray(coef_cs, dtype=np.float32).squeeze()
        if values.ndim == 1:
            payload["coef_cs"] = values
    for key in ("selectivity_ratio", "mean_spectrum"):
        values = artifact.get(key)
        if values is not None and np.ndim(np.squeeze(values)) == 1:
            payload[key] = np.asarray(values, dtype=np.float32).reshape(-1)
    vip = artifact.get("vip")
    if vip is not None and np.ndim(np.squeeze(vip)) == 1:
        payload["vip"] = np.asarray(vip, dtype=np.float32).reshape(-1)
    scores = artifact.get("x_scores_", artifact.get("scores_"))
    if scores is not None:
        matrix = np.asarray(scores, dtype=np.float64)
        if matrix.ndim == 2 and matrix.shape[0] > 1 and matrix.shape[1] >= 2:
            payload["score_variances"] = matrix[:, :2].var(axis=0, ddof=1)
    for key in ("t2", "dmodx"):
        if artifact.get(key) is not None:
            payload[f"{key}_pixels"] = np.asarray(artifact[key], dtype=np.float32)
    for key in ("t2_crit_095", "t2_crit_099", "t2_crit_2_095", "t2_crit_2_099", "dcrit_095", "dcrit_099"):
        if artifact.get(key) is not None:
            payload[key] = float(np.asarray(artifact[key]))
    for key in ("roi_share_above_dcrit", "roi_share_above_t2crit"):  # per ROI, as stored
        if artifact.get(key) is not None:
            payload[key] = np.asarray(artifact[key], dtype=np.float32).reshape(-1)
    return payload


def _roi_score_payload(artifact: dict[str, Any] | None) -> dict[str, Any]:
    """The ROI scores the fit stored (model-workspace-diagnostics contract §2).

    The viewer never rebuilds them from pixel counts: a run without stored
    ROI scores shows them as not available.
    """
    scores = None if artifact is None else artifact.get("roi_scores")
    if scores is None:
        return {"scores_message": "ROI scores are not available for this model."}
    matrix = np.asarray(scores, dtype=np.float32)
    if matrix.ndim != 2:
        return {"scores_message": "ROI scores of this model cannot be read (not shown)."}
    return {"scores_roi": matrix,
            "scores_without_pixels": int(np.sum(~np.isfinite(matrix).all(axis=1)))}


#: Readable names of the stored cross-validation splitters.
_CV_KINDS = {"RoundRobinGroups": "round-robin", "GroupKFold": "group k-fold",
             "KFold": "k-fold", "LeaveOneGroupOut": "leave one out",
             "LeaveOneOut": "leave one out"}


def _auto_folds_label(n_groups: int) -> str:
    """What the folds "Auto" are for ``n_groups`` groups of ROIs (0 or 1: not known yet)."""
    if n_groups < 2:
        return "Auto (7 folds, or leave one out)"
    return "Auto (7 folds)" if n_groups >= 7 else f"Auto (leave one out, {n_groups} folds)"


def describe_cv(cv_spec: Mapping[str, Any]) -> str:
    """How a model was cross-validated, e.g. ``"7 folds, round-robin over 20 samples"``.

    Reads the stored splitter (``type``, ``n_splits``, ``n_groups``,
    ``grouping_unit``) and the older one-key form (``{"cv": 7}``); ``"-"``
    when nothing is recorded.
    """
    if not cv_spec:
        return "-"
    if cv_spec.get("type") == "none":
        return "none"
    if "type" not in cv_spec:
        value = cv_spec.get("cv", next(iter(cv_spec.values())) if len(cv_spec) == 1 else None)
        return "-" if value is None else str(value)
    kind = _CV_KINDS.get(str(cv_spec["type"]), str(cv_spec["type"]))
    n_splits = cv_spec.get("n_splits")
    text = kind if n_splits is None else f"{n_splits} folds, {kind}"
    n_groups = cv_spec.get("n_groups")
    if n_groups is not None:
        # Fold groups are samples: ROIs with one sample label, or an ROI without one.
        text += f" over {n_groups} sample{'' if int(n_groups) == 1 else 's'}"
    return text


def model_label(model_record: ModelRecord) -> str:
    """The model's name (e.g. ``"PLS 7 LV, SNV"``), else its type; never its id."""
    return model_record.name or f"{model_record.model_type} model"


class ModelingView(QWidget):
    """Modeling controls for target editing, sample-set builds, and model fitting."""

    view_state_changed = pyqtSignal()
    #: Show the ROI table (target values of all ROIs).
    roi_table_requested = pyqtSignal()

    def __init__(
        self,
        viewer_state: ViewerState,
        project_state: ProjectState,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.state = viewer_state
        self.project_state = project_state
        self._selected_target_id: str | None = None
        self._selected_model_id: str | None = None
        self._last_calibration_set_id: str | None = None
        self._job_thread: QThread | None = None
        self._job_worker: BackgroundWorker | None = None
        # Hold the relay strongly so Qt callbacks remain connected for the full job lifetime.
        self._job_relay: object | None = None
        #: Set to stop the running fit (closing the window); None while no fit runs.
        self._fit_cancel: threading.Event | None = None
        self._cached_diagnostics_model_key: tuple[str, str] | None = None
        self._cached_diagnostics_model_artifact: dict[str, Any] | None = None
        # Models are immutable, so their CV outputs are read once per run.
        self._cached_cv_outputs_key: tuple[str, str] | None = None
        self._cached_cv_outputs: dict[str, Any] | None = None
        self._cached_workspace_diagnostics_token: tuple[Any, ...] | None = None
        self._cached_workspace_diagnostics_payload: dict[str, Any] | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._build_group())

        self.project_state.project_loaded.connect(self._invalidate_diagnostics_cache)
        self.project_state.project_loaded.connect(self._sync_selected_target)
        self.project_state.datasets_changed.connect(self._update_readiness_status)
        self.project_state.reference_corrections_changed.connect(self._update_readiness_status)
        self.project_state.targets_changed.connect(self._sync_selected_target)
        self.project_state.rois_changed.connect(self._invalidate_diagnostics_payload)
        self.project_state.rois_changed.connect(self._update_readiness_status)
        self.project_state.target_assignments_changed.connect(self._update_readiness_status)
        self.project_state.calibration_sets_changed.connect(self._invalidate_diagnostics_payload)
        self.project_state.calibration_sets_changed.connect(self._update_model_status)
        self.project_state.models_changed.connect(self._invalidate_diagnostics_cache)
        self.project_state.models_changed.connect(self._update_model_status)
        self.project_state.active_model_changed.connect(self._on_active_model_changed)
        self.state.units_changed.connect(self._update_readiness_status)
        self._sync_selected_target()

    def _build_group(self) -> QGroupBox:
        box = QGroupBox("Modeling")
        self._group_box = box
        layout = QVBoxLayout(box)
        layout.setSpacing(4)
        self._group_layout = layout

        action_panel = QWidget(box)
        action_panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        action_grid = QGridLayout(action_panel)
        action_grid.setContentsMargins(0, 0, 0, 0)
        action_grid.setHorizontalSpacing(8)
        action_grid.setVerticalSpacing(4)
        action_grid.setColumnStretch(0, 1)
        action_grid.setColumnStretch(1, 1)
        self._action_grid = action_grid

        def configure_status(label: QLabel) -> None:
            label.setStyleSheet(secondary_text_style())
            label.setWordWrap(True)
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        def configure_action(button: QToolButton) -> None:
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self.target_status_label = QLabel("Target: none")
        configure_status(self.target_status_label)
        action_grid.addWidget(self.target_status_label, 0, 0)

        self._calibration_set_status = QLabel("Calibration set: none")
        configure_status(self._calibration_set_status)
        action_grid.addWidget(self._calibration_set_status, 0, 1)

        self._readiness_status = QLabel("Ready: define or select a target.")
        configure_status(self._readiness_status)
        action_grid.addWidget(self._readiness_status, 2, 0)

        self._model_status = QLabel("Model: none")
        configure_status(self._model_status)
        action_grid.addWidget(self._model_status, 2, 1)

        self._btn_target = QToolButton()
        self._btn_target.setText("Target...")
        self._btn_target.setToolTip(wrap_tooltip("Select the target to model, or define a new "
                                                 "one with its unit (New Target...)"))
        configure_action(self._btn_target)
        self._btn_target.clicked.connect(self.select_target_btn_clicked)
        action_grid.addWidget(self._btn_target, 1, 0)

        self._btn_assign_target = QToolButton()
        self._btn_assign_target.setText("Target Values...")
        self._btn_assign_target.setToolTip(wrap_tooltip("Type the target values of all ROIs in the ROI table"))
        configure_action(self._btn_assign_target)
        self._btn_assign_target.clicked.connect(self.target_values_btn_clicked)
        action_grid.addWidget(self._btn_assign_target, 1, 1)

        self._btn_fit_model = QToolButton()
        self._btn_fit_model.setText("Fit Model")
        configure_action(self._btn_fit_model)
        self._btn_fit_model.clicked.connect(lambda: self.fit_model_btn_clicked())
        action_grid.addWidget(self._btn_fit_model, 3, 1)

        self._btn_fit_again = QToolButton()
        self._btn_fit_again.setText("Fit Again...")
        self._btn_fit_again.setToolTip(wrap_tooltip("Open the fit dialog with the selected model's settings, "
                                       "e.g. to fit with another number of components"))
        configure_action(self._btn_fit_again)
        self._btn_fit_again.clicked.connect(self.fit_again_btn_clicked)
        action_grid.addWidget(self._btn_fit_again, 3, 0)

        self._service_status = BusyStatusWidget(idle_text="Service: idle", parent=self)
        self._service_status.label.setWordWrap(True)
        action_grid.addWidget(self._service_status, 4, 0, 1, 2)

        layout.addWidget(action_panel)
        #: The Fit settings panel (the embedded fit form) of the main window, if any.
        self._fit_form: FitModelDialog | None = None
        self._fit_form_host = QVBoxLayout()
        self._fit_form_host.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(self._fit_form_host)
        self._fit_changed_label = QLabel("")
        self._fit_changed_label.setObjectName("ChangedMark")
        self._fit_changed_label.setWordWrap(True)
        layout.addWidget(self._fit_changed_label)
        self._fitted_key: tuple[Any, ...] | None = None
        #: The model whose settings the form shows (fitted with them, or loaded from it).
        self._fitted_run_id: str | None = None
        #: The Explore preview the form last followed: (recipe, signal unit).
        self._preview_seen: tuple[Any, str] | None = None
        self._fit_footer: QWidget | None = None
        layout.addStretch(1)

        return box

    # -- Fit settings panel ----------------------------------

    def embed_fit_settings(self, prepare: Callable[[FitModelDialog], None] | None = None
                           ) -> FitModelDialog:
        """Show the fit settings in this view instead of a dialog; returns the form.

        The main window calls this once, when the Model step is first shown:
        from then on Fit Model fits with what
        the form shows, the form shows the settings of the selected model
        until they are edited, and the preprocessing follows the Explore
        preview. Target and calibration set are in the form, so the status
        lines and the Target buttons above it go (the menus keep them).
        ``prepare`` pre-fills the new form (the user's defaults) before the
        selected model's settings are shown in it.
        """
        if self._fit_form is None:
            self._fit_form = self._new_fit_form()
            if prepare is not None:
                prepare(self._fit_form)
            self._fit_form.embed()
            self._fit_form_host.addWidget(self._fit_form)
            self._fit_form.watch_changes(self._update_fit_changed_mark)
            self._fit_form.watch_changes(self._follow_form_target)
            self.project_state.targets_changed.connect(self._refresh_fit_form_targets)
            self.project_state.project_loaded.connect(self._refresh_fit_form_targets)
            self.project_state.project_loaded.connect(self._on_project_loaded_for_form)
            self.project_state.rois_changed.connect(self._fit_form._update_readiness)
            self.project_state.target_assignments_changed.connect(
                self._fit_form._update_readiness)
            self.state.units_changed.connect(self._follow_explore_preview)
            self._preview_seen = (self.state.recipe, self.state.y_unit)
            for widget in (self._readiness_status, self._model_status,
                           self.target_status_label, self._calibration_set_status,
                           self._btn_target, self._btn_assign_target):
                widget.hide()
            self._group_box.setTitle("")
            self._group_box.setFlat(True)
            self._group_layout.setContentsMargins(0, 0, 0, 0)
            self._btn_fit_again.setText("Load Model Settings")
            self._btn_fit_again.setToolTip(wrap_tooltip("Show the selected model's settings again, "
                                           "discarding the changes made here"))
            self._build_fit_footer()
            self._update_fit_changed_mark()
            self._show_selected_model_settings()
        return self._fit_form

    def _build_fit_footer(self) -> None:
        """The actions of the form: the changed mark, Load Model Settings and Fit Model."""
        footer = QWidget()
        footer.setObjectName("FitFooter")
        layout = QVBoxLayout(footer)
        layout.setContentsMargins(6, 4, 6, 6)
        layout.setSpacing(4)
        for widget in (self._btn_fit_again, self._btn_fit_model, self._service_status):
            self._action_grid.removeWidget(widget)
        self._group_layout.removeWidget(self._fit_changed_label)
        layout.addWidget(self._fit_changed_label)
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(self._btn_fit_again, 1)
        row.addWidget(self._btn_fit_model, 1)
        layout.addLayout(row)
        layout.addWidget(self._service_status)
        self._btn_fit_model.setObjectName("PrimaryAction")
        # Only what happens is said: no "Service: idle" line under the buttons.
        status = self._service_status
        status.status_changed.connect(
            lambda text, _busy: status.label.setVisible(text != "Service: idle"))
        status.label.setVisible(status.label.text() != "Service: idle")
        self._fit_footer = footer
        self._group_layout.addWidget(footer)

    def take_fit_footer(self) -> QWidget | None:
        """The form's actions, to place them outside the scrolling settings (the dock).

        The caller owns their place and shows them with the Model step.
        """
        if self._fit_footer is not None:
            self._group_layout.removeWidget(self._fit_footer)
        return self._fit_footer

    @property
    def fit_form(self) -> FitModelDialog | None:
        """The Fit settings panel, when the view shows one."""
        return self._fit_form

    def _target_choices(self) -> list[tuple[str, str]]:
        return [(target_id, with_unit(target.name, target.unit))
                for target_id, target in sorted(self.project_state.targets.items(),
                                                key=lambda item: item[1].name.lower())]

    def _new_fit_form(self, preset_calibration_set: Any = None,
                      preset_recipe: Mapping[str, Any] | None = None) -> FitModelDialog:
        current = self.current_target()
        return FitModelDialog(
            self._target_choices(),
            default_target_id=(preset_calibration_set.target_id if preset_calibration_set is not None
                               else None if current is None else current.target_id),
            recipe=(PreprocessingRecipe.from_dict(preset_recipe) if preset_recipe is not None
                    else self.state.recipe),
            default_signal_unit=self.state.y_unit,
            readiness=self.fit_readiness,
            smallest_roi=self._smallest_labelled_roi,
            axis_unit=self._calibration_axis_unit,
            band_source=self._band_source,
            band_proposer=self._band_proposer,
            fold_warner=self._dialog_fold_warnings,
            fold_counter=self._dialog_fold_groups,
            is_class=self._is_class_target,
            pca_readiness=self._pca_readiness,
            parent=self,
        )

    def _refresh_fit_form_targets(self, *_args: Any) -> None:
        if self._fit_form is not None:
            current = self.current_target()
            self._fit_form.set_targets(self._target_choices(),
                                       None if current is None else current.target_id)

    def _follow_explore_preview(self, *_args: Any) -> None:
        """The form takes what changed in the Explore preview, and only that.

        A model's settings shown in the form stay when the preview changes in
        something else: opening a dataset switches the preview's signal unit,
        which must not replace the model's preprocessing by the preview's.
        """
        if self._fit_form is None:
            return
        preview = (self.state.recipe, self.state.y_unit)
        seen = self._preview_seen
        if preview == seen:
            return
        self._preview_seen = preview
        recipe, unit = preview
        unit_changed = seen is None or unit != seen[1]
        try:
            shown = self._fit_form.recipe
        except ValueError:
            shown = None
        if seen is None or shown is None:
            self._fit_form.apply_recipe(recipe, unit if unit_changed else None)
            return
        changed = {field.name: getattr(recipe, field.name) for field in fields(recipe)
                   if getattr(recipe, field.name) != getattr(seen[0], field.name)}
        if changed or unit_changed:
            self._fit_form.apply_recipe(replace(shown, **changed),
                                        unit if unit_changed else None)

    def _follow_form_target(self, *_args: Any) -> None:
        """The target chosen in the form is the view's target (ROI table column, summary)."""
        if self._fit_form is None:
            return
        target_id = self._fit_form._target_combo.currentData()
        if target_id is not None and str(target_id) != self._selected_target_id \
                and str(target_id) in self.project_state.targets:
            self._selected_target_id = str(target_id)
            self._update_target_status()
            self._update_model_status()

    def load_model_settings(self, model_record: ModelRecord) -> None:
        """Put a stored model's settings into the Fit settings panel."""
        form = self.embed_fit_settings()
        state = self.project_state
        calibration_set = state.calibration_sets.get(model_record.calibration_set_id)
        recipe = None if calibration_set is None else state.recipes.get(
            calibration_set.preprocessing_recipe_id)
        domain = state.input_contracts.get(model_record.input_contract_id)
        if calibration_set is not None:
            form.set_targets(self._target_choices(), calibration_set.target_id or None)
        if recipe is not None:
            form.apply_recipe(PreprocessingRecipe.from_dict(recipe),
                              None if domain is None else domain.required_signal_unit)
        form.apply_model(model_record, signal_unit=None if domain is None
                             else domain.required_signal_unit)
        self._fitted_key = form.settings_key()
        self._fitted_run_id = model_record.model_id
        self._update_fit_changed_mark()

    def shown_model(self) -> ModelRecord | None:
        """The model the workspace shows."""
        return self._resolved_workspace_model()

    def choose_components(self, n_components: int) -> None:
        """Put ``n_components`` into the Fit settings of the shown model, without fitting.

        Settings that belong to another model are replaced by those of the shown one;
        changes already made to its own settings stay.
        """
        model_record = self._resolved_workspace_model()
        if model_record is not None and self._fitted_run_id != model_record.model_id:
            self.load_model_settings(model_record)
        self.embed_fit_settings().set_components(n_components)

    def _on_project_loaded_for_form(self, *_args: Any) -> None:
        self._fitted_key = None
        self._fitted_run_id = None
        # The bands a fit showed in Explore are of the project before.
        state = self.state
        if state.bands_keep or state.bands_exclude:
            state.bands_keep = state.bands_exclude = ()
            state._image_cache = None
            state.units_changed.emit()
        self._show_selected_model_settings()

    def _show_selected_model_settings(self, *_args: Any) -> None:
        """The form shows the selected model's settings, unless they were edited.

        Edited settings stay (the mark says so; Load Model Settings discards
        them), and so do those a model was just fitted with (e.g. Auto
        components).
        """
        if self._fit_form is None:
            return
        run = self._resolved_workspace_model()
        if run is None or run.model_id == self._fitted_run_id \
                or self.fit_settings_changed():
            self._update_fit_changed_mark()
            return
        self.load_model_settings(run)

    def _update_fit_changed_mark(self, *_args: Any) -> None:
        if self._fit_form is None:
            return
        run = self.project_state.models.get(self._fitted_run_id or "")
        self._fit_form.set_fold_warning_shown(
            self._fitted_key is None or run is None
            or self._fit_form.settings_key() != self._fitted_key)
        if self._fitted_key is None or run is None:
            text = ""
        elif self._fit_form.settings_key() != self._fitted_key:
            text = f"● Changed since the last fit ('{model_label(run)}')"
        else:
            shown = self._resolved_workspace_model()
            other = shown is not None and shown.model_id != run.model_id
            text = f"Settings of '{model_label(run)}'" + (
                ", not of the model shown" if other else "")
        self._fit_changed_label.setText(text)
        changed = text.startswith("●")
        if self._fit_changed_label.property("changed") != changed:
            self._fit_changed_label.setProperty("changed", changed)
            style = self._fit_changed_label.style()
            if style is not None:
                style.unpolish(self._fit_changed_label)
                style.polish(self._fit_changed_label)
        self._fit_changed_label.setVisible(bool(text))

    def fit_settings_changed(self) -> bool:
        """Whether the Fit settings differ from those of the last fit or loaded model."""
        return (self._fit_form is not None and self._fitted_key is not None
                and self._fit_form.settings_key() != self._fitted_key)

    def visible_targets(self) -> list[TargetDefinition]:
        return sorted(
            self.project_state.targets.values(),
            key=lambda target: target.name,
        )

    def current_target(self) -> TargetDefinition | None:
        if self._selected_target_id is None:
            return None
        target = self.project_state.targets.get(self._selected_target_id)
        if target is None:
            return None
        return target

    @property
    def selected_target_id(self) -> str | None:
        return self._selected_target_id

    @property
    def selected_model_id(self) -> str | None:
        """The model selected on the Model page, or ``None``."""
        return self._selected_model_id

    @selected_target_id.setter
    def selected_target_id(self, value: str | None) -> None:
        self._selected_target_id = None if value is None else str(value)

    def _project_open(self) -> bool:
        if self.project_state.project_path is not None:
            return True
        QMessageBox.warning(
            self,
            "No project open",
            "No project open. Use File > New Project or File > Open Project first.",
        )
        return False

    def select_target_btn_clicked(self) -> None:
        """Select the target to model; with no target yet, define one (New Target)."""
        if not self._project_open():
            return
        targets = self.visible_targets()
        if not targets:
            self.new_target_btn_clicked()
            return
        dlg = TargetSelectionDialog(targets, self._selected_target_id, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        if dlg.selected_target_id is None and dlg.target_name:
            self._define_target(dlg.target_name, dlg.target_unit)
            return
        self._selected_target_id = dlg.selected_target_id
        self._update_target_status()
        self._update_model_status()

    def new_target_btn_clicked(self) -> str | None:
        """Define a new target (name and unit) and select it; its id, or ``None``."""
        if not self._project_open():
            return None
        dlg = NewTargetDialog([target.name for target in self.visible_targets()], parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        return self._define_target(dlg.target_name, dlg.target_unit, dlg.classes)

    def _define_target(self, name: str, unit: str, classes: list[str] | None = None) -> str:
        target = TargetDefinition(
            target_id=str(uuid.uuid4()),
            name=name,
            unit="" if classes else unit,
            value_type="class" if classes else "float",
            classes=classes,
            missing_value_policy="allowed",
            created_at=now_iso(),
        )
        self.project_state.define_target(target)
        self._selected_target_id = target.target_id
        self._update_target_status()
        self._update_model_status()
        return target.target_id

    def target_values_btn_clicked(self) -> None:
        """Open the ROI table on the selected target (ROI/target contract)."""
        if not self._project_open():
            return
        self.roi_table_requested.emit()

    def fit_again_btn_clicked(self) -> None:
        """Open the fit dialog with the selected model's settings (e.g. other components)."""
        model_record = self._resolved_workspace_model()
        if model_record is None:
            QMessageBox.information(self, "No model", "Select a fitted model first.")
            return
        if self._fit_form is not None:
            self.load_model_settings(model_record)
            return
        self.fit_model_btn_clicked(preset=model_record)

    def _show_bands_in_explore(self, recipe: PreprocessingRecipe) -> None:
        """The Explore preview shows the fit's band selection (unselected bands blank)."""
        state = self.state
        before = (state.bands_keep, state.bands_exclude)
        state.show_bands_of(recipe)
        if (state.bands_keep, state.bands_exclude) == before:
            return
        state._image_cache = None
        # The form holds these bands already; only the user's edits of the preview
        # change the form (a fit must not take Explore's other preprocessing).
        self._preview_seen = (state.recipe, state.y_unit)
        state.units_changed.emit()

    def _band_proposer(self, target_id: str, recipe: PreprocessingRecipe, model_type: str,
                       hyperparameters: dict[str, Any], fit_spec: FitSpec | None
                       ) -> ProposalRun | None:
        """A band proposal through the facade (headless contract, Band proposal)."""
        project = self.project_state.project
        target = self.project_state.targets.get(target_id)
        if project is None or target is None:
            return None

        def run(progress: Callable[[int, int], None], cancel: Callable[[], bool]) -> Any:
            return project.propose_bands(target, recipe=recipe, model=model_type,
                                         fit_spec=fit_spec, progress=progress, cancel=cancel,
                                         **hyperparameters)

        return run

    def _band_source(self, target_id: str, signal_unit: str,
                     recipe: PreprocessingRecipe) -> BandSource | None:
        """Mean spectrum of the ROIs a fit of the target uses, and the selected model's VIP or coefficients."""
        state = self.project_state
        rois = [roi for roi_id, roi in state.rois.items() if roi.role == "calibration"
                and (assignment := state.target_assignments.get((roi_id, target_id))) is not None
                and assignment.value is not None]
        path = state.project_path
        if not rois or path is None:
            return None
        datasets, reference_corrections = dict(state.datasets), dict(state.reference_corrections)
        from ..modeling import roi_spectrum_summaries

        # A model has one axis: only the ROIs that share the first one's.
        shared = rois[0].axis
        roi_axis = np.asarray(shared.values)
        rois = [roi for roi in rois if roi.axis.same_as(shared)]

        def load() -> tuple[np.ndarray, np.ndarray]:
            summaries, skipped = roi_spectrum_summaries(
                str(path), rois, datasets=datasets, reference_corrections=reference_corrections,
                signal_unit=signal_unit, recipe=recipe)
            if not summaries:
                log_and_raise("No ROI gives {} spectra: {}", signal_unit,
                              "; ".join(sorted(set(skipped.values()))) or "no spectra")
            means = np.stack([np.asarray(s.mean, dtype=np.float64)
                              for s in summaries.values()])
            return recipe.output_wavelengths(roi_axis), means.mean(axis=0)

        guide = None
        payload = self.workspace_diagnostics_payload() or {}
        axis = payload.get("spectral_axis") if payload.get("axis_unit") == shared.unit else None
        for key, label in (("vip", "VIP"), ("coefficients", "Coefficient")):
            values = payload.get(key)
            if values is not None and axis is not None and np.size(values) == np.size(axis):
                guide = (np.asarray(axis, dtype=float), np.asarray(values, dtype=float), label)
                break
        return BandSource(load=load, guide=guide,
                          axis_label=shared.label)

    def _calibration_axis_unit(self) -> str:
        """The unit of the calibration ROIs' axis, in which a fit takes its band ranges."""
        rois = self.project_state.rois.values()
        first = next((roi for roi in rois if roi.role == "calibration"), None)
        return self.state.wavelength_unit if first is None else first.wavelength_unit

    def fit_model_btn_clicked(self, preset: ModelRecord | None = None) -> None:
        if self._job_thread is not None:
            return
        state = self.project_state
        if state.project_path is None:
            QMessageBox.warning(self, "No project open", "Open a project before fitting a model.")
            return
        if not state.targets and (self._fit_form is None or self._fit_form.model_type != "PCA"):
            QMessageBox.information(self, "No target", "Define a target and its values first, or "
                                                       "fit a PCA, which needs none.")
            return
        preset_calibration_set = (None if preset is None
                             else state.calibration_sets.get(preset.calibration_set_id))
        preset_recipe = (None if preset_calibration_set is None else state.recipes.get(
            preset_calibration_set.preprocessing_recipe_id))
        if self._fit_form is not None and preset is None:
            dlg = self._fit_form
            if not dlg.ready:
                QMessageBox.information(self, "Cannot fit yet", dlg.readiness_text)
                return
            try:
                dlg.recipe  # noqa: B018 (validates the preprocessing)
            except ValueError as exc:
                QMessageBox.warning(self, "Preprocessing", str(exc))
                return
        else:
            dlg = self._new_fit_form(preset_calibration_set, preset_recipe)
            if preset is not None:
                domain = state.input_contracts.get(preset.input_contract_id)
                dlg.apply_model(
                    preset, signal_unit=None if domain is None else domain.required_signal_unit)
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
        if dlg.model_type in ("PCA", "PLS-DA"):
            self._fit_with_project(dlg)
            return
        self._selected_target_id = dlg.target_id
        # Read once: showing the bands in Explore changes the preview, which must not
        # put Explore's other preprocessing into the form (or into this fit).
        fit_recipe = dlg.recipe
        self._show_bands_in_explore(fit_recipe)
        planned = self._plan_fit_calibration_set(dlg.target_id, fit_recipe)
        if planned is None:
            return
        calibration_set, is_new, recipe = planned
        # Like Project.fit: check, fit, and store the recipe and calibration set only with the model.
        preflight_error = self._validate_fit_preflight(
            calibration_set=calibration_set,
            cv=dlg.cv,
            required_signal_unit=dlg.signal_unit,
        )
        if preflight_error is not None:
            QMessageBox.warning(self, "Fit model failed", preflight_error)
            return
        input_contract = resolve_input_contract(self._build_input_contract(
            calibration_set=calibration_set,
            required_signal_unit=dlg.signal_unit,
        ), self.project_state.input_contracts)
        project_path = self._require_project_path()
        target = self.project_state.targets.get(calibration_set.target_id)
        target_name = None if target is None else target.name
        resolved_input_contracts = dict(self.project_state.input_contracts)
        resolved_input_contracts[input_contract.input_contract_id] = input_contract
        datasets = dict(self.project_state.datasets)
        reference_corrections = dict(self.project_state.reference_corrections)
        rois = dict(self.project_state.rois)
        target_assignments = dict(self.project_state.target_assignments)
        recipes = dict(self.project_state.recipes)
        recipes.setdefault(calibration_set.preprocessing_recipe_id, recipe.to_dict())

        from ..modeling import fit_model as fit_project_model

        # A fit specification, when the choices need one, also carries the
        # fold rule (cv and a fit_spec that sets the folds are not combined).
        fit_spec = dlg.fit_spec
        cv: int | str | None = dlg.cv if fit_spec is None else None
        hyperparameters = dlg.hyperparameters
        model_type = dlg.model_type  # read here, on the UI thread, as every setting
        cancel = threading.Event()

        def job():
            return fit_project_model(
                project_path=project_path,
                calibration_set=calibration_set,
                datasets=datasets,
                reference_corrections=reference_corrections,
                rois=rois,
                target_assignments=target_assignments,
                recipes=recipes,
                input_contracts=resolved_input_contracts,
                input_contract_id=input_contract.input_contract_id,
                model_type=model_type,
                hyperparameters=hyperparameters,
                cv=cv,
                fit_spec=fit_spec,
                target_name=target_name,
                cancel=cancel.is_set,
            )

        # The settings this fit uses: the form stays editable while it runs.
        fitted_key = None if self._fit_form is None else self._fit_form.settings_key()
        job_project = self.project_state.project
        self._fit_cancel = cancel
        self._set_busy(True, "Fitting model...")
        self._job_thread, self._job_worker, self._job_relay = start_background_job(
            owner=self,
            fn=job,
            on_success=lambda model_result: self._on_fit_model_success(
                model_result=model_result,
                input_contract=input_contract,
                project_path=project_path,
                calibration_set=calibration_set if is_new else None,
                recipe=recipe,
                fitted_key=fitted_key,
                job_project=job_project,
            ),
            on_error=lambda msg: self._on_job_error("Fit model failed", msg),
            on_finished=self._clear_job,
        )

    def _fit_with_project(self, dlg: FitModelDialog) -> None:
        """Fit a PCA or a PLS-DA: the library plans, computes and stores it."""
        project, project_path = self.project_state.project, self._require_project_path()
        if project is None:
            return
        pca = dlg.model_type == "PCA"
        target = None if pca else self.project_state.targets[dlg.target_id]
        if target is not None:
            self._selected_target_id = target.target_id
        recipe, fit_spec = dlg.recipe, dlg.fit_spec
        self._show_bands_in_explore(recipe)
        arguments: dict[str, Any] = dict(
            recipe=recipe, model=dlg.model_type, unit=dlg.signal_unit, fit_spec=fit_spec,
            **dlg.hyperparameters)
        if not pca and fit_spec is None:
            arguments["cv"] = dlg.cv
        cancel = threading.Event()
        fitted_key = None if self._fit_form is None else self._fit_form.settings_key()

        def done(fitted: ComputedFit) -> None:
            if self._job_result_is_stale(project_path, what="model", job_project=project):
                return
            if self._fit_form is not None:
                self._fitted_key, self._fitted_run_id = fitted_key, fitted.run.model_id

            def stored(_result: Any) -> None:
                self._last_calibration_set_id = fitted.calibration_set.calibration_set_id
                self._service_status.set_idle(f"Service: model {fitted.run.name}")
                self._update_model_status()
                self._update_fit_changed_mark()

            self.project_state.write_in_background(
                window=self.window(), text="Saving the model in the project…",
                write=lambda: self.project_state.save_fit(fitted), on_done=stored,
                on_error=lambda message: self._on_job_error("Fit model failed", message))

        self._fit_cancel = cancel
        self._set_busy(True, "Fitting model...")
        self._job_thread, self._job_worker, self._job_relay = start_background_job(
            owner=self, fn=lambda: project.compute_fit(target, cancel=cancel.is_set, **arguments),
            on_success=done, on_error=lambda msg: self._on_job_error("Fit model failed", msg),
            on_finished=self._clear_job)

    def _smallest_labelled_roi(self, target_id: str) -> int | None:
        """Pixel count of the smallest ROI with a value for ``target_id`` (the draw limit)."""
        state = self.project_state
        counts = [roi.n_pixels for roi in state.rois.values()
                  if (roi.roi_id, target_id) in state.target_assignments
                  and roi.role == "calibration"]
        return min(counts) if counts else None

    def _is_class_target(self, target_id: str) -> bool:
        target = self.project_state.targets.get(target_id)
        return target is not None and target.is_class

    def _pca_readiness(self) -> tuple[str, bool]:
        """What a PCA would use: every calibration ROI."""
        rois = [roi for roi in self.project_state.rois.values() if roi.role == "calibration"]
        n_datasets = len({roi.dataset_id for roi in rois})
        return (f"The PCA uses {len(rois)} calibration ROIs from {n_datasets} dataset(s)."
                if rois else "No calibration ROI yet.", bool(rois))

    def fit_readiness(self, target_id: str) -> tuple[str, bool]:
        """What a fit of ``target_id`` would use, per data file; and whether it can run."""
        state = self.project_state
        per_file: dict[str, list[int]] = {}
        for roi in state.rois.values():
            counts = per_file.setdefault(roi.dataset_id, [0, 0, 0])
            if roi.role == "prediction":
                counts[2] += 1
                continue
            counts[1] += 1
            counts[0] += (roi.roi_id, target_id) in state.target_assignments
        lines = []
        for dataset_id, (labelled, total, predicted) in sorted(
                per_file.items(), key=lambda item: self._data_file_name(item[0]).lower()):
            text = (f"{self._data_file_name(dataset_id)}: {labelled} of {total} ROIs "
                    "have a value")
            if predicted:
                text += f" ({predicted} prediction ROI(s) not used)"
            lines.append(text)
        calibration_set = preview_calibration_set(  # logs nothing: asking is not a failed fit
            rois=state.rois, target_assignments=state.target_assignments,
            target_id=target_id, target_name=self._target_name(target_id))
        if isinstance(calibration_set, str):
            lines.append(f"Cannot fit: {calibration_set}")
            return "\n".join(lines), False
        lines.append(f"The model uses {len(calibration_set.roi_ids)} ROIs from "
                     f"{len(calibration_set.dataset_ids)} dataset(s).")
        return "\n".join(lines), True

    def _target_name(self, target_id: str) -> str | None:
        target = self.project_state.targets.get(target_id)
        return target.name if target is not None else None

    def _data_file_name(self, dataset_id: str) -> str:
        return self.project_state.data_file_label(dataset_id)

    def _plan_fit_calibration_set(self, target_id: str, recipe: PreprocessingRecipe
                             ) -> tuple[CalibrationSet, bool, PreprocessingRecipe] | None:
        """The stored calibration set of the target's labelled ROIs with ``recipe``, or a new one."""
        state = self.project_state
        try:
            calibration_set, is_new = resolve_calibration_set(
                rois=state.rois, target_assignments=state.target_assignments,
                target_id=target_id, recipe_id=recipe_id_for(recipe),
                calibration_sets=state.calibration_sets, target_name=self._target_name(target_id))
        except ValueError as exc:
            logger.error("No calibration set for the fit: {}", exc)
            QMessageBox.warning(self, "Fit model failed", str(exc))
            return None
        return calibration_set, is_new, recipe

    def _validate_fit_preflight(
        self,
        *,
        calibration_set: CalibrationSet,
        cv: int | str,
        required_signal_unit: str,
    ) -> str | None:
        stale_message = self._stale_message(calibration_set)
        if stale_message is not None:
            return stale_message
        n_roi_groups = self._calibration_set_group_count(calibration_set)
        cv_error = self._validate_cv_preflight(n_roi_groups=n_roi_groups, cv=cv)
        if cv_error is not None:
            return cv_error
        input_contract_error = self._validate_input_contract_preflight(
            calibration_set=calibration_set,
            required_signal_unit=required_signal_unit,
        )
        if input_contract_error is not None:
            return input_contract_error
        return None

    def _stale_message(self, calibration_set: CalibrationSet) -> str | None:
        """Why a stored calibration set cannot be refit (a planned one is never stale)."""
        if calibration_set.calibration_set_id not in self.project_state.calibration_sets:
            return None
        return self.project_state.stale_calibration_set_message(calibration_set.calibration_set_id)

    def _default_calibration_set_id(self) -> str | None:
        current_target = self.current_target()
        if self._last_calibration_set_id in self.project_state.calibration_sets and (
            current_target is None
            or self.project_state.calibration_sets[self._last_calibration_set_id].target_id
            == current_target.target_id
        ):
            return self._last_calibration_set_id
        if current_target is not None:
            for calibration_set in self.project_state.calibration_sets.values():
                if calibration_set.target_id == current_target.target_id:
                    return calibration_set.calibration_set_id
            return None
        return next(iter(self.project_state.calibration_sets), None)

    def _build_input_contract(
        self,
        *,
        calibration_set: CalibrationSet,
        required_signal_unit: str,
    ) -> InputContract:
        stale_message = self._stale_message(calibration_set)
        if stale_message is not None:
            log_and_raise("{}", stale_message)
        state = self.project_state  # the rule of Project.fit: every ROI checked, one domain
        return training_input_contract(calibration_set, state.rois, state.datasets,
                                      state.reference_corrections, required_signal_unit)

    def fold_warnings_for(self, calibration_set: CalibrationSet, *, fit_spec: Any) -> list[str]:
        """The fold warnings (in words) a fit of ``calibration_set`` with ``fit_spec`` would record."""
        return self._predicted_warnings(list(calibration_set.roi_ids), calibration_set.target_id,
                                        fit_spec, None)

    def _predicted_warnings(self, roi_ids: list[str], target_id: str, fit_spec: Any,
                            cv: Any) -> list[str]:
        from ..modeling import predicted_fold_warnings

        try:
            codes = predicted_fold_warnings(
                roi_ids=roi_ids, target_id=target_id, rois=self.project_state.rois,
                target_assignments=self.project_state.target_assignments, fit_spec=fit_spec,
                cv=cv)
        except ValueError:  # an impossible request: the fit itself explains it
            return []
        return fold_warning_text(codes)

    def _dialog_fold_warnings(self, target_id: str, fit_spec: Any, cv: Any) -> list[str]:
        """Fold warnings for the fit dialog: all ROIs with a value for the target."""
        return self._predicted_warnings(self._calibration_roi_ids(target_id), target_id,
                                        fit_spec, cv)

    def _dialog_fold_groups(self, target_id: str, group_by: str) -> int:
        """How many groups of ROIs the validation holds out, one after another."""
        from ..modeling._service import fold_groups

        calibration: Any = SimpleNamespace(roi_ids=self._calibration_roi_ids(target_id),
                                           target_id=target_id)
        state = self.project_state
        return len(set(fold_groups(group_by, calibration, state.rois,
                                   state.target_assignments).tolist()))

    def _calibration_roi_ids(self, target_id: str) -> list[str]:
        """The ROIs a model of ``target_id`` is fitted to."""
        return [roi_id for roi_id, roi in self.project_state.rois.items()
                if (roi_id, target_id) in self.project_state.target_assignments
                and roi.role == "calibration"]

    def _calibration_set_label(self, calibration_set: CalibrationSet) -> str:
        """``"20 ROIs, SNV"``: the ROI count and the recipe (ids stay in tooltips and exports)."""
        n = len(calibration_set.roi_ids)
        recipe = self.project_state.recipes.get(calibration_set.preprocessing_recipe_id)
        described = "none" if recipe is None else PreprocessingRecipe.from_dict(recipe).describe()
        rois = f"{n} ROI" if n == 1 else f"{n} ROIs"
        return rois if described == "none" else f"{rois}, {described}"

    def _sync_selected_target(self) -> None:
        visible_targets = self.visible_targets()
        visible_target_ids = {target.target_id for target in visible_targets}
        if self._selected_target_id not in visible_target_ids:
            self._selected_target_id = None if not visible_targets else visible_targets[0].target_id
        self._update_target_status()
        self._update_model_status()
        self._update_readiness_status()

    def select_model(self, model_id: str | None) -> None:
        selected_model_id = None if model_id is None else str(model_id)
        if selected_model_id not in self.project_state.models:
            selected_model_id = None
        if selected_model_id == self._selected_model_id:
            return
        self._selected_model_id = selected_model_id
        self._invalidate_diagnostics_cache()
        self._update_model_status()
        self._show_selected_model_settings()

    def workspace_summary(self) -> dict[str, Any]:
        model_record = self._resolved_workspace_model()
        calibration_set = self._resolved_workspace_calibration_set(model_record=model_record)
        target = self._resolved_workspace_target(model_record=model_record, calibration_set=calibration_set)
        target_text = "none"
        if target is not None:
            target_text = with_unit(target.name, target.unit)

        roi_count = 0
        pixel_count = 0
        if calibration_set is not None:
            roi_count = len(calibration_set.roi_ids)
            pixel_count = sum(
                int(self.project_state.rois[roi_id].n_pixels)
                for roi_id in calibration_set.roi_ids
                if roi_id in self.project_state.rois
            )

        dataset_count = 0 if calibration_set is None else len({
            self.project_state.rois[roi_id].dataset_id for roi_id in calibration_set.roi_ids
            if roi_id in self.project_state.rois})
        signal_text = "-"
        if model_record is not None:
            domain = self.project_state.input_contracts.get(model_record.input_contract_id)
            recipe = None if calibration_set is None else \
                self.project_state.recipes.get(calibration_set.preprocessing_recipe_id)
            if domain is not None:
                signal_text = f"{signal_label(domain.required_signal_unit)}, {recipe_text(recipe)}"

        model_text = "none"
        components_text = "-"
        cv_text = "-"
        r2_text = "-"
        rmsecv_text = "-"
        bias_text = "-"
        if model_record is not None:
            model_text = model_label(model_record)
            n_components = model_record.hyperparameters.get("n_components")
            if n_components is not None:
                components_text = str(n_components)
            cv_text = describe_cv(model_record.cv_spec)
            if "r2" in model_record.metrics:
                r2_text = f"{float(model_record.metrics['r2']):.4g}"
            if "rmsecv" in model_record.metrics:
                rmsecv_text = f"{float(model_record.metrics['rmsecv']):.4g}"
            if "bias" in model_record.metrics:
                bias_text = f"{float(model_record.metrics['bias']):.4g}"
        roi_metrics, pixel_metrics, warnings = self._level_metrics(model_record)

        return {
            "title": "Model diagnostics",
            "target": target_text,
            "calibration_set": "none" if calibration_set is None else self._calibration_set_label(calibration_set),
            "model": model_text,
            "components": components_text,
            "cv": cv_text,
            "roi_count": str(roi_count),
            "dataset_count": str(dataset_count),
            "pixel_count": str(pixel_count),
            "signal": signal_text,
            "r2": r2_text,
            "rmsecv": rmsecv_text,
            "bias": bias_text,
            "roi_metrics": roi_metrics,
            "pixel_metrics": pixel_metrics,
            "warnings": warnings,
            "readiness": self._readiness_status.text(),
        }

    def _level_metrics(self, model_record: ModelRecord | None
                       ) -> tuple[list[tuple[str, str]], list[tuple[str, str]], str]:
        """(label, value) rows *per ROI* and *per pixel*, and the fold warnings in words.

        Per ROI: over ROI means (the model's quality); per pixel: over single
        spectra (model-workspace-diagnostics contract, Levels).
        """
        if model_record is None:
            return [], [], ""
        metrics = model_record.metrics

        def value(key: str) -> str | None:
            number = metrics.get(key)
            return None if number is None else f"{float(number):.4g}"

        r2y = None
        payload = self.workspace_diagnostics_payload() or {}  # cached per run
        curve = payload.get("component_curve")
        n = model_record.hyperparameters.get("n_components")
        if isinstance(curve, dict) and curve.get("r2y_cum_roi") is not None \
                and isinstance(n, (int, np.integer)) \
                and 1 <= int(n) <= np.size(curve["r2y_cum_roi"]):
            r2y = f"{float(np.asarray(curve['r2y_cum_roi'])[int(n) - 1]):.4g}"
        roi = [(label, text) for label, text in (
            ("Balanced accuracy", value("balanced_accuracy")),
            ("Wrong class (CV)", None if "n_wrong_rois" not in metrics else
             f"{int(metrics['n_wrong_rois'])} of {int(metrics['n_rois'])} ROIs"),
            ("Q² over all classes", value("q2")), ("R²X", value("r2x")),
            ("R²Y (fit)", r2y), ("Q² (CV R²)", value("r2")), ("RMSEE (per ROI)", value("rmsee")),
            ("RMSECV (per ROI)", value("rmsecv")), ("Bias", value("bias")), ("RPD", value("rpd")))
            if text is not None]
        pixel = [(label, text) for label, text in (
            ("R² (CV)", value("pixel_r2")), ("RMSEE (per pixel)", value("pixel_rmsee")),
            ("RMSECV (per pixel)", value("pixel_rmsecv")), ("RPD", value("pixel_rpd")),
            ("Pixels", None if metrics.get("n_pixels") is None
             else str(int(metrics["n_pixels"]))))
            if text is not None]
        codes = model_record.cv_spec.get("warnings")
        warnings = "; ".join(fold_warning_text(codes)) if codes else ""
        return roi, pixel, warnings

    def workspace_diagnostics_provenance(self) -> dict[str, str]:
        """Provenance lines for exported diagnostics (Plot panel policy)."""
        provenance = {"project_id": str(self.project_state.project_meta.get("project_id", ""))}
        model_record = self._resolved_workspace_model()
        if model_record is None:
            return provenance
        calibration_set = self._resolved_workspace_calibration_set(model_record=model_record)
        target = self._resolved_workspace_target(model_record=model_record, calibration_set=calibration_set)
        provenance["model_id"] = model_record.model_id
        provenance["model_type"] = model_record.model_type
        provenance["calibration_set_id"] = model_record.calibration_set_id
        if calibration_set is not None:
            provenance["dataset_ids"] = ", ".join(calibration_set.dataset_ids)
            provenance["recipe_id"] = calibration_set.preprocessing_recipe_id
        input_contract = self.project_state.input_contracts.get(model_record.input_contract_id)
        provenance["input_contract_id"] = model_record.input_contract_id
        if input_contract is not None:
            provenance["signal_unit"] = input_contract.required_signal_unit
        if target is not None:
            provenance["target"] = target.name
            provenance["target_unit"] = target.unit
        n_components = model_record.hyperparameters.get("n_components")
        if n_components is not None:
            provenance["components"] = str(n_components)
        provenance["cv"] = ", ".join(f"{key}={value}"
                                     for key, value in model_record.cv_spec.items())
        return provenance

    def workspace_diagnostics_payload(self) -> dict[str, Any] | None:
        """Return one stable diagnostics payload for the selected Model workspace run.

        The payload object is cached by the selected run and loaded artifact
        identities so repeated shell refreshes can treat unchanged diagnostics as
        a no-op redraw.
        """
        model_record = self._resolved_workspace_model()
        if model_record is None:
            self._cached_workspace_diagnostics_token = None
            self._cached_workspace_diagnostics_payload = None
            return None

        calibration_set = self._resolved_workspace_calibration_set(model_record=model_record)
        target = self._resolved_workspace_target(model_record=model_record, calibration_set=calibration_set)
        target_unit = "" if target is None else target.unit

        cv_outputs = model_record.artifact_refs.get("cv_outputs")
        if (
            not isinstance(cv_outputs, dict)
            or cv_outputs.get("y_true_roi") is None
            or cv_outputs.get("y_pred_roi") is None
        ):
            cv_outputs = self._load_model_cv_outputs(model_record)
        if not isinstance(cv_outputs, dict):
            self._cached_workspace_diagnostics_token = None
            self._cached_workspace_diagnostics_payload = None
            return None
        y_true_roi = cv_outputs.get("y_true_roi")
        y_pred_roi = cv_outputs.get("y_pred_roi")
        if model_record.model_type == "PCA":  # no values: one place per ROI, for its scores
            y_true_roi = y_pred_roi = cv_outputs["y_true_roi"] = cv_outputs["y_pred_roi"] = \
                np.zeros(np.size(cv_outputs["roi_ids"]), dtype=np.float32)
        if y_true_roi is None or y_pred_roi is None:
            self._cached_workspace_diagnostics_token = None
            self._cached_workspace_diagnostics_payload = None
            return None

        artifact = self._load_model_artifact(model_record)
        roi_ids = cv_outputs.get("roi_ids")
        roi_names = None if roi_ids is None else tuple(
            self.project_state.rois[str(roi_id)].name
            if str(roi_id) in self.project_state.rois else str(roi_id)
            for roi_id in np.asarray(roi_ids, dtype=object).reshape(-1)
        )
        token = (
            model_record.model_id,
            target_unit,
            id(cv_outputs),
            id(y_true_roi),
            id(y_pred_roi),
            id(roi_ids),
            roi_names,  # a renamed ROI changes the exported names
            id(artifact),
        )
        if self._cached_workspace_diagnostics_token == token:
            return self._cached_workspace_diagnostics_payload

        payload: dict[str, Any] = {
            "kind": model_record.model_type,
            "target_unit": target_unit,
            "y_true_roi": np.asarray(y_true_roi, dtype=np.float32),
            "y_pred_roi": np.asarray(y_pred_roi, dtype=np.float32),
        }
        if roi_ids is not None:
            payload["roi_ids"] = np.asarray(roi_ids, dtype=object).reshape(-1)
            payload["roi_names"] = roi_names
        payload.update(_roi_score_payload(artifact))
        if artifact is not None:
            coefficients = artifact.get("coef_")
            if coefficients is not None:
                coef_arr = np.asarray(coefficients, dtype=np.float32).squeeze()
                if coef_arr.ndim == 2:
                    coef_arr = coef_arr[:, 0]
                if coef_arr.ndim == 1:
                    payload["coefficients"] = coef_arr
            loadings = artifact.get("x_loadings_")
            if loadings is None:
                loadings = artifact.get("loadings_")
            if loadings is not None:
                loadings_arr = np.asarray(loadings, dtype=np.float32).squeeze()
                if loadings_arr.ndim == 2:
                    loadings_arr = loadings_arr[:, 0]
                if loadings_arr.ndim == 1:
                    payload["loadings"] = loadings_arr
            wavelengths = artifact.get("wavelengths")
            if wavelengths is not None:
                spectral_axis = np.asarray(wavelengths, dtype=np.float32).squeeze()
                if spectral_axis.ndim == 1:
                    payload["spectral_axis"] = spectral_axis
                    payload["axis_unit"] = artifact.get("wavelength_unit", "nm")
            payload.update(_component_payload(model_record, artifact))
            if model_record.model_type in ("PCA", "PLS-DA"):
                payload.pop("coefficients", None)  # one vector per component or class
            if model_record.model_type == "PLS-DA" and self.project_state.project is not None:
                payload["class_report"] = Model(self.project_state.project,
                                                model_record).class_report()
                payload["coef_cs_classes"] = np.asarray(artifact["coef_cs"], dtype=np.float32)
        self._cached_workspace_diagnostics_token = token
        self._cached_workspace_diagnostics_payload = payload
        return payload

    def _load_model_cv_outputs(self, model_record: ModelRecord) -> dict[str, Any] | None:
        project_path = self.project_state.project_path
        if not project_path:
            return None
        cache_key = (project_path, model_record.model_id)
        if self._cached_cv_outputs_key == cache_key:
            return self._cached_cv_outputs
        try:
            artifact_refs = load_model_artifact_refs(
                project_path,
                model_record.model_id,
                keys=("cv_outputs",),
            )
        except Exception as exc:
            logger.warning(
                "Could not load model CV outputs '{}': {}",
                model_record.model_id,
                exc,
            )
            return None
        cv_outputs = artifact_refs.get("cv_outputs")
        self._cached_cv_outputs_key = cache_key
        self._cached_cv_outputs = cv_outputs if isinstance(cv_outputs, dict) else None
        return self._cached_cv_outputs

    def _load_model_artifact(self, model_record) -> dict[str, Any] | None:
        project_path = self.project_state.project_path
        if not project_path:
            return None
        cache_key = (project_path, model_record.model_id)
        if self._cached_diagnostics_model_key == cache_key:
            return self._cached_diagnostics_model_artifact
        try:
            artifact_refs = load_model_artifact_refs(
                project_path,
                model_record.model_id,
                keys=("prediction_model", "diagnostics", "component_curve"),
            )
        except Exception as exc:
            logger.warning(
                "Could not load model diagnostics artifact '{}': {}",
                model_record.model_id,
                exc,
            )
            return None
        artifact = {}
        prediction_model = artifact_refs.get("prediction_model")
        diagnostics = artifact_refs.get("diagnostics")
        if isinstance(prediction_model, dict):
            artifact.update(prediction_model)
        if isinstance(diagnostics, dict):
            artifact.update(diagnostics)
        curve = artifact_refs.get("component_curve")
        if isinstance(curve, dict) and curve:
            artifact["component_curve"] = curve
        if not artifact:
            return None
        self._cached_diagnostics_model_key = cache_key
        self._cached_diagnostics_model_artifact = artifact
        return artifact

    def _update_target_status(self) -> None:
        target = self.current_target()
        if target is None:
            self.target_status_label.setText("Target: none")
            self.view_state_changed.emit()
            return
        label = with_unit(target.name, target.unit)
        self.target_status_label.setText(f"Target: {label}")
        self.view_state_changed.emit()

    def _update_model_status(self) -> None:
        model_record = self._resolved_workspace_model()
        calibration_set = self._resolved_workspace_calibration_set(model_record=model_record)
        if calibration_set is None:
            self._calibration_set_status.setText("Calibration set: none")
        else:
            suffix = (
                " (stale: deleted ROI)"
                if self.project_state.missing_roi_ids_for_calibration_set(calibration_set.calibration_set_id)
                else ""
            )
            self._calibration_set_status.setText(
                f"Calibration set: {self._calibration_set_label(calibration_set)}{suffix}")

        if model_record is None:
            self._model_status.setText("Model: none")
        else:
            metric = model_record.metrics.get("rmsecv")
            suffix = "" if metric is None else f" | RMSECV (per ROI)={float(metric):.4g}"
            self._model_status.setText(f"Model: {model_label(model_record)}{suffix}")
        self._update_readiness_status()
        self.view_state_changed.emit()

    def _on_active_model_changed(self, model_id: str) -> None:
        logger.info("Active model -> {}", model_id)
        self._invalidate_diagnostics_cache()
        self._update_model_status()
        self._show_selected_model_settings()

    def _invalidate_diagnostics_cache(self) -> None:
        """Forget the model results read from the file (a model was added, renamed or retired:
        retiring deletes its per-pixel diagnostics) and the payload built from them."""
        self._cached_diagnostics_model_key = None
        self._cached_diagnostics_model_artifact = None
        self._cached_cv_outputs_key = None
        self._cached_cv_outputs = None
        self._invalidate_diagnostics_payload()

    def _invalidate_diagnostics_payload(self) -> None:
        """Build the payload again (ROI names, sample labels) from the results already read:
        an ROI or sample-set change leaves a stored model's results as they are, and reading
        them again costs seconds on a network drive."""
        self._cached_workspace_diagnostics_token = None
        self._cached_workspace_diagnostics_payload = None

    def _require_project_path(self) -> str:
        project_path = self.project_state.project_path
        if project_path is not None:
            return project_path
        log_and_raise(
            "ModelingView requires an open project before starting a background job.", error=RuntimeError,
        )

    def _update_readiness_status(self) -> None:
        model_record = self._resolved_workspace_model()
        if model_record is not None:
            message = f"Ready: model {model_label(model_record)} is available for prediction."
            stale_message = self.project_state.stale_calibration_set_message(model_record.calibration_set_id)
            if stale_message is not None:
                message += f" {stale_message}"
            codes = model_record.cv_spec.get("warnings")
            if codes:
                message += " Validation likely optimistic: " + "; ".join(
                    fold_warning_text(codes)) + "."
            self._readiness_status.setText(message)
            return

        target = self.current_target()
        if target is None:
            self._readiness_status.setText("Ready: define or select a target.")
            return

        labeled_roi_ids = {
            roi_id
            for roi_id, roi in self.project_state.rois.items()
            if (roi_id, target.target_id) in self.project_state.target_assignments
            and roi.role == "calibration"
        }
        if not self.project_state.rois:
            self._readiness_status.setText("Ready: draw ROIs in Explore.")
            return
        if not labeled_roi_ids:
            self._readiness_status.setText("Ready: assign target values to ROIs.")
            return
        if self._default_calibration_set_id() is None:
            labeled_count = len(labeled_roi_ids)
            label = "ROI" if labeled_count == 1 else "ROIs"
            self._readiness_status.setText(
                f"Ready: fit a model from {labeled_count} labeled {label}."
            )
            return

        calibration_set_id = self._default_calibration_set_id()
        calibration_set = (
            None if calibration_set_id is None else self.project_state.calibration_sets.get(calibration_set_id)
        )
        if model_record is None:
            details: list[str] = []
            if calibration_set is not None:
                roi_count = len(calibration_set.roi_ids)
                roi_label = "ROI" if roi_count == 1 else "ROIs"
                n_roi_groups = self._calibration_set_group_count(calibration_set)
                group_label = "group" if n_roi_groups == 1 else "groups"
                details.append(
                    f"{roi_count} labeled {roi_label} across {n_roi_groups} ROI {group_label}"
                )
                stale_message = self.project_state.stale_calibration_set_message(
                    calibration_set.calibration_set_id
                )
                if stale_message is not None:
                    details.append(stale_message)
                else:
                    if n_roi_groups < 2:
                        details.append("Grouped validation unavailable")
                    elif n_roi_groups < 7:
                        details.append("Auto validation will leave one ROI out at a time")
                    input_contract_error = self._validate_input_contract_preflight(
                        calibration_set=calibration_set,
                        required_signal_unit=str(self.state.y_unit_effective),
                    )
                    if input_contract_error is not None:
                        details.append(
                            f"Current signal unit {self.state.y_unit_effective} is incompatible: {input_contract_error}"
                        )
                    details += [f"Warning: {text}" for text in self.fold_warnings_for(
                        calibration_set, fit_spec=None) if "fewer than 7" not in text]
            message = "Ready: fit a model from the selected calibration set."
            if details:
                message += " " + " ".join(
                    detail if detail.endswith(".") else f"{detail}." for detail in details
                )
            self._readiness_status.setText(message)
            return

    def _job_result_is_stale(self, project_path: str, *, what: str, job_project: Any) -> bool:
        """Return True (and inform the user) when the project changed mid-job. Projects are
        compared as objects: a new project created at the same path is another project."""
        if job_project is self.project_state.project:
            return False
        msg = "Discarding {} computed for project '{}' because project '{}' is now open"
        logger.warning(msg, what, project_path, self.project_state.project_path)
        self._service_status.set_idle("Service: idle")
        QMessageBox.information(
            self,
            "Result discarded",
            msg.format(what, project_path, self.project_state.project_path) + ".",
        )
        return True

    def _on_fit_model_success(
        self,
        *,
        model_result: Any,
        input_contract: InputContract,
        project_path: str,
        calibration_set: CalibrationSet | None = None,
        recipe: PreprocessingRecipe | None = None,
        fitted_key: tuple[Any, ...] | None = None,
        job_project: Any = None,
    ) -> None:
        """Store the fitted run with its new calibration set and recipe (``None``: already stored).

        ``fitted_key`` is the form's :meth:`settings_key` when the fit started, so a
        setting changed while it ran shows as changed since the fit.
        """
        if self._job_result_is_stale(project_path, what="model", job_project=job_project):
            return
        if self._fit_form is not None:  # before the run is stored and selected
            self._fitted_key = (self._fit_form.settings_key() if fitted_key is None
                                else fitted_key)
            self._fitted_run_id = model_result.model_record.model_id
        state = self.project_state
        new_recipe = calibration_set is not None and recipe is not None \
            and calibration_set.preprocessing_recipe_id not in state.recipes
        new_calibration_set = calibration_set is not None and calibration_set.calibration_set_id not in state.calibration_sets

        def write() -> None:
            if new_recipe and calibration_set is not None and recipe is not None:
                state.register_recipe(calibration_set.preprocessing_recipe_id, recipe.to_dict())
            if new_calibration_set and calibration_set is not None:
                state.create_calibration_set(calibration_set)
            state.finalize_model_result(model_result=model_result,
                                            input_contract=input_contract)

        def stored(_result: Any) -> None:
            self._last_calibration_set_id = model_result.model_record.calibration_set_id
            fitted = model_result.model_record
            if fitted is not None:  # the stored run carries the name given when it was saved
                run = self.project_state.models.get(fitted.model_id) or fitted
                self._service_status.set_idle(f"Service: model {model_label(run)}")
            self._update_model_status()
            self._update_fit_changed_mark()

        # The model's per-pixel diagnostics take seconds to write on a network drive: in a
        # job behind a progress window.
        state.write_in_background(window=self.window(), text="Saving the model in the project…",
                                  write=write, on_done=stored,
                                  on_error=lambda message: self._on_job_error("Fit model failed",
                                                                              message))

    def _on_job_error(self, title: str, message: str) -> None:
        self._service_status.set_idle("Service: idle")
        logger.error("{}: {}", title, message)
        QMessageBox.warning(self, title, message)

    def _set_busy(self, busy: bool, text: str | None = None) -> None:
        self._btn_target.setEnabled(not busy)
        self._btn_assign_target.setEnabled(not busy)
        self._btn_fit_model.setEnabled(not busy)
        if busy:
            self._service_status.set_busy(text or "Working...")
        elif text is not None:
            self._service_status.set_idle(text)
        else:
            self._service_status.set_idle()

    def running_job(self) -> str | None:
        """What runs that closing the window would stop (a fit), or ``None``."""
        return None if self._fit_cancel is None else "A model is being fitted"

    def cancel_running_job(self) -> None:
        """Stop the running fit after its current step; its result is not stored."""
        if self._fit_cancel is not None:
            self._fit_cancel.set()

    def _clear_job(self) -> None:
        self._fit_cancel = None
        self._job_thread = None
        self._job_worker = None
        self._job_relay = None
        self._btn_target.setEnabled(True)
        self._btn_assign_target.setEnabled(True)
        self._btn_fit_model.setEnabled(True)

    def _selected_workspace_model(self) -> ModelRecord | None:
        if self._selected_model_id is None:
            return None
        model_record = self.project_state.models.get(self._selected_model_id)
        if model_record is None:
            self._selected_model_id = None
            return None
        return model_record

    def _resolved_workspace_model(self) -> ModelRecord | None:
        """The model the workspace shows: the selected one, else the active one, else the
        latest, of the chosen target.

        Without a selection only the target decides: models of one target may
        have different calibration sets (other preprocessing, other ROIs), and
        each of them is a model of that target.
        """
        selected_model = self._selected_workspace_model()
        if selected_model is not None:
            return selected_model

        state = self.project_state
        current_target = self.current_target()
        # Latest by the time of the fit: a reopened project lists its models by id.
        latest_first = sorted(reversed(state.models),
                              key=lambda run_id: str(state.models[run_id].created_at),
                              reverse=True)
        candidates = [*([state.active_model_name] if state.active_model_name else []),
                      *latest_first]
        for model_id in candidates:
            model_record = state.models.get(model_id)
            if model_record is None:
                continue
            calibration_set = state.calibration_sets.get(model_record.calibration_set_id)
            if current_target is None or calibration_set is None \
                    or calibration_set.target_id == current_target.target_id:
                return model_record
        return None

    def _resolved_workspace_calibration_set(self, *, model_record: ModelRecord | None) -> CalibrationSet | None:
        if model_record is not None:
            return self.project_state.calibration_sets.get(model_record.calibration_set_id)
        calibration_set_id = self._default_calibration_set_id()
        if calibration_set_id is None:
            return None
        return self.project_state.calibration_sets.get(calibration_set_id)

    def _resolved_workspace_target(
        self,
        *,
        model_record: ModelRecord | None,
        calibration_set: CalibrationSet | None,
    ) -> TargetDefinition | None:
        if model_record is not None and model_record.model_type == "PCA":
            return None  # a PCA has no target
        if calibration_set is not None:
            target = self.project_state.targets.get(calibration_set.target_id)
            if target is not None:
                return target
        return self.current_target()

    @staticmethod
    def _calibration_set_group_count(calibration_set: Any) -> int:
        return len({str(roi_id) for roi_id in calibration_set.roi_ids})

    @staticmethod
    def _validate_cv_preflight(*, n_roi_groups: int, cv: int | str) -> str | None:
        # Round-robin folds over fewer ROIs than requested folds hold out one
        # ROI each (calibration-set-model contract §4); only 2 ROIs are needed.
        if n_roi_groups < 2:
            return ("Cross-validation requires at least 2 ROIs in the selected calibration set, "
                    f"it has {n_roi_groups}.")
        return None

    def _validate_input_contract_preflight(
        self,
        *,
        calibration_set: CalibrationSet,
        required_signal_unit: str,
    ) -> str | None:
        stale_message = self._stale_message(calibration_set)
        if stale_message is not None:
            return stale_message
        state = self.project_state  # asked without logging: a readiness line, not an error
        return training_input_contract_problem(calibration_set, state.rois, state.datasets,
                                              state.reference_corrections, required_signal_unit)


__all__ = [
    "FitModelDialog",
    "ModelingView",
    "NewROIDialog",
    "NewTargetDialog",
    "TargetSelectionDialog",
]

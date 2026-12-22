"""Export of the ROI spectra: which signal, with or without preprocessing, pixels or means."""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from .._workflow import SIGNAL_UNITS
from ..preprocessing import PreprocessingRecipe
from ._state import signal_label
from ._theme import secondary_text_style
from ._ui_helpers import recipe_text

#: Files a table can be written to, for the save dialog.
TABLE_FILTER = "Excel workbook (*.xlsx);;CSV (*.csv)"


class RoiSpectraExportDialog(QDialog):
    """What the exported file holds; starts with the signal and preprocessing of Explore."""

    def __init__(self, unit: str, recipe: PreprocessingRecipe,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export ROI spectra")
        self._recipe = recipe
        self.signal = QComboBox()
        for name in SIGNAL_UNITS:
            self.signal.addItem(signal_label(name), name)
        self.signal.setCurrentIndex(self.signal.findData(unit))
        self.rows = QComboBox()
        self.rows.addItem("One row per ROI (mean spectrum)", True)
        self.rows.addItem("One row per pixel", False)
        self.preprocessed = QCheckBox(f"With the preprocessing of Explore: {recipe_text(recipe)}")
        self.preprocessed.setVisible(recipe != PreprocessingRecipe())
        self.preprocessed.setChecked(recipe != PreprocessingRecipe())
        form = QFormLayout()
        form.addRow("Signal:", self.signal)
        form.addRow("Rows:", self.rows)
        form.addRow(self.preprocessed)
        note = QLabel("Every ROI is corrected with its own references. The file names the signal "
                      "and the preprocessing.")
        note.setWordWrap(True)
        note.setStyleSheet(secondary_text_style())
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(note)
        layout.addWidget(buttons)

    def choices(self) -> dict[str, object]:
        """Keyword arguments for :meth:`enginir.Project.export_roi_spectra`."""
        return {"unit": self.signal.currentData(), "means": self.rows.currentData(),
                "recipe": self._recipe if self.preprocessed.isChecked() else None}


__all__ = ["TABLE_FILTER", "RoiSpectraExportDialog"]

"""Model > Model Report...: what the report holds, and where it is written."""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ._theme import secondary_text_style


class ModelReportDialog(QDialog):
    """The optional parts of a model report."""

    def __init__(self, model_name: str, model_type: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Model report")
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"<b>{model_name}</b>"))
        note = QLabel("One HTML file with verdict and checks, data and references, settings, "
                      "validation, plots, versions and ids. It opens in the browser and prints to "
                      "PDF there.")
        note.setWordWrap(True)
        note.setStyleSheet(secondary_text_style())
        layout.addWidget(note)
        form = QFormLayout()
        self._permute = QCheckBox("Permutation test with")
        self._permute.setChecked(model_type != "PCA")
        self._permute.setEnabled(model_type != "PCA")
        self._count = QSpinBox()
        self._count.setRange(20, 9999)
        self._count.setValue(100)
        self._count.setSuffix(" permutations")
        self._permute.toggled.connect(self._count.setEnabled)
        self._count.setEnabled(self._permute.isChecked())
        self._jack = QCheckBox("Intervals of the coefficients (jack-knife)")
        self._jack.setEnabled(model_type not in ("PCA", "PLS-DA"))
        self._jack.setChecked(self._jack.isEnabled())
        form.addRow(self._permute, self._count)
        form.addRow(self._jack)
        layout.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @property
    def permutations(self) -> int:
        """How many permutations; 0 for no test."""
        return self._count.value() if self._permute.isChecked() else 0

    @property
    def jack_knife(self) -> bool:
        """Whether the coefficients get intervals."""
        return self._jack.isEnabled() and self._jack.isChecked()


__all__ = ["ModelReportDialog"]

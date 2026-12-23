"""Project > Audit Trail: who changed what, when and why (project-schema contract §8)."""

from __future__ import annotations

from typing import Any

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from .._logging import get_logger
from ..io._audit import AuditEntry
from ..project._ids import now_iso
from ._plot_panel import PlotColumn, PlotTable
from ._roi_export import TABLE_FILTER
from ._theme import secondary_text_style
from ._ui_helpers import ask_save_path, utc_time

logger = get_logger(__name__)

_COLUMNS = ("No.", "Time", "User", "Computer", "Change", "What", "Name", "Field", "Old", "New", "Reason")
#: The stored names of an ROI's set, as the ROI table shows them.
_SETS = {"calibration": "Calibration", "prediction": "Prediction", "excluded": "Excluded"}


def ask_reason(parent: QWidget | None, change: str) -> str | None:
    """Ask why; ``None`` when the change is canceled."""
    while True:
        text, ok = QInputDialog.getText(
            parent, "Reason", f"{change} is recorded in the audit trail with a reason.\n\n"
                              "Reason:")
        if not ok:
            return None
        if text.strip():
            return text.strip()
        QMessageBox.information(parent, "Reason", "Enter why, or cancel the change.")


def entry_cells(entry: AuditEntry) -> tuple[str, ...]:
    """One entry as the texts of its row."""
    def shown(value: Any) -> str:
        if value is None:
            return ""
        if entry.field == "set":
            return _SETS.get(str(value), str(value))
        return f"{value:g}" if isinstance(value, float) else str(value)

    return (str(entry.number), utc_time(entry.at), entry.user, entry.computer, entry.action,
            entry.kind,
            entry.name or entry.object_id, entry.field, shown(entry.old), shown(entry.new),
            entry.reason)


class AuditTrailDialog(QDialog):
    """The audit trail, newest first, with a filter and an export."""

    def __init__(self, entries: list[AuditEntry], problem: str, project_id: str,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Audit trail")
        self.resize(1050, 560)
        self._entries, self._project_id = entries, project_id
        layout = QVBoxLayout(self)
        state = QLabel(f"⚠ {problem}. The trail does not hold together." if problem else
                       f"{len(entries)} entries, each linked to the one before; the links hold.")
        state.setWordWrap(True)
        state.setObjectName("ChangedMark" if problem else "")
        layout.addWidget(state)
        row = QHBoxLayout()
        self._filter = QLineEdit()
        self._filter.setPlaceholderText("Filter, e.g. an ROI, a user or a word of the reason")
        self._filter.setClearButtonEnabled(True)
        self._filter.textChanged.connect(self._apply_filter)
        export = QPushButton("Export...")
        export.clicked.connect(self._export)
        row.addWidget(self._filter, 1)
        row.addWidget(export)
        layout.addLayout(row)
        self.table = QTableWidget(len(entries), len(_COLUMNS))
        self.table.setHorizontalHeaderLabels(list(_COLUMNS))
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        for index, entry in enumerate(reversed(entries)):
            for column, text in enumerate(entry_cells(entry)):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.table.setItem(index, column, item)
        if (header := self.table.horizontalHeader()) is not None:
            self.table.resizeColumnsToContents()
            header.setMaximumSectionSize(320)
            header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
            header.setStretchLastSection(True)
        if (numbers := self.table.verticalHeader()) is not None:
            numbers.hide()
            numbers.setDefaultSectionSize(24)
        layout.addWidget(self.table, 1)
        note = QLabel("The trail finds entries that were changed or removed one by one. "
                      "Protecting the file itself is the task of its storage.")
        note.setWordWrap(True)
        note.setStyleSheet(secondary_text_style())
        layout.addWidget(note)

    def _apply_filter(self, text: str) -> None:
        wanted = text.strip().casefold()
        for row in range(self.table.rowCount()):
            cells = (self.table.item(row, column) for column in range(len(_COLUMNS)))
            self.table.setRowHidden(row, bool(wanted) and not any(
                cell is not None and wanted in cell.text().casefold() for cell in cells))

    def export(self, path: str) -> None:
        """Write every entry with its hash to an Excel workbook or a CSV file."""
        rows = [(*entry_cells(entry), entry.object_id, entry.enginir, entry.hash)
                for entry in self._entries]
        names = (*(name.rstrip(".").lower() for name in _COLUMNS), "id", "enginir", "sha256")
        table = PlotTable(columns=tuple(
            PlotColumn(name, np.array([row[index] for row in rows], dtype=object))
            for index, name in enumerate(names)))
        about = {"project_id": self._project_id, "enginir_version": __version__,
                 "exported_at": now_iso()}
        (table.write_xlsx if path.lower().endswith(".xlsx") else table.write_csv)(path, about)
        logger.info("Exported the audit trail ({} entries) to {}", len(rows), path)

    def _export(self) -> None:
        path = ask_save_path(self, "Export audit trail", TABLE_FILTER, ".xlsx", (".csv",))
        if path:
            try:
                self.export(path)
            except (OSError, ValueError) as exc:
                logger.error("Export of the audit trail failed: {}", exc)
                QMessageBox.warning(self, "Export failed", str(exc))


__all__ = ["AuditTrailDialog", "ask_reason", "entry_cells"]

"""Importing a table: its rows as ROIs (Add Dataset), or target values for ROIs (ROI table).

Both show what will happen before anything is written; the rules are those of
:mod:`enginir._tables`.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .._logging import get_logger
from .._tables import (
    ValueChange,
    ValueImport,
    guess_columns,
    header_target,
    rows_as_rois,
    rows_text,
    target_columns,
)
from ..io._value_table import ValueTable, read_value_table, sheet_names
from ..project import TargetDefinition
from ._roi_table import number_text
from ._state import ProjectState
from ._theme import secondary_text_style
from ._ui_helpers import with_unit, wrap_tooltip

logger = get_logger(__name__)

#: Rows of the preview of new ROIs.
_PREVIEW_ROWS = 6


def _item(text: str, *, editable: bool = False, checked: bool | None = None) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
    if editable:
        flags |= Qt.ItemFlag.ItemIsEditable
    if checked is not None:
        flags |= Qt.ItemFlag.ItemIsUserCheckable
        item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
    item.setFlags(flags)
    return item


def _checked(item: QTableWidgetItem | None) -> bool:
    return item is not None and item.checkState() == Qt.CheckState.Checked


class TargetColumns(QTableWidget):
    """The columns of numbers of a table: which are target values, and of which target.

    A column named like a target (``API`` or ``API (%)``) is ticked; the others are offered
    as new targets, whose name and unit can be edited.
    """

    def __init__(self, targets: Sequence[TargetDefinition], *, tick_new: bool) -> None:
        super().__init__(0, 3)
        self._targets = list(targets)
        self._tick_new = tick_new
        self.setHorizontalHeaderLabels(["Column", "Target", "Unit"])
        self.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        if (header := self.horizontalHeader()) is not None:
            header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        if (numbers := self.verticalHeader()) is not None:
            numbers.hide()
        self.setMinimumHeight(90)
        self.setMaximumHeight(130)

    def set_table(self, table: ValueTable, used: Iterable[str]) -> None:
        """Offer the columns of numbers that are not ``used`` for something else."""
        self.blockSignals(True)
        known = target_columns(table, self._targets)
        headers = [header for header in table.headers if header not in set(used)
                   and (header in known or table.is_numeric(header))]
        self.setRowCount(len(headers))
        by_id = {target.target_id: target for target in self._targets}
        for row, header in enumerate(headers):
            target = by_id.get(known.get(header, ""))
            name, unit = header_target(header) if target is None else (target.name, target.unit)
            self.setItem(row, 0, _item(header, checked=target is not None or self._tick_new))
            self.setItem(row, 1, _item(name, editable=True))
            self.setItem(row, 2, _item(unit, editable=target is None))
        self.blockSignals(False)

    def chosen(self) -> dict[str, str | tuple[str, str]]:
        """``{header: target id, or (name, unit) of a new target}`` of the ticked columns."""
        by_name = {target.name: target.target_id for target in self._targets}
        found: dict[str, str | tuple[str, str]] = {}
        for row in range(self.rowCount()):
            header, name, unit = (self.item(row, column) for column in range(3))
            if header is None or name is None or unit is None or not _checked(header):
                continue
            text = name.text().strip()
            if not text:
                raise ValueError(f"Column '{header.text()}': enter the name of its target")
            if text not in by_name and not unit.text().strip():
                raise ValueError(f"New target '{text}': enter the unit of its values, "
                                 "e.g. % w/w")
            found[header.text()] = by_name.get(text, (text, unit.text().strip()))
        named = [target if isinstance(target, str) else target[0] for target in found.values()]
        if len(set(named)) != len(named):
            raise ValueError("Two columns have the same target")
        return found


class RowsGroup(QGroupBox):
    """Add Dataset, for a table with text columns: make its rows ROIs."""

    def __init__(self, table: ValueTable, targets: Sequence[TargetDefinition]) -> None:
        super().__init__("Make the rows ROIs")
        self._table = table
        self._names = {target.target_id: target.name for target in targets}
        self.setCheckable(True)
        self.setChecked(True)
        self.setToolTip(wrap_tooltip(
            "Every row becomes an ROI; neighboring rows with the same name and values "
            "become one ROI. The same name elsewhere is an ROI of its own, a replicate."))
        self._name = QComboBox()
        self._name.addItems(list(table.headers))
        self._sample = QComboBox()
        self._sample.addItem("Same as the name", True)
        self._sample.addItem("None", False)
        for header in table.headers:
            self._sample.addItem(header, header)
        self._sample.setToolTip(wrap_tooltip(
            "ROIs with the same label are one physical sample, which the cross-validation "
            "can hold out together."))
        self._columns = TargetColumns(targets, tick_new=True)
        self._preview = QLabel("")
        self._preview.setWordWrap(True)
        layout = QFormLayout(self)
        layout.addRow("ROI name:", self._name)
        layout.addRow("Sample label:", self._sample)
        layout.addRow("Target values:", self._columns)
        layout.addRow(self._preview)
        self._name.currentIndexChanged.connect(self._offer_columns)
        self._sample.currentIndexChanged.connect(self._offer_columns)
        self._columns.itemChanged.connect(self._update_preview)
        self.toggled.connect(self._update_preview)
        self._offer_columns()

    def _offer_columns(self, *_args: Any) -> None:
        sample = self._sample.currentData()
        self._columns.set_table(self._table, [self._name.currentText(),
                                              *([sample] if isinstance(sample, str) else [])])
        self._update_preview()

    def request(self) -> dict[str, Any] | None:
        """Keyword arguments for :meth:`enginir.Dataset.add_rois_from_rows`; ``None`` when the
        rows stay without ROIs. Raises :class:`ValueError` for choices that cannot be used."""
        if not self.isChecked():
            return None
        values = {self._names[target] if isinstance(target, str) else target[0]:
                  header if isinstance(target, str) else (header, target[1])
                  for header, target in self._columns.chosen().items()}
        return {"name": self._name.currentText(), "sample": self._sample.currentData(),
                "values": values}

    def _update_preview(self, *_args: Any) -> None:
        self._preview.setText(self.preview())

    def preview(self) -> str:
        """What the choices make, or why they cannot be used."""
        try:
            request = self.request()
            if request is None:
                return "The table is added without ROIs."
            rois = rows_as_rois(self._table, name=request["name"], sample=request["sample"],
                                values={target: spec if isinstance(spec, str) else spec[0]
                                        for target, spec in request["values"].items()})
        except ValueError as exc:
            return f"⚠ {exc}"
        shown = [", ".join([roi.name, f"{roi.n_rows} row{'s' if roi.n_rows > 1 else ''}", *(
            f"{target} {number_text(value)}" for target, value in roi.values.items())])
            for roi in rois[:_PREVIEW_ROWS]]
        more = [f"... and {len(rois) - _PREVIEW_ROWS} more"] if len(rois) > _PREVIEW_ROWS else []
        return "\n".join([rows_text(rois), *shown, *more])


class ImportValuesDialog(QDialog):
    """Target values and sample labels from a table, matched with the ROIs of the project."""

    def __init__(self, state: ProjectState, path: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import values")
        self.resize(720, 620)
        self._state = state
        self._path = path
        self._found: ValueImport | None = None
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"<b>{os.path.basename(path)}</b>"))
        form = QFormLayout()
        layout.addLayout(form)
        self._sheet = QComboBox()
        self._sheet.addItems(sheet_names(path))
        if self._sheet.count() > 1:
            form.addRow("Worksheet:", self._sheet)
        self._by = QComboBox()
        for label, by in (("an ROI, by its name", "name"), ("an ROI, by its id", "roi_id"),
                          ("a sample: all ROIs with this label", "sample")):
            self._by.addItem(label, by)
        self._match = QComboBox()
        self._dataset = QComboBox()
        self._dataset.setToolTip(wrap_tooltip(
            "Tells ROIs of the same name in different datasets apart."))
        self._label = QComboBox()
        self._columns = TargetColumns(list(state.targets.values()), tick_new=False)
        form.addRow("Each row is:", self._by)
        form.addRow("Its name is in:", self._match)
        form.addRow("Dataset:", self._dataset)
        form.addRow("Target values:", self._columns)
        form.addRow("Sample label:", self._label)
        self._summary = QLabel("")
        self._summary.setWordWrap(True)
        layout.addWidget(self._summary)
        self._tick_all = QCheckBox("Give the value to every ROI of the same name")
        self._tick_all.toggled.connect(self._tick_several)
        layout.addWidget(self._tick_all)
        self._changes = QTableWidget(0, 4)
        self._changes.setHorizontalHeaderLabels(["ROI", "Value", "Stored", "New"])
        self._changes.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        if (header := self._changes.horizontalHeader()) is not None:
            header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        if (numbers := self._changes.verticalHeader()) is not None:
            numbers.setDefaultSectionSize(24)
            numbers.hide()
        layout.addWidget(self._changes, 1)
        self._left_out = QLabel("")
        self._left_out.setWordWrap(True)
        self._left_out.setStyleSheet(secondary_text_style())
        layout.addWidget(self._left_out)
        self._buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                         | QDialogButtonBox.StandardButton.Cancel)
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        layout.addWidget(self._buttons)
        self._changes.itemChanged.connect(self._update_button)
        self._columns.itemChanged.connect(self._match_rows)
        self._sheet.currentIndexChanged.connect(self._read)
        for combo in (self._by, self._match, self._dataset, self._label):
            combo.currentIndexChanged.connect(self._offer_columns)
        self._read()

    # -- choices ----------------------------------------------------------

    def _read(self, *_args: Any) -> None:
        """Read the table (of the chosen worksheet) and choose its columns."""
        try:
            self._table: ValueTable | None = read_value_table(
                self._path, sheet=self._sheet.currentText() or 0)
        except (OSError, ValueError) as exc:
            self._table = None
            self._show(None, str(exc))
            return
        guessed = guess_columns(self._table)
        combos = ((self._match, guessed["match"], ()),
                  (self._dataset, guessed["dataset"], (("Not given", None),)),
                  (self._label, guessed["sample"], (("Do not change", None),)))
        for combo, chosen, first in combos:
            combo.blockSignals(True)
            combo.clear()
            for label, data in (*first, *((header, header) for header in self._table.headers)):
                combo.addItem(label, data)
            combo.setCurrentIndex(max(0, combo.findData(chosen)))
            combo.blockSignals(False)
        self._by.blockSignals(True)
        self._by.setCurrentIndex(self._by.findData(guessed["by"]))
        self._by.blockSignals(False)
        self._offer_columns()

    def _offer_columns(self, *_args: Any) -> None:
        if self._table is None:
            return
        self._dataset.setEnabled(self._by.currentData() == "name")
        self._columns.set_table(self._table, [
            header for combo in (self._match, self._dataset, self._label)
            if (header := combo.currentData()) is not None])
        self._match_rows()

    def _match_rows(self, *_args: Any) -> None:
        by = str(self._by.currentData())
        project = self._state.project
        if self._table is None or project is None:
            return
        try:
            self._show(project.import_values(
                self._path, by=by, match=self._match.currentData(),
                dataset=self._dataset.currentData() or False,
                values=self._columns.chosen(), sample=self._label.currentData() or False,
                table=self._table))
        except (ValueError, KeyError) as exc:
            self._show(None, str(exc))

    # -- what would change --------------------------------------------------

    def _show(self, found: ValueImport | None, problem: str = "") -> None:
        self._found = found
        self._changes.blockSignals(True)
        self._changes.setRowCount(0)
        left_out: list[str] = []
        if found is None:
            self._summary.setText(f"⚠ {problem}")
        else:
            for change in found.changes:
                self._add_row(self._roi_text(change), [change], None)
            for name, changes in found.several.items():
                self._add_row(f"{name}: {len({c.roi_id for c in changes})} ROIs", changes, name)
            self._summary.setText(
                f"{len(found.changes)} value(s) change, {found.unchanged} are stored already."
                + (f" {len(found.several)} name(s) belong to several ROIs; tick those whose "
                   "ROIs all get the value." if found.several else ""))
            for names, text in ((found.unmatched, "Without an ROI"),
                                (found.contradicting, "Several rows with different values")):
                if names:
                    left_out.append(f"{text}: {', '.join(names[:12])}"
                                    + (f" and {len(names) - 12} more" if len(names) > 12 else ""))
        self._left_out.setText("\n".join(left_out))
        self._changes.blockSignals(False)
        self._tick_all.setVisible(found is not None and bool(found.several))
        self._tick_several(self._tick_all.isChecked())

    def _add_row(self, roi: str, changes: Sequence[ValueChange], several: str | None) -> None:
        row = self._changes.rowCount()
        self._changes.insertRow(row)
        first = _item(roi, checked=None if several is None else False)
        first.setData(Qt.ItemDataRole.UserRole, several)
        self._changes.setItem(row, 0, first)
        by_header = {change.header: change for change in changes}
        stored = {change.header: list(dict.fromkeys(
            self._text(other.old, other.header) for other in changes if other.header == change.header))
            for change in changes}
        for column, texts in enumerate((
                [self._what(header) for header in by_header],
                [" / ".join(stored[header]) for header in by_header],
                [self._text(change.new, change.header) for change in by_header.values()]), 1):
            item = _item("; ".join(texts))
            if column == 3 and any(change.old is not None for change in changes):
                font = item.font()
                font.setBold(True)  # it replaces a stored value
                item.setFont(font)
            self._changes.setItem(row, column, item)

    def _tick_several(self, ticked: bool) -> None:
        state = Qt.CheckState.Checked if ticked else Qt.CheckState.Unchecked
        self._changes.blockSignals(True)
        for row in range(self._changes.rowCount()):
            item = self._changes.item(row, 0)
            if item is not None and item.data(Qt.ItemDataRole.UserRole):
                item.setCheckState(state)
        self._changes.blockSignals(False)
        self._update_button()

    def _roi_text(self, change: ValueChange) -> str:
        roi = self._state.rois[change.roi_id]
        return f"{roi.name} ({self._state.data_file_label(roi.dataset_id)})"

    def _what(self, header: str | None) -> str:
        if header is None:
            return "Sample"
        target: str | tuple[str, str] = self._found.targets[header] if self._found else header
        if isinstance(target, tuple):
            return with_unit(*target)
        return with_unit(self._state.targets[target].name, self._state.targets[target].unit)

    def _text(self, value: float | str | None, header: str | None = None) -> str:
        target = self._state.targets.get(str(self._found.targets.get(header))) \
            if self._found is not None and header is not None else None
        if value is None:
            return "–"
        if isinstance(value, str):
            return value
        return target.value_text(value) if target is not None and target.is_class \
            else number_text(value)

    def several(self) -> list[str]:
        """The ticked names of several ROIs."""
        items = [self._changes.item(row, 0) for row in range(self._changes.rowCount())]
        return [item.data(Qt.ItemDataRole.UserRole) for item in items
                if item is not None and item.data(Qt.ItemDataRole.UserRole) and _checked(item)]

    def _update_button(self, *_args: Any) -> None:
        found = self._found
        count = 0 if found is None else len(found.changes) + sum(
            len(found.several[name]) for name in self.several())
        ok = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok is not None:
            ok.setText(f"Import {count} Value{'' if count == 1 else 's'}")
            ok.setEnabled(count > 0)

    @property
    def found(self) -> ValueImport | None:
        """The matches of the choices made; ``None`` when the table cannot be used."""
        return self._found


__all__ = ["ImportValuesDialog", "RowsGroup", "TargetColumns"]

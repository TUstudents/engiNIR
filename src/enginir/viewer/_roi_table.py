"""ROI table: the target values of all ROIs, one column per target (ROI/target contract).

One row per ROI with its data file, name and pixel count, then one column per
target. Read-only columns follow, never stored: the ROI's values in the shown
Spatial Image (mean, SD, min, max), and, while the session has per-ROI
prediction results, per model mean, SD, % removed, % above DCrit and residual
(viewer contract §3). A header click sorts the rows. Values are edited in place:

- typing a value and pressing Enter stores it and moves to the next row;
- clearing a cell removes the value (the ROI becomes unlabeled for it);
- pasting a column (``Ctrl+V``) fills consecutive rows from the current cell;
  every pasted value is checked first, and an invalid one writes nothing.

Every write goes through :meth:`ProjectState.set_roi_values`. The table needs
only the project file, never the data files.
"""

from __future__ import annotations

import math
from pathlib import PureWindowsPath
from typing import Any

import numpy as np
from PyQt6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QPersistentModelIndex,
    Qt,
    QTimer,
    pyqtSignal,
)
from PyQt6.QtGui import QGuiApplication, QKeyEvent, QKeySequence
from PyQt6.QtWidgets import (
    QAbstractItemDelegate,
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QStyledItemDelegate,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from .._logging import get_logger
from ..prediction import RoiStatistics
from ..project._ids import now_iso
from ._plot_panel import PlotColumn, PlotTable
from ._roi_export import TABLE_FILTER
from ._ui_helpers import ask_save_path, natural_key, with_unit, wrap_tooltip
from ._state import ProjectState
from ._theme import secondary_text_style

logger = get_logger(__name__)

_FIXED = ("Dataset", "ROI", "Pixels", "Set", "Sample")
_SAMPLE_COLUMN = _FIXED.index("Sample")
#: The ROI's set, chosen from a drop-down (roi-target contract, ``role``; terminology
#: contract, Calibration, Prediction and Excluded).
_SET_COLUMN = _FIXED.index("Set")
#: Stored ``role`` -> the label of the Set column, in the drop-down's order.
SET_LABELS = {"calibration": "Calibration", "prediction": "Prediction", "excluded": "Excluded"}
_ALL_FILES = "__all__"
#: The source of the columns with the ROI's values in the shown Spatial Image.
_IMAGE = "image"
_IMAGE_COLUMNS = (("mean", "mean", ".3g"), ("sd", "SD", ".2g"), ("min", "min", ".3g"),
                  ("max", "max", ".3g"))
#: Per-ROI prediction result columns per model: (key, header, decimals as format).
_RESULT_COLUMNS = (("mean", "mean", ".3g"), ("sd", "SD", ".2g"),
                   ("removed", "% excluded", ".0f"), ("dcrit", "% above DCrit", ".0f"),
                   ("residual", "residual", ".3g"))
ModelIndex = QModelIndex | QPersistentModelIndex


def parse_value(text: str) -> float | None:
    """A cell's text as a value: empty means "no value"; otherwise a finite number.

    A decimal comma is accepted. Raises :class:`ValueError` for anything else.
    """
    text = text.strip()
    if not text:
        return None
    value = float(text.replace(",", ".")) if text.count(",") == 1 and "." not in text \
        else float(text)
    if not math.isfinite(value):
        raise ValueError(f"{text!r} is not a finite number")
    return value


def parse_limits(text: str) -> tuple[float, float] | None:
    """Two numbers, low and high, from ``text``; ``None`` for an empty one.

    A semicolon or a space separates them, so a decimal comma is read (``0,5; 1,2``);
    without either, a single comma separates (``0,5`` is 0 and 5). Raises
    :class:`ValueError` for anything but two finite numbers.
    """
    if not text.strip():
        return None
    parts = text.split(";") if ";" in text else [part.removesuffix(",") for part in text.split()]
    if len(parts) == 1:
        parts = text.split(",")
    numbers = [parse_value(part) for part in parts]
    if len(numbers) != 2 or numbers[0] is None or numbers[1] is None:
        raise ValueError(f"{text!r} is not two numbers")
    return numbers[0], numbers[1]


def number_text(value: float) -> str:
    """``value`` with every digit it has (``float`` reads the same number), ``12`` for 12.0."""
    return repr(float(value)).removesuffix(".0")


def _header_and_format(column: tuple[str, str, str]) -> tuple[str, str]:
    columns = _IMAGE_COLUMNS if column[0] == _IMAGE else _RESULT_COLUMNS
    return next((header, fmt) for key, header, fmt in columns if key == column[2])


def _prediction_values(row: RoiStatistics) -> dict[str, float | None]:
    return {"mean": row.mean, "sd": row.sd,
            "removed": 100.0 * row.n_removed / max(row.n_pixels, 1),
            "dcrit": 100.0 * row.share_above_dcrit, "residual": row.residual}


class RoiTableModel(QAbstractTableModel):
    """Rows: ROIs (filtered by data file); columns: data file, ROI, pixels, sample, targets."""

    #: A value could not be stored; the message says why.
    edit_failed = pyqtSignal(str)

    def __init__(self, project_state: ProjectState, parent: Any = None) -> None:
        super().__init__(parent)
        self.project_state = project_state
        self._dataset_filter: str | None = None
        self._missing_target: str | None = None
        self._roi_ids: list[str] = []
        self._target_ids: list[str] = []
        #: (source, its name, key) per result column; the source is a model id or the image.
        self._result_columns: list[tuple[str, str, str]] = []
        #: (source, roi id) -> the values by key.
        self._results: dict[tuple[str, str], dict[str, float | None]] = {}
        self._sort: tuple[int, Qt.SortOrder] | None = None
        for signal in (project_state.project_loaded, project_state.rois_changed,
                       project_state.targets_changed, project_state.target_assignments_changed,
                       project_state.datasets_changed, project_state.roi_results_changed):
            signal.connect(self.reload)
        self.reload()

    # -- content ----------------------------------------------------------

    def set_dataset_filter(self, dataset_id: str | None) -> None:
        """Show only the ROIs of one data file (``None``: all)."""
        if dataset_id != self._dataset_filter:  # the filters are set again after every edit
            self._dataset_filter = dataset_id
            self.reload()

    def set_missing_filter(self, target_id: str | None) -> None:
        """Show only ROIs without a value for ``target_id`` (``None``: all)."""
        if target_id != self._missing_target:
            self._missing_target = target_id
            self.reload()

    def reload(self, *_args: Any) -> None:
        """Re-read the project; unchanged rows and columns only refresh their cells.

        Keeping the layout when only values change keeps the current cell, so
        Enter can move on to the next row after a value was stored.
        """
        state = self.project_state
        target_ids = sorted(state.targets, key=lambda t: state.targets[t].name.lower())
        rois = [roi for roi in state.rois.values()
                if self._dataset_filter is None or roi.dataset_id == self._dataset_filter]
        if self._missing_target is not None:
            rois = [roi for roi in rois
                    if (roi.roi_id, self._missing_target) not in state.target_assignments]
        rois.sort(key=lambda roi: (natural_key(self._file_key(roi.dataset_id)),
                                   natural_key(roi.name or roi.roi_id)))
        roi_ids = [roi.roi_id for roi in rois]
        label, image_values = state.image_values
        self._results = {(_IMAGE, roi_id): dict(values) for roi_id, values in image_values.items()}
        self._results |= {(summary.model_id, row.roi_id): _prediction_values(row)
                          for summary in state.roi_results for row in summary.rois}
        result_columns = [(_IMAGE, label, key) for key, _h, _f in _IMAGE_COLUMNS if image_values]
        result_columns += [(summary.model_id, summary.model_name, key)
                           for summary in state.roi_results for key, _h, _f in _RESULT_COLUMNS]
        if (set(roi_ids) == set(self._roi_ids) and target_ids == self._target_ids
                and result_columns == self._result_columns):
            # Same rows: keep their order (an edit never moves the row being edited).
            if roi_ids:
                self.dataChanged.emit(self.index(0, 0),
                                      self.index(len(roi_ids) - 1, self.columnCount() - 1))
            return
        gone = [row for row, roi_id in enumerate(self._roi_ids) if roi_id not in set(roi_ids)]
        if (len(gone) == 1 and len(roi_ids) == len(self._roi_ids) - 1
                and self._roi_ids[gone[0]] in state.rois
                and target_ids == self._target_ids and result_columns == self._result_columns):
            # "Only ROIs without a value": the ROI just got one. Only its row goes, so the
            # table stays at this place and Enter can open the next one.
            self.beginRemoveRows(QModelIndex(), gone[0], gone[0])
            del self._roi_ids[gone[0]]
            self.endRemoveRows()
            return
        self.beginResetModel()
        self._target_ids, self._result_columns = target_ids, result_columns
        self._roi_ids = self._sorted(roi_ids)
        self.endResetModel()

    def sort(self, column: int, order: Qt.SortOrder = Qt.SortOrder.AscendingOrder) -> None:
        """Sort the rows by a column (numbers by value; empty cells last); a negative column
        restores the data file and name order."""
        self._sort = (column, order) if column >= 0 else None
        if self._sort is None:
            self._roi_ids = []  # the next reload rebuilds the default order
            self.reload()
            return
        self.layoutAboutToBeChanged.emit()
        self._roi_ids = self._sorted(self._roi_ids)
        self.layoutChanged.emit()

    def parse(self, target_id: str, text: str) -> float | None:
        """The stored value of a cell's text: a number, or a class by its name (``None`` for an
        empty cell); :class:`ValueError` says what is wrong."""
        target = self.project_state.targets[target_id]
        if not target.is_class:
            try:
                return parse_value(text)
            except ValueError:
                raise ValueError(f"{text!r} is not a number") from None
        name = text.strip()
        if not name:
            return None
        classes = target.classes or []
        if name not in classes:
            raise ValueError(f"{name!r} is no class of {target.name} ({', '.join(classes)})")
        return float(classes.index(name))

    def _sorted(self, roi_ids: list[str]) -> list[str]:
        if self._sort is None or not 0 <= self._sort[0] < self.columnCount():
            return roi_ids
        column, order = self._sort
        values = {roi_id: self._sort_value(roi_id, column) for roi_id in roi_ids}
        filled = sorted((r for r in roi_ids if values[r] is not None), key=lambda r: values[r],
                        reverse=order == Qt.SortOrder.DescendingOrder)
        return filled + [r for r in roi_ids if values[r] is None]  # empty cells last

    def _sort_value(self, roi_id: str, column: int) -> Any:
        """A cell's sort key: a float for numbers, a natural key for text, None if empty."""
        roi = self.project_state.rois[roi_id]
        if column == _SET_COLUMN:
            return SET_LABELS[roi.role]
        if column == 0:
            return natural_key(self._file_key(roi.dataset_id))
        if column == 2:
            return float(roi.n_pixels)
        number = self._number(roi_id, column)
        if number is not None or column >= len(_FIXED):
            return number
        text = self._text(roi, column)
        return natural_key(text) if text else None

    def _number(self, roi_id: str, column: int) -> float | None:
        """The value of a target or result cell, if any."""
        target_id = self.target_id(column)
        if target_id is not None:
            assignment = self.project_state.target_assignments.get((roi_id, target_id))
            return None if assignment is None else float(assignment.value)
        result = self.result_column(column)
        if result is None:
            return None
        source, _name, key = result
        value = self._results.get((source, roi_id), {}).get(key)
        return None if value is None or not math.isfinite(value) else float(value)

    def result_column(self, column: int) -> tuple[str, str, str] | None:
        """(source, its name, key) of an image or prediction result column, else ``None``."""
        index = column - len(_FIXED) - len(self._target_ids)
        return self._result_columns[index] if 0 <= index < len(self._result_columns) else None

    def roi_id(self, row: int) -> str:
        return self._roi_ids[row]

    def row_of(self, roi_id: str) -> int | None:
        return self._roi_ids.index(roi_id) if roi_id in self._roi_ids else None

    def target_id(self, column: int) -> str | None:
        index = column - len(_FIXED)
        return self._target_ids[index] if 0 <= index < len(self._target_ids) else None

    def column_of(self, target_id: str) -> int | None:
        return (len(_FIXED) + self._target_ids.index(target_id)
                if target_id in self._target_ids else None)

    def _file_name(self, dataset_id: str) -> str:
        """The data file's name without its folder; the ROI name tells the sample."""
        label = self.project_state.data_file_full_label(dataset_id)
        ref = self.project_state.datasets.get(dataset_id)
        path = ref.source_path if ref is not None and ref.source_path else ""
        return PureWindowsPath(path).name if path else label

    def _file_key(self, dataset_id: str) -> str:
        """Orders the rows by data file, also when file names repeat in different folders."""
        return self.project_state.data_file_full_label(dataset_id)

    def table(self) -> PlotTable:
        """The shown rows and columns, numbers with all their digits, and the ROI ids."""
        columns = [PlotColumn("roi_id", np.array(self._roi_ids, dtype=object))]
        for column in range(self.columnCount()):
            target = self.project_state.targets.get(self.target_id(column) or "")
            numeric = column == 2 or (column >= len(_FIXED)
                                      and not (target is not None and target.is_class))
            values = [self._sort_value(roi_id, column) if numeric
                      else self.data(self.index(row, column)) or ""
                      for row, roi_id in enumerate(self._roi_ids)]
            columns.append(PlotColumn(
                str(self.headerData(column, Qt.Orientation.Horizontal)),
                np.array(values, dtype=np.float64 if numeric else object)))
        label = self.project_state.image_values[0]
        return PlotTable(columns=tuple(columns),
                         metadata={"image": label} if self.project_state.image_values[1] else {})

    # -- Qt model -----------------------------------------------------------

    def rowCount(self, parent: ModelIndex = QModelIndex()) -> int:  # noqa: N802 (Qt API)
        return 0 if parent.isValid() else len(self._roi_ids)

    def columnCount(self, parent: ModelIndex = QModelIndex()) -> int:  # noqa: N802 (Qt API)
        return 0 if parent.isValid() else (len(_FIXED) + len(self._target_ids)
                                           + len(self._result_columns))

    def headerData(self, section: int, orientation: Qt.Orientation,  # noqa: N802 (Qt API)
                   role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if role != Qt.ItemDataRole.DisplayRole or orientation != Qt.Orientation.Horizontal:
            return None
        if section < len(_FIXED):
            return _FIXED[section]
        result = self.result_column(section)
        if result is not None:
            header, _format = _header_and_format(result)
            return f"{'Image' if result[0] == _IMAGE else result[1]}: {header}"
        target = self.project_state.targets.get(self.target_id(section) or "")
        if target is None:
            return None
        return with_unit(target.name, target.unit)

    def data(self, index: ModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid():
            return None
        state = self.project_state
        roi = state.rois[self._roi_ids[index.row()]]
        column = index.column()
        if column == _SET_COLUMN:
            if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
                return SET_LABELS[roi.role]
            if role == Qt.ItemDataRole.ToolTipRole:
                return ("Prediction ROI: predicted in Predict > Predict ROIs, never used to fit "
                        "a model (double-click to change)" if roi.role == "prediction"
                        else "Calibration ROI: used to fit models (double-click to change)")
            return None
        result = self.result_column(column)
        if result is not None:
            if role == Qt.ItemDataRole.TextAlignmentRole:
                return Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            if role == Qt.ItemDataRole.ToolTipRole:
                return (f"{result[1]}, in the shown Spatial Image (not stored)"
                        if result[0] == _IMAGE else
                        f"Predicted by '{result[1]}' in this session (not stored); "
                        "follows the pixel exclusion of Predict")
            if role != Qt.ItemDataRole.DisplayRole:
                return None
            number = self._number(roi.roi_id, column)
            return "" if number is None else format(number, _header_and_format(result)[1])
        if role == Qt.ItemDataRole.ToolTipRole and column in (0, 1):
            # The Dataset column shows the file name only: the full label; the ROI's id.
            return (state.data_file_full_label(roi.dataset_id) if column == 0
                    else f"{roi.name} ({roi.roi_id})")
        if role not in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole,
                        Qt.ItemDataRole.TextAlignmentRole):
            return None
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return (Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    if column == 2 or column > _SAMPLE_COLUMN else None)
        if column < len(_FIXED):
            return self._text(roi, column)
        assignment = state.target_assignments.get((roi.roi_id, self.target_id(column) or ""))
        if assignment is None:
            return ""
        target = state.targets[assignment.target_id]
        if role == Qt.ItemDataRole.EditRole and not target.is_class:
            return number_text(assignment.value)  # every digit: leaving the editor stores it
        return target.value_text(assignment.value)

    def _text(self, roi: Any, column: int) -> str:
        if column == 0:
            return self._file_name(roi.dataset_id)
        if column == 1:
            return roi.name or roi.roi_id
        if column == 2:
            return str(roi.n_pixels)
        if column == _SAMPLE_COLUMN:
            return roi.sample or ""
        return ""

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        base = super().flags(index)
        editable = (self.target_id(index.column()) is not None
                    or index.column() in (_SAMPLE_COLUMN, _SET_COLUMN))
        return base | Qt.ItemFlag.ItemIsEditable if editable else base

    def setData(self, index: ModelIndex, value: Any,  # noqa: N802 (Qt API)
                role: int = Qt.ItemDataRole.EditRole) -> bool:
        if role == Qt.ItemDataRole.EditRole and index.column() == _SET_COLUMN:
            roi_id = self._roi_ids[index.row()]
            by_label = {label.lower(): new_role for new_role, label in SET_LABELS.items()}
            new_role = by_label.get(str(value).strip().lower(), str(value))
            if new_role not in SET_LABELS:
                self.edit_failed.emit(f"{value!r} is not a set: choose "
                                      f"{', '.join(SET_LABELS.values())}.")
                return False
            if new_role != self.project_state.rois[roi_id].role:
                try:
                    self.project_state.set_roi_roles([(roi_id, new_role)])
                except (OSError, ValueError, KeyError) as exc:
                    logger.error("ROI role not stored: {}", exc)
                    self.edit_failed.emit(str(exc))
                    return False
            return True
        if role == Qt.ItemDataRole.EditRole and index.column() == _SAMPLE_COLUMN:
            roi_id = self._roi_ids[index.row()]
            label = str(value).strip() or None
            if label != self.project_state.rois[roi_id].sample:
                self.write_samples([(roi_id, label)])
            return True
        target_id = self.target_id(index.column())
        if role != Qt.ItemDataRole.EditRole or target_id is None:
            return False
        roi_id = self._roi_ids[index.row()]
        try:
            parsed = self.parse(target_id, str(value))
        except ValueError as exc:
            logger.warning("Target value not stored: {}", exc)
            self.edit_failed.emit(f"{exc}; the value was not changed.")
            return False
        current = self.project_state.target_assignments.get((roi_id, target_id))
        if (current is None and parsed is None) or (
                current is not None and parsed is not None and current.value == parsed):
            return True  # unchanged: no write
        self.write_values([(roi_id, target_id, parsed)])
        return True

    def write_values(self, changes: list[tuple[str, str, float | None]]) -> None:
        """Store values (``None`` removes); the table reloads from the project afterwards."""
        try:
            self.project_state.set_roi_values(changes)
        except (OSError, ValueError, KeyError) as exc:
            logger.error("Target values not stored: {}", exc)
            self.edit_failed.emit(str(exc))

    def write_samples(self, changes: list[tuple[str, str | None]]) -> None:
        """Store sample labels (``None`` removes); the table reloads afterwards."""
        try:
            self.project_state.set_roi_samples(changes)
        except (OSError, ValueError, KeyError) as exc:
            logger.error("Sample labels not stored: {}", exc)
            self.edit_failed.emit(str(exc))


class _SetDelegate(QStyledItemDelegate):
    """The Set column's editor: a drop-down with Calibration, Prediction and Excluded."""

    def createEditor(self, parent: QWidget | None, option: Any,  # noqa: N802 (Qt API)
                     index: QModelIndex) -> QWidget:
        combo = QComboBox(parent)
        for stored, label in SET_LABELS.items():
            combo.addItem(label, stored)
        return combo

    def setEditorData(self, editor: QWidget | None, index: QModelIndex) -> None:  # noqa: N802
        if isinstance(editor, QComboBox):
            editor.setCurrentIndex(max(0, editor.findText(str(index.data()))))

    def setModelData(self, editor: QWidget | None, model: Any,  # noqa: N802 (Qt API)
                     index: QModelIndex) -> None:
        if isinstance(editor, QComboBox) and model is not None:
            model.setData(index, editor.currentData(), Qt.ItemDataRole.EditRole)


class _ValueDelegate(QStyledItemDelegate):
    """Numbers are typed; a class is chosen from its target's list."""

    def createEditor(self, parent: QWidget | None, option: Any,  # noqa: N802 (Qt API)
                     index: QModelIndex) -> QWidget | None:
        model: Any = index.model()
        target_id = model.target_id(index.column())
        target = None if target_id is None else model.project_state.targets.get(target_id)
        if target is None or not target.is_class:
            return super().createEditor(parent, option, index)
        combo = QComboBox(parent)
        combo.addItems(["", *(target.classes or [])])
        return combo

    def setEditorData(self, editor: QWidget | None, index: QModelIndex) -> None:  # noqa: N802
        if isinstance(editor, QComboBox):
            editor.setCurrentIndex(max(0, editor.findText(str(index.data() or ""))))
        else:
            super().setEditorData(editor, index)

    def setModelData(self, editor: QWidget | None, model: Any,  # noqa: N802 (Qt API)
                     index: QModelIndex) -> None:
        if isinstance(editor, QComboBox) and model is not None:
            model.setData(index, editor.currentText(), Qt.ItemDataRole.EditRole)
        else:
            super().setModelData(editor, model, index)


class _RoiTableView(QTableView):
    """Enter stores the value and edits the row below; Ctrl+V pastes a column."""

    paste_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._next_edit: QPersistentModelIndex | None = None
        self._edited: QPersistentModelIndex | None = None  # the cell being stored
        self._edited_cell = (-1, -1)
        self._edit_timer = QTimer(self)
        self._edit_timer.setSingleShot(True)
        self._edit_timer.timeout.connect(self._edit_next)

    def keyPressEvent(self, e: QKeyEvent | None) -> None:  # noqa: N802 (Qt API)
        if e is None:
            return
        if e.matches(QKeySequence.StandardKey.Paste):
            self.paste_requested.emit()
            return
        super().keyPressEvent(e)

    def commitData(self, editor: QWidget | None) -> None:  # noqa: N802 (Qt API)
        """Storing can take the row out of the table ("Only ROIs without a value")."""
        current = self.currentIndex()
        self._edited = QPersistentModelIndex(current)
        self._edited_cell = (current.row(), current.column())
        super().commitData(editor)

    def closeEditor(self, editor: QWidget | None,  # noqa: N802 (Qt API)
                    hint: QAbstractItemDelegate.EndEditHint) -> None:
        """Enter in a cell editor (``SubmitModelCache``) continues in the row below."""
        current = self.currentIndex()
        if hint != QAbstractItemDelegate.EndEditHint.SubmitModelCache:
            super().closeEditor(editor, hint)
            return
        model = self.model()
        if model is not None and self._edited is not None and not self._edited.isValid():
            # The row left the table: the next one is in its place, if there is one. (Qt has
            # moved on by itself, but to another column, and from the last row upwards.)
            below = model.index(*self._edited_cell)
        else:
            below = current.siblingAtRow(current.row() + 1)
        super().closeEditor(editor, QAbstractItemDelegate.EndEditHint.NoHint)
        if editor is not None:
            # An editor whose row is gone keeps the focus, and reports once more that it is
            # done when it loses it: here, before the next one opens and would be closed.
            editor.hide()
            self.setFocus()
        if below.isValid():
            self.setCurrentIndex(below)
            # Open the next editor once the closed one is gone; the timer is a
            # child of the view, so it never fires after the view was deleted.
            self._next_edit = QPersistentModelIndex(below)
            self._edit_timer.start(0)

    def _edit_next(self) -> None:
        if self._next_edit is not None and self._next_edit.isValid():
            self.edit(QModelIndex(self._next_edit))
        self._next_edit = None


class RoiTableWidget(QWidget):
    """The ROI table with its data file filter, for a dock."""

    #: The user selected an ROI in the table.
    roi_selected = pyqtSignal(str)
    #: The user asked for a new target (the window defines it and selects its column).
    new_target_requested = pyqtSignal()
    #: The user wants to read values from a file (the window asks for it).
    import_requested = pyqtSignal()

    def __init__(self, project_state: ProjectState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.project_state = project_state
        self.model = RoiTableModel(project_state, self)
        self.model.edit_failed.connect(self._show_error)
        self._file_filter = QComboBox()
        self._file_filter.currentIndexChanged.connect(self._on_filter_changed)
        self._missing = QCheckBox("Only ROIs without a value for")
        self._missing_target = QComboBox()
        self._missing.toggled.connect(self._on_filter_changed)
        self._missing_target.currentIndexChanged.connect(self._on_filter_changed)
        self._count = QLabel("")
        self._count.setStyleSheet(secondary_text_style())
        self._new_target = QPushButton("New Target...")
        self._new_target.setToolTip(wrap_tooltip("Define a property to model with its unit, "
                                                 "e.g. API in % w/w; it gets a column here"))
        self._new_target.clicked.connect(self.new_target_requested.emit)
        #: Shown while the project has no target: the table has no value column yet.
        self._no_target_hint = QLabel(
            "No target yet: click New Target... to add a column for the values "
            "(e.g. API in % w/w).")
        self._no_target_hint.setWordWrap(True)
        self.view = _RoiTableView()
        self.view.setModel(self.model)
        self.view.setItemDelegate(_ValueDelegate(self.view))
        self.view.setItemDelegateForColumn(_SET_COLUMN, _SetDelegate(self.view))
        self.view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        self.view.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked
                                  | QAbstractItemView.EditTrigger.EditKeyPressed
                                  | QAbstractItemView.EditTrigger.AnyKeyPressed)
        header = self.view.horizontalHeader()
        if header is not None:
            header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        rows = self.view.verticalHeader()
        if rows is not None:  # compact rows, as the Checks and Models tables: more ROIs in view
            rows.setDefaultSectionSize(24)
        # A header click sorts (numbers by value); the indicator starts unset, so the rows
        # keep their data file and name order until then.
        if header is not None:
            header.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        self.view.setSortingEnabled(True)
        self.view.paste_requested.connect(self.paste_clipboard)
        selection = self.view.selectionModel()
        if selection is not None:
            selection.currentRowChanged.connect(self._on_current_row_changed)

        filters = QHBoxLayout()
        filters.addWidget(QLabel("Dataset:"))
        filters.addWidget(self._file_filter, 1)
        filters.addWidget(self._missing)
        filters.addWidget(self._missing_target)
        filters.addWidget(self._new_target)
        self._import = QPushButton("Import Values...")
        self._import.setToolTip(wrap_tooltip(
            "Target values and sample labels from an Excel or CSV table. Shows what "
            "changes before anything is written; an exported ROI table can be filled in "
            "and read back."))
        self._import.clicked.connect(self.import_requested.emit)
        filters.addWidget(self._import)
        self._export = QPushButton("Export...")
        self._export.setToolTip(wrap_tooltip("The rows and columns shown here, as an Excel "
                                             "workbook or CSV"))
        self._export.clicked.connect(self._export_table)
        filters.addWidget(self._export)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(filters)
        layout.addWidget(self._no_target_hint)
        layout.addWidget(self.view, 1)
        layout.addWidget(self._count)
        for signal in (project_state.project_loaded, project_state.datasets_changed,
                       project_state.targets_changed, project_state.rois_changed,
                       project_state.target_assignments_changed):
            signal.connect(self._refresh_choices)
        self._refresh_choices()

    def _export_table(self) -> None:
        path = ask_save_path(self, "Export ROI table", TABLE_FILTER, ".xlsx", (".csv",))
        if path:
            try:
                self.export_table(path)
            except (OSError, ValueError) as exc:
                logger.error("Export of the ROI table failed: {}", exc)
                QMessageBox.warning(self, "Export failed", str(exc))

    def export_table(self, path: str) -> None:
        """Write the shown table to an Excel workbook (``.xlsx``) or a CSV file."""
        table = self.model.table()
        about = {"project_id": self.project_state.project_meta.get("project_id", ""),
                 "enginir_version": __version__, "exported_at": now_iso()}
        (table.write_xlsx if path.lower().endswith(".xlsx") else table.write_csv)(path, about)
        logger.info("Exported the ROI table to {}", path)

    # -- filters --------------------------------------------------------

    def show_data_file(self, dataset_id: str | None) -> None:
        """Filter to one data file (``None``: all files)."""
        index = self._file_filter.findData(dataset_id if dataset_id is not None else _ALL_FILES)
        self._file_filter.setCurrentIndex(max(0, index))

    def focus_target(self, target_id: str | None) -> None:
        """Make ``target_id``'s column current, e.g. the target selected in Model."""
        column = self.model.column_of(target_id) if target_id is not None else None
        if column is not None and self.model.rowCount() > 0:
            self.view.setCurrentIndex(self.model.index(0, column))

    def _refresh_choices(self, *_args: Any) -> None:
        state = self.project_state
        current_file = self._file_filter.currentData()
        current_target = self._missing_target.currentData()
        for combo in (self._file_filter, self._missing_target):
            combo.blockSignals(True)
            combo.clear()
        self._file_filter.addItem("All datasets", _ALL_FILES)
        for dataset_id, dataset in sorted(state.datasets.items(),
                                          key=lambda item: item[1].source_path.lower()):
            self._file_filter.addItem(state.data_file_label(dataset_id), dataset_id)
            self._file_filter.setItemData(self._file_filter.count() - 1, dataset.source_path,
                                          Qt.ItemDataRole.ToolTipRole)
        for target_id, target in sorted(state.targets.items(),
                                        key=lambda item: item[1].name.lower()):
            self._missing_target.addItem(target.name, target_id)
        self._file_filter.setCurrentIndex(max(0, self._file_filter.findData(current_file)))
        self._missing_target.setCurrentIndex(
            max(0, self._missing_target.findData(current_target)))
        for combo in (self._file_filter, self._missing_target):
            combo.blockSignals(False)
        has_targets = bool(state.targets)
        self._no_target_hint.setVisible(not has_targets and state.project_path is not None)
        self._missing.setEnabled(has_targets)
        self._missing_target.setEnabled(has_targets)
        self._new_target.setEnabled(state.project_path is not None)
        self._import.setEnabled(bool(state.rois))
        self._on_filter_changed()

    def _on_filter_changed(self, *_args: Any) -> None:
        dataset = self._file_filter.currentData()
        self.model.set_dataset_filter(None if dataset in (None, _ALL_FILES) else str(dataset))
        target = self._missing_target.currentData() if self._missing.isChecked() else None
        self.model.set_missing_filter(None if target is None else str(target))
        self._update_count()

    def _update_count(self) -> None:
        state = self.project_state
        rows = self.model.rowCount()
        parts = [f"{rows} ROIs"]
        for target_id in sorted(state.targets, key=lambda t: state.targets[t].name.lower()):
            done = sum((self.model.roi_id(row), target_id) in state.target_assignments
                       for row in range(rows))
            parts.append(f"{state.targets[target_id].name}: {done} of {rows}")
        self._count.setText(" | ".join(parts))

    # -- selection ------------------------------------------------------

    def select_roi(self, roi_id: str | None) -> None:
        """Make the row of ``roi_id`` current (without emitting ``roi_selected``)."""
        row = None if roi_id is None else self.model.row_of(roi_id)
        if row is None:
            return
        column = max(self.view.currentIndex().column(), 1)
        selection = self.view.selectionModel()
        if selection is not None:
            selection.blockSignals(True)
        self.view.setCurrentIndex(self.model.index(row, column))
        if selection is not None:
            selection.blockSignals(False)

    def _on_current_row_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        if current.isValid():
            self.roi_selected.emit(self.model.roi_id(current.row()))

    # -- paste ------------------------------------------------------------

    def paste_clipboard(self, text: str | None = None) -> bool:
        """Fill the current target or Sample column downwards from the clipboard (or ``text``).

        One value per line (the first tab-separated field); an empty line
        removes a value. Every value is checked first: an invalid one, or more
        lines than rows below, writes nothing. Sample labels are text, so any
        text is accepted.
        """
        if text is None:
            clipboard = QGuiApplication.clipboard()
            text = clipboard.text() if clipboard is not None else ""
        current = self.view.currentIndex()
        is_sample = current.isValid() and current.column() == _SAMPLE_COLUMN
        target_id = self.model.target_id(current.column()) if current.isValid() else None
        if target_id is None and not is_sample:
            self._show_error("Select a cell in a target or the Sample column, then paste.")
            return False
        lines = text.splitlines()
        while lines and not lines[-1].strip():
            lines.pop()  # spreadsheets end a copied column with a newline
        if current.row() + len(lines) > self.model.rowCount():
            self._show_error(f"{len(lines)} values do not fit below this row "
                             f"({self.model.rowCount() - current.row()} rows); nothing pasted.")
            return False
        if is_sample:
            samples = [(self.model.roi_id(current.row() + offset),
                        line.split("\t", 1)[0].strip() or None)
                       for offset, line in enumerate(lines)]
            if samples:
                self.model.write_samples(samples)
            return True
        if target_id is None:  # not reached: a sample paste returned above
            return False
        changes: list[tuple[str, str, float | None]] = []
        for offset, line in enumerate(lines):
            field = line.split("\t", 1)[0]
            try:
                value = self.model.parse(target_id, field)
            except ValueError as exc:
                self._show_error(f"Line {offset + 1}: {exc}; nothing pasted.")
                return False
            changes.append((self.model.roi_id(current.row() + offset), target_id, value))
        if changes:
            self.model.write_values(changes)
        return True

    def _show_error(self, message: str) -> None:
        QMessageBox.warning(self, "ROI table", message)


__all__ = ["RoiTableModel", "RoiTableWidget", "parse_value"]

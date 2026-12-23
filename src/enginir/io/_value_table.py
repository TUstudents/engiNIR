"""Tables of names and values, as a laboratory writes them (``.csv``, ``.xlsx``)."""

from __future__ import annotations

import csv
import io
import math
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from enginir._checks import log_and_raise
from enginir._logging import get_logger

from ._common import require_file
from ._types import SpectralData
from .csv_io import _UNIT_COLUMN, csv_text, is_missing, is_spectral_header, read_sheet

logger = get_logger(__name__)

_DELIMITERS = (",", ";", "\t")
_COMMA_NUMBER = re.compile(r"[+-]?\d*,\d+([eE][+-]?\d+)?")
#: Wrong cells named in one message.
_NAMED = 5


@dataclass(frozen=True)
class ValueTable:
    """The cells of a table as written: text stays text, an empty cell is ``None``.

    ``row_numbers`` are the rows as a spreadsheet counts them, for messages.
    """

    path: str
    headers: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    row_numbers: tuple[int, ...]

    def _cells(self, header: str) -> list[Any]:
        if header not in self.headers:
            log_and_raise("{} has no column '{}'; its columns are {}", self.path, header,
                          ", ".join(f"'{name}'" for name in self.headers), depth=2)
        position = self.headers.index(header)
        return [row[position] for row in self.rows]

    def text(self, header: str) -> list[str]:
        """The cells of a column as text, ``"001"`` as written; empty cells as ``""``."""
        return [cell_text(cell) for cell in self._cells(header)]

    def decimal_mark(self, headers: Iterable[str]) -> str:
        """``","`` when a cell of these columns is a number with a decimal comma."""
        return "," if any(isinstance(cell, str) and _COMMA_NUMBER.fullmatch(cell.strip())
                          for header in headers for cell in self._cells(header)) else "."

    def numbers(self, header: str, decimal: str = ".") -> list[float | None]:
        """The cells of a column as numbers, ``None`` where empty.

        Anything else is refused, naming the rows. With a decimal comma a point is
        refused too: ``1.234`` could be 1234.
        """
        values: list[float | None] = []
        wrong: list[str] = []
        for number, cell in zip(self.row_numbers, self._cells(header), strict=True):
            try:
                values.append(_number(cell, decimal))
            except ValueError:
                values.append(None)
                wrong.append(f"row {number}: {cell_text(cell)!r}")
        if wrong:
            more = f" and {len(wrong) - _NAMED} more" if len(wrong) > _NAMED else ""
            log_and_raise("Column '{}' of {} has cells that are not numbers: {}{}", header,
                          Path(self.path).name, ", ".join(wrong[:_NAMED]), more)
        return values

    def is_numeric(self, header: str) -> bool:
        """Whether a column holds numbers only, and at least one."""
        cells = [cell for cell in self._cells(header) if not is_missing(cell)]
        decimal = self.decimal_mark([header])
        try:
            return bool([_number(cell, decimal) for cell in cells])
        except ValueError:
            return False


def cell_text(cell: Any) -> str:
    """A cell as text; a whole number from Excel has no decimals (``12``, not ``12.0``)."""
    if cell is None:
        return ""
    if isinstance(cell, float) and cell.is_integer() and abs(cell) < 1e15:
        return str(int(cell))
    return str(cell).strip()


def _number(cell: Any, decimal: str) -> float | None:
    if is_missing(cell):
        return None
    if isinstance(cell, bool):
        raise ValueError(cell)
    if isinstance(cell, str) and decimal == ",":
        if "." in cell:
            raise ValueError(cell)
        cell = cell.replace(",", ".")
    try:
        value = float(cell)
    except TypeError as exc:  # a date
        raise ValueError(cell) from exc
    if not math.isfinite(value):
        raise ValueError(cell)
    return value


def sheet_names(path: str | os.PathLike[str]) -> list[str]:
    """The worksheets of an Excel workbook; empty for a CSV file."""
    if Path(path).suffix.lower() != ".xlsx":
        return []
    import openpyxl

    workbook = openpyxl.load_workbook(require_file(path), read_only=True)
    try:
        return list(workbook.sheetnames)
    finally:
        workbook.close()


def read_value_table(path: str | os.PathLike[str], *, sheet: str | int = 0,
                     delimiter: str | None = None) -> ValueTable:
    """Read a table of names and values from CSV or Excel.

    The header is the first row with at least two filled cells, so a title above the
    table is passed over; so are empty rows, and lines starting with ``#`` before the header, as
    engiNIR's own exports have. A CSV file may separate its cells with commas, semicolons
    or tabs: the one that gives the most rows with as many cells as the header is taken.

    Parameters
    ----------
    path:
        A ``.csv`` or ``.xlsx`` file.
    sheet:
        Name or position of the Excel sheet; the first by default.
    delimiter:
        What separates the cells of a CSV file; found by itself without it.
    """
    file = require_file(path)
    if file.suffix.lower() == ".xlsx":
        numbered = _excel_rows(file, sheet)
    elif file.suffix.lower() == ".csv":
        text = csv_text(file)
        readings = [_csv_rows(text, separator) for separator in
                    (_DELIMITERS if delimiter is None else (delimiter,))]
        numbered = max(readings, key=_fit)
    else:
        log_and_raise("{} is no table: give a .csv or .xlsx file", file)
    if not numbered:
        log_and_raise("{} has no row with two filled cells: it needs a header, with a column of "
                      "names and at least one of values", file)
    header = numbered[0][1]
    last = max(index for index, cell in enumerate(header) if not is_missing(cell)) + 1
    headers: list[str] = []
    for index, cell in enumerate(header[:last]):
        name = cell_text(cell) or f"column {index + 1}"
        copies = sum(other == name or other.startswith(f"{name} (") for other in headers)
        headers.append(name if name not in headers else f"{name} ({copies + 1})")
    body = [(number, row) for number, row in numbered[1:] if _filled(row)]
    longer = [number for number, row in body if _filled(row[last:])]
    if longer:
        log_and_raise("{} has cells beyond its header in row {}", file, longer[0])
    logger.info("Read a table of {} rows and {} columns from {}", len(body), last, file)
    return ValueTable(str(file), tuple(headers), tuple(
        tuple(row[index] if index < len(row) and not _empty(row[index]) else None
              for index in range(last)) for _number_, row in body),
        tuple(number for number, _row in body))


def read_row_columns(data: SpectralData) -> ValueTable:
    """The text columns before the spectra of a table read by :func:`enginir.io.load_csv`:
    one row per spectrum, the cells as written."""
    path, mark = Path(data.meta["source_path"]), data.meta.get("decimal", ".")
    if path.suffix.lower() == ".xlsx":
        numbered = list(enumerate(read_sheet(path, 0), 1))
    else:
        reader = csv.reader(io.StringIO(csv_text(path), newline=""),
                            delimiter=data.meta.get("delimiter", ","))
        numbered = [(reader.line_num, row) for row in reader if row]
    header = ["" if cell is None else cell for cell in numbered[0][1]]
    n_text = next((index for index, cell in enumerate(header) if is_spectral_header(cell, mark)),
                  len(header))
    kept = [index for index in range(n_text) if header[index] != _UNIT_COLUMN]
    return ValueTable(str(path), tuple(cell_text(header[index]) or f"column {index + 1}"
                                       for index in kept), tuple(
        tuple(row[index] if index < len(row) and not _empty(row[index]) else None
              for index in kept) for _number_, row in numbered[1:]),
        tuple(number for number, _row in numbered[1:]))


def _empty(cell: Any) -> bool:
    return cell is None or (isinstance(cell, str) and not cell.strip())


def _filled(row: Iterable[Any]) -> list[Any]:
    return [cell for cell in row if not _empty(cell)]


def _from_header(rows: Iterable[tuple[int, list[Any]]]) -> list[tuple[int, list[Any]]]:
    """The numbered rows from the header on."""
    kept: list[tuple[int, list[Any]]] = []
    for number, row in rows:
        if kept or (len(_filled(row)) >= 2 and not str(row[0]).lstrip().startswith("#")):
            kept.append((number, row))
    return kept


def _fit(rows: list[tuple[int, list[Any]]]) -> tuple[int, int]:
    """How well a separator reads a table: the cells of the rows as long as the header, then
    how few rows are not."""
    if not rows:
        return 0, 0
    width = len(rows[0][1])
    fitting = sum(len(row) == width for _number_, row in rows)
    return fitting * width, fitting - len(rows)


def _csv_rows(text: str, separator: str) -> list[tuple[int, list[Any]]]:
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=separator)
    return _from_header((reader.line_num, list(row)) for row in reader)


def _excel_rows(path: Path, sheet: str | int) -> list[tuple[int, list[Any]]]:
    return _from_header((number, row) for number, row in enumerate(read_sheet(path, sheet), 1))


__all__ = ["ValueTable", "cell_text", "read_row_columns", "read_value_table", "sheet_names"]

"""CSV and Excel (``.xlsx``) reader and CSV writer for spectra tables."""

from __future__ import annotations

import csv
import io
import os
from collections.abc import Iterator, Mapping, Sequence
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np

from enginir._checks import log_and_raise
from enginir._logging import get_logger

from ._xlsx import sheet_cells, write_workbook

from ._common import base_meta, require_file
from ._types import SpectralData

logger = get_logger(__name__)


def load_csv(
    path: str | os.PathLike[str],
    wavelength_row: int = 0,
    sample_col: str | int | None = None,
    sheet_name: str | int = 0,
    x_units: str | None = None,
    *,
    delimiter: str | None = None,
    decimal: str | None = None,
) -> SpectralData:
    """Load a table of spectra with one spectrum per row from CSV or Excel.

    Expected layout (the header row holds the spectral axis)::

        sample_id, 1000.0, 1002.0, ..., 2500.0
        sample_1,    0.42,   0.41, ...,   0.38
        sample_2,    0.51,   0.50, ...,   0.47

    Further columns between the sample column and the spectra whose header is
    not a number (e.g. ``roi_name``, ``data_file`` written by
    :func:`save_csv`) are kept as text in ``meta["sample_columns"]``.

    A CSV file may separate its cells with commas, semicolons or tabs and write
    decimals with a point or a comma, as Excel does in many countries. The
    reading that gives the most spectral columns is taken; ``delimiter`` and
    ``decimal`` name another one. Thousands separators are not read. Text that
    is not UTF-8 is read as Windows-1252, with a warning.

    Parameters
    ----------
    path:
        ``.csv`` or ``.xlsx`` file.
    wavelength_row:
        0-based row index of the header row with the spectral axis values.
    sample_col:
        Name or 0-based index of the column with sample identifiers. If
        ``None`` (default), the first column is used when its header is not a
        number; otherwise samples are numbered from 0.
    sheet_name:
        Sheet name or index for Excel files; ignored for CSV.
    x_units:
        Unit of the header values, stored in ``meta["x_units"]``. By default the
        one named in the file's text column ``x_units`` (:func:`save_csv` writes
        it for an axis that is not in nm), else ``"nm"``.
    delimiter:
        Character between the cells of a CSV file, e.g. ``";"``. Found from the
        file by default; ignored for Excel.
    decimal:
        Decimal mark of a CSV file, ``"."`` or ``","``. Found from the file by
        default; ignored for Excel.

    Returns
    -------
    SpectralData
        ``X`` of shape ``(n_samples, n_wavelengths)`` (float64), the header
        values as ``wavelengths``, and ``meta`` with the common keys (see
        :class:`~enginir.io.SpectralData`) plus ``"sample_names"`` and
        ``"sample_columns"`` (``{header: values}``, possibly empty), and for
        CSV files ``"delimiter"`` and ``"decimal"`` as read.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the header or a cell cannot be read as a number.
    """
    path = require_file(path)
    if delimiter is not None and (not isinstance(delimiter, str) or len(delimiter) != 1
                                  or delimiter in "\r\n\""):
        log_and_raise("delimiter must be one character, e.g. ';', got {!r}", delimiter)
    if decimal not in (None, ".", ","):
        log_and_raise("decimal must be '.' or ',', got {!r}", decimal)
    csv_format: dict[str, str] = {}
    mark = "."
    if path.suffix.lower() == ".xlsx":
        rows = read_sheet(path, sheet_name)
    else:
        rows, separator, mark = _read_csv(path, wavelength_row, sample_col, delimiter, decimal)
        csv_format = {"delimiter": separator, "decimal": mark}
    if len(rows) <= wavelength_row:
        log_and_raise("{} has no header row {} (it has {} rows)", path, wavelength_row, len(rows))
    headers: list[Any] = ["" if cell is None else cell for cell in rows[wavelength_row]]
    body = rows[wavelength_row + 1:]
    if any(len(row) > len(headers) for row in body):
        log_and_raise("{} has rows with more cells than its header", path)
    columns = [[row[index] if index < len(row) else None for row in body]
               for index in range(len(headers))]

    if sample_col is None and headers and not _is_number(_plain(headers[0], mark)) \
            and headers[0] != _UNIT_COLUMN:
        sample_col = 0
    if sample_col is None:
        sample_names = [str(index) for index in range(len(body))]
    else:
        if isinstance(sample_col, int):
            if not 0 <= sample_col < len(headers):
                log_and_raise(
                    "sample_col index {} is outside the {} columns of {}",
                    sample_col,
                    len(headers),
                    path,
                )
            position = sample_col
        elif sample_col in headers:
            position = headers.index(sample_col)
        else:
            log_and_raise("sample_col {!r} is not a column of {}", sample_col, path)
        sample_names = _text_column(columns.pop(position))
        del headers[position]

    sample_columns: dict[str, list[str]] = {}
    while headers and not _is_number(_plain(headers[0], mark)):
        sample_columns[str(headers.pop(0))] = _text_column(columns.pop(0))
    units = sorted(set(sample_columns.pop(_UNIT_COLUMN, ())) - {"", "nan"})
    if x_units is None:
        if len(units) > 1:
            log_and_raise("Column '{}' of {} names more than one unit: {}", _UNIT_COLUMN, path,
                          ", ".join(units))
        x_units = units[0] if units else "nm"
    if not headers:
        log_and_raise("{} contains no spectral columns: no column header reads as a wavelength "
                      "(first ones: {})", path, ", ".join(map(repr, list(sample_columns)[:3])))
    texts = [header for header in headers if not _is_number(_plain(header, mark))]
    if texts:
        log_and_raise("Header of {} contains non-numeric wavelengths: {!r}. Columns that are not "
                      "spectra (names, target values) belong before the first wavelength", path,
                      str(texts[0]))
    wavelengths = np.array([float(_plain(header, mark)) for header in headers])
    try:
        X = np.array([[_number(cell, mark) for cell in column] for column in columns],
                     dtype=np.float64).T.reshape(len(body), len(headers))
    except (TypeError, ValueError) as exc:
        log_and_raise("{} contains non-numeric spectral values", path, cause=exc)

    meta = base_meta(path, "csv", x_units)
    meta["sample_names"] = sample_names
    meta["sample_columns"] = sample_columns
    meta.update(csv_format)
    logger.info("Loaded CSV: shape {} from {}", X.shape, path)
    return SpectralData(X, wavelengths, meta)


def save_csv(
    path: str | os.PathLike[str],
    X: np.ndarray,
    wavelengths: np.ndarray,
    sample_names: list[str] | None = None,
    columns: Mapping[str, Sequence[str]] | None = None,
    x_units: str = "nm",
) -> None:
    """Write spectra to a CSV file readable by :func:`load_csv`.

    Parameters
    ----------
    path:
        Output file.
    X:
        Spectra, shape ``(n_samples, n_wavelengths)``.
    wavelengths:
        Spectral axis, shape ``(n_wavelengths,)``; written as the header row.
    sample_names:
        Optional sample identifiers, written as a first ``sample_id`` column.
    columns:
        Optional text columns ``{header: values}`` written after it, e.g. a
        label next to an id; :func:`load_csv` returns them in
        ``meta["sample_columns"]``. Headers must not be numbers.
    x_units:
        Unit of ``wavelengths``, e.g. ``meta["x_units"]`` of the loaded data. A unit
        other than nm is written as a last text column ``x_units``, from which
        :func:`load_csv` reads it.
    """
    X = np.asarray(X)
    wavelengths = np.asarray(wavelengths)
    text_columns = _text_columns(X, wavelengths, sample_names, columns, x_units)
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator=os.linesep)
        writer.writerow([*text_columns, *(str(w) for w in wavelengths)])
        for index, row in enumerate(X):
            writer.writerow([*(values[index] for values in text_columns.values()),
                             *(_cell_text(value) for value in row)])
    logger.info("Saved CSV: shape {} to {}", X.shape, path)


def save_xlsx(
    path: str | os.PathLike[str],
    X: np.ndarray,
    wavelengths: np.ndarray,
    sample_names: list[str] | None = None,
    columns: Mapping[str, Sequence[str]] | None = None,
    x_units: str = "nm",
    notes: Mapping[str, Any] | None = None,
) -> None:
    """Write spectra to an Excel workbook readable by :func:`load_csv`.

    ``path``, ``X``, ``wavelengths``, ``sample_names``, ``columns`` and ``x_units`` are those of
    :func:`save_csv`; ``notes`` go to a second sheet, "About". Refused when the table has more rows
    or columns than an Excel sheet holds.
    """
    X = np.asarray(X)
    wavelengths = np.asarray(wavelengths)
    text_columns = _text_columns(X, wavelengths, sample_names, columns, x_units)
    write_workbook(path, [*text_columns, *sheet_cells(wavelengths)],
                   ([*(values[index] for values in text_columns.values()), *sheet_cells(row)]
                    for index, row in enumerate(X)), len(X), notes)


def _text_columns(X: np.ndarray, wavelengths: np.ndarray, sample_names: list[str] | None,
                  columns: Mapping[str, Sequence[str]] | None,
                  x_units: str) -> dict[str, Sequence[str]]:
    """The checked text columns written before the spectra."""
    if X.ndim != 2:
        log_and_raise("X must be 2-D, got shape {}", X.shape)
    if wavelengths.shape != (X.shape[1],):
        log_and_raise(
            "wavelengths must have shape ({},) to match X, got {}", X.shape[1], wavelengths.shape
        )
    text_columns: dict[str, Sequence[str]] = {}
    if sample_names is not None:
        if len(sample_names) != X.shape[0]:
            log_and_raise(
                "sample_names has {} entries but X has {} rows", len(sample_names), X.shape[0]
            )
        text_columns["sample_id"] = sample_names
    for header, values in (columns or {}).items():
        if _is_number(header) or len(values) != X.shape[0]:
            log_and_raise("Column {!r} needs a non-numeric header and {} values, got {}",
                          header, X.shape[0], len(values))
        text_columns[str(header)] = values
    if _UNIT_COLUMN in text_columns:
        log_and_raise("Give the unit of the axis as x_units=, not as a column '{}'", _UNIT_COLUMN)
    if x_units != "nm":
        text_columns[_UNIT_COLUMN] = [x_units] * X.shape[0]
    return text_columns


#: Text column with the unit of the axis, written when it is not nm.
_UNIT_COLUMN = "x_units"

#: Cells read as missing (NaN), as pandas reads them.
_MISSING = frozenset({"", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
                      "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a",
                      "nan", "null"})


#: Separators and decimal marks tried on a CSV file; of equal readings the first is taken.
_DELIMITERS = (",", ";", "\t")
_DECIMALS = (".", ",")
#: Rows after the header that decide how a CSV file is read.
_ROWS_TRIED = 20


def _read_csv(path: Path, wavelength_row: int, sample_col: str | int | None,
              delimiter: str | None, decimal: str | None) -> tuple[list[list[Any]], str, str]:
    """The rows of a CSV file as text cells, its separator and its decimal mark.

    Blank lines are skipped, a BOM is dropped.
    """
    text = csv_text(path)

    def rows_with(separator: str) -> Iterator[list[str]]:
        return (row for row in csv.reader(io.StringIO(text, newline=""), delimiter=separator)
                if row)

    if delimiter is None or decimal is None:
        most = 0
        separator, mark = delimiter or ",", decimal or "."
        for tried in _DELIMITERS if delimiter is None else (delimiter,):
            head = list(islice(rows_with(tried), wavelength_row + 1 + _ROWS_TRIED))
            joined_by = "" if delimiter is not None else _other_separator(head, wavelength_row)
            if joined_by:  # not this separator, even when some cells read as numbers
                if not most:  # if nothing fits, the error is about this reading
                    separator = joined_by
                continue
            for tried_mark in _DECIMALS if decimal is None else (decimal,):
                n_bands = _n_spectral_columns(head, wavelength_row, sample_col, tried_mark)
                if n_bands > most:
                    most, separator, mark = n_bands, tried, tried_mark
        if (separator, mark) != (",", "."):
            logger.info("{} is read with delimiter {!r} and decimal mark {!r}", path, separator,
                        mark)
        delimiter, decimal = separator, mark
    return list(rows_with(delimiter)), delimiter, decimal


def csv_text(path: Path) -> str:
    """The text of a CSV file: UTF-8, or Windows-1252 as Excel writes it in many countries."""
    content = path.read_bytes()
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        logger.warning("{} is not UTF-8 text; it is read as Windows-1252", path)
        return content.decode("cp1252", errors="replace")


def _other_separator(rows: list[list[str]], wavelength_row: int) -> str:
    """The separator still inside a header cell, before a number (``id;1000``), or ``""``."""
    for cell in rows[wavelength_row] if len(rows) > wavelength_row else ():
        for separator in _DELIMITERS[1:]:
            if any(part.strip()[:1].isdigit() for part in cell.split(separator)[1:]):
                return separator
    return ""


def _n_spectral_columns(rows: list[list[str]], wavelength_row: int, sample_col: str | int | None,
                        mark: str) -> int:
    """How many spectral columns ``rows`` have when read so; 0 when they do not read so."""
    if len(rows) <= wavelength_row:
        return 0
    headers, body = rows[wavelength_row], rows[wavelength_row + 1:]
    if any(len(row) > len(headers) for row in body):
        return 0
    columns = list(range(len(headers)))
    if isinstance(sample_col, int):
        if not 0 <= sample_col < len(headers):
            return 0
        columns.remove(sample_col)
    elif sample_col is not None:
        if sample_col not in headers:
            return 0
        columns.remove(headers.index(sample_col))
    while columns and not _is_number(_plain(headers[columns[0]], mark)):
        columns.pop(0)
    try:
        for index in columns:
            float(_plain(headers[index], mark))
            for row in body:
                _number(row[index] if index < len(row) else None, mark)
    except ValueError:
        return 0
    return len(columns)


def _plain(cell: Any, mark: str) -> Any:
    """``cell`` with the decimal mark ``mark`` written as a point.

    With a decimal comma a point is no decimal mark (``1.234`` may be 1234): the cell is
    then no number.
    """
    if mark == "." or not isinstance(cell, str):
        return cell
    return cell.replace(".", "?").replace(",", ".")


def read_sheet(path: Path, sheet_name: str | int) -> list[list[Any]]:
    """The rows of one worksheet as cell values (``None`` for empty cells)."""
    import openpyxl

    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        if isinstance(sheet_name, int):
            if not 0 <= sheet_name < len(workbook.worksheets):
                log_and_raise("Worksheet {} not found: {} has {} sheets", sheet_name, path,
                              len(workbook.worksheets))
            sheet = workbook.worksheets[sheet_name]
        elif sheet_name in workbook.sheetnames:
            sheet = workbook[sheet_name]
        else:
            log_and_raise("Worksheet named {!r} not found", sheet_name)
        rows = [list(row) for row in sheet.iter_rows(values_only=True)]
    finally:
        workbook.close()
    return rows


def is_missing(cell: Any) -> bool:
    """Whether a cell is empty or says so (``NA``, ``n/a``, ``nan``)."""
    return cell is None or (isinstance(cell, str) and cell.strip() in _MISSING)


def _number(cell: Any, mark: str = ".") -> float:
    return np.nan if is_missing(cell) else float(_plain(cell, mark))


def _text_column(cells: list[Any]) -> list[str]:
    """Cells of a text column as pandas gave them: a column of numbers is read
    as numbers (``"001"`` gives ``"1"``; ``"1.0"`` once a cell is missing or
    not whole), a missing cell is ``"nan"``."""
    present = [cell for cell in cells if not is_missing(cell)]
    if present and all(_is_int(cell) for cell in present) and len(present) == len(cells):
        return [str(int(cell)) for cell in cells]
    if present and all(_is_number(cell) for cell in present):
        return [str(_number(cell)) for cell in cells]
    return ["nan" if is_missing(cell) else str(cell) for cell in cells]


def _is_int(cell: Any) -> bool:
    if isinstance(cell, bool):
        return False
    if isinstance(cell, int):
        return True
    if isinstance(cell, str):
        try:
            int(cell)
        except ValueError:
            return False
        return True
    return False


def _cell_text(value: Any) -> str:
    """A number as pandas writes it: shortest repr of its own dtype, NaN empty."""
    if isinstance(value, np.floating) and np.isnan(value):
        return ""
    return str(value)


def is_spectral_header(cell: Any, mark: str) -> bool:
    """Whether a header cell is a wavelength, with the decimal mark ``mark``."""
    return _is_number(_plain(cell, mark))


def _is_number(value: object) -> bool:
    try:
        float(str(value))
    except ValueError:
        return False
    return True


__all__ = ["load_csv", "save_csv", "save_xlsx"]

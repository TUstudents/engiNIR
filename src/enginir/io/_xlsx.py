"""Tables written as Excel workbooks (``.xlsx``)."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from enginir._checks import log_and_raise
from enginir._logging import get_logger

logger = get_logger(__name__)

#: What one Excel sheet holds.
MAX_ROWS, MAX_COLUMNS = 1_048_576, 16_384


def sheet_cells(values: np.ndarray) -> list[Any]:
    """A vector as cells: numbers with the digits of their own precision, empty when not
    finite, text and other values as they are."""
    values = np.asarray(values)
    if values.dtype.kind != "f":
        return values.tolist()
    digits = 9 if values.dtype == np.float32 else 17
    return [float(text) if finite else None for text, finite in zip(
        np.char.mod(f"%.{digits}g", values).tolist(), np.isfinite(values).tolist(), strict=True)]


def write_workbook(path: str | os.PathLike[str], header: Sequence[Any],
                   rows: Iterable[Sequence[Any]], n_rows: int,
                   notes: Mapping[str, Any] | None = None) -> None:
    """Write ``header`` and ``rows`` to the sheet "Data" and ``notes`` to the sheet "About".

    ``rows`` hold plain values (:func:`sheet_cells`). Text is never taken as a formula.
    Refused when a sheet cannot hold the table.
    """
    if n_rows + 1 > MAX_ROWS or len(header) > MAX_COLUMNS:
        log_and_raise("An Excel sheet holds at most {} rows and {} columns, this table has {} "
                      "and {}; export it as CSV", MAX_ROWS, MAX_COLUMNS, n_rows + 1, len(header))
    import openpyxl
    from openpyxl.cell import WriteOnlyCell

    workbook = openpyxl.Workbook(write_only=True)

    def append(sheet: Any, row: Sequence[Any]) -> None:
        cells = list(row)
        for index, value in enumerate(cells):
            if type(value) is str and value.startswith("="):
                cells[index] = WriteOnlyCell(sheet, value=value)
                cells[index].data_type = "s"
        sheet.append(cells)

    sheet = workbook.create_sheet("Data")
    append(sheet, header)
    for row in rows:
        append(sheet, row)
    if notes:
        about = workbook.create_sheet("About")
        for key, value in notes.items():
            append(about, (str(key), str(value)))
    workbook.save(path)
    logger.info("Saved Excel workbook: {} rows x {} columns to {}", n_rows, len(header), path)

"""The ROI grid of a tray: :class:`GridCell` and :func:`roi_grid`.

Pure geometry, kept apart from the workflow so ``from enginir import GridCell,
roi_grid`` loads neither scikit-learn, scipy, pandas nor h5py (an application
that names a tray's cells before its window shows starts fast).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ._checks import log_and_raise

__all__ = ["GridCell", "roi_grid"]


@dataclass(frozen=True)
class GridCell:
    """One cell of an ROI grid: its grid position, pixel ranges and ROI name."""

    row: int
    column: int
    frames: tuple[int, int]
    rows: tuple[int, int]
    name: str
    #: How the grid was laid out, recorded in the ROI's provenance.
    grid: str = ""

    @property
    def position(self) -> str:
        """The cell's place in the tray, e.g. ``B4``."""
        return f"{_row_letters(self.row)}{self.column + 1}"


def roi_grid(
    *,
    n_rows: int,
    n_columns: int,
    size: tuple[int, int],
    origin: tuple[int, int] = (0, 0),
    spacing: tuple[int, int] = (0, 0),
    skip: Iterable[tuple[int, int]] = (),
    order: str = "rows",
    name_pattern: str = "{row}{column:02d}",
    file: str = "",
    name: str = "",
    folder: str = "",
    image_size: tuple[int, int] | None = None,
    flip_frames: bool = False,
    flip_rows: bool = False,
) -> list[GridCell]:
    """Lay out a grid of equal ROIs (a tray of samples) in pixels.

    ``x`` runs along frames (the image's horizontal, scan axis) and ``y``
    along rows (across the sensor). Columns step along ``x``, rows along
    ``y``. Cell ``(r, c)`` covers frames ``origin_x + c * (width + spacing_x)``
    onwards for ``width`` frames, and rows ``origin_y + r * (height +
    spacing_y)`` onwards for ``height`` rows.

    With ``flip_frames`` or ``flip_rows`` (a dataset shown mirrored,
    :meth:`Dataset.set_orientation`), the grid covers the same pixels, but its
    rows and columns are counted as shown: cell ``(0, 0)``, ``A01``, is the
    top-left one on screen, i.e. the one at the largest frames with
    ``flip_frames`` and at the largest rows with ``flip_rows``. ``skip`` and
    ``order`` follow the shown positions too.

    Parameters
    ----------
    n_rows, n_columns:
        Grid size.
    size:
        ``(width, height)`` of every ROI, in frames and rows.
    origin:
        ``(x, y)``, the smallest frame and row of the grid (the first ROI's
        top-left pixel when the dataset is not flipped).
    spacing:
        ``(x, y)`` gap between neighbouring ROIs; ``0`` makes them touch.
    skip:
        ``(row, column)`` positions (0-based) without a sample.
    order:
        ``"rows"`` (row by row) or ``"columns"``: the order of the cells and
        of ``{n}``.
    name_pattern:
        Format string with ``{row}`` (``A``, ``B``, ..., ``AA``),
        ``{column}`` (1-based), ``{n}`` (1-based running number in ``order``),
        ``{name}``, ``{file}`` and ``{folder}``.
    file:
        Value of ``{file}``, e.g. the data file's name without extension.
    name:
        Value of ``{name}``: the dataset's name ("Layer 7"); ``""`` gives ``file``.
        Files of one instrument often share a file name (every Kestreleye scan
        is ``stream_hsi.h5``), so ``{name}`` tells the scans apart.
    folder:
        Value of ``{folder}``: the name of the data file's folder.
    image_size:
        ``(n_frames, height)`` of the image; every created cell must lie
        inside it.
    flip_frames, flip_rows:
        Count columns from the largest frame, rows from the largest row: the
        dataset's display orientation (:attr:`Dataset.flip_frames`,
        :attr:`Dataset.flip_rows`), so names read as the samples are seen.

    Returns
    -------
    list of GridCell
    """
    cells, problem = _plan_roi_grid(
        n_rows=n_rows, n_columns=n_columns, size=size, origin=origin, spacing=spacing,
        skip=skip, order=order, name_pattern=name_pattern, file=file, name=name,
        folder=folder, image_size=image_size, flip_frames=flip_frames, flip_rows=flip_rows)
    if problem is not None:
        log_and_raise("{}", problem)
    return cells


def _plan_roi_grid(
    *, n_rows: int, n_columns: int, size: tuple[int, int], origin: tuple[int, int],
    spacing: tuple[int, int], skip: Iterable[tuple[int, int]], order: str,
    name_pattern: str, file: str, name: str, folder: str,
    image_size: tuple[int, int] | None, flip_frames: bool = False, flip_rows: bool = False,
) -> tuple[list[GridCell], str | None]:
    """The cells of :func:`roi_grid`, or why there are none; logs nothing.

    For a dialog that shows the grid while its pattern is typed: a half-typed
    pattern is not an error worth a log line (:func:`roi_grid` logs it when
    the grid is made).
    """
    n_rows, n_columns = int(n_rows), int(n_columns)
    width, height = (int(v) for v in size)
    x0, y0 = (int(v) for v in origin)
    gap_x, gap_y = (int(v) for v in spacing)
    if n_rows < 1 or n_columns < 1:
        return [], f"An ROI grid needs at least one row and column, got {n_rows} x {n_columns}"
    if width < 1 or height < 1:
        return [], f"ROIs need a size of at least 1 x 1 pixel, got {width} x {height}"
    if x0 < 0 or y0 < 0:
        return [], f"The grid origin must not be negative, got ({x0}, {y0})"
    if gap_x < 0 or gap_y < 0:
        return [], ("The spacing must not be negative (ROIs would overlap), got "
                    f"({gap_x}, {gap_y})")
    if order not in ("rows", "columns"):
        return [], f"order must be 'rows' or 'columns', got {order!r}"
    grid = (f"{n_rows} x {n_columns}, size {width} x {height}, origin ({x0}, {y0}), "
            f"spacing ({gap_x}, {gap_y})")
    shown = [label for label, flag in (("frames flipped", flip_frames),
                                       ("rows flipped", flip_rows)) if flag]
    if shown:  # named as shown: the same pixels, other names
        grid += ", " + " and ".join(shown)
    skipped = {(int(r), int(c)) for r, c in skip}
    positions = [(r, c) for r in range(n_rows) for c in range(n_columns)]
    if order == "columns":
        positions.sort(key=lambda rc: (rc[1], rc[0]))
    cells: list[GridCell] = []
    for r, c in positions:
        if (r, c) in skipped:
            continue
        # (r, c) is the position as shown; the pixels count from the recorded corner.
        pc = n_columns - 1 - c if flip_frames else c
        pr = n_rows - 1 - r if flip_rows else r
        f0, r0 = x0 + pc * (width + gap_x), y0 + pr * (height + gap_y)
        try:
            cell_name = name_pattern.format(row=_row_letters(r), column=c + 1,
                                            n=len(cells) + 1, file=file,
                                            name=name or file, folder=folder)
        except (KeyError, IndexError, ValueError, AttributeError, TypeError) as exc:
            # {row.x} raises AttributeError, {n[0]} TypeError, {n!z} ValueError
            return [], f"Name pattern {name_pattern!r} is not valid: {exc}"
        cell = GridCell(row=r, column=c, frames=(f0, f0 + width - 1),
                        rows=(r0, r0 + height - 1), name=cell_name, grid=grid)
        if image_size is not None and (cell.frames[1] >= image_size[0]
                                       or cell.rows[1] >= image_size[1]):
            return [], (f"ROI {cell.position} ({cell_name}) lies outside the image of "
                        f"{image_size[0]} frames x {image_size[1]} rows")
        cells.append(cell)
    names = [cell.name for cell in cells]
    if len(set(names)) != len(names):
        return [], (f"Name pattern {name_pattern!r} gives repeated names; use {{row}} and "
                    "{column} or {n}")
    return cells, None


def _row_letters(index: int) -> str:
    letters = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        letters = chr(ord("A") + remainder) + letters
    return letters

"""Tables a laboratory writes, as ROIs and as target values (ROI/target contract, Tables).

:func:`rows_as_rois` reads which rows of a spectra table are one ROI, with its name,
sample label and target values; :meth:`enginir.Project.import_values` matches a table of
values with ROIs that exist (:class:`ValueImport`). Both say what will happen before
anything is written, and nothing is guessed.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ._checks import log_and_raise
from ._logging import get_logger
from .io import SpectralData, load_spectra
from .io._value_table import ValueTable, read_row_columns, read_value_table
from .project import TargetDefinition, TrainingROI

if TYPE_CHECKING:
    from ._workflow import Project

logger = get_logger(__name__)

#: How the rows of a value table name their ROIs.
MATCH_BY = ("roi_id", "name", "sample")
#: Column headers taken without being asked for, in lower case.
_ID_HEADERS = ("roi_id",)
_NAME_HEADERS = ("roi", "roi_name", "roi name", "name", "sample_id", "sample id")
_DATASET_HEADERS = ("dataset", "data_file")
_SAMPLE_HEADERS = ("sample", "sample label")


@dataclass(frozen=True)
class RowROI:
    """An ROI made of the rows ``first`` to ``last`` of a spectra table (counted from 0)."""

    name: str
    first: int
    last: int
    sample: str | None = None
    values: Mapping[str, float] = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        """How many spectra the ROI has."""
        return self.last - self.first + 1


def row_columns(path: str | os.PathLike[str]) -> ValueTable:
    """The text columns of a spectra table: names, labels and values, before the spectra."""
    return read_row_columns(_spectra_table(path))


def _spectra_table(path: str | os.PathLike[str]) -> SpectralData:
    data = load_spectra(os.fspath(path))
    if data.meta.get("format") != "csv":
        log_and_raise("{} is no table of spectra: rows become ROIs only from .csv or .xlsx",
                      path)
    return data


def rows_as_rois(table: ValueTable, *, name: str | None = None, sample: str | bool = True,
                 values: Mapping[str, str] | None = None) -> list[RowROI]:
    """Which rows of ``table`` are one ROI.

    Neighboring rows with the same name, sample label and values are the pixels of one
    ROI. The same name elsewhere, or with other values, is an ROI of its own with the
    same name: replicates stay apart, and values are never averaged.

    Parameters
    ----------
    table:
        :func:`row_columns` of the file.
    name:
        Header of the column with the ROI names; ``None`` is the first column.
    sample:
        Header of the column with the sample labels. ``True`` (default): the label is the
        ROI's name, so replicates belong to one sample. ``False``: no labels.
    values:
        ``{target name: header}`` of the columns with target values. An empty cell is no
        value; text is refused, naming its rows.
    """
    if not table.headers:
        log_and_raise("{} has no column before the spectra: its rows have no names", table.path)
    names = table.text(name if name is not None else table.headers[0])
    unnamed = [number for number, text in zip(table.row_numbers, names, strict=True) if not text]
    if unnamed:
        log_and_raise("Column '{}' of {} has no name in row(s) {}", name or table.headers[0],
                      table.path, ", ".join(map(str, unnamed[:10])))
    labels: Sequence[str | None] = [None] * len(names)
    if sample is True:
        labels = names
    elif isinstance(sample, str):
        labels = [text or None for text in table.text(sample)]
    columns = dict(values or {})
    mark = table.decimal_mark(columns.values())
    numbers = {target: table.numbers(header, mark) for target, header in columns.items()}
    rois: list[RowROI] = []
    for row, (text, label) in enumerate(zip(names, labels, strict=True)):
        found = {target: value for target, column in numbers.items()
                 if (value := column[row]) is not None}
        last = rois[-1] if rois else None
        if last is not None and (last.name, last.sample, last.values) == (text, label, found):
            rois[-1] = RowROI(text, last.first, row, label, found)
        else:
            rois.append(RowROI(text, row, row, label, found))
    if not rois:
        log_and_raise("{} has no rows", table.path)
    return rois


def rows_text(rois: Sequence[RowROI]) -> str:
    """What an import of these rows makes, e.g. ``"36 rows → 36 ROIs of 12 samples; API: 36
    values"``."""
    samples = {roi.sample for roi in rois if roi.sample}
    text = (f"{_count(sum(roi.n_rows for roi in rois), 'row')} → {_count(len(rois), 'ROI')}"
            + (f" of {_count(len(samples), 'sample')}" if samples else ""))
    targets = list(dict.fromkeys(target for roi in rois for target in roi.values))
    return "; ".join([text, *(
        f"{target}: {_count(sum(target in roi.values for roi in rois), 'value')}"
        for target in targets)])


def _count(number: int, what: str) -> str:
    return f"{number} {what}{'' if number == 1 else 's'}"


def target_columns(table: ValueTable, targets: Sequence[TargetDefinition]) -> dict[str, str]:
    """``{header: target_id}`` of the columns named like a target: ``API`` or ``API (%)``."""
    named: dict[str, str] = {}
    for target in targets:
        for text in (target.name, f"{target.name} ({target.unit})"):
            named.setdefault(text.casefold(), target.target_id)
    return {header: named[header.casefold()] for header in table.headers
            if header.casefold() in named}


def header_target(header: str) -> tuple[str, str]:
    """The name and unit a column header proposes for a new target: ``API (% w/w)``."""
    name, bracket, unit = header.rpartition(" (")
    return (name.strip(), unit[:-1].strip()) if bracket and unit.endswith(")") and name.strip() \
        else (header.strip(), "")


@dataclass(frozen=True)
class ValueChange:
    """A target value (``header`` of a column) or sample label (``header`` ``None``) of an
    ROI as the table gives it, next to the stored one (``None``: there is none)."""

    roi_id: str
    header: str | None
    old: float | str | None
    new: float | str
    row: int


@dataclass(frozen=True)
class ValueImport:
    """What a table of values would change (:meth:`enginir.Project.import_values`).

    Attributes
    ----------
    changes:
        The values and sample labels that differ from the stored ones, of the ROIs that
        are matched without doubt.
    several:
        Names that belong to several ROIs, with the changes a value for all of them would
        make. :meth:`apply` writes them only for the names it is told.
    unmatched:
        Names in the table without an ROI in the project.
    contradicting:
        Names with several rows that say different things; nothing is written for them.
    unchanged:
        How many values and labels are stored as the table gives them.
    """

    path: str
    changes: tuple[ValueChange, ...]
    several: Mapping[str, tuple[ValueChange, ...]]
    unmatched: tuple[str, ...]
    contradicting: tuple[str, ...]
    unchanged: int
    targets: Mapping[str, str | tuple[str, str]]
    _write: Callable[[ValueImport, Sequence[ValueChange], str | None], int] = field(repr=False)

    def apply(self, *, several: Sequence[str] | bool = False, reason: str | None = None) -> int:
        """Write the changes, all in one write, and return how many there were.

        ``reason`` is needed when a value changes that a model was fitted with.

        ``several`` names those of :attr:`several` whose ROIs all get the value of their
        row (replicates of one sample); ``True`` is all of them.
        """
        names = list(self.several) if several is True else list(several or ())
        unknown = [name for name in names if name not in self.several]
        if unknown:
            log_and_raise("Not a name of several ROIs in {}: {}", self.path, unknown)
        return self._write(self, [*self.changes, *(
            change for name in names for change in self.several[name])], reason)


def match_values(project: Project, path: str | os.PathLike[str], *, by: str | None = None,
                 match: str | None = None, dataset: str | bool | None = None,
                 values: Mapping[str, str | tuple[str, str]] | None = None,
                 sample: str | bool | None = None, sheet: str | int = 0,
                 table: ValueTable | None = None,
                 write: Callable[[ValueImport, Sequence[ValueChange], str | None], int]) -> ValueImport:
    """See :meth:`enginir.Project.import_values`."""
    ws = project.workspace
    table = table if table is not None else read_value_table(path, sheet=sheet)
    guessed = guess_columns(table)
    if by is None:
        by = "name" if match is not None else guessed["by"]
    if by not in MATCH_BY:
        log_and_raise("by must be one of {}, got {!r}", MATCH_BY, by)
    keyed: str = match if match is not None else \
        guessed["match"] if by == guessed["by"] else table.headers[0]
    dataset = None if by != "name" else guessed["dataset"] if dataset is None else \
        dataset or None
    targets: dict[str, str | tuple[str, str]] = {}
    for header, target in (values.items() if values is not None else target_columns(
            table, list(ws.targets.values())).items()):
        table.text(header)  # refuses a header the table does not have
        targets[header] = target if isinstance(target, tuple) or target in ws.targets \
            else project.target(target).target_id
    repeated = {str(target) for target in targets.values()
                if list(targets.values()).count(target) > 1}
    if repeated:
        log_and_raise("Two columns of {} are the same target", table.path)
    label_header = guessed["sample"] if sample is None and keyed != guessed["sample"] else \
        sample if isinstance(sample, str) else None
    if not targets and label_header is None:
        log_and_raise("{} has no column named like a target of the project ({}); its columns "
                      "are {}", table.path, ", ".join(t.name for t in ws.targets.values())
                      or "it has none", ", ".join(table.headers))
    mark = table.decimal_mark([header for header, target in targets.items()
                               if not (isinstance(target, str) and ws.targets[target].is_class)])
    columns: dict[str | None, Sequence[float | str | None]] = {}
    for header, target in targets.items():
        known = ws.targets.get(target) if isinstance(target, str) else None
        columns[header] = table.numbers(header, mark) if known is None or not known.is_class \
            else [float(known.class_position(name)) if name else None
                  for name in table.text(header)]
    if label_header is not None:
        columns[None] = [text or None for text in table.text(label_header)]
    keys = table.text(keyed)
    files = table.text(str(dataset)) if dataset is not None else [""] * len(keys)

    rows_of: dict[tuple[str, str], list[int]] = {}
    for row, key in enumerate(zip(keys, files, strict=True)):
        if key[0]:
            rows_of.setdefault(key, []).append(row)
    rois_of = _rois_by_key(project, by)
    labels = _dataset_labels(project) if dataset is not None else {}

    def stored(roi: TrainingROI, header: str | None) -> float | str | None:
        if header is None:
            return roi.sample
        target = targets[header]
        assignment = ws.target_assignments.get((roi.roi_id, target)) \
            if isinstance(target, str) else None
        return None if assignment is None else float(assignment.value)

    changes: list[ValueChange] = []
    several: dict[str, tuple[ValueChange, ...]] = {}
    unmatched: list[str] = []
    contradicting: list[str] = []
    unchanged = 0
    for (key, file), rows in rows_of.items():
        rois = [roi for roi in rois_of.get(key, ())
                if not file or file in labels.get(roi.dataset_id, (file,))]
        name = f"{key} ({file})" if file else key
        if not rois:
            unmatched.append(name)
            continue
        given: dict[str | None, set[float | str]] = {
            header: {value for row in rows if (value := column[row]) is not None}
            for header, column in columns.items()}
        if any(len(found) > 1 for found in given.values()):
            contradicting.append(name)
            continue
        made = [ValueChange(roi.roi_id, header, stored(roi, header), next(iter(found)),
                            table.row_numbers[rows[0]])
                for roi in rois for header, found in given.items() if found]
        differing = tuple(change for change in made if change.old != change.new)
        unchanged += len(made) - len(differing)
        if len(rois) > 1 and by == "name" and differing:
            several[name] = differing
        else:
            changes.extend(differing)
    result = ValueImport(table.path, tuple(changes), several, tuple(unmatched),
                         tuple(contradicting), unchanged, targets, write)
    logger.info("{}: {} change(s), {} unchanged, {} name(s) of several ROIs, {} without an ROI, "
                "{} contradicting", table.path, len(changes), unchanged, len(several),
                len(unmatched), len(contradicting))
    return result


def guess_columns(table: ValueTable) -> dict[str, Any]:
    """The columns taken when none are named: how rows match, which column names the ROIs,
    their dataset and their sample label (headers of engiNIR's own exports)."""
    def first(names: Sequence[str]) -> str | None:
        return next((header for name in names for header in table.headers
                     if header.casefold() == name), None)

    by_id, by_name = first(_ID_HEADERS), first(_NAME_HEADERS)
    match = by_id or by_name or table.headers[0]
    return {"by": "roi_id" if by_id else "name", "match": match,
            "dataset": None if by_id else first(_DATASET_HEADERS),
            "sample": None if (label := first(_SAMPLE_HEADERS)) == match else label}


def _rois_by_key(project: Project, by: str) -> dict[str, list[TrainingROI]]:
    found: dict[str, list[TrainingROI]] = {}
    for roi in project.workspace.rois.values():
        key = {"roi_id": roi.roi_id, "name": roi.name, "sample": roi.sample}[by]
        if key:
            found.setdefault(key, []).append(roi)
    return found


def _dataset_labels(project: Project) -> dict[str, tuple[str, ...]]:
    """What a table may call each dataset: its label in the viewer, its file name or its path."""
    from ._workflow import data_file_labels

    datasets = project.workspace.datasets
    shown = data_file_labels(datasets)
    return {dataset_id: (shown[dataset_id], record.label,
                         os.path.basename(record.source_path.replace("\\", "/")),
                         record.source_path)
            for dataset_id, record in datasets.items()}


__all__ = ["MATCH_BY", "RowROI", "ValueChange", "ValueImport", "guess_columns", "header_target",
           "match_values", "row_columns", "rows_as_rois", "rows_text", "target_columns"]

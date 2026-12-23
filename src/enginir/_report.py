"""Reports as one HTML file that prints to PDF (model-workspace-diagnostics contract, Report).

A report shows what is stored and what :meth:`Model.checks` and :meth:`Model.verdict` say; it
judges nothing itself. Pictures are inside the file.
"""

from __future__ import annotations

import base64
import io
import os
from collections.abc import Iterable, Sequence
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ._guidance import figure_text
from ._logging import get_logger
from .modeling._service import fold_warning_text
from .project._ids import now_iso
from .project._models import MODEL_TYPE_NAMES

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from ._workflow import Model

logger = get_logger(__name__)

_STYLE = """
@page { size: A4; margin: 16mm 14mm }
body { font: 10.5pt/1.45 system-ui, "Segoe UI", sans-serif; color: #1a1a1a; max-width: 190mm;
       margin: 2em auto; padding: 0 1em }
h1 { font-size: 18pt; margin: 0 0 .2em } h2 { font-size: 13pt; margin: 1.6em 0 .4em;
     border-bottom: 1px solid #bbb } h3 { font-size: 11pt; margin: 1em 0 .3em }
table { border-collapse: collapse; margin: .4em 0; width: 100% }
th, td { text-align: left; padding: .18em .6em .18em 0; border-bottom: 1px solid #e4e4e4;
         vertical-align: top } th { font-weight: 600 }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums }
thead { display: table-header-group } tr, figure { break-inside: avoid }
.good { color: #1e6b2e } .care { color: #8a5a00 } .bad { color: #a3211b }
.state { font-size: 12pt; font-weight: 600 } .muted { color: #666 } code { font-size: 9pt }
figure { margin: .6em 0 } figure img { width: 100% } .two { display: grid;
         grid-template-columns: 1fr 1fr; gap: 0 1em }
"""


class ReportPage:
    """An HTML page built section by section; every text is escaped."""

    def __init__(self, title: str) -> None:
        self.title = title
        self._parts: list[str] = [f"<h1>{escape(title)}</h1>"]

    def section(self, title: str) -> None:
        """Start a section."""
        self._parts.append(f"<h2>{escape(title)}</h2>")

    def heading(self, title: str) -> None:
        """Start a part of a section."""
        self._parts.append(f"<h3>{escape(title)}</h3>")

    def text(self, text: str, style: str = "") -> None:
        """A paragraph; ``style`` is one of the classes of the style sheet."""
        self._parts.append(f'<p class="{style}">{escape(text)}</p>')

    def facts(self, facts: Iterable[tuple[str, Any]]) -> None:
        """A two-column table of names and values; empty values are left out."""
        rows = [f"<tr><th>{escape(name)}</th><td>{escape(str(value))}</td></tr>"
                for name, value in facts if value not in (None, "")]
        self._parts.append(f"<table>{''.join(rows)}</table>")

    def table(self, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
        """A table; numbers are shown with four digits and set right."""
        shown = [list(row) for row in rows]
        numeric = [any(isinstance(row[i], (int, float, np.number)) for row in shown)
                   for i in range(len(header))]

        def cell(tag: str, value: Any, i: int) -> str:
            text = "–" if value is None or (isinstance(value, (float, np.floating))
                                            and not np.isfinite(value)) \
                else figure_text(float(value)) if isinstance(value, (float, np.floating)) else str(value)
            return f"<{tag}{' class=\"n\"' if numeric[i] else ''}>{escape(text)}</{tag}>"

        head = "".join(cell("th", name, i) for i, name in enumerate(header))
        body = "".join(f"<tr>{''.join(cell('td', v, i) for i, v in enumerate(row))}</tr>"
                       for row in shown)
        self._parts.append(f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>")

    def figures(self, *figures: Figure) -> None:
        """Pictures, two beside each other."""
        images = "".join(f"<figure>{_image(figure)}</figure>" for figure in figures)
        self._parts.append(f'<div class="{"two" if len(figures) > 1 else ""}">{images}</div>')

    def write(self, path: str | os.PathLike[str]) -> Path:
        """Write the page as one UTF-8 file."""
        target = Path(path)
        target.write_text(
            f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f"<title>{escape(self.title)}</title><style>{_STYLE}</style></head>"
            f"<body>{''.join(self._parts)}</body></html>", encoding="utf-8")
        logger.info("Report written to {}", target)
        return target


def _image(figure: Figure) -> str:
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    FigureCanvasAgg(figure)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="svg", metadata={"Date": None})
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f'<img alt="" src="data:image/svg+xml;base64,{data}">'


def _axes(xlabel: str, ylabel: str, *, wide: bool = False) -> tuple[Figure, Any]:
    from matplotlib.figure import Figure

    figure = Figure(figsize=(7.4, 2.6) if wide else (3.7, 2.8), layout="constrained")
    axes = figure.add_subplot(111)
    axes.set_xlabel(xlabel, fontsize=8)
    axes.set_ylabel(ylabel, fontsize=8)
    axes.tick_params(labelsize=7)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    return figure, axes


_BLUE, _GRAY, _ORANGE = "#2f5bd3", "#8a8a8a", "#c2570c"


def with_unit(name: str, unit: str) -> str:
    """``API (%)``; a dimensionless target has no unit."""
    return f"{name} ({unit})" if unit not in ("", "1") else name


def write_model_report(model: Model, path: str | os.PathLike[str], *, permutations: int = 0,
                       jack_knife: bool = False) -> Path:
    """See :meth:`enginir._workflow.Model.report`."""
    page = ReportPage(f"Model report: {model.name}")
    add_model(page, model, permutations=permutations, jack_knife=jack_knife)
    return page.write(path)


def add_model(page: ReportPage, model: Model, *, permutations: int = 0,
              jack_knife: bool = False) -> None:
    """The sections of a model report."""
    project, run = model.project, model.record
    ws, kind = project.workspace, MODEL_TYPE_NAMES[run.model_type]
    unit = model.target.unit
    verdict = model.verdict()
    if verdict is not None:
        page.text(verdict.summary, {"good": "state good", "usable_with_care": "state care",
                                    "not_usable": "state bad"}[verdict.level])
    if model.retired:
        page.text(f"Retired on {run.retired_at}: {run.retired_reason}", "bad")
    page.facts([("Target", "none" if run.model_type == "PCA"
                 else with_unit(model.target.name, unit)),
                ("Classes", ", ".join(model.classes)),
                ("Model", f"{kind}, {run.hyperparameters['n_components']} components"),
                ("Fitted", run.created_at), ("Model id", run.model_id),
                ("Project", os.path.basename(project.path)),
                ("Project id", ws.project_meta.get("project_id")),
                ("Report made", now_iso())])

    page.section("Checks")
    checks = model.checks()
    page.table(["", "Check"], [("open" if check.is_open else "ok" if check.severity == "ok"
                                else "note", check.message) for check in checks])

    _data(page, model)
    _settings(page, model)
    if run.model_type == "PLS-DA":
        _classes(page, model)
    elif run.model_type != "PCA":
        _validation(page, model)
    if run.model_type != "PCA":
        _evidence(page, model, permutations, jack_knife)
    _spectral(page, model)

    page.section("Records")
    entries = project.audit_trail()
    problem = project.verify_audit_trail()
    page.facts([("Audit trail", f"{len(entries)} entries; " + (problem or "the links hold")),
                ("Last entry", f"{entries[-1].at}, sha256 {entries[-1].hash}" if entries else ""),
                *((f"Fitted with {name}", version)
                  for name, version in (run.software or {}).items())])
    used = set(ws.calibration_sets[run.calibration_set_id].roi_ids) | {run.model_id}
    rows = [(entry.number, entry.at, entry.user, entry.computer, f"{entry.action} {entry.kind}", entry.name,
             entry.field, "" if entry.old is None else entry.old,
             "" if entry.new is None else entry.new, entry.reason)
            for entry in entries if entry.object_id in used and entry.reason]
    if rows:
        page.heading("Changes with a reason, of this model and its ROIs")
        page.table(["No.", "Time", "User", "Computer", "Change", "Name", "Field", "Old", "New",
                    "Reason"], rows)


def _data(page: ReportPage, model: Model) -> None:
    from ._workflow import data_file_labels

    ws, run = model.project.workspace, model.record
    calibration_set, target = ws.calibration_sets[run.calibration_set_id], model.target
    labels = data_file_labels(ws.datasets)
    rois = [ws.rois[roi_id] for roi_id in calibration_set.roi_ids if roi_id in ws.rois]
    page.section("Data")
    rows = []
    for dataset_id in calibration_set.dataset_ids:
        dataset = ws.datasets[dataset_id]
        mine = [roi for roi in rois if roi.dataset_id == dataset_id]
        for correction_id in dict.fromkeys(roi.reference_correction_id for roi in mine):
            correction = ws.reference_corrections[correction_id]
            rows.append((labels[dataset_id], " × ".join(map(str, dataset.cube_shape)),
                         len(mine), correction_text(correction)))
    page.table(["Dataset", "Frames × rows × bands", "ROIs", "Reference correction"], rows)
    cv = model._stored_cv_outputs()
    true, predicted = (dict(zip(np.asarray(cv["roi_ids"]).astype(str),
                                np.asarray(cv[key]).reshape(-1), strict=True))
                       if key in cv else {} for key in ("y_true_roi", "y_pred_roi"))
    shares = {}
    shown = model.diagnostics
    if "roi_share_above_dcrit" in shown:
        shares = dict(zip(np.asarray(cv["roi_ids"]).astype(str),
                          np.asarray(shown["roi_share_above_dcrit"]).reshape(-1), strict=True))
    page.heading(f"{len(rois)} calibration ROIs")

    def value(values: dict[str, Any], roi_id: str) -> Any:
        found = values.get(roi_id)
        return None if found is None else target.value_text(found) if target.is_class \
            else float(found)

    header = ["ROI", "Dataset", "Sample", "Pixels"]
    if true:
        header += [with_unit(target.name, target.unit), "Predicted (CV)"]
    page.table([*header, "Pixels above DCrit (%)"], [
        (roi.name, labels[roi.dataset_id], roi.sample or "", roi.n_pixels,
         *((value(true, roi.roi_id), value(predicted, roi.roi_id)) if true else ()),
         100 * float(shares[roi.roi_id]) if roi.roi_id in shares else None) for roi in rois])
    excluded = [roi for roi in ws.rois.values() if roi.role == "excluded"]
    if excluded:
        page.heading("Excluded ROIs of the project")
        page.table(["ROI", "Dataset", "Reason"], [
            (roi.name, labels[roi.dataset_id], roi.excluded_reason or "not given") for roi in excluded])


def correction_text(correction: Any) -> str:
    """A reference correction in one line: its sources, or its levels."""
    if correction.mode == "raw_dn":
        return "none (raw counts)"
    if correction.mode == "already_corrected":
        return f"already corrected ({correction.output_signal_unit.lower()})"
    if correction.dark_ref_data is None:
        return (f"detector levels {correction.black_level:g} and "
                f"{correction.white_level:g}")
    names = [os.path.basename(str(source or "array").replace("\\", "/"))
             for source in (correction.dark_ref_source, correction.white_ref_source)]
    return f"dark {names[0]}, white {names[1]}"


def _settings(page: ReportPage, model: Model) -> None:
    from ._workflow import _recipe_label

    run, spec = model.record, model.record.fit_specification
    page.section("Model settings")
    recipe = model.recipe
    page.facts([
        ("Signal", model.input_contract.required_signal_unit.replace("DN", "Raw counts (DN)")),
        ("Preprocessing", _recipe_label(recipe)),
        ("Bands", f"{model.input_contract.wavelengths.size} measured, "
                  f"{recipe.output_wavelengths(model.input_contract.wavelengths).size} used"),
        ("Scaling of X", run.hyperparameters.get("x_scaling")),
        ("Scaling of Y", run.hyperparameters.get("y_scaling")),
        ("Algorithm", run.hyperparameters.get("algorithm")),
        ("Components chosen", "" if run.model_type == "PCA" else
         "given" if spec.components_rule == "fixed" else f"by the rule {spec.components_rule}"),
        ("Pixels per ROI", "all" if spec.pixels_per_roi is None else spec.pixels_per_roi),
        ("Pixel exclusion", "none" if spec.exclusion == "none" else
         f"DModX above {spec.exclusion_level:g}, {spec.exclusion_rounds} round(s)"),
        ("Pixels fitted", int(model.metrics.get("n_pixels", 0))
         - int(model.metrics.get("n_excluded_pixels", 0)))])


def _folds_text(model: Model) -> str:
    spec, cv = model.record.fit_specification, model.record.cv_spec
    held_out = {"roi": "one ROI after the other", "sample": "the ROIs of a sample together",
                "target": "the ROIs of a value together"}[spec.group_by]
    return f"{cv.get('n_splits', '–')} folds, {held_out}; {cv.get('n_groups', '–')} groups"


def _validation(page: ReportPage, model: Model) -> None:
    metrics, unit = model.metrics, model.target.unit
    page.section("Cross-validation")
    page.text(f"{_folds_text(model)}. Every fold is fitted completely anew.")
    for text in fold_warning_text(model.record.cv_spec.get("warnings") or ""):
        page.text(f"Likely optimistic: {text}.", "care")
    page.table(["Per ROI", "", "Per pixel", ""], [
        (with_unit("RMSECV (per ROI)", unit), metrics.get("rmsecv"),
         with_unit("RMSECV (per pixel)", unit), metrics.get("pixel_rmsecv")),
        ("Q²", metrics.get("r2"), "Q²", metrics.get("pixel_r2")),
        ("Bias", metrics.get("bias"), "Bias", metrics.get("pixel_bias")),
        ("RPD", metrics.get("rpd"), "RPD", metrics.get("pixel_rpd")),
        (with_unit("RMSEE (per ROI)", unit), metrics.get("rmsee"),
         with_unit("RMSEE (per pixel)", unit), metrics.get("pixel_rmsee")),
        ("R² adjusted", metrics.get("r2_adj"), "R² adjusted", metrics.get("pixel_r2_adj"))])
    cv = model._stored_cv_outputs()
    true, predicted = (np.asarray(cv[key], dtype=float).reshape(-1)
                       for key in ("y_true_roi", "y_pred_roi"))
    left, axes = _axes(with_unit("Target value", unit), with_unit("Predicted (CV)", unit))
    ends = [min(true.min(), predicted.min()), max(true.max(), predicted.max())]
    axes.plot(ends, ends, color=_GRAY, linewidth=.8, linestyle="--")
    axes.scatter(true, predicted, s=14, color=_BLUE, alpha=.8, linewidths=0)
    right, axes = _axes("Number of components", with_unit("Error per ROI", unit))
    curve = model.component_curve or {}
    if "rmsecv" in curve:
        a = np.arange(1, len(curve["rmsecv"]) + 1)
        axes.plot(a, curve["rmsecv"], marker=".", color=_BLUE, label="RMSECV (per ROI)")
        if "rmsee_roi" in curve:
            axes.plot(a, curve["rmsee_roi"], marker=".", color=_GRAY, linestyle="--",
                      label="RMSEE (per ROI)")
        axes.axvline(int(model.record.hyperparameters["n_components"]), color="#444", linewidth=.8)
        axes.legend(fontsize=7, frameon=False)
    page.figures(left, right)


def _classes(page: ReportPage, model: Model) -> None:
    report = model.class_report()
    page.section("Cross-validation")
    page.text(f"{_folds_text(model)}. Every fold is fitted completely anew.")
    for text in fold_warning_text(model.record.cv_spec.get("warnings") or ""):
        page.text(f"Likely optimistic: {text}.", "care")
    page.facts([("Balanced accuracy", f"{100 * report.balanced_accuracy:.1f} %"),
                ("Accuracy", f"{100 * report.accuracy:.1f} %"),
                ("ROIs with a wrong class", int(report.table.sum() - np.trace(report.table)))])
    page.table(["True class", *(f"given {name}" for name in report.names), "Sensitivity (%)",
                "Specificity (%)"], [
        (name, *(int(n) for n in row), 100 * float(sensitivity), 100 * float(specificity))
        for name, row, sensitivity, specificity in zip(
            report.names, report.table, report.sensitivity, report.specificity, strict=True)])


def _evidence(page: ReportPage, model: Model, permutations: int, jack_knife: bool) -> None:
    numbers = model.record.model_type != "PLS-DA"
    if not (numbers or permutations):
        return
    page.section("Is it more than chance?")
    if numbers:
        anova = model.cv_anova()
        page.heading("CV-ANOVA")
        page.table(["", "Sum of squares", "Degrees of freedom", "Mean square"], [
            ("Regression", anova.ss_regression, anova.df_regression,
             anova.ss_regression / anova.df_regression),
            ("Residual", anova.ss_residual, anova.df_residual,
             anova.ss_residual / anova.df_residual if anova.df_residual > 0 else None)])
        page.text(f"{anova.n_samples} samples; F = {anova.f:.4g}, p = {anova.p:.3g}"
                  if np.isfinite(anova.p) else
                  f"Not defined: {anova.n_samples} samples are too few for "
                  f"{anova.n_components} components.")
    if permutations:
        found = model.permutation_test(permutations)
        page.heading("Permutation test")
        page.text(f"{permutations} models of target values exchanged between the samples: the best "
                  f"has Q² {found.permuted_q2.max():.3f}, the model {found.q2:.3f}; "
                  f"p = {found.p:.3g}.")
        figure, axes = _axes("Correlation with the real values", "Per ROI", wide=True)
        for values, own, name, color in ((found.permuted_r2, found.r2, "R²Y", _GRAY),
                                         (found.permuted_q2, found.q2, "Q²", _BLUE)):
            axes.scatter(found.correlation, values, s=10, color=color, alpha=.6, linewidths=0,
                         label=name)
            axes.scatter([1], [own], s=36, color=color, marker="D")
        axes.legend(fontsize=7, frameon=False)
        page.figures(figure)
    if jack_knife and numbers:
        found = model.jack_knife()
        page.heading("Jack-knife")
        page.text(f"Scaled coefficients with their {100 * found.level:.0f} % interval over "
                  f"{found.n_folds} folds.")
        figure, axes = _axes(model.input_contract.axis.label, "CoeffCS", wide=True)
        axes.fill_between(found.wavelengths, found.coef_cs - found.coef_half,
                          found.coef_cs + found.coef_half, color=_BLUE, alpha=.2, linewidth=0)
        axes.plot(found.wavelengths, found.coef_cs, color=_BLUE, linewidth=1)
        axes.axhline(0, color=_GRAY, linewidth=.7)
        page.figures(figure)


def _spectral(page: ReportPage, model: Model) -> None:
    shown, run = model.diagnostics, model.record
    axis = np.asarray(shown["wavelengths"], dtype=float)
    page.section("Spectra and distances")
    figures = []
    loadings = shown.get("x_loadings_", shown.get("loadings_"))
    coefficients = shown.get("coef_cs")
    if coefficients is not None:
        figure, axes = _axes(model.input_contract.axis.label, "CoeffCS")
        columns = np.asarray(coefficients, dtype=float).reshape(axis.size, -1)
        for index, name in enumerate(model.classes or [""]):
            axes.plot(axis, columns[:, index], linewidth=1, label=name or None)
        if model.classes:
            axes.legend(fontsize=7, frameon=False)
        axes.axhline(0, color=_GRAY, linewidth=.7)
        figures.append(figure)
    if loadings is not None:
        figure, axes = _axes(model.input_contract.axis.label, "Loading")
        prefix = "PC" if run.model_type in ("PCR", "PCA") else "LV"
        columns = np.asarray(loadings, dtype=float).reshape(axis.size, -1)
        for index in range(min(3, columns.shape[1])):
            axes.plot(axis, columns[:, index], linewidth=1, label=f"{prefix}{index + 1}")
        axes.legend(fontsize=7, frameon=False)
        figures.append(figure)
    page.figures(*figures)
    figures = []
    for key, limit, name in (("dmodx", "dcrit_095", "Normalized DModX"),
                             ("t2", "t2_crit_095", "T²")):
        values = shown.get(key)
        if values is None:
            continue
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if not values.size:
            continue
        figure, axes = _axes(name, "Calibration pixels")
        axes.hist(np.clip(values, None, np.percentile(values, 99.5)), bins=40, color=_BLUE)
        crit = float(shown.get(limit, np.nan))
        if np.isfinite(crit):
            axes.axvline(crit, color=_ORANGE, linewidth=1)
            axes.set_title(f"{100 * float(np.mean(values > crit)):.1f} % above the 0.95 limit",
                           fontsize=8)
        figures.append(figure)
    if figures:
        page.figures(*figures)


__all__ = ["ReportPage", "add_model", "correction_text", "with_unit", "write_model_report"]

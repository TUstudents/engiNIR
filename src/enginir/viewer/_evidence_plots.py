"""The Evidence page of the Model step: is the model more than chance?
(model-workspace-diagnostics contract, Evidence)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
from matplotlib.figure import Figure
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSpinBox, QWidget

from .._axis import SpectralAxis
from ..modeling import CvAnova, JackKnife, PermutationTest
from ._plot_grid import PlotPage, PlotSlot
from ._plot_help import MODEL_PLOT_HELP
from ._plot_panel import PlotColumn, PlotSpec, PlotTable, draw_placeholder
from ._theme import GUIDE_COLOR
from ._ui_helpers import axis_head, legend_above, style_axes, wrap_tooltip

_EMPTY = "Press Test above: the model is fitted again with exchanged values and without each fold."


@dataclass(frozen=True)
class Evidence:
    """What the page shows of one model; parts that do not exist for it are ``None``."""

    permutation: PermutationTest
    anova: CvAnova | None
    jack_knife: JackKnife | None


def _axes(fig: Figure, colors: Mapping[str, str], xlabel: str, ylabel: str):
    ax = fig.add_subplot(111)
    style_axes(ax, colors)
    ax.set_xlabel(xlabel, color=colors["fg"])
    ax.set_ylabel(ylabel, color=colors["fg"])
    return ax


def _render_permutations(fig: Figure, evidence: Evidence, colors: Mapping[str, str]) -> None:
    found = evidence.permutation
    ax = _axes(fig, colors, "Correlation with the real values", "Per ROI")
    for values, own, intercept, label, color in (
            (found.permuted_r2, found.r2, found.r2_intercept, "R²Y", GUIDE_COLOR),
            (found.permuted_q2, found.q2, found.q2_intercept, "Q²", colors["accent"])):
        ax.scatter(found.correlation, values, s=14, alpha=0.7, edgecolors="none", color=color,
                   label=f"{label}, exchanged")
        ax.scatter([1.0], [own], s=46, marker="D", color=color, label=f"{label}, model")
        ax.plot([0, 1], [intercept, own], color=color, linewidth=0.8, linestyle="--")
    text = (f"p = {found.p:.3g}\nQ² of the model {found.q2:.3g}\n"
            f"best exchanged {found.permuted_q2.max():.3g}")
    ax.text(0.98, 0.03, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            color=colors["fg"])
    legend_above(ax, colors)


def _table_permutations(evidence: Evidence) -> PlotTable:
    found = evidence.permutation
    return PlotTable(columns=(PlotColumn("correlation", found.correlation),
                              PlotColumn("r2y", found.permuted_r2),
                              PlotColumn("q2", found.permuted_q2)),
                     metadata={"p": f"{found.p:.6g}", "model_r2y": f"{found.r2:.6g}",
                               "model_q2": f"{found.q2:.6g}"})


def _render_anova(fig: Figure, evidence: Evidence, colors: Mapping[str, str]) -> None:
    found = evidence.anova
    ax = _axes(fig, colors, "", "Sum of squares, per sample")
    if found is None:
        draw_placeholder(ax, "CV-ANOVA exists for models that predict a number.", colors)
        return
    ax.bar([0, 1], [found.ss_regression, found.ss_residual], width=0.55,
           color=[colors["accent"], GUIDE_COLOR])
    ax.set_xticks([0, 1], [f"explained in\ncross-validation\n(df {found.df_regression})",
                           f"residual\n(df {found.df_residual})"])
    ax.text(0.98, 0.97, f"{found.n_samples} samples\nF = {found.f:.3g}\np = {found.p:.3g}"
            if np.isfinite(found.p) else
            f"{found.n_samples} samples are too few\nfor {found.n_components} components",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=colors["fg"])


def _table_anova(evidence: Evidence) -> PlotTable:
    found = evidence.anova
    if found is None:
        return PlotTable()
    return PlotTable(columns=(PlotColumn("part", ["regression", "residual"]),
                              PlotColumn("sum_of_squares",
                                         np.array([found.ss_regression, found.ss_residual]))),
                     metadata={"f": f"{found.f:.6g}", "p": f"{found.p:.6g}",
                               "df": f"{found.df_regression}, {found.df_residual}",
                               "samples": str(found.n_samples)})


def _interval_plot(what: str, ylabel: str):
    def values(evidence: Evidence) -> tuple[SpectralAxis, np.ndarray, np.ndarray] | None:
        found = evidence.jack_knife
        if found is None:
            return None
        center, half = ((found.coef_cs, found.coef_half) if what == "coef"
                        else (found.vip, found.vip_half))
        return None if center is None or half is None else (
            SpectralAxis(found.wavelengths, found.wavelength_unit), center, half)

    def render(fig: Figure, evidence: Evidence, colors: Mapping[str, str]) -> None:
        ax = _axes(fig, colors, "Wavelength", ylabel)
        found = values(evidence)
        if found is None:
            draw_placeholder(ax, "The jack-knife exists for PLS and O-PLS"
                             + (", and PCR" if what == "coef" else "") + " of a target with "
                                                                         "numbers.", colors)
            return
        shown, center, half = found
        ax.set_xlabel(shown.label, color=colors["fg"])
        axis = shown.values
        ax.plot(axis, center - half, linewidth=0.6, color=colors["accent"], alpha=0.6)
        ax.plot(axis, center + half, linewidth=0.6, color=colors["accent"], alpha=0.6)
        ax.fill_between(axis, center - half, center + half, color=colors["accent"], alpha=0.22,
                        linewidth=0)
        ax.plot(axis, center, linewidth=1.3, color=colors["accent"])
        ax.axhline(0.0 if what == "coef" else 1.0, color=GUIDE_COLOR, linewidth=0.8,
                   linestyle="--")

    def table(evidence: Evidence) -> PlotTable:
        found = values(evidence)
        if found is None:
            return PlotTable()
        axis, center, half = found
        name = "coef_cs" if what == "coef" else "vip"
        head, unit = axis_head(axis)
        return PlotTable(columns=(PlotColumn(head, axis.values, unit), PlotColumn(name, center),
                                  PlotColumn(f"{name}_low", center - half),
                                  PlotColumn(f"{name}_high", center + half)),
                         metadata={"level": "0.95", "method": "jack-knife over the folds"})
    return render, table


_COEF, _VIP = _interval_plot("coef", "CoeffCS"), _interval_plot("vip", "VIP")
EVIDENCE_SPECS = tuple(replace(spec, help=MODEL_PLOT_HELP.get(spec.plot_id, "")) for spec in (
    PlotSpec("evidence.permutation", "Permutation test", _render_permutations,
             _table_permutations, empty_text=_EMPTY),
    PlotSpec("evidence.cv_anova", "CV-ANOVA", _render_anova, _table_anova, empty_text=_EMPTY),
    PlotSpec("evidence.coef_cs", "Scaled coefficients (CoeffCS), 95 % interval", *_COEF,
             empty_text=_EMPTY),
    PlotSpec("evidence.vip", "VIP, 95 % interval", *_VIP, empty_text=_EMPTY)))
EVIDENCE_PAGE = PlotPage("Evidence", (
    PlotSlot("evidence.permutation", 0, 0), PlotSlot("evidence.cv_anova", 0, 1),
    PlotSlot("evidence.coef_cs", 1, 0), PlotSlot("evidence.vip", 1, 1)))


class EvidenceBar(QWidget):
    """Starts the tests of the Evidence page."""

    #: The number of permutations.
    asked = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._count = QSpinBox()
        self._count.setRange(20, 9999)
        self._count.setValue(100)
        self._count.setToolTip(wrap_tooltip(
            "How often the target values are exchanged between the samples. The smallest p the "
            "test can give is 1 / (number + 1)."))
        self._button = QPushButton("Test")
        self._button.clicked.connect(lambda: self.asked.emit(self._count.value()))
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 0)
        layout.addWidget(QLabel("Is the model more than chance? Permutations:"))
        layout.addWidget(self._count)
        layout.addWidget(self._button)
        layout.addStretch(1)

    def set_busy(self, busy: bool) -> None:
        """While the tests run, no others start."""
        self._button.setEnabled(not busy)
        self._button.setText("Testing…" if busy else "Test")


__all__ = ["EVIDENCE_PAGE", "EVIDENCE_SPECS", "Evidence", "EvidenceBar"]

"""The Contributions page of the Model step, and the "Why?" window of a map pixel
(model-workspace-diagnostics contract, Contributions)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .._axis import SpectralAxis
from .._contributions import Contribution, Explanation
from .._guidance import figure_text
from ._plot_grid import PlotGrid, PlotPage, PlotSlot
from ._plot_help import MODEL_PLOT_HELP
from ._plot_panel import PlotColumn, PlotSpec, PlotTable, draw_placeholder
from ._theme import GUIDE_COLOR
from ._ui_helpers import axis_head, style_axes, with_unit, wrap_tooltip

#: What a spectrum is compared with unless another ROI is chosen.
AVERAGE = "the calibration average"
_EMPTY = "Select an ROI above or in a plot to see which bands make it different."


@dataclass(frozen=True)
class ContributionView:
    """What the four plots show: a spectrum explained, and its names."""

    explanation: Explanation
    component: int
    name: str
    compared_name: str
    #: ``LV`` (PLS) or ``PC`` (PCR).
    prefix: str = "LV"
    unit: str = ""


def _contribution(view: ContributionView, of: str) -> Contribution | None:
    if (of == "dmodx" and view.explanation.explained is None) \
            or (of == "prediction" and view.explanation.coefficients is None):
        return None
    return view.explanation.contribution(of, view.component)


def _render(of: str, label: str) -> Callable[[Figure, Any, Mapping[str, str]], None]:
    def render(fig: Figure, view: ContributionView, colors: Mapping[str, str]) -> None:
        ax = fig.add_subplot(111)
        style_axes(ax, colors)
        found = _contribution(view, of)
        if found is None:
            draw_placeholder(ax, "DModX needs the spectra of all calibration ROIs of the model; "
                                 "one was deleted." if of == "dmodx" else
                             "Only models that predict a number have this plot.", colors)
            return
        x = found.wavelengths
        step = float(np.median(np.abs(np.diff(x)))) if x.size > 1 else 1.0
        ax.bar(x, found.values, width=0.9 * step, color=colors["accent"])
        ax.axhline(0.0, color=GUIDE_COLOR, linewidth=0.8)
        figure = f"{view.prefix}{view.component} score" if of == "score" else label
        unit = f" {view.unit}" if of == "prediction" and view.unit not in ("", "1") else ""
        text = f"{figure} {figure_text(found.amount)}{unit}"
        if of != "dmodx":
            other = "average" if view.compared_name == AVERAGE else view.compared_name
            text += f" ({other} {figure_text(found.compared_amount)})"
        ax.text(0.01, 1.01, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=8,
                color=colors["fg"])
        ax.set_xlabel(SpectralAxis(x, found.wavelength_unit).label, color=colors["fg"])
        ax.set_ylabel("Contribution", color=colors["fg"])
    return render


def _table(of: str) -> Callable[[Any], PlotTable]:
    def table(view: ContributionView) -> PlotTable:
        found = _contribution(view, of)
        if found is None:
            return PlotTable()
        metadata = {"of": of, "spectrum": view.name, "value": f"{found.amount:.6g}"}
        if of != "dmodx":
            metadata |= {"compared_with": view.compared_name,
                         "compared_value": f"{found.compared_amount:.6g}"}
        if found.component is not None:
            metadata["component"] = str(found.component)
        name, unit = axis_head(SpectralAxis(found.wavelengths, found.wavelength_unit))
        return PlotTable(columns=(
            PlotColumn(name, found.wavelengths, unit),
            PlotColumn("contribution", found.values)), metadata=metadata)
    return table


CONTRIBUTION_SPECS = tuple(
    PlotSpec(f"contributions.{of}", title, _render(of, label), _table(of), empty_text=_EMPTY,
             help=MODEL_PLOT_HELP.get(f"contributions.{of}", ""))
    for of, title, label in (("score", "Contributions to the score", "Score"),
                             ("t2", "Contributions to T²", "T²"),
                             ("dmodx", "Contributions to DModX", "DModX"),
                             ("prediction", "Contributions to the predicted value", "Predicted")))

CONTRIBUTION_PAGE = PlotPage("Contributions", (
    PlotSlot("contributions.score", 0, 0), PlotSlot("contributions.t2", 0, 1),
    PlotSlot("contributions.dmodx", 1, 0), PlotSlot("contributions.prediction", 1, 1)))


class ContributionBar(QWidget):
    """Which ROI is explained, what it is compared with, and the component of the score."""

    #: The ROI, and the one it is compared with (``""``: the calibration average).
    asked = pyqtSignal(str, str)
    component_changed = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._roi = QComboBox()
        self._compared = QComboBox()
        self._compared.setToolTip(wrap_tooltip("The average of the calibration, or another ROI"))
        for combo in (self._roi, self._compared):
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(14)
            combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._component = QSpinBox()
        self._component.setMinimum(1)
        self._component.setToolTip(wrap_tooltip("The component of the score"))
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 0)
        for label, widget, stretch in (("Why is", self._roi, 1),
                                       ("different from", self._compared, 1),
                                       ("Component:", self._component, 0)):
            layout.addWidget(QLabel(label))
            layout.addWidget(widget, stretch)
        self._roi.currentIndexChanged.connect(self._ask)
        self._compared.currentIndexChanged.connect(self._ask)
        self._component.valueChanged.connect(self.component_changed.emit)

    @property
    def component(self) -> int:
        """The component of the score, from 1."""
        return self._component.value()

    def set_model(self, n_components: int) -> None:
        """The components of the shown model."""
        self._component.setMaximum(max(1, n_components))

    def set_rois(self, rois: Sequence[tuple[str, str]]) -> None:
        """The ROIs to choose from, ``(id, label)``; the chosen ones stay where they exist."""
        before = self.chosen()
        for combo, first in ((self._roi, ("Choose an ROI", "")),
                             (self._compared, (AVERAGE, ""))):
            chosen = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(*first)
            for roi_id, label in rois:
                combo.addItem(label, roi_id)
            combo.setCurrentIndex(max(0, combo.findData(chosen)))
            combo.blockSignals(False)
        if self.chosen() != before:  # an ROI was deleted
            self._ask()

    def choose(self, roi_id: str) -> None:
        """Explain this ROI (it was selected in a plot, the image or the ROI table)."""
        index = self._roi.findData(roi_id)
        if index > 0:
            self._roi.setCurrentIndex(index)

    def chosen(self) -> tuple[str, str]:
        """The ROI and the one it is compared with, by id; empty for none."""
        return str(self._roi.currentData() or ""), str(self._compared.currentData() or "")

    def names(self) -> tuple[str, str]:
        """What the plots call the two."""
        return self._roi.currentText(), self._compared.currentText()

    def _ask(self, *_args: Any) -> None:
        self.asked.emit(*self.chosen())


class PixelContributions(QDialog):
    """The "Why?" window: the contributions of one pixel of a prediction map."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Why?")
        self.resize(900, 620)
        self._view: ContributionView | None = None
        self._title = QLabel("")
        self._component = QSpinBox()
        self._component.setMinimum(1)
        self._component.valueChanged.connect(self._draw)
        top = QHBoxLayout()
        top.addWidget(self._title, 1)
        top.addWidget(QLabel("Component:"))
        top.addWidget(self._component)
        self.grid = PlotGrid((CONTRIBUTION_PAGE,),
                             {spec.plot_id: spec for spec in CONTRIBUTION_SPECS})
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.grid, 1)

    def show_waiting(self, name: str) -> None:
        """The spectrum ``name`` is being explained."""
        self._view = None
        self._title.setText(name)
        self.grid.update_data({}, empty_reason="Reading the spectra…")

    def show_problem(self, message: str) -> None:
        """Why there is nothing to show."""
        self.grid.update_data({}, empty_reason=message)

    def show_view(self, view: ContributionView, target: str) -> None:
        """Show the contributions of ``view``."""
        self._view = view
        self._title.setText(f"Why is {view.name} different from {view.compared_name}? "
                            f"({with_unit(target, view.unit)})")
        self._component.blockSignals(True)
        self._component.setMaximum(view.explanation.projection.n_components)
        self._component.blockSignals(False)
        self._draw()

    def _draw(self, *_args: Any) -> None:
        if self._view is not None:
            view = replace(self._view, component=self._component.value())
            self.grid.update_data({spec.plot_id: view for spec in CONTRIBUTION_SPECS})


__all__ = ["AVERAGE", "CONTRIBUTION_PAGE", "CONTRIBUTION_SPECS", "ContributionBar", "ContributionView",
           "PixelContributions"]

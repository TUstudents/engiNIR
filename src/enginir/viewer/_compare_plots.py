"""The Compare page of the Model step: two to five models of one target, one color each
(model-workspace-diagnostics contract, Compare)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from matplotlib.figure import Figure

from .._axis import SpectralAxis
from .._comparison import ComparedModel, ModelComparison
from ._plot_grid import PlotPage, PlotSlot
from ._plot_help import MODEL_PLOT_HELP
from ._plot_panel import PlotColumn, PlotSpec, PlotTable, RoiPoints
from ._theme import GUIDE_COLOR
from ._ui_helpers import legend_above, style_axes, with_unit

_EMPTY = ("Select two to five models of one target in the Models panel (Ctrl or Shift and "
          "click), then press Compare.")


def _models(comparison: ModelComparison, colors: Mapping[str, str]
            ) -> Iterator[tuple[ComparedModel, str]]:
    for index, model in enumerate(comparison.models):
        yield model, colors[f"series{index}"]


def _axes(fig: Figure, colors: Mapping[str, str], xlabel: str, ylabel: str) -> Any:
    ax = fig.add_subplot(111)
    style_axes(ax, colors)
    ax.set_xlabel(xlabel, color=colors["fg"])
    ax.set_ylabel(ylabel, color=colors["fg"])
    return ax


def _long_table(comparison: ModelComparison, columns: Mapping[str, Any]) -> PlotTable:
    """One block of rows per model: ``columns`` give each model's values for a header."""
    blocks = {name: [np.asarray(values(model)) for model in comparison.models]
              for name, values in columns.items()}
    lengths = [len(block) for block in next(iter(blocks.values()))]
    return PlotTable(
        columns=(PlotColumn("model", [model.name for model, count
                                      in zip(comparison.models, lengths, strict=True)
                                      for _ in range(count)]),
                 *(PlotColumn(name, np.concatenate(values)) for name, values in blocks.items())),
        metadata={"target": with_unit(comparison.target.name, comparison.target.unit),
                  "notes": " ".join(comparison.notes)})


def _render_rmsecv(fig: Figure, comparison: ModelComparison, colors: Mapping[str, str]) -> None:
    ax = _axes(fig, colors, "Number of components",
               with_unit("RMSECV (per ROI)", comparison.target.unit))
    longest = 1
    for model, color in _models(comparison, colors):
        a = np.arange(1, model.rmsecv.size + 1)
        longest = max(longest, a.size)
        ax.plot(a, model.rmsecv, marker=".", linewidth=1.2, color=color, label=model.name)
        if 1 <= model.components <= a.size:  # the number the model uses
            ax.plot([model.components], [model.rmsecv[model.components - 1]], marker="o",
                    markersize=9, markerfacecolor="none", markeredgecolor=color, linestyle="none")
    ax.set_xticks(np.arange(1, longest + 1))
    legend_above(ax, colors)


def _render_coefficients(fig: Figure, comparison: ModelComparison, colors: Mapping[str, str]
                         ) -> None:
    from ._model_diagnostics import _gapped

    # Models in nm and in cm⁻¹ are drawn in nm; one with band numbers keeps its own.
    axes = [SpectralAxis(model.wavelengths, model.wavelength_unit) for model in comparison.models]
    units = {axis.unit for axis in axes}
    if len(units) > 1:
        axes = [axis if (nm := axis.in_nm()) is None else SpectralAxis(nm) for axis in axes]
    ax = _axes(fig, colors, " / ".join(dict.fromkeys(axis.label for axis in axes)), "CoeffCS")
    for axis, (model, color) in zip(axes, _models(comparison, colors), strict=True):
        ax.plot(*_gapped(axis.values, model.coef_cs), linewidth=1.1, color=color,
                label=model.name)
    ax.axhline(0.0, color=GUIDE_COLOR, linewidth=0.6, linestyle="--")
    legend_above(ax, colors)


def _render_predicted(fig: Figure, comparison: ModelComparison, colors: Mapping[str, str]
                      ) -> Sequence[RoiPoints]:
    unit = comparison.target.unit
    ax = _axes(fig, colors, with_unit("Target value", unit), with_unit("Predicted (CV)", unit))
    points = []
    for model, color in _models(comparison, colors):
        ax.scatter(model.y_true, model.y_pred, s=26, alpha=0.75, edgecolors="none", color=color,
                   label=model.name)
        points.append(RoiPoints(ax, model.y_true, model.y_pred, model.roi_ids))
    values = np.concatenate([np.concatenate([model.y_true, model.y_pred])
                             for model in comparison.models])
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    ax.plot([low, high], [low, high], color=GUIDE_COLOR, linewidth=1.0, linestyle="--")
    legend_above(ax, colors)
    return points


def _roi_positions(comparison: ModelComparison) -> dict[str, int]:
    """Every ROI's place on the x axis, by target value."""
    values = {roi_id: value for model in reversed(comparison.models)
              for roi_id, value in zip(model.roi_ids, model.y_true, strict=True)}
    return {roi_id: index + 1 for index, roi_id
            in enumerate(sorted(values, key=lambda roi_id: values[roi_id]))}


def _render_errors(fig: Figure, comparison: ModelComparison, colors: Mapping[str, str]
                   ) -> Sequence[RoiPoints]:
    ax = _axes(fig, colors, "ROI, by target value",
               with_unit("Predicted (CV) − target", comparison.target.unit))
    position = _roi_positions(comparison)
    points = []
    n = len(comparison.models)
    for index, (model, color) in enumerate(_models(comparison, colors)):
        x = np.array([position[roi_id] for roi_id in model.roi_ids], dtype=float)
        x += 0.6 * (index - (n - 1) / 2) / n  # side by side, not on top of each other
        error = model.y_pred - model.y_true
        ax.vlines(x, 0.0, error, color=color, linewidth=1.2, alpha=0.7)
        ax.scatter(x, error, s=16, color=color, label=model.name)
        points.append(RoiPoints(ax, x, error, model.roi_ids))
    ax.axhline(0.0, color=GUIDE_COLOR, linewidth=0.8, linestyle="--")
    ax.xaxis.get_major_locator().set_params(integer=True)
    legend_above(ax, colors)
    return points


def _ids(model: ComparedModel) -> np.ndarray:
    return np.array(model.roi_ids, dtype=object)


COMPARE_SPECS = (
    PlotSpec("compare.rmsecv", "RMSECV (per ROI) vs components", _render_rmsecv,
             lambda comparison: _long_table(comparison, {
                 "n_components": lambda model: np.arange(1, model.rmsecv.size + 1),
                 "rmsecv": lambda model: model.rmsecv}), empty_text=_EMPTY),
    PlotSpec("compare.coef_cs", "Scaled coefficients (CoeffCS)", _render_coefficients,
             lambda comparison: _long_table(comparison, {
                 "wavelength": lambda model: model.wavelengths,
                 "wavelength_unit": lambda model: np.full(model.wavelengths.size,
                                                          model.wavelength_unit, dtype=object),
                 "coef_cs": lambda model: model.coef_cs}), empty_text=_EMPTY),
    PlotSpec("compare.pred_vs_ref", "Predicted vs target value, per ROI", _render_predicted,
             lambda comparison: _long_table(comparison, {
                 "roi_id": _ids, "target_value": lambda model: model.y_true,
                 "predicted_cv": lambda model: model.y_pred}), empty_text=_EMPTY),
    PlotSpec("compare.errors", "Error per ROI", _render_errors,
             lambda comparison: _long_table(comparison, {
                 "roi_id": _ids, "error": lambda model: model.y_pred - model.y_true}),
             empty_text=_EMPTY),
)
COMPARE_SPECS = tuple(replace(spec, help=MODEL_PLOT_HELP[spec.plot_id]) for spec in COMPARE_SPECS)

COMPARE_PAGE = PlotPage("Compare", (
    PlotSlot("compare.rmsecv", 0, 0), PlotSlot("compare.coef_cs", 0, 1),
    PlotSlot("compare.pred_vs_ref", 1, 0), PlotSlot("compare.errors", 1, 1)))

__all__ = ["COMPARE_PAGE", "COMPARE_SPECS"]

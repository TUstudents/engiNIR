"""What the Model pages show for a PCA and a PLS-DA, which have no numbers to predict
(model-workspace-diagnostics contract, PCA and PLS-DA)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.figure import Figure

from .._axis import SpectralAxis
from ._plot_help import KIND_PLOT_HELP
from ._plot_panel import ComponentPoints, PlotColumn, PlotTable, RoiPoints, draw_placeholder
from ._theme import GUIDE_COLOR, series_colors
from ._ui_helpers import axis_head, legend_above, style_axes

#: Titles of the plots that show something else for these models.
TITLES: dict[str, dict[str, str]] = {
    "PCA": {"model.pred_vs_ref": "R²X of the components, per pixel",
            "model.residuals": "Scores (components 1 and 3), per ROI",
            "model.target_distribution": "Hotelling's T² and DModX, per ROI",
            "model.components": "R²X vs components, per pixel"},
    "PLS-DA": {"model.pred_vs_ref": "Classes in cross-validation, per ROI",
               "model.residuals": "Sensitivity and specificity, per ROI",
               "model.target_distribution": "ROIs per class",
               "model.components": "ROIs with a wrong class vs components",
               "model.r2_q2": "Q² over all classes vs components, per ROI",
               "model.coef_cs": "Scaled coefficients (CoeffCS) per class"}}


#: Plots that do not exist for these models.
ABSENT = {"PCA": ("model.coefficients", "model.coef_cs", "model.vip", "model.vip_sorted",
                  "model.selectivity_ratio", "model.r2_q2", "model.per_component",
                  "model.r2_pixels"),
          "PLS-DA": ("model.coefficients", "model.selectivity_ratio", "model.per_component",
                     "model.r2_pixels")}


def kind_of(payload: Any) -> str:
    """``"PCA"`` or ``"PLS-DA"`` for their payloads, else ``""``."""
    kind = payload.get("kind", "") if isinstance(payload, Mapping) else ""
    return kind if kind in TITLES else ""


def title_of(plot_id: str, payload: Any) -> str | None:
    """The title of a plot for this payload, ``None`` for its own."""
    return TITLES.get(kind_of(payload), {}).get(plot_id)


def help_of(plot_id: str, payload: Any) -> str | None:
    """The help text of a plot for this payload, ``None`` for its own."""
    return KIND_PLOT_HELP.get(kind_of(payload), {}).get(plot_id)


def draws(plot_id: str, payload: Any) -> bool:
    """Whether this module draws the plot for this payload."""
    return title_of(plot_id, payload) is not None or plot_id in ABSENT.get(kind_of(payload), ())


def _axes(fig: Figure, colors: Mapping[str, str], xlabel: str, ylabel: str) -> Any:
    ax = fig.add_subplot(111)
    style_axes(ax, colors)
    ax.set_xlabel(xlabel, color=colors["fg"])
    ax.set_ylabel(ylabel, color=colors["fg"])
    return ax


def render(plot_id: str, fig: Figure, payload: Mapping[str, Any], colors: Mapping[str, str]
           ) -> Sequence[RoiPoints | ComponentPoints] | None:
    """Draw a plot of :data:`TITLES`, or say that a plot of :data:`ABSENT` does not exist."""
    kind = kind_of(payload)
    if plot_id in ABSENT[kind]:
        draw_placeholder(fig.add_subplot(111), f"This plot does not exist for a {kind}.", colors)
        return None
    return _RENDERERS[kind_of(payload), plot_id](fig, payload, colors)


def table(plot_id: str, payload: Mapping[str, Any]) -> PlotTable:
    """The drawn values."""
    if plot_id in ABSENT[kind_of(payload)]:
        return PlotTable()
    return _TABLES[kind_of(payload), plot_id](payload)


# -- PCA --------------------------------------------------------------------------------


def _r2x(payload: Mapping[str, Any]) -> np.ndarray:
    return np.asarray(payload["component_curve"]["r2x_cum"], dtype=float).reshape(-1)


def _render_r2x(fig: Figure, payload: Mapping[str, Any], colors: Mapping[str, str]) -> None:
    ax = _axes(fig, colors, "Component", "R²X, per pixel")
    cumulative = _r2x(payload)
    a = np.arange(1, cumulative.size + 1)
    ax.bar(a, np.diff(np.concatenate([[0], cumulative])), color=colors["accent"], width=0.7,
           label="of the component")
    ax.set_xticks(a)
    legend_above(ax, colors)


def _render_r2x_curve(fig: Figure, payload: Mapping[str, Any], colors: Mapping[str, str]
                      ) -> Sequence[ComponentPoints]:
    ax = _axes(fig, colors, "Number of components", "R²X(cum), per pixel")
    cumulative = _r2x(payload)
    a = np.arange(1, cumulative.size + 1)
    ax.plot(a, cumulative, marker="o", markersize=4, color=colors["accent"])
    ax.axvline(int(payload["n_components"]), color=colors["fg"], linewidth=1.0, alpha=0.6)
    ax.set_xticks(a)
    return [ComponentPoints(ax, a, cumulative, tuple(
        f"{n} component{'s' if n > 1 else ''} explain {100 * value:.2f} % of the spectra. Click "
        f"to use {n} in the Fit settings." for n, value in zip(a, cumulative, strict=True)))]


def _ids(payload: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(str(r) for r in np.asarray(payload["roi_ids"], dtype=object).reshape(-1))


def _render_third_score(fig: Figure, payload: Mapping[str, Any], colors: Mapping[str, str]
                        ) -> Sequence[RoiPoints] | None:
    ax = _axes(fig, colors, "PC1 score", "PC3 score")
    scores = np.asarray(payload.get("scores_roi", np.zeros((0, 0))), dtype=float)
    if scores.ndim != 2 or scores.shape[1] < 3:
        draw_placeholder(ax, "The PCA has fewer than three components.", colors)
        return None
    ax.scatter(scores[:, 0], scores[:, 2], s=32, alpha=0.8, edgecolors="none",
               color=colors["accent"])
    ax.axhline(0, color=GUIDE_COLOR, linewidth=0.6, linestyle="--")
    ax.axvline(0, color=GUIDE_COLOR, linewidth=0.6, linestyle="--")
    return [RoiPoints(ax, scores[:, 0], scores[:, 2], _ids(payload))]


def _table_third_score(payload: Mapping[str, Any]) -> PlotTable:
    scores = np.asarray(payload.get("scores_roi", np.zeros((0, 0))), dtype=float)
    if scores.ndim != 2 or scores.shape[1] < 3:
        return PlotTable()
    return PlotTable(columns=(PlotColumn("roi_id", list(_ids(payload))),
                              PlotColumn("pc1_score", scores[:, 0]),
                              PlotColumn("pc3_score", scores[:, 2])))


def _roi_distances(payload: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    shares = [payload.get(key) for key in ("roi_share_above_t2crit", "roi_share_above_dcrit")]
    if any(share is None for share in shares):
        return None
    t2, dmodx = (100 * np.asarray(share, dtype=float).reshape(-1) for share in shares)
    return t2, dmodx


def _render_roi_distances(fig: Figure, payload: Mapping[str, Any], colors: Mapping[str, str]
                          ) -> Sequence[RoiPoints] | None:
    ax = _axes(fig, colors, "Pixels above the T² limit (%)", "Pixels above the DModX limit (%)")
    found = _roi_distances(payload)
    if found is None:
        draw_placeholder(ax, "No distances are stored for this model.", colors)
        return None
    ax.scatter(*found, s=32, alpha=0.8, edgecolors="none", color=colors["accent"])
    return [RoiPoints(ax, *found, _ids(payload))]


def _table_roi_distances(payload: Mapping[str, Any]) -> PlotTable:
    found = _roi_distances(payload)
    return PlotTable() if found is None else PlotTable(columns=(
        PlotColumn("roi_id", list(_ids(payload))), PlotColumn("t2_above_percent", found[0]),
        PlotColumn("dmodx_above_percent", found[1])))


# -- PLS-DA -----------------------------------------------------------------------------


def _render_confusion(fig: Figure, payload: Mapping[str, Any], colors: Mapping[str, str]) -> None:
    report = payload["class_report"]
    ax = _axes(fig, colors, "Class given", "True class")
    n = len(report.names)
    share = report.table / np.maximum(report.table.sum(axis=1, keepdims=True), 1)
    from matplotlib.colors import LinearSegmentedColormap

    blend = LinearSegmentedColormap.from_list("share", [colors.get("ax_bg", colors["bg"]),
                                                        colors["accent"]])
    ax.imshow(share, cmap=blend, vmin=0, vmax=1.6, aspect="auto")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(int(report.table[i, j])), ha="center", va="center",
                    color=colors["fg"], fontsize=11,
                    fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(n), report.names)
    ax.set_yticks(range(n), report.names)


def _table_confusion(payload: Mapping[str, Any]) -> PlotTable:
    report = payload["class_report"]
    return PlotTable(columns=(PlotColumn("true_class", list(report.names)), *(
        PlotColumn(f"given {name}", report.table[:, j])
        for j, name in enumerate(report.names))))


def _render_sensitivity(fig: Figure, payload: Mapping[str, Any], colors: Mapping[str, str]
                        ) -> None:
    report = payload["class_report"]
    ax = _axes(fig, colors, "Class", "Share of the ROIs (%)")
    x = np.arange(len(report.names), dtype=float)
    for offset, values, label, color in (
            (-0.2, report.sensitivity, "sensitivity", colors["accent"]),
            (0.2, report.specificity, "specificity", colors["series1"])):
        ax.bar(x + offset, 100 * np.nan_to_num(values), width=0.38, color=color, label=label)
    ax.set_xticks(x, report.names)
    ax.set_ylim(0, 105)
    legend_above(ax, colors)


def _table_sensitivity(payload: Mapping[str, Any]) -> PlotTable:
    report = payload["class_report"]
    return PlotTable(columns=(PlotColumn("class", list(report.names)),
                              PlotColumn("sensitivity_percent", 100 * report.sensitivity),
                              PlotColumn("specificity_percent", 100 * report.specificity)))


def _render_class_counts(fig: Figure, payload: Mapping[str, Any], colors: Mapping[str, str]
                         ) -> None:
    report = payload["class_report"]
    ax = _axes(fig, colors, "Class", "ROI count")
    x = np.arange(len(report.names))
    ax.bar(x, report.table.sum(axis=1), width=0.6, color=colors["accent"], alpha=0.85)
    ax.set_xticks(x, report.names)
    ax.yaxis.get_major_locator().set_params(integer=True)


def _table_class_counts(payload: Mapping[str, Any]) -> PlotTable:
    report = payload["class_report"]
    return PlotTable(columns=(PlotColumn("class", list(report.names)),
                              PlotColumn("roi_count", report.table.sum(axis=1))))


def _render_wrong(fig: Figure, payload: Mapping[str, Any], colors: Mapping[str, str]
                  ) -> Sequence[ComponentPoints]:
    ax = _axes(fig, colors, "Number of components", "ROIs with a wrong class (CV)")
    wrong = np.asarray(payload["component_curve"]["n_wrong_rois"], dtype=float).reshape(-1)
    a = np.arange(1, wrong.size + 1)
    ax.plot(a, wrong, marker="o", markersize=4, color=colors["accent"])
    ax.axvline(int(payload["n_components"]), color=colors["fg"], linewidth=1.0, alpha=0.6)
    ax.set_xticks(a)
    ax.set_ylim(bottom=min(0.0, ax.get_ylim()[0]))
    ax.yaxis.get_major_locator().set_params(integer=True)
    return [ComponentPoints(ax, a, wrong, tuple(
        f"{n} component{'s' if n > 1 else ''}: {int(value)} wrong. Click to use {n} in the Fit "
        "settings." for n, value in zip(a, wrong, strict=True)))]


def _render_class_q2(fig: Figure, payload: Mapping[str, Any], colors: Mapping[str, str]
                     ) -> Sequence[ComponentPoints]:
    ax = _axes(fig, colors, "Number of components", "Q²(cum), per ROI")
    q2 = np.asarray(payload["component_curve"]["q2_cum"], dtype=float).reshape(-1)
    a = np.arange(1, q2.size + 1)
    ax.plot(a, q2, marker="o", markersize=4, color=colors["accent"])
    ax.set_xticks(a)
    return [ComponentPoints(ax, a, q2, tuple(f"{n}: Q² {value:.3g}. Click to use {n} in the Fit "
                                             "settings." for n, value in zip(a, q2, strict=True)))]


def _render_class_coefficients(fig: Figure, payload: Mapping[str, Any],
                               colors: Mapping[str, str]) -> None:
    shown = SpectralAxis(payload["spectral_axis"], payload["axis_unit"])
    axis = np.asarray(shown.values, dtype=float)
    ax = _axes(fig, colors, shown.label, "CoeffCS")
    values = np.asarray(payload["coef_cs_classes"], dtype=float)
    palette = series_colors()
    for index, name in enumerate(payload["class_report"].names):
        ax.plot(axis, values[:, index], linewidth=1.1, label=name,
                color=palette[index % len(palette)])
    ax.axhline(0.0, color=GUIDE_COLOR, linewidth=0.6, linestyle="--")
    legend_above(ax, colors, ncols=3)


def _table_class_coefficients(payload: Mapping[str, Any]) -> PlotTable:
    values = np.asarray(payload["coef_cs_classes"], dtype=float)
    axis = SpectralAxis(np.asarray(payload["spectral_axis"]), payload["axis_unit"])
    name, unit = axis_head(axis)
    return PlotTable(columns=(PlotColumn(name, axis.values, unit), *(
        PlotColumn(name, values[:, index])
        for index, name in enumerate(payload["class_report"].names))))


def _curve_table(key: str) -> Any:
    def made(payload: Mapping[str, Any]) -> PlotTable:
        values = np.asarray(payload["component_curve"][key], dtype=float).reshape(-1)
        return PlotTable(columns=(PlotColumn("n_components", np.arange(1, values.size + 1)),
                                  PlotColumn(key, values)))
    return made


def _table_r2x(payload: Mapping[str, Any]) -> PlotTable:
    cumulative = _r2x(payload)
    return PlotTable(columns=(PlotColumn("component", np.arange(1, cumulative.size + 1)),
                              PlotColumn("r2x", np.diff(np.concatenate([[0], cumulative])))))


_RENDERERS: dict[tuple[str, str], Any] = {
    ("PCA", "model.pred_vs_ref"): _render_r2x,
    ("PCA", "model.residuals"): _render_third_score,
    ("PCA", "model.target_distribution"): _render_roi_distances,
    ("PCA", "model.components"): _render_r2x_curve,
    ("PLS-DA", "model.pred_vs_ref"): _render_confusion,
    ("PLS-DA", "model.residuals"): _render_sensitivity,
    ("PLS-DA", "model.target_distribution"): _render_class_counts,
    ("PLS-DA", "model.components"): _render_wrong,
    ("PLS-DA", "model.r2_q2"): _render_class_q2,
    ("PLS-DA", "model.coef_cs"): _render_class_coefficients,
}
_TABLES: dict[tuple[str, str], Any] = {
    ("PCA", "model.pred_vs_ref"): _table_r2x,
    ("PCA", "model.residuals"): _table_third_score,
    ("PCA", "model.target_distribution"): _table_roi_distances,
    ("PCA", "model.components"): _curve_table("r2x_cum"),
    ("PLS-DA", "model.pred_vs_ref"): _table_confusion,
    ("PLS-DA", "model.residuals"): _table_sensitivity,
    ("PLS-DA", "model.target_distribution"): _table_class_counts,
    ("PLS-DA", "model.components"): _curve_table("n_wrong_rois"),
    ("PLS-DA", "model.r2_q2"): _curve_table("q2_cum"),
    ("PLS-DA", "model.coef_cs"): _table_class_coefficients,
}

__all__ = ["ABSENT", "TITLES", "draws", "help_of", "kind_of", "render", "table", "title_of"]

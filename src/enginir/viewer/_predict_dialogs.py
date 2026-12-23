"""Predict ROIs and Predict map: dialogs and the per-ROI results plot.

Prediction ROIs (ROI ``job = prediction``) are predicted from the project file
alone (:func:`enginir.prediction.predict_rois`); a map prediction predicts a
registered data file with its own reference correction. Both dialogs name models and
data files, show the chain the prediction applies read-only (the data file's
reference correction, the model's signal unit and recipe, the model), and refuse an
incompatible choice before running (viewer-workspace contract §3,
prediction-runtime contract, Prediction ROIs).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ._plot_panel import PlotColumn, PlotSpec, PlotTable, RoiPoints, draw_placeholder
from ._theme import SERIES, secondary_text_style
from ._ui_helpers import legend_above, style_axes, wrap_tooltip

#: "All data files" in the Predict ROIs dialog.
ALL_FILES = "__all__"


def _show_whole_items(combo: QComboBox) -> None:
    """Size the combo and its open list to its longest item (data file folders are long)."""
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
    view = combo.view()
    if view is not None:
        width = max((combo.fontMetrics().horizontalAdvance(combo.itemText(i))
                     for i in range(combo.count())), default=0)
        view.setMinimumWidth(width + 40)


@dataclass(frozen=True)
class ModelChoice:
    """A model offered for prediction: its id, name and the chain it applies."""

    model_run_id: str
    name: str
    chain: str


class PredictRoisDialog(QDialog):
    """Choose models and the data file(s) whose prediction ROIs are predicted."""

    def __init__(self, models: Sequence[ModelChoice], files: Sequence[tuple[str, str, int]],
                 *, default_model_id: str | None = None,
                 default_file: str | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Predict ROIs")
        self._models = list(models)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Models (tick one or more; each gives its own columns):"))
        self._model_list = QListWidget()
        for model in self._models:
            item = QListWidgetItem(model.name)
            item.setData(Qt.ItemDataRole.UserRole, model.model_run_id)
            item.setToolTip(wrap_tooltip(model.chain))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if model.model_run_id == default_model_id
                               else Qt.CheckState.Unchecked)
            self._model_list.addItem(item)
        self._model_list.itemChanged.connect(self._update)
        self._model_list.currentRowChanged.connect(self._update)
        layout.addWidget(self._model_list)
        form = QFormLayout()
        self._file_combo = QComboBox()
        total = sum(count for _id, _label, count in files)
        self._file_combo.addItem(f"All datasets ({total} prediction ROIs)", ALL_FILES)
        for dataset_id, label, count in files:
            self._file_combo.addItem(f"{label} ({count} prediction ROIs)", dataset_id)
        self._file_combo.setCurrentIndex(max(0, self._file_combo.findData(default_file)))
        self._file_combo.currentIndexChanged.connect(self._update)
        _show_whole_items(self._file_combo)
        form.addRow("Prediction ROIs of:", self._file_combo)
        layout.addLayout(form)
        self._chain = QLabel("")
        self._chain.setWordWrap(True)
        self._chain.setStyleSheet(secondary_text_style())
        layout.addWidget(self._chain)
        self._buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                         | QDialogButtonBox.StandardButton.Cancel)
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        layout.addWidget(self._buttons)
        self._counts = {dataset_id: count for dataset_id, _label, count in files}
        self._counts[ALL_FILES] = total
        self._update()

    @property
    def model_ids(self) -> list[str]:
        """The ticked models, in list order."""
        items = [self._model_list.item(row) for row in range(self._model_list.count())]
        return [str(item.data(Qt.ItemDataRole.UserRole)) for item in items
                if item is not None and item.checkState() == Qt.CheckState.Checked]

    @property
    def dataset_id(self) -> str | None:
        """The chosen data file, or ``None`` for all."""
        value = self._file_combo.currentData()
        return None if value == ALL_FILES else str(value)

    def _update(self, *_args: Any) -> None:
        chosen = [model for model in self._models if model.model_run_id in self.model_ids]
        lines = [f"<b>{model.name}</b>: {model.chain}" for model in chosen]
        count = self._counts.get(self._file_combo.currentData() or ALL_FILES, 0)
        if not count:
            lines.append("No prediction ROIs here: tick Prediction only when adding ROIs, "
                         "or set Prediction in the Set column of the ROI table.")
        self._chain.setText("<br>".join(lines) or "Tick at least one model.")
        ok = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok is not None:
            ok.setEnabled(bool(chosen) and count > 0)


class PredictMapDialog(QDialog):
    """Choose one model and one project data file to predict pixel by pixel."""

    def __init__(self, models: Sequence[ModelChoice], files: Sequence[tuple[str, str]], *,
                 check: Callable[[str, str], str | None],
                 add_data_file: Callable[[str], str | None] | None = None,
                 file_label: Callable[[str], str] = str,
                 default_model_id: str | None = None, default_file: str | None = None,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Predict map")
        self._models = {model.model_run_id: model for model in models}
        self._check, self._add_data_file, self._file_label = check, add_data_file, file_label
        form = QFormLayout(self)
        self._model_combo = QComboBox()
        for model in models:
            self._model_combo.addItem(model.name, model.model_run_id)
        self._model_combo.setCurrentIndex(max(0, self._model_combo.findData(default_model_id)))
        self._model_combo.currentIndexChanged.connect(self._update)
        form.addRow("Model:", self._model_combo)
        self._file_combo = QComboBox()
        for dataset_id, label in files:
            self._file_combo.addItem(label, dataset_id)
        self._file_combo.setCurrentIndex(max(0, self._file_combo.findData(default_file)))
        self._file_combo.currentIndexChanged.connect(self._update)
        _show_whole_items(self._file_combo)
        add = QPushButton("Add Dataset...")
        add.setToolTip(wrap_tooltip("Register a new scan with the Add Dataset dialog (its reference correction "
                       "is chosen there, as for the calibration scans)"))
        add.clicked.connect(self._add)
        add.setEnabled(add_data_file is not None)
        row = QHBoxLayout()
        row.addWidget(self._file_combo, 1)
        row.addWidget(add)
        form.addRow("Dataset:", row)
        self._chain = QLabel("")
        self._chain.setWordWrap(True)
        self._chain.setStyleSheet(secondary_text_style())
        form.addRow("Chain:", self._chain)
        self._reason = QLabel("")
        self._reason.setWordWrap(True)
        form.addRow(self._reason)
        self._buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                         | QDialogButtonBox.StandardButton.Cancel)
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        form.addRow(self._buttons)
        self._update()

    @property
    def model_id(self) -> str:
        return str(self._model_combo.currentData())

    @property
    def dataset_id(self) -> str | None:
        value = self._file_combo.currentData()
        return None if value is None else str(value)

    def _add(self) -> None:
        if self._add_data_file is None:
            return
        dataset_id = self._add_data_file(self.model_id)
        if dataset_id is None:
            return
        if self._file_combo.findData(dataset_id) < 0:
            self._file_combo.addItem(self._file_label(dataset_id), dataset_id)
            _show_whole_items(self._file_combo)
        self._file_combo.setCurrentIndex(self._file_combo.findData(dataset_id))

    def _update(self, *_args: Any) -> None:
        model = self._models.get(self.model_id)
        self._chain.setText("" if model is None else model.chain)
        reason = None
        if self.dataset_id is None:
            reason = "Add a dataset first."
        elif model is not None:
            reason = self._check(model.model_run_id, self.dataset_id)
        self._reason.setText("" if reason is None else f"⚠ Cannot predict: {reason}")
        ok = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok is not None:
            ok.setEnabled(model is not None and reason is None)


# ----------------------------------------------------------------------
# The per-ROI results plot (viewer-workspace contract §3)
# ----------------------------------------------------------------------


def _rows(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    return list(payload.get("roi_rows") or [])


def _render_roi_results(fig: Figure, payload: Any, colors: Mapping[str, str]
                        ) -> Sequence[RoiPoints] | None:
    ax = fig.add_subplot(111)
    style_axes(ax, colors)
    rows = _rows(payload)
    if not rows:
        draw_placeholder(ax, payload.get("message") or "Predict ROIs to see one result per "
                         "tablet (Predict > Predict ROIs...).", colors)
        return None
    from ._project_rois import _short_names

    if all(row.get("class") for row in rows):
        return _render_class_shares(ax, rows, colors)
    rows = [row for row in rows if not row.get("class")]  # classes are no numbers: ROI table
    models = list(dict.fromkeys(row["model"] for row in rows))
    rois = list(dict.fromkeys(row["roi_id"] for row in rows))
    names = _short_names({row["roi_id"]: row["roi"] for row in rows}, {})
    width = 0.8 / max(len(models), 1)
    points: list[RoiPoints] = []
    for m, model in enumerate(models):
        color = colors[f"series{m % len(SERIES[False])}"]
        mine = [row for row in rows if row["model"] == model]
        x = np.array([rois.index(row["roi_id"]) + (m - (len(models) - 1) / 2) * width
                      for row in mine])
        mean = np.array([row["mean"] for row in mine], dtype=float)
        low = np.array([row["p05"] for row in mine], dtype=float)
        high = np.array([row["p95"] for row in mine], dtype=float)
        ax.vlines(x, low, high, colors=color, linewidth=max(2.0, 18 * width), alpha=0.35)
        ax.scatter(x, mean, color=color, s=28, zorder=3, label=f"{model} (mean, 5–95 %)")
        if len(rows) <= 40:  # the reported value, readable at the dot
            for xi, value, row in zip(x, mean, mine, strict=True):
                if np.isfinite(value):
                    ax.annotate(row.get("class") or f"{value:.3g}", (xi, value), xytext=(5, 0),
                                textcoords="offset points", va="center", fontsize=7,
                                color=color)
        refs = [(xi, row["reference"]) for xi, row in zip(x, mine, strict=True)
                if row["reference"] is not None]
        if refs and m == 0:
            rx, ry = zip(*refs, strict=True)
            ax.scatter(rx, ry, marker="x", color=colors["fg"], s=40, zorder=4,
                       label="target value")
        points.append(RoiPoints(ax, x, mean, tuple(row["roi_id"] for row in mine)))
    ax.set_xticks(range(len(rois)))
    labels = [names[roi_id] for roi_id in rois]
    long_labels = max(len(label) for label in labels) > 6
    ax.set_xticklabels(labels, rotation=60 if long_labels else 0,
                       ha="right" if long_labels else "center", fontsize=7)
    unit = str(payload.get("target_unit", ""))
    ax.set_ylabel(f"Prediction{f' ({unit})' if unit else ''}", color=colors["fg"])
    note = payload.get("exclusion_text", "")
    ax.set_xlabel(f"ROI ({note})" if note else "ROI", color=colors["fg"], fontsize=8)
    handles, labels_ = ax.get_legend_handles_labels()
    # Unusual spectra: the ROIs outside their model by the library's rule
    # (enginir.prediction.unusual_rois, marked per row); the shares are in the ROI table.
    ring_x, ring_y = [], []
    for m, model in enumerate(models):
        mine = [row for row in rows if row["model"] == model]
        for xi, row in zip(points[m].x, mine, strict=True):
            if row.get("unusual") and np.isfinite(row["mean"]):
                ring_x.append(xi)
                ring_y.append(row["mean"])
    if ring_x:
        ax.scatter(ring_x, ring_y, s=150, facecolors="none", edgecolors=colors["fg"],
                   linewidths=1.4, zorder=4)
        handles.append(Line2D([], [], marker="o", linestyle="", markerfacecolor="none",
                              markeredgecolor=colors["fg"], markersize=9))
        labels_.append("unusual spectra: outside the model")  # the rule is in the plot help
    legend_above(ax, colors, handles=handles, labels=labels_, ncols=1 if len(handles) < 3 else 2)
    ax.set_xlim(-0.6, len(rois) - 0.4)
    return points


def _share_columns(rows: list[dict[str, Any]]) -> list[PlotColumn]:
    classes = dict.fromkeys(name for row in rows for name in row["classes"])
    shares = [dict(zip(row["classes"], row["class_shares"], strict=True)) for row in rows]
    return [PlotColumn(f"share {name}", [share.get(name, np.nan) for share in shares])
            for name in classes]


def _render_class_shares(ax: Any, rows: list[dict[str, Any]], colors: Mapping[str, str]
                         ) -> Sequence[RoiPoints]:
    """PLS-DA: per ROI and model the share of its pixels given each class, stacked, with the
    ROI's class above the bar."""
    from ._project_rois import _short_names

    models = list(dict.fromkeys(row["model"] for row in rows))
    rois = list(dict.fromkeys(row["roi_id"] for row in rows))
    classes = list(dict.fromkeys(name for row in rows for name in row["classes"]))
    names = _short_names({row["roi_id"]: row["roi"] for row in rows}, {})
    width = 0.8 / len(models)
    x = np.array([rois.index(row["roi_id"])
                  + (models.index(row["model"]) - (len(models) - 1) / 2) * width for row in rows])
    bottom = np.zeros(len(rows))
    for index, name in enumerate(classes):
        share = np.array([100 * dict(zip(row["classes"], row["class_shares"], strict=True)
                                     ).get(name, 0.0) for row in rows])
        ax.bar(x, share, width=0.92 * width, bottom=bottom, label=name,
               color=colors[f"series{index % len(SERIES[False])}"])
        bottom += share
    ax.bar(x, 100 - bottom, width=0.92 * width, bottom=bottom, label="no class (outside the model)",
           facecolor="none", edgecolor=colors["fg"], linewidth=0.8)
    if len(rows) <= 40:
        for xi, row in zip(x, rows, strict=True):
            known = row["true_class"]
            wrong = known is not None and known != row["class"]
            ax.annotate(f"{row['class']} (known: {known})" if wrong else row["class"], (xi, 100),
                        xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                        fontsize=7, color=colors["fg"])
    ax.set_xticks(range(len(rois)), [names[roi_id] for roi_id in rois], fontsize=7)
    if max(len(names[roi_id]) for roi_id in rois) > 6:
        ax.tick_params(axis="x", labelrotation=60)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel("Share of the pixels (%)", color=colors["fg"])
    ax.set_xlabel("ROI" if len(models) == 1 else f"ROI ({', '.join(models)}, left to right)",
                  color=colors["fg"], fontsize=8)
    ax.set_xlim(-0.6, len(rois) - 0.4)
    legend_above(ax, colors, ncols=min(4, len(classes) + 1))
    return [RoiPoints(ax, x, np.full(len(rows), 50.0), tuple(row["roi_id"] for row in rows))]


def _table_roi_results(payload: Any) -> PlotTable:
    rows = _rows(payload)
    if not rows:
        return PlotTable()
    unit = str(payload.get("target_unit", ""))

    def column(key: str, unit_: str = "", *, title: str | None = None) -> PlotColumn:
        return PlotColumn(title or key, [row[key] for row in rows], unit_)

    return PlotTable(
        columns=(column("roi"), column("roi_id"), column("data_file", title="dataset"),
                 column("model"), column("model_run_id"), column("pixels"),
                 column("removed", title="excluded"),
                 column("mean", unit), column("median", unit), column("sd", unit),
                 column("p05", unit), column("p95", unit), column("mean_dmodx", title="mean_dmodxps"),
                 column("mean_t2", title="mean_t2ps"), column("share_above_dcrit"), column("share_above_t2crit"),
                 PlotColumn("target_value", [np.nan if row["reference"] is None
                                          else row["reference"] for row in rows], unit),
                 PlotColumn("residual", [np.nan if row["residual"] is None
                                         else row["residual"] for row in rows], unit),
                 *([PlotColumn("class", [row["class"] or "" for row in rows]),
                    PlotColumn("known_class", [row["true_class"] or "" for row in rows]),
                    *_share_columns(rows)]
                   if any(row.get("class") for row in rows) else [])),
        metadata={"exclusion": payload.get("exclusion_text", "none") or "none",
                  **{f"rmsep {name}": text for name, text in
                     (payload.get("rmsep") or {}).items()}})


ROI_RESULTS = PlotSpec(
    "predict.roi_results", "Prediction per ROI", _render_roi_results, _table_roi_results,
    empty_text="No ROI predictions yet.",
    help=("Each prediction ROI (a tablet), predicted from its stored pixels: the dot is the "
          "mean of its pixel predictions (the reported value, written next to it), the bar "
          "the 5–95 % range of its pixels; one color per model; × the target value when "
          "the ROI has one. With a PLS-DA model the bar is the share of the ROI's pixels given "
          "each class, the ROI's class written above it; pixels outside the model have none. "
          "A ring marks unusual spectra: a larger share of the ROI's pixels "
          "above DCrit (0.95) than 90 % of the model's calibration ROIs have. The shares, SD "
          "and excluded pixels are in the ROI table. Exclude pixels above the DModXPS limit "
          "(Predict controls) to leave glare and substrate out of the statistics."))

__all__ = ["ALL_FILES", "ROI_RESULTS", "ModelChoice", "PredictMapDialog", "PredictRoisDialog"]

"""Project object inspector for the workspace shell."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import html

from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtWidgets import QLabel, QFrame, QScrollArea, QSizePolicy, QVBoxLayout, QWidget

from typing import Any

import numpy as np

from .._logging import get_logger
from ..io.project_store import load_model_artifact_refs
from ..project import ModelRecord
from ..project._models import MODEL_TYPE_NAMES
from ._browser import correction_text
from ._state import ProjectState
from ._theme import tokens
from ._ui_helpers import natural_key, utc_time, with_unit

__all__ = ["ProjectInspector", "fit_summary"]

logger = get_logger(__name__)

_FOLD_RULES = {"round_robin": "round-robin, {n} folds", "leave_one_group_out": "leave one out",
               "group_kfold": "GroupKFold, {n} folds"}
_GROUPS = {"roi": "each ROI", "sample": "ROIs with the same Sample label",
           "target": "ROIs with the same target value"}
_SCALINGS = {"center": "center", "uv": "unit variance", "pareto": "Pareto"}
#: What a calibration set was fitted on (terminology contract, Pixel: "Fitted on: ...").
_FITTED_ON = {"pixel": "pixels", "roi_mean": "ROI means"}
#: The stored algorithm of a model (calibration-set-model contract §7), for people.
_ALGORITHMS = {"kernel": "kernel PLS (from XᵀX)", "nipals": "NIPALS",
               "gram": "PCA from XᵀX", "svd": "PCA by full SVD"}
#: Reference correction modes as people say them (terminology contract, Reference correction).
_CORRECTION_MODES = {"raw_dn": "none (raw counts)",
                     "dark_white_reference": "dark/white references or detector levels",
                     "already_corrected": "already corrected"}


def fit_summary(model_record: ModelRecord, roi_names: dict[str, str],
                exclusion: dict[str, Any] | None = None) -> list[str]:
    """How a model was fitted, as lines for people (calibration-set-model contract §7).

    ``exclusion`` is the run's stored ``artifact_refs/exclusion`` (with its
    arrays); ROI ids are shown by name.
    """
    spec = model_record.fit_specification
    folds = _FOLD_RULES.get(spec.fold_rule, spec.fold_rule).format(n=spec.n_folds)
    lines = [f"Folds: {folds}; held out together: {_GROUPS.get(spec.group_by, spec.group_by)}"]
    lines.append("Pixels: all" if spec.pixels_per_roi is None
                 else f"Pixels: {spec.pixels_per_roi} per ROI (seed {spec.seed})")
    hyper = model_record.hyperparameters
    scaling = f"X {_SCALINGS.get(str(hyper.get('x_scaling')), hyper.get('x_scaling', '–'))}"
    if "y_scaling" in hyper:
        scaling += f", Y {_SCALINGS.get(str(hyper['y_scaling']), hyper['y_scaling'])}"
    lines.append(f"Scaling: {scaling}")
    algorithm = model_record.hyperparameters.get("algorithm")
    lines.append(f"Algorithm: {_ALGORITHMS.get(str(algorithm), algorithm or '–')}")
    software = model_record.software or {}
    lines.append("Software: " + (", ".join(f"{package} {version}" for package, version
                                          in software.items()) or "not available"))
    if spec.exclusion == "none":
        lines.append("Pixel exclusion: none")
        return lines
    weighting = "weighted" if spec.exclusion_formula == "dmodx-2" else "unweighted"
    lines.append(f"Pixel exclusion: DModX ({weighting}), level {spec.exclusion_level:g}, "
                 f"{spec.exclusion_rounds} round(s), at most "
                 f"{spec.exclusion_max_fraction:.0%} per ROI; "
                 f"{model_record.metrics.get('n_excluded_pixels', 0)} pixels excluded")
    if exclusion:
        roi_ids = [str(r) for r in np.atleast_1d(exclusion.get("roi_ids", []))]
        counts = np.atleast_1d(exclusion.get("counts", [])).astype(int)
        if roi_ids:
            lines.append("Excluded per ROI: " + ", ".join(
                f"{roi_names.get(r, r)} {n}" for r, n in zip(roi_ids, counts)))
        flagged = [str(r) for r in np.atleast_1d(exclusion.get("flagged_roi_ids", []))]
        if flagged:
            lines.append("Flagged ROIs (more pixels above DCrit than allowed): "
                         + ", ".join(roi_names.get(r, r) for r in flagged))
        if "dcrit" in exclusion:
            lines.append(f"DCrit: {float(exclusion['dcrit']):.4g}")
    return lines


#: A line "Key: value" is a table row when its key is at most this long (a sentence
#: with a colon stays a sentence).
_MAX_KEY_CHARS = 28


def binning_text(binning: int) -> str:
    """``"2 × 2"`` for a binned dataset or model, ``"none"`` without binning."""
    return "none" if binning == 1 else f"{binning} × {binning}"


class _PropertiesLabel(QLabel):
    """The lines "Key: value" as a two-column table: keys muted, values aligned.

    ``text()`` stays the plain lines given to ``setText`` (what tests and
    copies read); only the display is a table. Lines without a key span both
    columns.
    """

    def __init__(self, text: str = "") -> None:
        super().__init__()
        self._plain = ""
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setText(text)

    def setText(self, a0: str | None) -> None:  # noqa: N802 (Qt API)
        self._plain = a0 or ""
        super().setText(self._html())

    def text(self) -> str:
        return self._plain

    def _html(self) -> str:
        muted = tokens()["text_secondary"]
        rows = []
        for line in self._plain.split("\n"):
            key, separator, value = line.partition(": ")
            if separator and 0 < len(key) <= _MAX_KEY_CHARS and value:
                rows.append(f'<tr><td style="color:{muted}; padding-right:8px;">'
                            f'{html.escape(key)}</td><td>{html.escape(value)}</td></tr>')
            else:
                rows.append(f'<tr><td colspan="2">{html.escape(line) or "&nbsp;"}</td></tr>')
        return f'<table cellspacing="0" cellpadding="1">{"".join(rows)}</table>'

    def changeEvent(self, a0: QEvent | None) -> None:  # noqa: N802 (Qt API)
        super().changeEvent(a0)
        if a0 is not None and a0.type() == QEvent.Type.PaletteChange \
                and hasattr(self, "_plain"):
            super().setText(self._html())


class ProjectInspector(QWidget):
    """Simple selection-driven inspector for project browser objects."""

    def __init__(self, project_state: ProjectState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.project_state = project_state
        self.setMinimumWidth(260)
        self.setMaximumWidth(260)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(8, 6, 4, 6)
        content_layout.setSpacing(6)

        self.title_label = QLabel("Properties")
        self.title_label.setObjectName("PropertiesTitle")
        self.title_label.setWordWrap(True)
        self.body_label = _PropertiesLabel("Select a project object to inspect details.")
        self.body_label.setWordWrap(True)
        self.body_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.body_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)

        content_layout.addWidget(self.title_label)
        content_layout.addWidget(self.body_label)
        content_layout.addStretch()
        scroll.setWidget(content)
        layout.addWidget(scroll)

    def show_default(self) -> None:
        """The project's file format and software, or a hint when no project is open."""
        meta = self.project_state.project_meta
        if self.project_state.project_path is None or not meta:
            self._show("Properties", ["Select a project object to inspect details."])
            return
        self._show(f"Project {Path(self.project_state.project_path).name}", [
            f"File format: {meta.get('FileSchemaVersion', '–')}",
            f"Created by: {meta.get('FileCreator', '–')}, {utc_time(meta.get('created_at'))}",
            f"Last written by: {meta.get('FileWriter', '–')}, "
            f"{utc_time(meta.get('updated_at'))}",
            "",
            "Select a project object to inspect details.",
        ])

    def show_workspace_summary(self, title: str, lines: list[str]) -> None:
        self._show(title, lines)

    def _show(self, title: str, lines: list[str], *ids: tuple[str, str | None]) -> None:
        """The title and the lines, then the ids: complete in the tooltip, since the
        panel is narrower than most of them."""
        named = [f"{key}: {value}" for key, value in ids if value]
        self.title_label.setText(title)
        self.body_label.setText("\n".join([*lines, *named]))
        self.body_label.setToolTip("\n".join(named))

    def show_item(self, payload: dict[str, str] | None) -> None:
        if not payload:
            self.show_default()
            return
        kind = payload.get("kind", "")
        object_id = payload.get("id", "")
        if kind == "section":
            self._show_section(object_id, payload.get("label", object_id))
            return
        handler = self._item_handlers().get(kind)
        if handler is None:
            self.show_default()
            return
        if kind == "target_assignment":
            self._show_target_assignment(payload)
            return
        handler(object_id)

    def _item_handlers(self) -> dict[str, Callable[[str], None]]:
        return {
            "dataset": self._show_dataset,
            "reference_correction": self._show_reference_correction,
            "roi": self._show_roi,
            "target": self._show_target,
            "calibration_set": self._show_calibration_set,
            "input_contract": self._show_input_contract,
            "model_record": self._show_model,
            "prediction": self._show_prediction,
        }

    def _show_section(self, section_id: str, label: str) -> None:
        names = self._section_names(section_id)
        if names is None:
            self.show_default()
            return
        self._show(label, [f"Count: {len(names)}",
                           "First: " + (", ".join(names[:3]) if names else "none")])

    def _section_names(self, section_id: str) -> list[str] | None:
        """The names the project tree shows in a section; ``None`` for an unknown section."""
        state = self.project_state
        names: dict[str, Callable[[], list[str]]] = {
            "datasets": lambda: [state.data_file_label(d) for d in state.datasets],
            "reference_corrections": lambda: [
                f"{state.data_file_label(c.dataset_id)}: {correction_text(c)}"
                for c in state.reference_corrections.values()],
            "rois": lambda: [self._roi_name(roi_id) for roi_id in state.rois],
            "targets": lambda: [with_unit(t.name, t.unit) for t in state.targets.values()],
            "target_assignments": lambda: [
                f"{self._roi_name(a.roi_id)}: {self._target_name(a.target_id)} = {a.value:.4g}"
                for a in state.target_assignments.values()],
            "models": lambda: [self._model_name(r) for r in state.models.values()
                                   if not r.retired_at],
            "retired_models": lambda: [self._model_name(r) for r in state.models.values()
                                       if r.retired_at],
            "predictions": lambda: [self._model_name(p.prediction_run.model_id)
                                    for p in state.predictions.values()],
        }
        return sorted(names[section_id](), key=natural_key) if section_id in names else None

    def _roi_name(self, roi_id: str) -> str:
        roi = self.project_state.rois.get(roi_id)
        return roi.name if roi is not None and roi.name else roi_id

    def _target_name(self, target_id: str) -> str:
        target = self.project_state.targets.get(target_id)
        return target.name if target is not None else target_id or "none"  # a PCA has none

    def _model_name(self, model: ModelRecord | str) -> str:
        run = self.project_state.models.get(model) if isinstance(model, str) else model
        if run is None:
            return str(model)
        return run.name or f"{run.model_type} model"

    def _show_dataset(self, dataset_id: str) -> None:
        dataset = self.project_state.datasets.get(dataset_id)
        if dataset is None:
            self.show_default()
            return
        self._show("Dataset", [
            f"Name: {self.project_state.data_file_label(dataset_id)}",
            f"File: {Path(dataset.source_path).name if dataset.source_path else 'none'}",
            f"Format: {dataset.source_format}",
            f"Modality: {dataset.source_modality}",
            f"Cube shape: {dataset.cube_shape}",
            f"Bands: {dataset.n_bands}",
            f"Binning: {binning_text(dataset.binning)}",
        ], ("ID", dataset.dataset_id))

    def _show_reference_correction(self, reference_correction_id: str) -> None:
        correction = self.project_state.reference_corrections.get(reference_correction_id)
        if correction is None:
            self.show_default()
            return
        dark = (correction.dark_ref_source, correction.dark_ref_data, correction.black_level)
        white = (correction.white_ref_source, correction.white_ref_data, correction.white_level)

        def given(values: tuple[Any, ...]) -> str:
            return "yes" if any(value is not None for value in values) else "no"

        self._show("Reference correction", [
            f"Dataset: {self.project_state.data_file_label(correction.dataset_id)}",
            f"Mode: {_CORRECTION_MODES.get(correction.mode, correction.mode)}",
            f"Output unit: {correction.output_signal_unit}",
            f"Dark: {given(dark)}",
            f"White: {given(white)}",
        ], ("ID", correction.reference_correction_id), ("Dataset ID", correction.dataset_id))

    def _show_roi(self, roi_id: str) -> None:
        roi = self.project_state.rois.get(roi_id)
        if roi is None:
            self.show_default()
            return
        values = [f"{self._target_name(target_id)} = "
                  f"{self.project_state.targets[target_id].value_text(assignment.value)}"
                  for (assigned_roi_id, target_id), assignment
                  in sorted(self.project_state.target_assignments.items())
                  if assigned_roi_id == roi_id]
        self._show("ROI", [
            f"Name: {roi.name or 'unnamed'}",
            f"Dataset: {self.project_state.data_file_label(roi.dataset_id)}",
            f"Pixels: {roi.n_pixels}",
            f"Bounds: {roi.spatial_bounds}",
            f"Target values: {'; '.join(values) or 'none'}",
            *([f"Excluded: {roi.excluded_reason or 'no reason given'}"]
              if roi.role == "excluded" else []),
        ], ("ID", roi.roi_id), ("Dataset ID", roi.dataset_id),
            ("Reference correction ID", roi.reference_correction_id))

    def _show_target(self, target_id: str) -> None:
        target = self.project_state.targets.get(target_id)
        if target is None:
            self.show_default()
            return
        n_values = sum(assignment.target_id == target_id
                       for assignment in self.project_state.target_assignments.values())
        self._show("Target", [
            f"Name: {target.name}",
            f"Unit: {target.unit}",
            f"Values: {', '.join(target.classes or []) if target.is_class else 'numbers'}",
            f"Missing policy: {target.missing_value_policy}",
            f"Target values: {n_values}",
        ], ("ID", target.target_id))

    def _show_calibration_set(self, calibration_set_id: str) -> None:
        calibration_set = self.project_state.calibration_sets.get(calibration_set_id)
        if calibration_set is None:
            self.show_default()
            return
        datasets = [self.project_state.data_file_label(d) for d in calibration_set.dataset_ids]
        self._show("Calibration set", [
            f"Target: {self._target_name(calibration_set.target_id)}",
            f"Datasets: {', '.join(datasets)}",
            f"ROIs: {len(calibration_set.roi_ids)}",
            f"Fitted on: {_FITTED_ON.get(calibration_set.observation_unit, calibration_set.observation_unit)}",
            f"Validation unit: {calibration_set.validation_unit}",
        ], ("ID", calibration_set.calibration_set_id), ("Recipe ID", calibration_set.preprocessing_recipe_id))

    def _show_input_contract(self, input_contract_id: str) -> None:
        input_contract = self.project_state.input_contracts.get(input_contract_id)
        if input_contract is None:
            self.show_default()
            return
        correction = input_contract.required_correction_mode
        self._show("Input contract", [
            f"Input: {input_contract.input_format} | {input_contract.source_modality}",
            f"Signal unit: {input_contract.required_signal_unit}",
            f"Reference correction: {_CORRECTION_MODES.get(correction, correction)}",
            f"Requires refs: dark={input_contract.requires_dark_ref}, "
            f"white={input_contract.requires_white_ref}",
            f"Corrected input allowed: {input_contract.corrected_input_allowed}",
            f"Bands: {input_contract.n_bands}",
            f"Binning: {binning_text(input_contract.binning)}",
            f"Band mapping: {input_contract.band_mapping_policy}",
        ], ("ID", input_contract.input_contract_id))

    def _show_model(self, model_id: str) -> None:
        model_record = self.project_state.models.get(model_id)
        if model_record is None:
            self.show_default()
            return
        retired = ([f"Retired: {utc_time(model_record.retired_at)} "
                    f"(engiNIR {model_record.retired_enginir})",
                    f"Reason: {model_record.retired_reason or 'none given'}",
                    "Kept: the predictive core and the metrics; the per-pixel diagnostics "
                    "were deleted. Refit for a new model."]
                   if model_record.retired_at else [])
        self._show("Retired model" if model_record.retired_at else "Model", [
            f"Name: {self._model_name(model_record)}",
            *retired,
            f"Type: {MODEL_TYPE_NAMES[model_record.model_type]}",
            f"Fitted: {utc_time(model_record.created_at)}",
            f"Fitted to: {model_record.metrics.get('n_rois', '–')} ROIs, "
            f"{model_record.metrics.get('n_pixels', '–')} pixels",
            *fit_summary(model_record, {r: roi.name for r, roi in self.project_state.rois.items()},
                         self._exclusion_of(model_record)),
        ], ("ID", model_record.model_id), ("Calibration set ID", model_record.calibration_set_id),
            ("Input contract ID", model_record.input_contract_id))

    def _exclusion_of(self, model_record: ModelRecord) -> dict[str, Any] | None:
        """The run's stored exclusion arrays, read on demand (``None`` without exclusion)."""
        path = self.project_state.project_path
        if model_record.fit_specification.exclusion == "none" or path is None:
            return None
        try:
            refs = load_model_artifact_refs(path, model_record.model_id,
                                                keys=("exclusion",))
        except (OSError, KeyError, ValueError) as exc:
            logger.warning("Excluded pixels of model '{}' not read: {}",
                           model_record.model_id, exc)
            return None
        return refs.get("exclusion")

    def _show_prediction(self, prediction_id: str) -> None:
        result = self.project_state.predictions.get(prediction_id)
        if result is None:
            self.show_default()
            return
        run = result.prediction_run
        shape = run.artifact_refs.get("spatial_shape", run.artifact_refs.get("spatial_map_shape"))
        map_shape = ("none" if shape is None
                     else " x ".join(str(int(v)) for v in np.asarray(shape).tolist()))
        summary = result.diagnostics or {}
        lines = [
            "Not stored: predictions live in this session only.",
            f"Dataset file: {result.dataset.source_path}",
            f"Reference correction: {_CORRECTION_MODES.get(result.reference_correction.mode, result.reference_correction.mode)}"
            f" -> {result.reference_correction.output_signal_unit}",
            f"Model: {self._model_name(run.model_id)}",
            f"Spatial map: {map_shape}",
        ]
        if summary:
            def share(key: str) -> str:  # NaN: the statistic is not defined for the model
                value = float(summary.get(key, float("nan")))
                return f"{100 * value:.2g} %" if np.isfinite(value) else "not defined"

            lines.append(f"Above DCrit: {share('share_above_dcrit')} | "
                         f"above T²Crit: {share('share_above_t2crit')}")
        else:
            lines.append("DModXPS and T²PS: not available")
        self._show("Prediction", lines, ("ID", prediction_id), ("Model ID", run.model_id))

    def _show_target_assignment(self, payload: dict[str, str]) -> None:
        roi_id = str(payload.get("roi_id", ""))
        target_id = str(payload.get("target_id", ""))
        assignment = self.project_state.target_assignments.get((roi_id, target_id))
        if assignment is None:
            self.show_default()
            return
        self._show("Target value", [
            f"Target: {self._target_name(target_id)}",
            f"ROI: {self._roi_name(roi_id)}",
            f"Value: {self.project_state.targets[assignment.target_id].value_text(assignment.value)}",
            f"Assigned: {utc_time(assignment.assigned_at)}",
        ], ("ROI ID", roi_id), ("Target ID", target_id))

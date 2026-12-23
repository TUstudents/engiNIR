"""Checks and verdicts: what a project needs next (headless-workflow contract, Guidance).

:func:`project_checks` lists what is done and what needs attention in each
step of the workflow (data, ROIs, values, model, predict); :func:`model_checks`
does so for one model, and :func:`model_verdict` condenses a model into one
level with its reasons. Everything is computed from the project file (and,
for the dataset files, from whether they are found), so scripts, the viewer
and reports show the same items. A check may name a :class:`Fix`: an action
with arguments that a caller (the viewer) can offer; nothing here changes a
project.
"""

from __future__ import annotations

import itertools
import json
import os
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ._logging import get_logger
from .validation.outliers import LIMIT_LEVEL

if TYPE_CHECKING:
    from ._workflow import Model, Project

logger = get_logger(__name__)

#: The workflow steps a check belongs to, in order.
STEPS = ("data", "rois", "values", "model", "predict")
#: ``ok``: done; ``info``: worth knowing; ``attention``: look at it;
#: ``blocking``: the next step cannot run.
SEVERITIES = ("ok", "info", "attention", "blocking")
#: The levels of a verdict, best first.
VERDICT_LEVELS = ("good", "usable_with_care", "not_usable")

#: Share of calibration pixels expected above the DModX limit at LIMIT_LEVEL (0.95: 5 %).
DMODX_SHARE_EXPECTED = 1.0 - LIMIT_LEVEL
#: Share of calibration pixels above the DModX limit that needs attention: three times
#: the expected share (15 % at 0.95; decided 2026-11-19).
DMODX_SHARE_ATTENTION = 3 * DMODX_SHARE_EXPECTED
#: Verdict thresholds on the cross-validated figures of merit per ROI
#: (model-workspace-diagnostics contract, Verdict). RPD = SD / RMSECV.
RPD_GOOD, RPD_MIN = 2.5, 1.5
Q2_GOOD, Q2_MIN = 0.8, 0.5
#: Verdict thresholds of a PLS-DA on its cross-validated balanced accuracy per ROI.
ACCURACY_GOOD, ACCURACY_MIN = 0.9, 0.7


def figure_text(value: float) -> str:
    """A figure of merit as text: four significant digits (terminology contract, numbers).

    One rule for RMSECV, RMSEE, bias, R², Q² and RPD, wherever they are
    shown: the verdict, the Models table, the fit summary, the plots.
    """
    return f"{float(value):.4g}"


@dataclass(frozen=True)
class Fix:
    """An action that resolves a check: a name, a button label and its arguments."""

    action: str
    label: str
    arguments: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Check:
    """One item of the workflow: what was checked, how it stands and what it refers to."""

    check_id: str
    step: str
    severity: str
    message: str
    roi_ids: tuple[str, ...] = ()
    dataset_ids: tuple[str, ...] = ()
    target_id: str | None = None
    model_id: str | None = None
    fix: Fix | None = None

    @property
    def is_open(self) -> bool:
        """Whether the check asks for an action (``attention`` or ``blocking``)."""
        return self.severity in ("attention", "blocking")


@dataclass(frozen=True)
class Verdict:
    """A model in one level (:data:`VERDICT_LEVELS`), one sentence and its evidence."""

    level: str
    summary: str
    reasons: tuple[str, ...]
    evidence: tuple[Check, ...]


def _active_models(project: Project) -> list[Model]:
    """The active models by id: ``project.models`` is by name and refuses repeated names,
    which two handles of a project can each give (a name is only a label)."""
    from ._workflow import Model

    return [Model(project, run) for run in project.workspace.models.values()
            if not run.retired_at]


def project_checks(project: Project, *, files: bool = True, predict: bool = True) -> list[Check]:
    """The checks of every step of ``project``, in workflow order.

    ``files=False`` skips looking for the dataset files (no file access
    beyond the project file). ``predict=False`` skips predicting the
    prediction ROIs for ``predict.rois_outside`` (:func:`prediction_roi_checks`);
    the predictions are cached, so only the first call costs.
    """
    checks = [*_result_checks(project), *_data_checks(project, files=files),
              *_roi_checks(project),
              *_value_checks(project)]
    models = _active_models(project)
    if not models:
        ready = _targets_ready_to_fit(project)
        if ready:
            checks.append(Check("model.none", "model", "info", "No model is fitted yet.",
                                target_id=ready[0],
                                fix=Fix("fit", "Fit Model", {"target_id": ready[0]})))
    for model in models:
        checks.extend(model_checks(model))
    checks.extend(_predict_checks(project, predict=predict))
    order = {step: index for index, step in enumerate(STEPS)}
    return sorted(checks, key=lambda check: order[check.step])  # stable within a step


def model_checks(model: Model) -> list[Check]:
    """The checks of one model: validation, calibration set, distance to the model, components.

    A PCA has no target and no cross-validation, so only its set and distances are checked.
    """
    run_id = model.record.model_id
    pca = model.record.model_type == "PCA"
    checks = [*([] if pca else _validation_checks(model)), *_calibration_set_checks(model)]
    distance = _distance_check(model)
    if distance is not None:
        checks.append(distance)
    for check in (*(() if pca else (_components_check(model),)),
                  _supported_components_check(model),
                  *(() if pca else (_calibration_size_check(model),))):
        if check is not None:
            checks.append(check)
    metrics = model.metrics
    if "n_rois" in metrics and "n_pixels" in metrics:
        checks.append(Check(
            "model.calibration_set", "model", "ok",
            f"'{model.name}' is fitted on {int(metrics['n_rois'])} ROIs "
            f"({_count(int(metrics['n_pixels']))} pixels).", model_id=run_id))
    return checks


def model_verdict(model: Model) -> Verdict | None:
    """``model`` in one level with its reasons (model-workspace-diagnostics contract, Verdict).

    ``None`` for a PCA, which predicts nothing that could be right or wrong. A PLS-DA is
    judged by its balanced accuracy (:data:`ACCURACY_MIN`, :data:`ACCURACY_GOOD`), the others:

    ``not_usable``: RPD below 1.5 or Q² below 0.5 (per ROI, cross-validated).
    ``good``: RPD at least 2.5, Q² at least 0.8 and no open check.
    ``usable_with_care``: everything between. A model without these figures
    of merit is judged by its checks alone.
    """
    if model.record.model_type == "PCA":
        return None
    checks = model_checks(model)
    open_checks = tuple(check for check in checks if check.is_open)
    metrics = model.metrics
    rpd, q2 = _finite(metrics.get("rpd")), _finite(metrics.get("r2"))
    reasons: list[str] = []
    level = "good"
    if rpd is not None and q2 is not None:
        if rpd < RPD_MIN or q2 < Q2_MIN:
            level = "not_usable"
            reasons.append(f"the cross-validated error is close to the spread of the values "
                           f"(RPD {figure_text(rpd)}, Q² {figure_text(q2)})")
        elif rpd < RPD_GOOD or q2 < Q2_GOOD:
            level = "usable_with_care"
            reasons.append(f"RPD {figure_text(rpd)} and Q² {figure_text(q2)} are below "
                           f"{RPD_GOOD} and {Q2_GOOD}")
    accuracy = _finite(metrics.get("balanced_accuracy"))
    if accuracy is not None and accuracy < ACCURACY_GOOD:
        level = "not_usable" if accuracy < ACCURACY_MIN else "usable_with_care"
        reasons.append(f"{int(metrics.get('n_wrong_rois', 0))} of {int(metrics['n_rois'])} ROIs "
                       f"get a wrong class in cross-validation (balanced accuracy "
                       f"{100 * accuracy:.0f} %)")
    if open_checks and level == "good":
        level = "usable_with_care"
    reasons.extend(_reason(check) for check in open_checks)
    unit = "" if model.target.unit in ("", "1") else f" {model.target.unit}"
    figures = [] if "rmsecv" not in metrics else [f"RMSECV {figure_text(metrics['rmsecv'])}{unit}"]
    figures += [f"{name} {figure_text(value)}" for name, value in (("Q²", q2), ("RPD", rpd))
                if value is not None]
    if accuracy is not None:
        figures = [f"Balanced accuracy {100 * accuracy:.0f} %"]
    label = {"good": "Good", "usable_with_care": "Usable with care",
             "not_usable": "Not usable"}[level]
    summary = f"{label}. {', '.join(figures)}." if figures else f"{label}."
    if open_checks and level != "not_usable":  # the first thing to act on
        summary += " " + _sentence(_reason(open_checks[0]))
    elif reasons:
        summary += " " + _sentence(reasons[0])
    logger.debug("Verdict of model '{}': {} ({} open check(s))", model.name, level,
                 len(open_checks))
    return Verdict(level, summary, tuple(reasons), tuple(checks))


# --- steps -----------------------------------------------------------------------------


def _result_checks(project: Project) -> list[Check]:
    """What a result file of a method run says about itself."""
    result = project.result
    if result is None:
        return []
    status = str(result.get("status", ""))
    broken = [str(limit.get("name")) for limit in json.loads(result.get("limits") or "[]")
              if limit.get("met") is False]
    return [Check(
        "data.result", "data", "attention" if broken else "ok",
        f"This file is a result of the method '{result.get('method_name')}', version "
        f"{result.get('method_version')} ({result.get('method_state')}), of "
        f"{result.get('created_at')}: {status}"
        + (f" ({', '.join(broken)})." if broken else "."))]


def _data_checks(project: Project, *, files: bool) -> list[Check]:
    datasets = project.workspace.datasets
    if not datasets:
        return [Check("data.none", "data", "attention", "The project has no dataset.",
                      fix=Fix("add_dataset", "Add Dataset"))]
    checks: list[Check] = []
    if files:
        missing = tuple(dataset_id for dataset_id in datasets
                        if project.find_data_file(dataset_id) is None)
        if missing:
            checks.append(Check(
                "data.files_missing", "data", "attention",
                f"The files of {len(missing)} of {len(datasets)} datasets were not found. "
                "Stored ROIs and models still work; images and prediction maps need the "
                "files.", dataset_ids=missing,
                fix=Fix("locate_dataset", "Locate", {"dataset_id": missing[0]})))
        else:
            checks.append(Check("data.files_found", "data", "ok",
                                f"The files of all {len(datasets)} datasets were found.",
                                dataset_ids=tuple(datasets)))
        changed = {dataset_id: change for dataset_id in datasets
                   if (change := project.data_file_change(dataset_id))}
        if changed:
            first = next(iter(changed))
            name = datasets[first].label or os.path.basename(datasets[first].source_path)
            checks.append(Check(
                "data.files_changed", "data", "attention",
                f"The files of {len(changed)} dataset(s) are not as they were when they were "
                f"added, e.g. {name}: {changed[first]}. The stored ROIs and models keep their "
                "spectra; images and prediction maps show the file as it is now.",
                dataset_ids=tuple(changed)))
    unnumbered = sorted(dataset_id for dataset_id, ref in datasets.items()
                        if ref.wavelength_unit == "band_index")
    if unnumbered:
        checks.append(_no_wavelengths_check(datasets, unnumbered))
    return checks


def _no_wavelengths_check(datasets: Mapping[str, Any], unnumbered: list[str]) -> Check:
    """Datasets with band numbers; the fix applies the one table of their band count, if any.

    With several band counts, the fix covers the datasets of the first band count
    that has exactly one table; the check stays open for the others.
    """
    from .io import wavelength_tables

    message = f"{len(unnumbered)} dataset(s) have no wavelengths; bands are numbered from 0."
    counts = list(dict.fromkeys(datasets[dataset_id].n_bands for dataset_id in unnumbered))
    found = next(((n, tables) for n in counts if len(tables := wavelength_tables(n)) == 1), None)
    if found is None:
        return Check("data.no_wavelengths", "data", "info", message,
                     dataset_ids=tuple(unnumbered))
    n_bands, tables = found
    same = tuple(dataset_id for dataset_id in unnumbered if datasets[dataset_id].n_bands == n_bands)
    return Check("data.no_wavelengths", "data", "info",
                 f"{message} The wavelength table '{tables[0].name}' fits "
                 f"{'them' if len(same) > 1 else 'it'} ({tables[0].camera or 'its camera'}).",
                 dataset_ids=tuple(unnumbered),
                 fix=Fix("set_wavelengths", "Set Wavelengths",
                         {"dataset_ids": same, "table": tables[0].name}))


def _roi_checks(project: Project) -> list[Check]:
    rois = project.workspace.rois
    if not rois:
        if not project.workspace.datasets:
            return []
        return [Check("rois.none", "rois", "attention", "The project has no ROI.",
                      fix=Fix("add_roi", "Add ROI"))]
    roles = Counter(roi.role for roi in rois.values())
    n_datasets = len({roi.dataset_id for roi in rois.values()})
    return [Check("rois.present", "rois", "ok",
                  f"{roles.get('calibration', 0)} calibration ROIs and "
                  f"{roles.get('prediction', 0)} prediction ROIs in {n_datasets} dataset(s).")]


def _value_checks(project: Project) -> list[Check]:
    ws = project.workspace
    calibration_rois = [roi for roi in ws.rois.values() if roi.role == "calibration"]
    if not calibration_rois:
        return []
    if not ws.targets:
        return [Check("values.no_target", "values", "attention",
                      "The project has no target.", fix=Fix("add_target", "Add Target"))]
    checks: list[Check] = []
    for target_id, target in ws.targets.items():
        without = tuple(roi.roi_id for roi in calibration_rois
                        if (roi.roi_id, target_id) not in ws.target_assignments)
        n_with = len(calibration_rois) - len(without)
        if without:
            checks.append(Check(
                "values.missing", "values", "blocking" if n_with < 2 else "attention",
                f"{len(without)} of {len(calibration_rois)} calibration ROIs have no value for "
                f"'{target.name}'.", roi_ids=without, target_id=target_id,
                fix=Fix("edit_values", "Enter Values",
                        {"target_id": target_id, "roi_ids": without})))
        else:
            checks.append(Check(
                "values.complete", "values", "ok",
                f"All {len(calibration_rois)} calibration ROIs have a value for '{target.name}'.",
                target_id=target_id))
        with_value = tuple(roi.roi_id for roi in calibration_rois
                           if (roi.roi_id, target_id) in ws.target_assignments)
        values = {float(ws.target_assignments[(roi_id, target_id)].value)
                  for roi_id in with_value}
        if len(with_value) > 1 and len(values) == 1:
            checks.append(Check(
                "values.constant", "values", "blocking",
                f"All {len(with_value)} calibration ROIs with a value have the same one for "
                f"'{target.name}' ({_number(values.pop())}); a model needs different values.",
                roi_ids=with_value, target_id=target_id,
                fix=Fix("edit_values", "Enter Values",
                        {"target_id": target_id, "roi_ids": with_value})))
        checks.extend(_sample_value_checks(project, target_id))
    return checks


def _sample_value_checks(project: Project, target_id: str) -> list[Check]:
    """ROIs whose value differs from the other ROIs of their sample (a likely typing error)."""
    ws = project.workspace
    by_sample: dict[str, list[tuple[str, float]]] = {}
    for roi in ws.rois.values():
        assignment = ws.target_assignments.get((roi.roi_id, target_id))
        if roi.sample and assignment is not None:
            by_sample.setdefault(roi.sample, []).append((roi.roi_id, float(assignment.value)))
    checks = []
    for sample, members in by_sample.items():
        counts = Counter(value for _roi_id, value in members)
        if len(counts) < 2:
            continue
        usual, n_usual = counts.most_common(1)[0]
        # Without a majority every ROI of the sample is listed.
        odd = [roi_id for roi_id, value in members
               if value != usual or n_usual * 2 <= len(members)]
        names = ", ".join(ws.rois[roi_id].name for roi_id in odd[:3]) + (
            "" if len(odd) <= 3 else f" and {len(odd) - 3} more")
        message = (f"{names} of sample '{sample}': the value differs from the other ROIs of "
                   f"the sample ({_number(usual)})." if n_usual * 2 > len(members) else
                   f"The ROIs of sample '{sample}' have different values for "
                   f"'{ws.targets[target_id].name}'.")
        checks.append(Check("values.differ_within_sample", "values", "attention", message,
                            roi_ids=tuple(odd), target_id=target_id,
                            fix=Fix("select_roi", "Go to ROI", {"roi_id": odd[0]})))
    return checks


def _predict_checks(project: Project, *, predict: bool) -> list[Check]:
    models = _active_models(project)
    if not models:
        return []
    prediction = tuple(roi.roi_id for roi in project.workspace.rois.values()
                       if roi.role == "prediction")
    if not prediction:
        return [Check("predict.no_rois", "predict", "info",
                      "No ROI is marked as a prediction ROI; a model can still predict a "
                      "whole dataset.")]
    return prediction_roi_checks(project) if predict else [_rois_ready(project, prediction)]


def prediction_roi_checks(project: Project) -> list[Check]:
    """The predict-step checks of the prediction ROIs, predicting them with the newest model.

    ``predict.rois_ready`` names the prediction ROIs the newest model can predict;
    ``predict.rois_refused`` (attention) those it refuses (another source format, a
    missing reference correction), with the first reason; ``predict.rois_outside``
    (attention) names those outside the model by :func:`enginir.prediction.unusual_rois`.
    With none outside, ``predict.rois_ready`` says so. A model without
    calibration shares at 0.95 (converted, not refitted) gives neither
    sentence. The result per (project file, model, ROI) is cached: the model
    and the ROI's stored pixels never change under their ids.
    """
    prediction = tuple(roi.roi_id for roi in project.workspace.rois.values()
                       if roi.role == "prediction")
    models = _active_models(project)
    if not models or not prediction:
        return _predict_checks(project, predict=False)
    newest = max(models, key=lambda model: model.record.created_at)
    outside, refused = _roi_outcomes(newest, prediction)
    checks = [] if not refused else [_rois_refused(newest, refused)]
    predictable = tuple(roi_id for roi_id in prediction if roi_id not in refused)
    if not predictable:
        return checks
    ready = _rois_ready(project, predictable)
    if outside is None:
        return [ready, *checks]
    if not outside:
        return [Check(ready.check_id, ready.step, ready.severity,
                      ready.message[:-1] + f"; all lie within '{newest.name}'.",
                      roi_ids=ready.roi_ids, model_id=ready.model_id, fix=ready.fix),
                *checks]
    return [ready, *checks, Check(
        "predict.rois_outside", "predict", "attention",
        f"{len(outside)} prediction ROI(s) are outside '{newest.name}': more of their pixels "
        f"lie above DCrit ({LIMIT_LEVEL:g}) than in 90 % of its calibration ROIs"
        + (" or most lie outside the model, so they get no class."
           if newest.record.model_type == "PLS-DA"
           else ", so the model does not describe their spectra."),
        roi_ids=outside, model_id=newest.record.model_id,
        fix=Fix("select_roi", "Go to ROI", {"roi_id": outside[0]}))]


def _rois_refused(model: Model, refused: dict[str, str]) -> Check:
    first = next(iter(refused))
    name = model.project.workspace.rois[first].name
    return Check("predict.rois_refused", "predict", "attention",
                 f"{len(refused)} prediction ROI(s) cannot be predicted with '{model.name}'; "
                 f"{name}: {refused[first]}", roi_ids=tuple(refused),
                 model_id=model.record.model_id,
                 fix=Fix("select_roi", "Go to ROI", {"roi_id": first}))


def _rois_ready(project: Project, prediction: tuple[str, ...]) -> Check:
    newest = max(_active_models(project), key=lambda model: model.record.created_at)
    return Check("predict.rois_ready", "predict", "info",
                 f"{len(prediction)} prediction ROI(s) can be predicted.", roi_ids=prediction,
                 model_id=newest.record.model_id,
                 fix=Fix("predict_rois", "Predict ROIs",
                         {"model_id": newest.record.model_id}))


#: Per (project file, model id): whether the model has the calibration shares the rule
#: needs, per predicted ROI whether it is outside, and per ROI its input contract refuses
#: why. Sound for the process's lifetime: a model, an ROI's stored pixels, its dataset and
#: its reference correction never change under their ids (identity rules). Other refusals
#: (a read that failed, a model retired meanwhile) are reported, not kept.
_OUTSIDE: dict[tuple[str, str], tuple[bool, dict[str, bool], dict[str, str]]] = {}


def _roi_outcomes(model: Model, roi_ids: tuple[str, ...]
                  ) -> tuple[tuple[str, ...] | None, dict[str, str]]:
    """The ROIs of ``roi_ids`` outside ``model`` (``None`` without the rule) and those the
    model refuses with the reason, predicting only the ones not seen yet."""
    import os

    from .prediction import unusual_rois

    key = (os.path.normcase(os.path.abspath(model.project.path)), model.record.model_id)
    has_rule, known, refused = _OUTSIDE.get(key, (True, {}, {}))
    missing = [roi_id for roi_id in roi_ids if roi_id not in known and roi_id not in refused]
    passing: dict[str, str] = {}  # refused this time only; looked at again next time
    if missing:  # also without the rule: an ROI added later may be refused
        ws = model.project.workspace
        prediction = model.roi_prediction([ws.rois[roi_id] for roi_id in missing])
        if prediction.pixels:  # the limits are known only when an ROI was predicted
            has_rule = (prediction.training_share_range is not None
                        and prediction.dcrit_095 is not None)
        outside = set(unusual_rois(prediction))
        refused = {**refused, **{roi_id: reason for roi_id, reason in prediction.refused.items()
                                 if roi_id in prediction.incompatible}}
        passing = {roi_id: reason for roi_id, reason in prediction.refused.items()
                   if roi_id not in prediction.incompatible}
        known = {**known, **{roi_id: roi_id in outside for roi_id in missing
                             if roi_id not in prediction.refused}}
        _OUTSIDE[key] = (has_rule, known, refused)
    chosen_refused = {roi_id: refused.get(roi_id) or passing[roi_id] for roi_id in roi_ids
                      if roi_id in refused or roi_id in passing}
    if not has_rule:
        return None, chosen_refused
    return tuple(roi_id for roi_id in roi_ids if known.get(roi_id)), chosen_refused


# --- one model -------------------------------------------------------------------------


def _validation_checks(model: Model) -> list[Check]:
    """The fold warnings (calibration-set-model contract §7.4) as checks: the stored ones,
    and whether the folds split a sample by the labels of today."""
    from .modeling._service import fold_warning_text, samples_split_by_folds

    run = model.record
    codes = run.cv_spec.get("warnings") or ""
    if isinstance(codes, bytes):
        codes = codes.decode()
    codes = [code for code in (codes.split(",") if isinstance(codes, str) else codes)
             if code and code != "sample_split"]
    ws = model.project.workspace
    calibration_set = ws.calibration_sets[run.calibration_set_id]
    split = samples_split_by_folds(run.fit_specification, calibration_set.roi_ids, ws.rois)
    if split:
        codes.append("sample_split")
    checks = []
    for code, text in zip(codes, fold_warning_text(codes)):
        fix = None
        if code == "one_level_per_file":
            members = [ws.rois[roi_id] for roi_id in calibration_set.roi_ids if roi_id in ws.rois]
            labelled = bool(members) and all(roi.sample for roi in members)
            by_sample = run.fit_specification.group_by == "sample"
            if labelled and not by_sample:
                fix = Fix("fit_again", "Hold Out by Sample",
                          {"model_id": run.model_id, "group_by": "sample"})
            else:  # no labels, or held out by sample already: the labels need a look
                fix = Fix("edit_samples", "Set Sample Labels",
                          {"roi_ids": tuple(roi.roi_id for roi in members
                                            if by_sample or not roi.sample)})
        elif code == "sample_split":
            fix = Fix("fit_again", "Hold Out by Sample",
                      {"model_id": run.model_id, "group_by": "sample"})
        checks.append(Check(
            f"model.validation.{code}", "model", "attention",
            f"The cross-validation of '{model.name}' is likely optimistic: {text}.",
            roi_ids=() if code != "sample_split" else tuple(
                roi_id for roi_id in calibration_set.roi_ids
                if roi_id in ws.rois and ws.rois[roi_id].sample in split),
            model_id=run.model_id, fix=fix))
    return checks


def _calibration_set_checks(model: Model) -> list[Check]:
    """Whether the calibration set of ``model`` still equals the project's ROIs and values."""
    project, run = model.project, model.record
    ws = project.workspace
    calibration_set = ws.calibration_sets[run.calibration_set_id]
    refit = Fix("refit", "Fit Again", {"model_id": run.model_id})
    checks = []
    deleted = tuple(project.missing_rois(run.calibration_set_id))
    if deleted:
        checks.append(Check(
            "model.rois_deleted", "model", "attention",
            f"'{model.name}' was fitted with {len(deleted)} ROI(s) that were deleted since; "
            "it can predict but cannot be fitted again.", roi_ids=deleted,
            model_id=run.model_id))
    changed = tuple(roi_id for roi_id in model._changed_values(calibration_set)
                    if roi_id not in deleted)
    if changed:
        checks.append(Check(
            "model.values_changed", "model", "attention",
            f"{len(changed)} value(s) changed after '{model.name}' was fitted.",
            roi_ids=changed, model_id=run.model_id, fix=None if deleted else refit))
    added = tuple(roi.roi_id for roi in ws.rois.values()
                  if roi.role == "calibration" and roi.roi_id not in calibration_set.roi_ids
                  and (not calibration_set.target_id
                       or (roi.roi_id, calibration_set.target_id) in ws.target_assignments))
    if added:
        checks.append(Check(
            "model.rois_added", "model", "info",
            f"{len(added)} calibration ROI(s) with a value are not in '{model.name}'.",
            roi_ids=added, model_id=run.model_id,
            fix=Fix("fit", "Fit Model", {"target_id": calibration_set.target_id})))
    return checks


def _distance_check(model: Model) -> Check | None:
    """The share of calibration pixels above the DModX limit, with the datasets it comes from."""
    stored = _stored(model, "diagnostics", ("roi_share_above_dcrit", "roi_ids",
                                            "roi_score_pixels"))
    if "roi_share_above_dcrit" not in stored or "roi_ids" not in stored:
        return None
    shares = np.asarray(stored["roi_share_above_dcrit"], dtype=float).reshape(-1)
    roi_ids = [str(roi_id) for roi_id in np.asarray(stored["roi_ids"]).reshape(-1)]
    pixels = np.asarray(stored.get("roi_score_pixels", np.ones(len(shares))),
                        dtype=float).reshape(-1)
    if len(shares) != len(roi_ids) or len(pixels) != len(shares):
        return None
    # A share is over all of an ROI's drawn pixels; roi_score_pixels counts the kept ones
    # only, so the pixels the DModX exclusion removed are added back (per-ROI counts).
    excluded = _stored(model, "exclusion", ("roi_ids", "counts"))
    position = {roi_id: index for index, roi_id in enumerate(roi_ids)}
    pixels = pixels.copy()
    for roi_id, count in zip(np.asarray(excluded.get("roi_ids", [])).reshape(-1),
                             np.asarray(excluded.get("counts", [])).reshape(-1), strict=False):
        if str(roi_id) in position:
            pixels[position[str(roi_id)]] += float(count)
    if pixels.sum() <= 0:
        return None
    overall = float(np.sum(shares * pixels) / pixels.sum())
    run_id = model.record.model_id
    if overall <= DMODX_SHARE_ATTENTION:
        return Check("model.distance", "model", "ok",
                     f"{overall:.1%} of the calibration pixels of '{model.name}' are above "
                     f"the DModX limit ({figure_text(100 * DMODX_SHARE_EXPECTED)} % expected).".replace("%", " %", 1),
                     model_id=run_id)
    ws = model.project.workspace
    by_dataset: dict[str, list[int]] = {}
    for index, roi_id in enumerate(roi_ids):
        if roi_id in ws.rois:
            by_dataset.setdefault(ws.rois[roi_id].dataset_id, []).append(index)
    share_of = {dataset_id: float(np.sum(shares[rows] * pixels[rows]) / pixels[rows].sum())
                for dataset_id, rows in by_dataset.items()}
    worst = tuple(sorted((d for d, share in share_of.items() if share > overall),
                         key=lambda d: -share_of[d]))
    high = tuple(roi_id for roi_id, share in zip(roi_ids, shares)
                 if share > DMODX_SHARE_ATTENTION and roi_id in ws.rois)
    where = "" if not worst or len(worst) == len(share_of) else (
        f", mostly in {len(worst)} of {len(share_of)} datasets "
        f"(up to {max(share_of.values()):.0%})".replace("%", " %"))
    return Check(
        "model.distance", "model", "attention",
        f"{overall:.1%}".replace("%", " %") + f" of the calibration pixels of '{model.name}' "
        f"are above the DModX limit ({figure_text(100 * DMODX_SHARE_EXPECTED)} % expected){where}; "
        "the model does not describe them "
        "well.", roi_ids=high, dataset_ids=worst, model_id=run_id,
        fix=Fix("show_page", "Open Distance Page", {"model_id": run_id,
                                                    "page": "Distance"}))


def _components_check(model: Model) -> Check | None:
    """The number of components against the selection rules and the structure ceiling."""
    curve = _stored(model, "component_curve", None) or None
    chosen = model.record.hyperparameters.get("n_components")
    if not curve or chosen is None:
        return None
    chosen = int(chosen)
    suggestions = [int(value) for key, value in curve.items()
                   if key.startswith("suggested_") and np.ndim(value) == 0 and int(value) > 0]
    if not suggestions:
        return None
    agree = sum(1 for value in suggestions if value == chosen)
    ceiling = curve.get("structure_ceiling")
    run_id = model.record.model_id
    if ceiling is not None and np.ndim(ceiling) == 0 and 0 < int(ceiling) < chosen:
        return Check(
            "model.components", "model", "attention",
            f"'{model.name}' uses {chosen} components; components beyond {int(ceiling)} "
            "describe noise.", model_id=run_id,
            fix=Fix("show_page", "Open Components Page", {"model_id": run_id,
                                                          "page": "Components"}))
    counts = Counter(suggestions)
    usual, n_usual = counts.most_common(1)[0]
    supported = agree == n_usual  # the chosen number is the most suggested one (ties count)
    return Check(
        "model.components", "model", "ok" if supported else "info",
        f"'{model.name}' uses {chosen} components; {agree} of {len(suggestions)} selection "
        f"rules suggest {chosen}" + ("." if supported else f", most suggest {usual}."),
        model_id=run_id)


#: The first engiNIR whose score-variance cutoff is relative to the data (prediction-runtime
#: contract); before it, small-scale data lost real components to an absolute 1e-10.
RELATIVE_VARIANCE_CUTOFF_SINCE = (1, 9, 3)


def _version(text: str) -> tuple[int, ...] | None:
    """``"1.9.2"`` → ``(1, 9, 2)``; ``None`` for a version that does not start with numbers."""
    parts = []
    for part in str(text).split(".")[:3]:
        digits = "".join(itertools.takewhile(str.isdigit, part))
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) if parts else None


def _supported_components_check(model: Model) -> Check | None:
    """Components without score variance: more components than the data support.

    Their score variance is stored as NaN, which makes T² (and with it the
    prediction intervals) NaN for every pixel (prediction-runtime contract).
    A model fitted before engiNIR 1.9.3 may have lost real but small
    variances to the absolute cutoff of then: refit with the same components.
    Reads one attribute of the stored model, no array.
    """
    stored = _stored(model, "prediction_model", ("score_variances",))
    if "score_variances" not in stored:
        return None
    finite = np.isfinite(np.asarray(stored["score_variances"], dtype=float).reshape(-1))
    if finite.all():
        return None
    supported, chosen = int(np.argmin(finite)), int(finite.size)  # the leading ones count
    run_id = model.record.model_id
    fitted_with = _version((model.record.software or {}).get("enginir", ""))
    logger.debug("Model '{}' (engiNIR {}): {} of {} components have score variance",
                 model.name, fitted_with, supported, chosen)
    if fitted_with is None or fitted_with < RELATIVE_VARIANCE_CUTOFF_SINCE:
        return Check(
            "model.supported_components", "model", "attention",
            f"'{model.name}' has no T² and no prediction intervals: engiNIR before 1.9.3 "
            f"dropped the score variance of components {supported + 1} to {chosen} as too "
            "small for its fixed cutoff; a refit keeps a small variance.",
            model_id=run_id,
            fix=Fix("refit", f"Refit with {chosen} Components",
                    {"model_id": run_id, "n_components": chosen}))
    return Check(
        "model.supported_components", "model", "attention",
        f"'{model.name}' has {chosen} components, but its data support {supported}: the "
        "others have no variance, so T² and the prediction intervals are not available.",
        model_id=run_id,
        fix=None if supported < 1 else Fix(
            "refit", f"Refit with {supported} Components",
            {"model_id": run_id, "n_components": supported}))


#: ASTM E1655 §17.4: a model of three or fewer variables (components) needs at least
#: this many calibration samples, after the outliers are removed.
E1655_MINIMUM = 24


def e1655_minimum(n_components: int) -> int:
    """The calibration samples ASTM E1655 asks for a mean-centred model of ``n_components``:
    24 up to three (§17.4), 6 (A + 1) above (§17.5)."""
    return max(E1655_MINIMUM, 6 * (int(n_components) + 1))


def _calibration_size_check(model: Model) -> Check | None:
    """Fewer calibration samples than ASTM E1655 asks for the model's components (§17.4,
    §17.5; decided 2026-12-12). A sample is a sample label (:meth:`Project.set_sample`), or
    an ROI without one; never a pixel, since the pixels of a sample share its value
    (E1655 Note 22: enough degrees of freedom for the statistics). A designed calibration
    set can do with fewer (§17.6): the check is "attention", not "blocking"."""
    n_components = model.record.hyperparameters.get("n_components")
    if not isinstance(n_components, int) or isinstance(n_components, bool) or n_components < 1:
        return None
    ws = model.project.workspace
    calibration_set = ws.calibration_sets.get(model.record.calibration_set_id)
    if calibration_set is None:
        return None
    samples = {(roi.sample if (roi := ws.rois.get(roi_id)) is not None and roi.sample
                else roi_id) for roi_id in calibration_set.roi_ids}
    minimum = e1655_minimum(n_components)
    if len(samples) >= minimum:
        return None
    run_id = model.record.model_id
    supported = len(samples) // 6 - 1  # the most components 6 (A + 1) allows
    fix = None
    if len(samples) >= E1655_MINIMUM and 1 <= supported < n_components:
        fix = Fix("refit", f"Refit with {supported} Components",
                  {"model_id": run_id, "n_components": supported})
    logger.debug("Model '{}': {} calibration samples for {} components, E1655 asks {}",
                 model.name, len(samples), n_components, minimum)
    return Check(
        "model.calibration_size", "model", "attention",
        f"'{model.name}' has {n_components} component{'s' if n_components > 1 else ''} and "
        f"{len(samples)} calibration samples; ASTM E1655 asks at least {minimum}"
        + ("." if fix is not None else ": add samples."),
        model_id=run_id, fix=fix)


# --- helpers ---------------------------------------------------------------------------

#: Stored model results read for checks, by (project file, model, artifact).
#: A stored model never changes (headless-workflow contract, ids), so entries
#: stay valid; the viewer recomputes checks after every change.
_STORED: dict[tuple[str, str, str], dict[str, Any]] = {}


def _stored(model: Model, artifact: str, keys: tuple[str, ...] | None) -> dict[str, Any]:
    """The arrays ``keys`` (all with ``None``) of a stored model artifact, read once."""
    key = (str(model.project.path), model.record.model_id, artifact)
    if key not in _STORED:
        if artifact == "component_curve":
            _STORED[key] = dict(model.component_curve or {})
        else:
            values = model.diagnostics if keys is None else _diagnostics(model, keys, artifact)
            _STORED[key] = dict(values)
    return _STORED[key]


def _diagnostics(model: Model, keys: tuple[str, ...],
                 artifact: str = "diagnostics") -> dict[str, Any]:
    """Only ``keys`` of a model's ``artifact`` group (with its cross-validation outputs
    for the diagnostics).

    ``Model.diagnostics`` reads every array, including per-pixel scores;
    the checks need a few per-ROI ones.
    """
    import h5py

    found = {} if artifact != "diagnostics" else {
        key: value for key, value in model._stored_cv_outputs().items() if key in keys}

    from .io._hdf5_groups import read_mapping

    from .io import _file_access

    with _file_access.reading(model.project.path), h5py.File(model.project.path, "r") as handle:
        group = handle.get(f"models/{model.record.model_id}/artifact_refs/{artifact}")
        if isinstance(group, h5py.Group):
            # Short vectors (a model of 16 ROIs or fewer) are stored as attributes.
            found.update(read_mapping(group, keys=set(keys)))
    return found


def _targets_ready_to_fit(project: Project) -> list[str]:
    ws = project.workspace
    return [target_id for target_id in ws.targets
            if sum(1 for roi in ws.rois.values() if roi.role == "calibration"
                   and (roi.roi_id, target_id) in ws.target_assignments) >= 2]


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _count(value: int) -> str:
    """An integer with thin spaces between thousands (terminology contract, numbers)."""
    return f"{value:,}".replace(",", " ")


def _number(value: float) -> str:
    return f"{value:g}"


def _reason(check: Check) -> str:
    """The message of a check as a clause: no model name prefix, no final period."""
    text = check.message.rstrip(".")
    marker = "is likely optimistic: "
    return "the cross-validation " + marker + text.split(marker, 1)[1] if marker in text \
        else text[:1].lower() + text[1:]


def _sentence(clause: str) -> str:
    return clause[:1].upper() + clause[1:] + "."

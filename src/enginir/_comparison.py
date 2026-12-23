"""Two to five models of one target side by side, from what they store (diagnostics contract,
Compare). Nothing is ranked."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ._checks import log_and_raise
from ._guidance import _diagnostics, _stored
from .project import TargetDefinition

if TYPE_CHECKING:
    from ._workflow import Model

#: How many models a comparison holds.
MIN_MODELS, MAX_MODELS = 2, 5


@dataclass(frozen=True)
class ComparedModel:
    """What a comparison shows of one model; arrays are empty where the model stores none."""

    model_id: str
    name: str
    components: int
    #: RMSECV (per ROI) with 1, 2, ... components.
    rmsecv: np.ndarray
    wavelengths: np.ndarray
    #: Scaled coefficients (CoeffCS), one per wavelength.
    coef_cs: np.ndarray
    roi_ids: tuple[str, ...]
    #: Target values and cross-validated predictions of the ROIs.
    y_true: np.ndarray
    y_pred: np.ndarray
    wavelength_unit: str = "nm"


@dataclass(frozen=True)
class ModelComparison:
    """The models of :meth:`enginir.Project.compare_models` and what makes them differ."""

    target: TargetDefinition
    models: tuple[ComparedModel, ...]
    #: Why the figures of the models are not directly comparable; empty when they are.
    notes: tuple[str, ...]


def compare_models(models: Sequence[Model]) -> ModelComparison:
    """See :meth:`enginir.Project.compare_models`."""
    ids = [model.id for model in models]
    if not MIN_MODELS <= len(set(ids)) <= MAX_MODELS or len(set(ids)) != len(ids):
        log_and_raise("A comparison needs {} to {} different models, got {}", MIN_MODELS,
                      MAX_MODELS, len(set(ids)))
    targets = {model.target.target_id: model.target for model in models}
    if len(targets) > 1:
        log_and_raise("Only models of one target can be compared; these predict {}",
                      ", ".join(f"'{target.name}'" for target in targets.values()))
    compared = tuple(_compared(model) for model in models)
    return ModelComparison(next(iter(targets.values())), compared, tuple(_notes(models, compared)))


def _compared(model: Model) -> ComparedModel:
    cv = model._stored_cv_outputs()
    wavelengths = np.asarray(_diagnostics(model, ("wavelengths",), "prediction_model").get(
        "wavelengths", ()), dtype=np.float64).reshape(-1)
    coef_cs = np.asarray(_diagnostics(model, ("coef_cs",)).get("coef_cs", ()),
                         dtype=np.float64).reshape(-1)
    if wavelengths.size != coef_cs.size and wavelengths.size:
        wavelengths = model.recipe.output_wavelengths(wavelengths)
    curve = _stored(model, "component_curve", None)
    return ComparedModel(
        model.id, model.name, int(model.record.hyperparameters.get("n_components", 0)),
        np.asarray(curve.get("rmsecv", ()), dtype=np.float64).reshape(-1),
        wavelengths if wavelengths.size == coef_cs.size else np.arange(coef_cs.size, dtype=float),
        coef_cs, tuple(str(roi_id) for roi_id in np.asarray(cv["roi_ids"]).reshape(-1)),
        np.asarray(cv["y_true_roi"], dtype=np.float64).reshape(-1),
        np.asarray(cv["y_pred_roi"], dtype=np.float64).reshape(-1),
        model.input_contract.wavelength_unit if wavelengths.size == coef_cs.size
        else "band_index")


def _notes(models: Sequence[Model], compared: Sequence[ComparedModel]) -> list[str]:
    """What the models do not have in common, as sentences."""
    notes = []
    first = compared[0]
    sets = [frozenset(model.roi_ids) for model in compared]
    if len(set(sets)) > 1:
        shared = len(frozenset.intersection(*sets))
        notes.append("The models are fitted with different ROIs: "
                     + ", ".join(f"'{model.name}' {len(rois)}" for model, rois
                                 in zip(compared, sets, strict=True))
                     + f"; {shared} are in all of them.")
    values = [dict(zip(model.roi_ids, model.y_true, strict=True)) for model in compared]
    changed = {roi_id for other in values[1:] for roi_id in other.keys() & values[0].keys()
               if other[roi_id] != values[0][roi_id]}
    if changed:
        notes.append(f"{len(changed)} ROI(s) had other target values when a model was fitted.")
    specs = [model.record.fit_specification for model in models]
    if len({(spec.fold_rule, spec.n_folds, spec.group_by) for spec in specs}) > 1 or any(
            model.roi_ids == first.roi_ids and spec.groups != specs[0].groups
            for model, spec in zip(compared, specs, strict=True)):
        notes.append("The models are cross-validated with different folds; their errors are not "
                     "directly comparable.")
    return notes


__all__ = ["MAX_MODELS", "MIN_MODELS", "ComparedModel", "ModelComparison", "compare_models"]

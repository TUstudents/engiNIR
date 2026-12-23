"""The folds of a cross-validation as sums, for models whose targets are one value per ROI."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..models import PLSRegression
from ..models._gram import GramStats
from ..preprocessing import PreprocessingRecipe
from ..preprocessing._pipeline import make_model_pipeline, transform_preprocessing_steps
from . import _gram_fit
from ._cancel import stop_if_cancelled


@dataclass(frozen=True)
class FoldSums:
    """One fold: the sums its model is fitted on, and the mean spectra of its held-out ROIs."""

    stats: GramStats
    train_blocks: np.ndarray
    test_rois: np.ndarray
    test_means: np.ndarray


def fold_sums(X: np.ndarray, Y: np.ndarray, *, recipe: PreprocessingRecipe,
              wavelengths: np.ndarray, signal_unit: str, splitter: Any, cv_groups: np.ndarray,
              lay: _gram_fit.Layout) -> tuple[list[FoldSums], dict[str, Any]]:
    """The folds of ``splitter`` and the cross-validation scheme.

    ``X`` are the preprocessed spectra, or for MSC and EMSC the spectra before them: these are
    fitted on the calibration pixels of each fold, so every fold has sums of its own.
    """
    folds, scheme = _gram_fit.folds(splitter, cv_groups, lay)
    if not recipe.requires_fitting:
        stats = _gram_fit.build_stats(X, Y, lay)
        means, _values = stats.roi_means()
        return [FoldSums(stats, fold.train_blocks, fold.test_rois, means[fold.test_rois])
                for fold in folds], scheme
    result = []
    for fold in folds:
        stop_if_cancelled("the cross-validation")
        train = np.isin(lay.block_of_row, fold.train_blocks)
        pipeline = make_model_pipeline(recipe=recipe, wavelengths=wavelengths,
                                       estimator=PLSRegression(n_components=1),
                                       signal_unit=signal_unit)
        pipeline[:-1].fit(X[train])
        stats = _gram_fit.build_stats(
            transform_preprocessing_steps(X, pipeline.steps[:-1]), Y, lay)
        means, _values = stats.roi_means()
        # Only what a fold needs: its calibration part as one block.
        result.append(FoldSums(stats, fold.train_blocks, fold.test_rois, means[fold.test_rois]))
    return result, scheme


def held_out(folds: list[FoldSums], make: Callable[[], PLSRegression], n_rois: int
             ) -> tuple[np.ndarray, list[PLSRegression]]:
    """Every ROI predicted by the model of its fold with 1, 2, ... components, shape
    ``(n_rois, n_targets, n_components)``, and the models."""
    predictions: np.ndarray | None = None
    models = []
    for fold in folds:
        stop_if_cancelled("the cross-validation")
        model = make().fit_stats(fold.stats, fold.train_blocks, single_target=False)
        found = model.predict_components(fold.test_means)
        if predictions is None:
            predictions = np.empty((n_rois, *found.shape[1:]))
        predictions[fold.test_rois] = found
        models.append(model)
    return (np.empty((n_rois, 0, 0)) if predictions is None else predictions), models


__all__ = ["FoldSums", "fold_sums", "held_out"]

"""Band proposal by forward interval PLS with nested validation (headless contract).

:func:`propose_bands` prepares the calibration data like a fit (input contract,
pixel subsample, fold groups) and searches for band ranges on the recipe's axis
after Savitzky-Golay: forward selection of contiguous intervals, the number
of components of every candidate chosen by the component rule, stopped by
the one-SE idea. The whole search is repeated inside every outer fold to
estimate the error of the procedure (``nested_rmsecv``). Nothing is stored.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from sklearn.model_selection import LeaveOneGroupOut

from .._checks import check_integer, log_and_raise
from ..errors import CancelledError
from .._logging import get_logger
from ..preprocessing import PreprocessingRecipe
from ..preprocessing._pipeline import apply_preprocessing_recipe, transform_preprocessing_steps
from ..project import (
    ReferenceCorrection,
    DatasetRecord,
    CalibrationSet,
    InputContract,
    TargetAssignment,
    TrainingROI,
)
from ..project._fit_spec import FitSpec
from ..models._gram import GramStats
from ..validation import choose_components
from ..validation.cross_val import _rest_of
from . import _gram_fit
from ._components import component_predictions, default_max, rank_limit
from ._service import (
    _CURVE_ESTIMATORS,
    _model_type,
    _plan_training,
    _input_contract_matrix,
    _splitter,
    _with_default_scaling,
)

logger = get_logger(__name__)

_EPS = 1e-10
_WORKING_DTYPE = np.float32
_FOLD_CACHE_BYTES = 64 * 1024**2  # per search, at most one outer and one inner search live


@dataclass(frozen=True)
class BandStep:
    """One step of the forward search: the intervals chosen so far and their RMSECV."""

    intervals: tuple[int, ...]
    rmsecv: float
    rmsecv_se: float
    n_components: int  # 0 for step 0, the mean predictor


@dataclass(frozen=True)
class BandProposal:
    """The result of :func:`propose_bands` (not stored in the project).

    Attributes
    ----------
    ranges:
        Proposed keep ranges ``(low, high)`` on the recipe's axis after
        Savitzky-Golay, ready for ``PreprocessingRecipe(bands_keep=...)``.
    steps:
        The forward search on all ROIs, step 0 (the mean predictor) first.
    intervals:
        ``(low, high)`` of every interval the axis was split into.
    nested_rmsecv:
        RMSECV of the whole procedure, the search repeated inside every outer
        fold (selection included).
    all_bands_rmsecv:
        RMSECV of the recipe with every band (same folds, rule, no exclusion).
    n_components:
        Components chosen at the last step (for a fit with ``ranges``).
    """

    ranges: tuple[tuple[float, float], ...]
    steps: tuple[BandStep, ...]
    intervals: tuple[tuple[float, float], ...]
    nested_rmsecv: float
    all_bands_rmsecv: float
    n_components: int


# -- the search on one set of ROIs ---------------------------------------------


@dataclass
class _Replay:
    """Keep the shared spectra and fitted transformers when transformed rows won't fit."""

    source: np.ndarray
    steps: list[tuple[str, Any]]

    def apply(self, rows: np.ndarray) -> np.ndarray:
        return transform_preprocessing_steps(self.source[rows], self.steps)


@dataclass
class _Folds:
    """Keep only held-out indices and the spectra that depend on a particular fold."""

    test: list[np.ndarray]
    X_all: np.ndarray
    transformed: list[tuple[np.ndarray, np.ndarray] | _Replay]  # MSC/EMSC only

    def split(self) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
        for i, test in enumerate(self.test):
            yield i, _rest_of(test, self.X_all.shape[0]), test

    def selected(self, i: int, train: np.ndarray, test: np.ndarray, columns: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray]:
        if self.transformed:
            fold = self.transformed[i]
            if isinstance(fold, _Replay):
                return fold.apply(train)[:, columns], fold.apply(test)[:, columns]
            block, held = fold
            return block[:, columns], held[:, columns]
        return self.X_all[np.ix_(train, columns)], self.X_all[np.ix_(test, columns)]

    def inner_spectra(self, i: int, train: np.ndarray) -> np.ndarray | None:
        """Reuse the outer fit on the complete calibration part of an inner search."""
        if not self.transformed:
            return None
        fold = self.transformed[i]
        return fold.apply(train) if isinstance(fold, _Replay) else fold[0]


def _split(splitter: Any, groups: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    folds = LeaveOneGroupOut() if isinstance(splitter, str) else splitter
    yield from folds.split(np.empty((groups.size, 0), dtype=np.float32), None, groups)


def _preprocessed_folds(X: np.ndarray, splits: Iterator[tuple[np.ndarray, np.ndarray]],
                        recipe: PreprocessingRecipe, wavelengths: np.ndarray,
                        signal_unit: str | None, X_all: np.ndarray | None = None) -> _Folds:
    """Stateless recipes were applied on read. Fit MSC/EMSC once per calibration part."""
    if not recipe.requires_fitting:
        return _Folds([test for _train, test in splits], X, [])
    tests = []
    transformed: list[tuple[np.ndarray, np.ndarray] | _Replay] = []
    remaining = _FOLD_CACHE_BYTES
    for train, test in splits:
        steps = recipe.build_steps(wavelengths, signal_unit=signal_unit)
        block = np.asarray(X[train], dtype=_WORKING_DTYPE)
        for _name, step in steps:
            transformer: Any = step
            block = np.asarray(transformer.fit_transform(block), dtype=_WORKING_DTYPE)
        tests.append(test)
        # A cropped derivative can still hold its full input-width buffer.
        if X.nbytes <= remaining:
            transformed.append((block, transform_preprocessing_steps(X[test], steps)))
            remaining -= X.nbytes
        else:
            transformed.append(_Replay(X, steps))
        del block
    # For inner searches the fit on all calibration rows is already the outer fold's fit.
    if X_all is None:
        X_all = apply_preprocessing_recipe(X, recipe=recipe, wavelengths=wavelengths,
                                           signal_unit=signal_unit)
    return _Folds(tests, X_all, transformed)


def _roi_means(values: np.ndarray, roi_index: np.ndarray, n_rois: int) -> np.ndarray:
    counts = np.bincount(roi_index, minlength=n_rois).astype(np.float64)
    if values.ndim == 1:
        return np.bincount(roi_index, weights=values, minlength=n_rois) / counts
    return np.stack([np.bincount(roi_index, weights=values[:, c], minlength=n_rois) / counts
                     for c in range(values.shape[1])], axis=1)


def _curve_values(oof: np.ndarray, y: np.ndarray, roi_index: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ROI-level (RMSECV, SE, PRESS) over the columns of ``oof`` (contract §7.4)."""
    n_rois = int(roi_index.max()) + 1
    y_roi = _roi_means(y, roi_index, n_rois)
    errors = _roi_means(oof, roi_index, n_rois) - y_roi[:, np.newaxis]
    press = (errors ** 2).sum(axis=0)
    rmsecv = np.sqrt(press / n_rois)
    spread = np.std(errors ** 2, axis=0, ddof=1) if n_rois > 1 else np.zeros_like(press)
    se = np.zeros_like(rmsecv)
    ok = rmsecv >= _EPS
    se[ok] = spread[ok] / (2.0 * rmsecv[ok] * np.sqrt(n_rois))
    return rmsecv, se, press


@dataclass
class _Search:
    """The search problem on one set of ROIs (all, or an outer calibration part)."""

    folds: _Folds
    y: np.ndarray
    roi_index: np.ndarray            # ROI position of every row, 0 … R − 1
    n_groups: int
    model_type: str
    params: dict[str, Any]           # estimator parameters without n_components
    rule: str
    a_max: int | None                # fit_spec components max, or None
    fixed: int | None                # a given number of components (rule "fixed")
    tick: Callable[[], None]

    def baseline(self) -> BandStep:
        """The step without bands: the cross-validated mean of y."""
        oof = np.empty(self.y.size)
        for _i, train, test in self.folds.split():
            oof[test] = self.y[train].mean()
        rmsecv, se, _press = _curve_values(oof[:, None], self.y, self.roi_index)
        return BandStep((), float(rmsecv[0]), float(se[0]), 0)

    def evaluate(self, columns: np.ndarray) -> tuple[float, float, int]:
        """RMSECV, SE and number of components of a candidate (its band columns)."""
        self.tick()
        sizes = [self.y.size - t.size for t in self.folds.test] + [self.y.size]
        limit = rank_limit(sizes, columns.size)
        if self.fixed is not None:
            a_max = min(self.fixed, limit)
        else:
            a_max = min(self.a_max or default_max(0, self.n_groups, limit), limit)
        estimator = _CURVE_ESTIMATORS[self.model_type]
        oof = np.empty((self.y.size, a_max))
        for i, train, test in self.folds.split():
            X_train, X_test = self.folds.selected(i, train, test, columns)
            model = estimator(n_components=a_max, **self.params).fit(X_train, self.y[train])
            oof[test] = model.predict_components(X_test)
        rmsecv, se, press = _curve_values(oof, self.y, self.roi_index)
        if self.fixed is not None:
            return float(rmsecv[-1]), float(se[-1]), a_max
        X_selected = self.folds.X_all[:, columns]
        full = estimator(n_components=a_max, **self.params).fit(X_selected, self.y)
        fitted = full.predict_components(X_selected)
        n_rois = int(self.roi_index.max()) + 1
        y_roi = _roi_means(self.y, self.roi_index, n_rois)
        rss_roi = ((_roi_means(fitted, self.roi_index, n_rois) - y_roi[:, None]) ** 2).sum(axis=0)
        ss = float(((y_roi - y_roi.mean()) ** 2).sum())
        previous = np.concatenate([[ss], rss_roi[:-1]])
        with np.errstate(divide="ignore", invalid="ignore"):
            q2 = np.where(previous > _EPS, 1.0 - press / previous, np.nan)
        chosen = choose_components({"rmsecv": rmsecv, "press": press, "rmsecv_se": se,
                                    "q2": q2}, self.rule, n_samples=self.n_groups)
        return float(rmsecv[chosen - 1]), float(se[chosen - 1]), chosen


def _curve_values_roi(predicted: np.ndarray, y_roi: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """:func:`_curve_values` from ROI predictions (R, A) and ROI values (R,)."""
    errors = predicted - y_roi[:, np.newaxis]
    n_rois = y_roi.size
    press = (errors ** 2).sum(axis=0)
    rmsecv = np.sqrt(press / n_rois)
    spread = np.std(errors ** 2, axis=0, ddof=1) if n_rois > 1 else np.zeros_like(press)
    se = np.zeros_like(rmsecv)
    ok = rmsecv >= _EPS
    se[ok] = spread[ok] / (2.0 * rmsecv[ok] * np.sqrt(n_rois))
    return rmsecv, se, press


@dataclass
class _StatsSearch:
    """:class:`_Search` on sufficient statistics.

    A candidate is a column selection of the block sums; held-out ROIs are
    predicted from their mean spectra. No pass over the pixels.
    """

    stats: GramStats
    blocks: np.ndarray               # the blocks (fold groups) of this search
    rois: np.ndarray                 # ROI positions of this search
    folds: list[tuple[np.ndarray, np.ndarray]]   # (calibration blocks, held-out ROI positions)
    n_groups: int
    model_type: str
    params: dict[str, Any]
    rule: str
    a_max: int | None
    fixed: int | None
    tick: Callable[[], None]

    def _n(self, blocks: np.ndarray) -> int:
        return int(self.stats.n[blocks].sum())

    def _mean_y(self, blocks: np.ndarray) -> float:
        return float(self.stats.sy[blocks, 0].sum() / self.stats.n[blocks].sum()
                     + self.stats.shift_y[0])

    def _model(self, n_components: int, blocks: np.ndarray, columns: np.ndarray) -> Any:
        model = _CURVE_ESTIMATORS[self.model_type](n_components=n_components, **self.params)
        return model.fit_stats(self.stats, blocks, single_target=True, columns=columns)

    def baseline(self) -> BandStep:
        """The step without bands: the cross-validated mean of y."""
        _x, y_roi = self.stats.roi_means()
        predicted = np.empty(self.stats.roi_n.size)
        for train, test in self.folds:
            predicted[test] = self._mean_y(train)
        rmsecv, se, _press = _curve_values_roi(predicted[self.rois, None], y_roi[self.rois, 0])
        return BandStep((), float(rmsecv[0]), float(se[0]), 0)

    def evaluate(self, columns: np.ndarray) -> tuple[float, float, int]:
        """RMSECV, SE and number of components of a candidate (its band columns)."""
        self.tick()
        sizes = [self._n(train) for train, _test in self.folds] + [self._n(self.blocks)]
        limit = rank_limit(sizes, columns.size)
        if self.fixed is not None:
            a_max = min(self.fixed, limit)
        else:
            a_max = min(self.a_max or default_max(0, self.n_groups, limit), limit)
        roi_x, roi_y = self.stats.roi_means(columns)
        y_roi = roi_y[self.rois, 0]
        oof = np.empty((self.stats.roi_n.size, a_max))
        for train, test in self.folds:
            oof[test] = component_predictions(self._model(a_max, train, columns), roi_x[test])
        rmsecv, se, press = _curve_values_roi(oof[self.rois], y_roi)
        if self.fixed is not None:
            return float(rmsecv[-1]), float(se[-1]), a_max
        full = self._model(a_max, self.blocks, columns)
        fitted = component_predictions(full, roi_x[self.rois])
        rss_roi = ((fitted - y_roi[:, None]) ** 2).sum(axis=0)
        ss = float(((y_roi - y_roi.mean()) ** 2).sum())
        previous = np.concatenate([[ss], rss_roi[:-1]])
        with np.errstate(divide="ignore", invalid="ignore"):
            q2 = np.where(previous > _EPS, 1.0 - press / previous, np.nan)
        chosen = choose_components({"rmsecv": rmsecv, "press": press, "rmsecv_se": se,
                                    "q2": q2}, self.rule, n_samples=self.n_groups)
        return float(rmsecv[chosen - 1]), float(se[chosen - 1]), chosen


def _forward(search: Any, intervals: list[np.ndarray], max_steps: int
             ) -> list[BandStep]:
    """Forward selection of intervals, stopped by the one-SE idea (headless contract)."""
    steps = [search.baseline()]
    chosen: list[int] = []
    while len(chosen) < max_steps and len(chosen) < len(intervals):
        best: tuple[float, float, int, int] | None = None
        for index in range(len(intervals)):
            if index in chosen:
                continue
            columns = np.sort(np.concatenate([intervals[i] for i in [*chosen, index]]))
            rmsecv, se, a = search.evaluate(columns)
            if best is None or rmsecv < best[0]:  # ties keep the lower index
                best = (rmsecv, se, a, index)
        if best is None:
            break
        current = steps[-1]
        if best[0] >= current.rmsecv - current.rmsecv_se:
            break
        chosen.append(best[3])
        steps.append(BandStep(tuple(sorted(chosen)), best[0], best[1], best[2]))
    return steps


def _ranges(chosen: tuple[int, ...], intervals: list[np.ndarray], axis: np.ndarray
            ) -> tuple[tuple[float, float], ...]:
    """Merge adjacent chosen intervals into ``[first band, last band]`` ranges."""
    ranges: list[tuple[float, float]] = []
    run: list[int] = []
    for index in sorted(chosen):
        if run and index != run[-1] + 1:
            ranges.append((float(axis[intervals[run[0]][0]]), float(axis[intervals[run[-1]][-1]])))
            run = []
        run.append(index)
    if run:
        ranges.append((float(axis[intervals[run[0]][0]]), float(axis[intervals[run[-1]][-1]])))
    return tuple(ranges)


# -- the public function ----------------------------------------------------------


def propose_bands(
    *,
    project_path: str,
    calibration_set: CalibrationSet,
    datasets: dict[str, DatasetRecord],
    reference_corrections: dict[str, ReferenceCorrection],
    rois: dict[str, TrainingROI],
    target_assignments: dict[tuple[str, str], TargetAssignment],
    recipes: dict[str, dict[str, Any]],
    input_contracts: dict[str, InputContract],
    input_contract_id: str,
    model_type: str = "PLS",
    hyperparameters: dict[str, Any] | None = None,
    n_intervals: int = 20,
    max_steps: int | None = None,
    fit_spec: FitSpec | Mapping[str, Any] | None = None,
    progress: Callable[[int, int], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> BandProposal:
    """Propose band ranges by forward interval PLS with nested validation.

    The search uses the calibration set's recipe without its band selection, the
    fit specification's folds, fold groups, pixel subsample and component rule
    (``headless-workflow-contract_v3.md``, Band proposal). ``progress(done,
    total)`` counts candidate evaluations (``total`` is an upper bound);
    ``cancel()`` returning ``True`` raises :class:`CancelledError`.

    Raises
    ------
    ValueError
        If there are fewer than 3 fold groups, ``n_intervals`` is not between
        2 and the band count, or the inputs are inconsistent.

    Parameters
    ----------
    project_path:
        The project file, for the spectra.
    calibration_set, input_contract_id:
        The ROIs, target and recipe, and the signal to work in.
    datasets, reference_corrections, rois, target_assignments, recipes, input_contracts:
        The project's objects by id.
    model_type, hyperparameters, fit_spec:
        As for a fit.
    n_intervals, max_steps:
        Number of equal intervals, and of steps at most.
    """
    model_type = _model_type(model_type)
    params = _with_default_scaling(model_type, dict(hyperparameters or {}))
    plan = _plan_training(
        calibration_set=calibration_set, datasets=datasets, reference_corrections=reference_corrections,
        rois=rois, target_assignments=target_assignments, recipes=recipes,
        input_contracts=input_contracts, input_contract_id=input_contract_id, cv=None, fit_spec=fit_spec)
    spec = plan.spec
    if plan.n_fold_groups < 3:
        log_and_raise("Proposing bands needs at least 3 fold groups (nested validation), got {}",
                      plan.n_fold_groups)
    recipe = replace(plan.recipe, bands_keep=(), bands_exclude=())
    on_statistics = _gram_fit.fits_on_statistics(recipe)
    wavelengths = np.asarray(plan.wavelengths, dtype=np.float64)
    axis = recipe.output_wavelengths(wavelengths)
    n_intervals = check_integer(n_intervals, "n_intervals", minimum=2)
    if n_intervals > axis.size:
        log_and_raise("n_intervals={} exceeds the {} bands after Savitzky-Golay", n_intervals,
                      axis.size)
    max_steps = n_intervals if max_steps is None else check_integer(max_steps, "max_steps",
                                                                    minimum=1)
    intervals = np.array_split(np.arange(axis.size), n_intervals)
    requested = params.pop("n_components", "auto")
    fixed = None
    if spec.components_rule == "fixed" and not isinstance(requested, str):
        fixed = check_integer(requested, "n_components", minimum=1)
    rule = "one_se" if spec.components_rule == "fixed" else spec.components_rule
    signal_unit = plan.input_contract.required_signal_unit
    data, X, _checksum = _input_contract_matrix(
        project_path, replace(plan, recipe=recipe), target_assignments, datasets, reference_corrections)
    y = np.asarray(data.y, dtype=np.float64)
    groups, roi_index = plan.cv_groups, plan.roi_index
    del data, plan
    per_search = sum(n_intervals - s for s in range(min(max_steps, n_intervals)))
    done = [0]
    if fixed is not None and fixed > axis.size:
        logger.warning("n_components={} is capped at the band count of each candidate", fixed)

    def tick() -> None:
        if cancel is not None and cancel():
            raise CancelledError("Band proposal canceled")
        done[0] += 1
        if progress is not None:
            progress(done[0], total)

    if on_statistics:  # X holds the preprocessed spectra (all bands after Savitzky-Golay)
        lay = _gram_fit.layout(roi_index, groups)
        stats = _gram_fit.build_stats(X, y, lay)
        del X, y, groups, roi_index, lay  # the entire nested search works on statistics

        def stats_search_on(blocks: np.ndarray) -> _StatsSearch:
            # Round-robin and leave-one-group-out only need one row per fold group.
            # GroupKFold also needs each group's actual number of pixels.
            labels = (np.repeat(blocks, stats.n[blocks].astype(np.intp))
                      if spec.fold_rule == "group_kfold" else blocks)
            folds = []
            for _train, test in _split(_splitter(spec, blocks.size), labels):
                held_blocks = np.unique(labels[test])
                train_blocks = np.setdiff1d(blocks, held_blocks, assume_unique=True)
                test_rois = np.flatnonzero(np.isin(stats.roi_block, held_blocks))
                folds.append((train_blocks, test_rois))
            rois = np.flatnonzero(np.isin(stats.roi_block, blocks))
            return _StatsSearch(stats, blocks, rois, folds, blocks.size, model_type,
                                params, rule, spec.components_max, fixed, tick)

        whole = stats_search_on(np.arange(stats.n_blocks))
        total = per_search * (len(whole.folds) + 1) + 1
        all_rmsecv, _se, _a = whole.evaluate(np.arange(axis.size))
        steps = _forward(whole, intervals, max_steps)
        held_out_roi = np.empty(stats.roi_n.size)
        for train_blocks, test_rois in whole.folds:
            last = _forward(stats_search_on(train_blocks), intervals, max_steps)[-1]
            if not last.intervals:  # no interval beat the mean: predict the calibration mean
                held_out_roi[test_rois] = whole._mean_y(train_blocks)
                continue
            columns = np.sort(np.concatenate([intervals[i] for i in last.intervals]))
            model = whole._model(last.n_components, train_blocks, columns)
            roi_x, _roi_y = stats.roi_means(columns)
            held_out_roi[test_rois] = np.asarray(model.predict(roi_x[test_rois])).reshape(-1)
        nested, _nested_se, _press = _curve_values_roi(held_out_roi[:, None],
                                                       stats.roi_means()[1][:, 0])
        return _proposal(calibration_set, steps, intervals, axis, nested, all_rmsecv)

    def search_on(rows: np.ndarray | slice, X_all: np.ndarray | None = None) -> _Search:
        sub_groups = groups[rows]
        n_groups = int(np.unique(sub_groups).size)
        _positions, sub_roi = np.unique(roi_index[rows], return_inverse=True)
        folds = _preprocessed_folds(
            X[rows], _split(_splitter(spec, n_groups), sub_groups), recipe,
            wavelengths, signal_unit, X_all)
        return _Search(folds, y[rows], sub_roi, n_groups, model_type, params, rule,
                       spec.components_max, fixed, tick)

    everything = search_on(slice(None))
    outer = everything.folds
    total = per_search * (len(outer.test) + 1) + 1
    all_rmsecv, _se, _a = everything.evaluate(np.arange(axis.size))
    steps = _forward(everything, intervals, max_steps)

    # Nested: the whole search inside every outer fold, judged on its held-out ROIs.
    held_out = np.empty(y.size)
    estimator = _CURVE_ESTIMATORS[model_type]
    for i, train, test in outer.split():
        inner = _forward(search_on(train, outer.inner_spectra(i, train)), intervals, max_steps)
        last = inner[-1]
        if not last.intervals:  # no interval beat the mean: predict the calibration mean
            held_out[test] = y[train].mean()
            continue
        columns = np.sort(np.concatenate([intervals[i] for i in last.intervals]))
        X_train, X_test = outer.selected(i, train, test, columns)
        model = estimator(n_components=last.n_components, **params).fit(X_train, y[train])
        held_out[test] = np.asarray(model.predict(X_test)).reshape(-1)
    nested, _nested_se, _press = _curve_values(held_out[:, None], y, roi_index)
    return _proposal(calibration_set, steps, intervals, axis, nested, all_rmsecv)


def _proposal(calibration_set: CalibrationSet, steps: list[BandStep], intervals: list[np.ndarray],
              axis: np.ndarray, nested: np.ndarray, all_rmsecv: float) -> BandProposal:
    proposal = BandProposal(
        ranges=_ranges(steps[-1].intervals, intervals, axis),
        steps=tuple(steps),
        intervals=tuple((float(axis[i[0]]), float(axis[i[-1]])) for i in intervals),
        nested_rmsecv=float(nested[0]),
        all_bands_rmsecv=float(all_rmsecv),
        n_components=steps[-1].n_components,
    )
    logger.info("Band proposal for calibration set '{}': ranges {}, RMSECV (per ROI) {:.4g} "
                "after {} step(s), nested RMSECV (per ROI) {:.4g}, all bands {:.4g}",
                calibration_set.calibration_set_id, list(proposal.ranges), steps[-1].rmsecv,
                len(steps) - 1, proposal.nested_rmsecv, proposal.all_bands_rmsecv)
    return proposal


__all__ = ["BandProposal", "BandStep", "propose_bands"]

"""Is a model more than chance? Permutation test, CV-ANOVA and jack-knife (model-run
contract §10).

All of them count samples (fold groups), never pixels: the pixels of a sample share its target
value, so counting them would make every model look significant. Nothing is stored.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import f as f_distribution
from scipy.stats import t as t_distribution

from .._checks import check_integer, log_and_raise
from .._logging import get_logger
from ..models import PCR, PLSRegression
from ..project import ModelRecord, CalibrationSet
from . import _gram_fit, _service
from ._cancel import cancellable, stop_if_cancelled
from ._folds import FoldSums, fold_sums, held_out

logger = get_logger(__name__)


@dataclass(frozen=True)
class CvAnova:
    """CV-ANOVA (Eriksson, Trygg, Wold 2008): is the cross-validated error smaller than the
    spread of the values by more than chance?

    ``F = ((SS - PRESS) / 2A) / (PRESS / (N - 1 - 2A))`` with ``n_samples`` = N samples and A
    components; SIMCA counts two degrees of freedom per component. ``f`` and ``p`` are NaN with
    too few samples for the components.
    """

    n_samples: int
    n_components: int
    ss_total: float
    ss_residual: float
    df_regression: int
    df_residual: int
    f: float
    p: float

    @property
    def ss_regression(self) -> float:
        """What cross-validation explains of the spread."""
        return self.ss_total - self.ss_residual


@dataclass(frozen=True)
class PermutationTest:
    """Models of target values exchanged between the samples, against the real one.

    Attributes
    ----------
    r2, q2:
        R²Y and Q² of the model, per ROI; for a PLS-DA over all classes.
    permuted_r2, permuted_q2, correlation:
        The same for every permutation, and how much its values still resemble the real ones
        (absolute correlation).
    p:
        ``(1 + permutations with a Q² as high as the model's) / (1 + permutations)``.
    r2_intercept, q2_intercept:
        The lines from the permutations to the model at correlation 0, as in SIMCA's plot;
        Q² should be below 0.05.
    """

    r2: float
    q2: float
    permuted_r2: np.ndarray
    permuted_q2: np.ndarray
    correlation: np.ndarray
    p: float
    r2_intercept: float
    q2_intercept: float


@dataclass(frozen=True)
class JackKnife:
    """How much the coefficients and VIP change when a fold is left out (Efron and Gong 1983).

    ``coef_cs`` and ``vip`` are those of the model, ``*_se`` their standard errors over the
    ``n_folds`` models of the cross-validation, ``*_half`` the half-widths of the intervals at
    ``level``. ``vip*`` are ``None`` for a PCR. A band whose interval contains zero has no
    proven influence.
    """

    wavelengths: np.ndarray
    coef_cs: np.ndarray
    coef_se: np.ndarray
    coef_half: np.ndarray
    vip: np.ndarray | None
    vip_se: np.ndarray | None
    vip_half: np.ndarray | None
    n_folds: int
    level: float
    wavelength_unit: str = "nm"


def cv_anova(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray, n_components: int
             ) -> CvAnova:
    """CV-ANOVA from the target values and cross-validated predictions per ROI; the ROIs of
    a sample (fold group) with one value count as one, by their means."""
    groups = _units(groups, np.asarray(y_true, dtype=np.float64)[:, None])
    counts = np.bincount(groups).astype(np.float64)
    true, pred = (np.bincount(groups, weights=np.asarray(v, dtype=np.float64)) / counts
                  for v in (y_true, y_pred))
    total = float(((true - true.mean()) ** 2).sum())
    press = float(((true - pred) ** 2).sum())
    df_regression, df_residual = 2 * n_components, len(true) - 1 - 2 * n_components
    f = p = float("nan")
    if df_residual >= 1 and press > 0:
        f = max(total - press, 0.0) / df_regression / (press / df_residual)
        p = float(f_distribution.sf(f, df_regression, df_residual))
    else:
        logger.warning("CV-ANOVA needs more than {} samples for {} components, got {}",
                       2 * n_components + 1, n_components, len(true))
    return CvAnova(len(true), n_components, total, press, df_regression, df_residual, f, p)


def _units(groups: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The observation each ROI belongs to: the ROIs of one sample (fold group) with the same
    value are one. A sample measured in several states, such as a tablet after each printed
    layer, has one observation per state."""
    rows = np.column_stack([np.unique(np.asarray(groups), return_inverse=True)[1], values])
    return np.unique(rows, axis=0, return_inverse=True)[1].reshape(-1)


@dataclass
class _Inputs:
    folds: list[FoldSums]
    whole: FoldSums
    #: One value (or 0/1 per class) per ROI, and each ROI's fold group.
    values: np.ndarray
    groups: np.ndarray
    make: Callable[[], Any]
    n_components: int


def _inputs(*, project_path: str, run: ModelRecord, calibration_set: CalibrationSet, datasets: dict[str, Any],
            reference_corrections: dict[str, Any], rois: dict[str, Any],
            target_assignments: dict[tuple[str, str], Any], recipes: dict[str, Any],
            input_contracts: dict[str, Any]) -> _Inputs:
    if run.model_type == "PCA":
        log_and_raise("A PCA has no target values to test")
    plan = _service._plan_training(
        calibration_set=calibration_set, datasets=datasets, reference_corrections=reference_corrections,
        rois=rois, target_assignments=target_assignments, recipes=recipes,
        input_contracts=input_contracts, input_contract_id=run.input_contract_id, cv=None,
        fit_spec=run.fit_specification)
    data, X, _checksum = _service._input_contract_matrix(
        project_path, plan, target_assignments, datasets, reference_corrections,
        retain_raw=plan.recipe.requires_fitting)
    values = np.array([float(target_assignments[(roi_id, calibration_set.target_id)].value)
                       for roi_id in plan.calibration_set.roi_ids])[:, None]
    if run.model_type == "PLS-DA":
        values = np.eye(np.unique(values).size)[np.unique(values, return_inverse=True)[1].ravel()]
    if plan.spec.exclusion != "none":
        logger.info("The evidence is computed on all calibration pixels, without the DModX "
                    "exclusion of the model")
    lay = _gram_fit.layout(plan.roi_index, plan.cv_groups)
    common: dict[str, Any] = dict(recipe=plan.recipe, wavelengths=data.wavelengths,
                                  signal_unit=plan.input_contract.required_signal_unit, lay=lay)
    Y = values[plan.roi_index]
    folds, _scheme = fold_sums(X, Y, splitter=plan.splitter, cv_groups=plan.cv_groups, **common)
    if plan.recipe.requires_fitting:  # MSC and EMSC of the final model: fitted on every pixel
        whole, _scheme = fold_sums(X, Y, splitter=_All(), cv_groups=plan.cv_groups, **common)
        everything = whole[0]
    else:
        stats = folds[0].stats
        everything = FoldSums(stats, np.arange(stats.n_blocks), np.arange(len(values)),
                              stats.roi_means()[0])
    n = int(run.hyperparameters["n_components"])
    x_scaling = str(run.hyperparameters.get("x_scaling", "center"))
    if run.model_type == "PCR":
        def make() -> Any:
            return PCR(n_components=n, x_scaling=x_scaling)
    else:
        def make() -> Any:
            return PLSRegression(n_components=n, x_scaling=x_scaling,
                                 y_scaling=str(run.hyperparameters.get("y_scaling", "uv")))
    return _Inputs(folds, everything, values, np.asarray(plan.spec.groups), make, n)


class _All:
    """A "splitter" with one fold that trains on, and predicts, everything."""

    def split(self, X: Any, y: Any = None, groups: Any = None) -> Any:
        rows = np.arange(len(X))
        yield rows, rows

    def get_n_splits(self, *_args: Any) -> int:
        return 1


def permutation_test(*, n_permutations: int = 100, seed: int = 0,
                     progress: Callable[[int, int], None] | None = None,
                     cancel: Callable[[], bool] | None = None,
                     **project: Any) -> PermutationTest:
    """See :meth:`enginir._workflow.Model.permutation_test`."""
    n_permutations = check_integer(n_permutations, "n_permutations", minimum=1)
    with cancellable(cancel):
        inputs = _inputs(**project)
        real = inputs.values
        units = _units(inputs.groups, real)
        by_unit = real[np.unique(units, return_index=True)[1]]
        r2, q2 = _r2_q2(inputs, real)
        rng = np.random.default_rng(seed)
        found = np.empty((n_permutations, 3))
        for index in range(n_permutations):
            stop_if_cancelled("the permutation test")
            values = by_unit[rng.permutation(len(by_unit))][units]
            found[index] = (*_r2_q2(inputs, values), _resemblance(values, real))
            if progress is not None:
                progress(index + 1, n_permutations)
    p = (1 + int(np.count_nonzero(found[:, 1] >= q2))) / (1 + n_permutations)
    logger.info("Permutation test of model '{}': Q² {:.3f}, best of {} permutations {:.3f}, "
                "p = {:.3g}", project["run"].model_id, q2, n_permutations, found[:, 1].max(), p)
    return PermutationTest(r2, q2, found[:, 0], found[:, 1], found[:, 2], p,
                           _intercept(found[:, 2], found[:, 0], r2),
                           _intercept(found[:, 2], found[:, 1], q2))


def _r2_q2(inputs: _Inputs, values: np.ndarray) -> tuple[float, float]:
    """R²Y and Q² per ROI of the model fitted on ``values`` instead of the real ones."""
    # Without MSC and EMSC the folds share their sums, which then change once.
    changed: dict[int, Any] = {}

    def of(fold: FoldSums) -> FoldSums:
        key = id(fold.stats)
        if key not in changed:
            changed[key] = fold.stats.with_roi_values(values)
        return FoldSums(changed[key], fold.train_blocks, fold.test_rois, fold.test_means)

    spread = float(((values - values.mean(axis=0)) ** 2).sum())
    if spread <= 0:
        return float("nan"), float("nan")
    held, _models = held_out([of(fold) for fold in inputs.folds], inputs.make, len(values))
    fitted, _models = held_out([of(inputs.whole)], inputs.make, len(values))
    return tuple(1 - float(((found[:, :, -1] - values) ** 2).sum()) / spread  # type: ignore[return-value]
                 for found in (fitted, held))


def _resemblance(values: np.ndarray, real: np.ndarray) -> float:
    a, b = values - values.mean(axis=0), real - real.mean(axis=0)
    return float(abs((a * b).sum()) / max(np.sqrt((a ** 2).sum() * (b ** 2).sum()), 1e-300))


def _intercept(x: np.ndarray, y: np.ndarray, at_one: float) -> float:
    """Where the least-squares line through (1, ``at_one``) meets x = 0."""
    dx = x - 1.0
    denominator = float((dx ** 2).sum())
    return at_one if denominator <= 0 else at_one - float((dx * (y - at_one)).sum()) / denominator


def jack_knife(*, level: float = 0.95, wavelengths: np.ndarray, wavelength_unit: str, coef_cs: np.ndarray,
               vip: np.ndarray | None, cancel: Callable[[], bool] | None = None,
               **project: Any) -> JackKnife:
    """See :meth:`enginir._workflow.Model.jack_knife`."""
    if not 0.5 < level < 1:
        log_and_raise("level must be between 0.5 and 1, got {}", level)
    run: ModelRecord = project["run"]
    if run.model_type == "PLS-DA":
        log_and_raise("The jack-knife exists for models of one target with numbers")
    coefs, vips = [], []
    with cancellable(cancel):
        inputs = _inputs(**project)
        for fold in inputs.folds:
            stop_if_cancelled("the jack-knife")
            estimator = _service._ESTIMATORS[run.model_type]
            model: Any = estimator(**inputs.make().get_params()).fit_stats(
                fold.stats, fold.train_blocks, single_target=True)
            y = fold.stats.moments(fold.train_blocks)
            scale = float(np.asarray(getattr(model, "y_std_", y.y_scale("uv"))).reshape(-1)[0])
            coefs.append(np.asarray(model.coef_) * np.asarray(model.x_std_) / scale)
            if vip is not None:
                vips.append(model.vip_scores())
    count = len(coefs)
    factor = float(t_distribution.ppf(0.5 + level / 2, count - 1))

    def error(values: list[np.ndarray]) -> np.ndarray:
        stack = np.stack(values)
        return np.sqrt((count - 1) / count * ((stack - stack.mean(axis=0)) ** 2).sum(axis=0))

    coef_se = error(coefs)
    vip_se = error(vips) if vips else None
    return JackKnife(np.asarray(wavelengths), np.asarray(coef_cs, dtype=np.float64), coef_se,
                     factor * coef_se, None if vip is None else np.asarray(vip, dtype=np.float64),
                     vip_se, None if vip_se is None else factor * vip_se, count, level,
                     wavelength_unit)


def project_inputs(project_path: str, run: ModelRecord, workspace: Any) -> Mapping[str, Any]:
    """What the tests need of a project (a ``ProjectWorkspace``)."""
    return dict(project_path=project_path, run=run,
                calibration_set=workspace.calibration_sets[run.calibration_set_id], datasets=workspace.datasets,
                reference_corrections=workspace.reference_corrections, rois=workspace.rois,
                target_assignments=workspace.target_assignments, recipes=workspace.recipes,
                input_contracts=workspace.input_contracts)


__all__ = ["CvAnova", "JackKnife", "PermutationTest", "cv_anova", "jack_knife",
           "permutation_test", "project_inputs"]

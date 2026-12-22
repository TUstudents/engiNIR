"""Chemometric and machine-learning estimators: numerics and sklearn contracts."""

from __future__ import annotations

import numpy as np
import pytest

from tests._tables import check_all
from sklearn.base import clone, is_classifier, is_regressor

from enginir.models import (
    PCR,
    SIMCA,
    LDAClassifier,
    MLPModel,
    PLSRegression,
    RandomForestModel,
    SVRModel,
)
from enginir.models.classification import jackson_mudholkar_limit
from enginir.validation.metrics import r2_score

RNG = np.random.default_rng(0)
N, P = 50, 100
X_DUMMY = RNG.random((N, P))
COEF_TRUE = np.r_[RNG.random(10), np.zeros(P - 10)]
Y_REG = X_DUMMY @ COEF_TRUE + 0.05 * RNG.standard_normal(N)

_rng = np.random.default_rng(7)
X_SEP = np.vstack([0.5 * _rng.standard_normal((20, P)) + centre for centre in (0.0, 10.0, 20.0)])
Y_SEP = np.repeat([0, 1, 2], 20)


# --- linear regression --------------------------------------------------------------------------

def test_linear_models_fold_scaling_and_centring_into_raw_space_coefficients():
    def check(case):
        model = case
        """``X @ coef_ + intercept_`` must equal the model evaluated step by step in score space."""

        def stepwise(model, X):
            if isinstance(model, PCR):
                return model.reg_.predict(model.transform(X))
            y_scaled = model.transform(X) @ model.y_loadings_.T  # PLS: T Q^T in scaled Y units
            return np.squeeze(y_scaled * model.y_std_ + model.y_mean_)

        for y in (Y_REG, np.column_stack([Y_REG, RNG.random(N)])):
            model.fit(X_DUMMY, y)
            np.testing.assert_allclose(X_DUMMY @ model.coef_ + model.intercept_,
                                       stepwise(model, X_DUMMY), rtol=1e-8, atol=1e-10)
        assert model.coef_.shape == (P, 2)

    check_all([PCR(n_components=10),
                                   PCR(n_components=10, x_scaling="center"),
                                   PCR(n_components=10, x_scaling="uv"),
                                   PCR(n_components=10, x_scaling="pareto"),
                                   PLSRegression(n_components=5),
                                   PLSRegression(n_components=5, x_scaling="uv", y_scaling="uv"),
                                   PLSRegression(n_components=5, x_scaling="center", y_scaling="uv"),
                                   PLSRegression(n_components=5, x_scaling="pareto",
                                                 y_scaling="center")], check)


def _textbook_pls1(X, y, n_components):
    """NIPALS PLS1 on centred X and y (Wold et al. 2001), coefficients in raw units."""
    x_mean, y_mean = X.mean(axis=0), y.mean()
    E, f = X - x_mean, y - y_mean
    W, P, q = [], [], []
    for _ in range(n_components):
        w = E.T @ f
        w /= np.linalg.norm(w)
        t = E @ w
        p_a, q_a = E.T @ t / (t @ t), f @ t / (t @ t)
        E, f = E - np.outer(t, p_a), f - q_a * t
        W.append(w), P.append(p_a), q.append(q_a)
    W, P = np.array(W).T, np.array(P).T
    coef = W @ np.linalg.solve(P.T @ W, np.array(q))
    return coef, y_mean - x_mean @ coef


def test_scaling_of_x_and_y():
    """§7: the default is centered X and unit-variance Y, centered X is textbook PLS1 on centered
    data, the Y scaling does not change PLS1 coefficients, uv and pareto divide by the SD (N - 1)
    and its square root."""
    default = PLSRegression(n_components=4).fit(X_DUMMY, Y_REG)
    uv = PLSRegression(n_components=4, x_scaling="uv", y_scaling="uv").fit(X_DUMMY, Y_REG)

    centred = PLSRegression(n_components=4, x_scaling="center", y_scaling="uv").fit(X_DUMMY, Y_REG)
    np.testing.assert_allclose(default.coef_, centred.coef_, rtol=1e-12)
    coef, intercept = _textbook_pls1(X_DUMMY, Y_REG, 4)
    np.testing.assert_allclose(centred.coef_, coef, rtol=1e-8)
    assert centred.intercept_ == pytest.approx(intercept, rel=1e-8)
    y_centred = PLSRegression(n_components=4, x_scaling="center",
                              y_scaling="center").fit(X_DUMMY, Y_REG)
    np.testing.assert_allclose(y_centred.coef_, centred.coef_, rtol=1e-10)

    sd = X_DUMMY.std(axis=0, ddof=1)
    np.testing.assert_allclose(uv.x_std_, sd, rtol=1e-12)
    pareto = PLSRegression(n_components=4, x_scaling="pareto").fit(X_DUMMY, Y_REG)
    np.testing.assert_allclose(pareto.x_std_, np.sqrt(sd), rtol=1e-12)
    np.testing.assert_allclose(PCR(n_components=4, x_scaling="uv").fit(X_DUMMY, Y_REG).x_std_,
                               sd, rtol=1e-12)
    assert not np.allclose(pareto.coef_, centred.coef_, rtol=1e-3)


@pytest.mark.parametrize(("model", "message"), [
    (PLSRegression(x_scaling="none"), "x_scaling must be one of"),
    (PCR(x_scaling="none"), "x_scaling must be one of"),
])
def test_invalid_scalings_are_refused(model, message):
    with pytest.raises(ValueError, match=message):
        model.fit(X_DUMMY, Y_REG)


def test_pls_matches_scikit_learn_and_keeps_2d_targets_2d():
    from sklearn.cross_decomposition import PLSRegression as SklearnPLS

    model = PLSRegression(n_components=4, x_scaling="uv", y_scaling="uv").fit(X_DUMMY, Y_REG)
    reference = SklearnPLS(n_components=4).fit(X_DUMMY, Y_REG)  # scikit-learn autoscales
    np.testing.assert_allclose(model.predict(X_DUMMY), reference.predict(X_DUMMY), rtol=1e-10)
    np.testing.assert_allclose(model.transform(X_DUMMY), reference.transform(X_DUMMY), rtol=1e-10)
    column_model = PLSRegression(n_components=4, x_scaling="uv",
                                 y_scaling="uv").fit(X_DUMMY, Y_REG[:, np.newaxis])
    assert column_model.coef_.shape == (P, 1)
    assert column_model.predict(X_DUMMY).shape == (N, 1)


def test_vip_matches_textbook_definition():
    """VIP weights each component by the Y variance it explains (Chong & Jun 2005)."""
    model = PLSRegression(n_components=4, x_scaling="uv", y_scaling="uv").fit(X_DUMMY, Y_REG)
    X = (X_DUMMY - X_DUMMY.mean(0)) / X_DUMMY.std(0, ddof=1)
    f = (Y_REG - Y_REG.mean()) / Y_REG.std(ddof=1)
    weights, explained = [], []
    for _ in range(4):  # NIPALS PLS1
        w = X.T @ f
        w /= np.linalg.norm(w)
        t = X @ w
        q = f @ t / (t @ t)
        X = X - np.outer(t, X.T @ t / (t @ t))
        f = f - q * t
        weights.append(w)
        explained.append(q**2 * (t @ t))
    weights, explained = np.array(weights).T, np.array(explained)
    expected = np.sqrt(P * (weights**2 @ explained) / explained.sum())
    np.testing.assert_allclose(model.vip_scores(), expected, rtol=1e-8)
    assert np.mean(model.vip_scores() ** 2) == pytest.approx(1.0)


def test_component_count_is_limited_by_the_rank_of_centred_x():
    X, y = RNG.random((5, 20)), RNG.random(5)
    with pytest.raises(ValueError, match="at most 4"):
        PLSRegression(n_components=5).fit(X, y)
    with pytest.raises(ValueError, match="at most 4"):
        PCR(n_components=5).fit(X, y)
    assert np.all(np.isfinite(PLSRegression(n_components=4).fit(X, y).vip_scores()))
    assert PCR(n_components=None).fit(X, y).pca_.n_components_ == 4
    with pytest.raises(ValueError, match="at least 2 samples"):
        PLSRegression(n_components=1).fit(X[:1], y[:1])


# --- SIMCA --------------------------------------------------------------------------------------

def test_simca_limit_uses_exact_discarded_eigenvalues():
    X = RNG.standard_normal((20, P))
    model = SIMCA(n_components=3, scale=False).fit(X, np.zeros(20, dtype=int))
    singular_values = np.linalg.svd(X - X.mean(axis=0), compute_uv=False)
    eigenvalues = singular_values[:19] ** 2 / 19  # rank of 20 centred samples is 19
    assert model.boundaries_[0] == pytest.approx(jackson_mudholkar_limit(eigenvalues[3:], 0.05))


def test_two_fits_of_a_class_model_are_identical():
    """scikit-learn picks a randomized PCA above 500 samples; two fits then differ."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1200, 6)) @ rng.normal(size=(6, 150)) + rng.normal(size=(1200, 150))
    y = np.repeat(["a", "b"], 600)

    def fits(make):
        for seed in (1, 2):
            np.random.seed(seed)
            yield make().fit(X, y)

    first, second = fits(lambda: SIMCA(n_components=3))
    np.testing.assert_array_equal(first.q_residuals(X), second.q_residuals(X))
    first, second = fits(lambda: LDAClassifier(n_pca_components=4))
    np.testing.assert_array_equal(first.predict_proba(X), second.predict_proba(X))


def test_simca_accepts_about_95_percent_of_new_class_members():
    rng = np.random.default_rng(3)
    loadings = rng.standard_normal((3, P))

    def draw(m):
        return 3 * rng.standard_normal((m, 3)) @ loadings + 0.3 * rng.standard_normal((m, P))

    model = SIMCA(n_components=3, scale=False).fit(draw(200), np.zeros(200, dtype=int))
    assert 0.92 <= np.mean(model.predict(draw(2000)) == 0) <= 0.98


@pytest.mark.parametrize("scale", [True, False])
def test_simca_q_residuals_are_the_squared_distance_to_each_class_subspace(scale):
    model = SIMCA(n_components=3, scale=scale).fit(X_SEP, Y_SEP)
    q = model.q_residuals(X_SEP[:5])
    for column, label in enumerate(model.classes_):
        scaled = model.scalers_[label].transform(X_SEP[:5]) if scale else X_SEP[:5]
        pca = model.pca_models_[label]
        expected = ((scaled - pca.inverse_transform(pca.transform(scaled))) ** 2).sum(axis=1)
        np.testing.assert_allclose(q[:, column], expected, rtol=1e-10)
    np.testing.assert_array_equal(model.predict(X_SEP), Y_SEP)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_simca_reduces_components_to_the_class_rank_and_accepts_its_training_data(dtype):
    X = np.vstack([RNG.random((30, 200)), RNG.random((30, 200)) + 2.0]).astype(dtype)
    y = np.repeat([0, 1], 30)
    model = SIMCA(n_components=40).fit(X, y)
    assert model.n_components_ == {0: 28, 1: 28}  # 30 centred samples: rank 29, one left over
    assert np.mean(model.predict(X) == y) > 0.9


def test_simca_rejection_label_matches_the_label_dtype():
    def check(case):
        labels, rejected, dtype_kind = case
        X = np.vstack([RNG.standard_normal((15, 10)), RNG.standard_normal((15, 10)) + 5])
        prediction = SIMCA(n_components=2).fit(X, np.repeat(labels, 15)).predict(np.full((1, 10), 1e3))
        assert prediction.dtype.kind == dtype_kind
        if rejected is None:
            assert prediction[0] is None
        elif isinstance(rejected, float):
            assert np.isnan(prediction[0])
        else:
            assert prediction[0] == rejected

    check_all([
        (np.array([1, 2]), -1, "i"),
        (np.array([1, 2], dtype=np.uint64), -1, "i"),  # -1 needs a signed dtype
        (np.array(["a", "b"]), "unknown", "U"),
        (np.array(["a", "b"], dtype=object), "unknown", "U"),  # e.g. a pandas Series
        (np.array([0.5, 1.5]), np.nan, "f"),
        (np.array([True, False]), None, "O"),
    ], check)


def test_simca_distinguishes_the_largest_unsigned_label_from_rejection():
    label = np.iinfo(np.uint64).max
    X = X_SEP[:20]
    model = SIMCA(n_components=2).fit(X, np.full(len(X), label, dtype=np.uint64))
    samples = np.vstack([X.mean(axis=0), np.full(P, 1e3)])
    assert model.predict(samples).tolist() == [label, -1]


@pytest.mark.parametrize("label", [np.iinfo(np.uint64).max, False, 0.5, "tablet"])
def test_simca_accuracy_counts_rejected_members_with_their_sample_weight(label):
    X = X_SEP[:20]
    y = np.full(len(X), label)
    model = SIMCA(n_components=2).fit(X, y)
    samples = np.vstack([X.mean(axis=0), np.full(P, 1e3)])
    assert model.score(samples, y[:2]) == 0.5
    assert model.score(samples, y[:2], sample_weight=[1, 3]) == 0.25


def test_simca_accuracy_checks_label_and_weight_alignment():
    model = SIMCA(n_components=2).fit(X_SEP, Y_SEP)
    with pytest.raises(ValueError, match="labels"):
        model.score(X_SEP[:2], Y_SEP[:1])
    for weights in ([1], [1, np.nan], [0, 0], [1, -0.5], [[1], [2]]):
        with pytest.raises(ValueError, match="sample_weight"):
            model.score(X_SEP[:2], Y_SEP[:2], sample_weight=weights)


def test_simca_rejects_unusable_class_definitions():
    with pytest.raises(ValueError, match="at least 3"):
        SIMCA(n_components=2).fit(RNG.random((4, P)), np.array([0, 0, 0, 1]))
    with pytest.raises(ValueError, match="no entry for class"):
        SIMCA(n_components={0: 2}).fit(X_SEP, Y_SEP)


# --- LDA and the machine-learning wrappers ------------------------------------------------------

def test_lda_classifier_separates_classes_and_transform_needs_a_projecting_solver():
    lda = LDAClassifier(n_pca_components=5).fit(X_SEP, Y_SEP)
    assert lda.transform(X_SEP).shape == (X_SEP.shape[0], 2)  # n_classes - 1 axes
    assert np.mean(lda.predict(X_SEP) == Y_SEP) >= 0.95
    with pytest.raises(NotImplementedError, match="lsqr"):
        LDAClassifier(solver="lsqr").fit(X_SEP, Y_SEP).transform(X_SEP)


@pytest.mark.parametrize(
    "model",
    [SVRModel(), RandomForestModel(n_estimators=10), MLPModel(hidden_layer_sizes=(16,), max_iter=50)],
    ids=["SVR", "RandomForest", "MLP"],
)
def test_regression_wrappers_are_sklearn_regressors(model):
    assert is_regressor(model) and not hasattr(model, "predict_proba")
    y_pred = model.fit(X_DUMMY, Y_REG).predict(X_DUMMY)
    assert y_pred.shape == (N,) and np.isfinite(y_pred).all()
    if not isinstance(model, MLPModel):  # 50 iterations do not converge the MLP
        assert r2_score(Y_REG, y_pred) > 0.5, "the model learns the training data"


@pytest.mark.parametrize(
    "model",
    [RandomForestModel(n_estimators=20, task="classification"),
     MLPModel(hidden_layer_sizes=(16,), max_iter=300, task="classification")],
    ids=["RandomForest", "MLP"],
)
def test_classification_wrappers_follow_the_classifier_contract(model):
    model.fit(X_SEP, Y_SEP)
    assert is_classifier(model) and not is_regressor(model)
    np.testing.assert_array_equal(model.classes_, [0, 1, 2])
    assert model.predict_proba(X_SEP).shape == (X_SEP.shape[0], 3)
    assert model.score(X_SEP, Y_SEP) == pytest.approx(np.mean(model.predict(X_SEP) == Y_SEP))
    assert model.score(X_SEP, Y_SEP) >= 0.9
    assert clone(model).get_params() == model.get_params()


def test_random_forest_importances_sum_to_one_and_favor_the_informative_bands():
    model = RandomForestModel(n_estimators=100).fit(X_DUMMY, Y_REG)
    assert model.feature_importances_.shape == (P,)
    assert model.feature_importances_.sum() == pytest.approx(1.0)
    # Only the first 10 of 100 bands carry the target; chance would give them 10 %.
    assert model.feature_importances_[:10].sum() > 0.2


def test_pickles_record_the_version_and_refuse_pre_1_0_state():
    """A pre-1.0 PLS pickle predicted wrong values silently; it is refused instead."""
    import pickle

    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(30, 8)), rng.normal(size=30)
    model = PLSRegression(n_components=2).fit(X, y)

    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))

    old_state = model.__getstate__()
    del old_state["_enginir_version"]
    with pytest.raises(ValueError, match="saved by engiNIR before 1.0"):
        PLSRegression.__new__(PLSRegression).__setstate__(old_state)


def test_predictions_for_every_number_of_components_come_from_one_fit():
    def check(case):
        model = case
        """predict_components column a - 1 equals a separate fit with a components (one and two
        targets), so the component curve needs one fit per fold."""
        from sklearn.base import clone

        rng = np.random.default_rng(11)
        X_new = rng.normal(size=(9, P))
        for y in (Y_REG, np.column_stack([Y_REG, X_DUMMY[:, 1]])):
            fitted = clone(model).fit(X_DUMMY, y)
            every = fitted.predict_components(X_new)
            assert every.shape == (9, 5) if y.ndim == 1 else (9, 2, 5)
            for a in range(1, 6):
                alone = clone(model).set_params(n_components=a).fit(X_DUMMY, y).predict(X_new)
                np.testing.assert_allclose(every[..., a - 1], alone, rtol=1e-9, atol=1e-12)
        assert fitted.predict_components(X_new, 2).shape == (9, 2, 2)

    check_all([PLSRegression(n_components=5),
                                   PLSRegression(n_components=5, x_scaling="center"),
                                   PLSRegression(n_components=5, x_scaling="pareto",
                                                 y_scaling="center"),
                                   PCR(n_components=5), PCR(n_components=5, x_scaling="center"),
                                   PCR(n_components=5, x_scaling="uv")], check)


@pytest.mark.parametrize("labels", [np.array([-1, 1]), np.array(["unknown", "tablet"])])
def test_simca_refuses_a_class_named_like_its_rejection(labels):
    """predict() marks rejected samples -1 (numbers) or "unknown" (text): a class of that
    label would be indistinguishable from a rejection."""
    y = np.repeat(labels, len(Y_SEP) // 2)[: len(Y_SEP)]
    with pytest.raises(ValueError, match="marks rejected samples .* is a class label"):
        SIMCA(n_components=2).fit(X_SEP[: len(y)], y)
    SIMCA(n_components=2).fit(X_SEP[: len(y)], np.repeat([0, 1], len(Y_SEP) // 2)[: len(y)])

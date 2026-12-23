"""The models of scikit-learn as references for engiNIR's own engines.

``sklearn_pls`` is NIPALS (one X weight vector after the other on the rows), ``sklearn_pcr`` a
full SVD of the rows with an ordinary regression: other algorithms than the engines, which work
on XᵀX. Both take float64 rows and engiNIR's scaling.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression


def divisor(values, scaling):
    """The divisor of every column: 1, the standard deviation (N - 1) or its square root."""
    sd = np.std(values, axis=0, ddof=1)
    return {"center": np.ones_like(sd), "uv": sd, "pareto": np.sqrt(sd)}[scaling]


def sklearn_pls(X, y, n_components, *, x_scaling="center", y_scaling="uv"):
    """Coefficients and per-component predictions of a NIPALS fit, in raw units."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(y, dtype=np.float64).reshape(len(X), -1)
    x_std, y_std = divisor(X, x_scaling), divisor(Y, y_scaling)
    fit = PLSRegression(n_components, scale=False, tol=1e-12, max_iter=5000).fit(
        (X - X.mean(axis=0)) / x_std, (Y - Y.mean(axis=0)) / y_std)
    coef = fit.coef_.T / x_std[:, None] * y_std
    steps = np.cumsum(fit.x_scores_[:, None, :] * fit.y_loadings_[None], axis=2)
    predictions = steps * y_std[None, :, None] + Y.mean(axis=0)[None, :, None]
    single = np.ndim(y) == 1
    return SimpleNamespace(coef_=coef[:, 0] if single else coef,
                           by_components=predictions[:, 0] if single else predictions)


def sklearn_pcr(X, y, n_components, *, x_scaling="center"):
    """Components, scores and coefficients of a full SVD, in raw units."""
    X = np.asarray(X, dtype=np.float64)
    x_std = divisor(X, x_scaling)
    pca = PCA(n_components, svd_solver="full")
    scores = pca.fit_transform((X - X.mean(axis=0)) / x_std)
    regression = LinearRegression().fit(scores, y)
    coef = pca.components_.T @ regression.coef_ / x_std
    return SimpleNamespace(
        coef_=coef, intercept_=float(np.mean(y) - X.mean(axis=0) @ coef), scores_=scores,
        components_=pca.components_, explained_variance_ratio_=pca.explained_variance_ratio_,
        by_components=np.cumsum(scores * regression.coef_, axis=1) + regression.intercept_)

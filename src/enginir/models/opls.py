"""Orthogonal PLS (O-PLS) for one target."""

from __future__ import annotations

import numpy as np
from sklearn.utils.validation import check_is_fitted

from enginir._checks import log_and_raise
from enginir._logging import get_logger

from ._common import _EPS
from ._gram import PLSFactors
from .pls import PLSRegression

logger = get_logger(__name__)


class OPLSRegression(PLSRegression):
    """Orthogonal partial least squares regression for one target.

    A PLS model with *A* components, turned so that its first component holds everything that
    predicts the target and the other *A* - 1 what varies in the spectra independently of it
    (Trygg and Wold 2002). Coefficients, predictions, T² and the distance to the model are those
    of :class:`PLSRegression` with the same number of components: O-PLS is easier to
    read, not better.

    Parameters
    ----------
    n_components:
        Number of components in total: one predictive and ``n_components - 1`` orthogonal ones.
    x_scaling, y_scaling, algorithm:
        As in :class:`PLSRegression`.

    Attributes
    ----------
    x_weights_, x_loadings_, x_rotations_, x_scores_ : numpy.ndarray
        One column per component, the predictive one first. The scores are uncorrelated.
    y_loadings_ : numpy.ndarray, shape (1, n_components)
        Zero for the orthogonal components: they do not predict.
    coef_, intercept_, x_mean_, x_std_, y_mean_, y_std_
        As in :class:`PLSRegression`.

    References
    ----------
    J. Trygg, S. Wold, "Orthogonal projections to latent structures (O-PLS)", *Journal of
    Chemometrics* 16 (2002) 119-128.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(30, 50))
    >>> y = X[:, 3] - 2 * X[:, 7]
    >>> model = OPLSRegression(n_components=3).fit(X, y)
    >>> np.allclose(model.predict(X), PLSRegression(n_components=3).fit(X, y).predict(X))
    True
    """

    def _set_factors(self, factors: PLSFactors, *, single_target: bool) -> None:
        if factors.y_loadings.shape[0] != 1:
            log_and_raise("O-PLS models one target, got {}", factors.y_loadings.shape[0])
        super()._set_factors(factors, single_target=single_target)
        gram, n = factors.gram, factors.weights.shape[1]
        w = factors.weights[:, 0]
        k = w.size
        weights, loadings, rotations = (np.zeros((k, n)) for _ in range(3))
        score_ss = np.zeros(n)

        def scores_of(weight: np.ndarray, filtered: int) -> tuple[np.ndarray, np.ndarray, float]:
            """Rotation, loading and tᵀt of the scores t = Xf · weight, Xf the scaled spectra
            without the first ``filtered`` orthogonal components."""
            part = slice(1, filtered + 1)
            r = weight - rotations[:, part] @ (loadings[:, part].T @ weight)
            product = gram @ r
            tt = float(r @ product)
            if tt <= 0.0:
                return r, np.zeros(k), 0.0
            p = (product - loadings[:, part] @ (rotations[:, part].T @ product)) / tt
            return r, p, tt

        found = 0
        for a in range(1, n):
            _r, p, tt = scores_of(w, a - 1)
            orthogonal = p - (w @ p) * w
            length = float(np.linalg.norm(orthogonal))
            if tt <= 0.0 or length < _EPS:
                logger.warning("O-PLS: the data support {} orthogonal component(s), not {}; the "
                               "others are zero", a - 1, n - 1)
                break
            weights[:, a] = orthogonal / length
            rotations[:, a], loadings[:, a], score_ss[a] = scores_of(weights[:, a], a - 1)
            found = a
        weights[:, 0] = w
        rotations[:, 0], loadings[:, 0], score_ss[0] = scores_of(w, found)
        self.x_weights_, self.x_loadings_, self.x_rotations_ = weights, loadings, rotations
        self.x_score_ss_ = score_ss
        q = np.zeros((1, n))
        if score_ss[0] > 0:
            q[0, 0] = float(factors.gram_y[:, 0] @ rotations[:, 0]) / score_ss[0]
        self.y_loadings_ = q

    def predict_components(self, X: np.ndarray, n_components: int | None = None) -> np.ndarray:
        """Not defined for O-PLS: every number of components turns all of them.

        Whatever ``X`` and ``n_components``, it raises :class:`NotImplementedError`. Fit
        :class:`PLSRegression`, whose predictions are the same.
        """
        log_and_raise("O-PLS has no predictions per number of components; use PLSRegression",
                      error=NotImplementedError)

    def _vip_terms(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Squared normalized loadings, and each component's share of the explained X and Y."""
        check_is_fitted(self, "x_weights_")
        lengths = np.sum(self.x_loadings_ ** 2, axis=0)
        squared = np.divide(self.x_loadings_ ** 2, lengths, out=np.zeros_like(self.x_loadings_),
                            where=lengths > 0)
        ss_x = self.x_score_ss_ * lengths
        ss_y = self.x_score_ss_ * self.y_loadings_[0] ** 2
        if ss_x.sum() <= 0 or ss_y.sum() <= 0:
            log_and_raise("VIP is undefined: the components explain nothing. The spectra or the "
                          "target values may all be the same")
        return squared, ss_x / ss_x.sum(), ss_y / ss_y.sum()

    def vip_scores(self) -> np.ndarray:
        """The total VIP of every wavelength, as SIMCA defines it for OPLS.

        .. math::

            \\mathrm{VIP} = \\sqrt{\\frac{K}{2} \\left( \\sum_a p_a^2 \\frac{SSX_a}{SSX}
                            + \\sum_a p_a^2 \\frac{SSY_a}{SSY} \\right)}

        over all components, with the loadings *p* scaled to length 1. The mean of its square
        is 1. :meth:`vip_predictive` and :meth:`vip_orthogonal` are its two parts.
        """
        squared, share_x, share_y = self._vip_terms()
        return np.sqrt(squared.shape[0] / 2 * (squared @ (share_x + share_y)))

    def vip_predictive(self) -> np.ndarray:
        """VIP of the predictive component (SIMCA's VIPpred)."""
        squared, share_x, share_y = self._vip_terms()
        return np.sqrt(squared.shape[0] * squared[:, 0] * (share_x[0] + share_y[0]))

    def vip_orthogonal(self) -> np.ndarray:
        """VIP of the orthogonal components (SIMCA's VIPorth)."""
        squared, share_x, _share_y = self._vip_terms()
        return np.sqrt(squared.shape[0] * (squared[:, 1:] @ share_x[1:]))


__all__ = ["OPLSRegression"]

"""Gaussian mixture model fit with EM, plus K-means -- both implemented from scratch (numpy/scipy only).

Design choices
* Covariance: 'full' (default) or 'diag'. The California-Housing features are strongly correlated
  (rooms/bedrooms, latitude/longitude), so full covariance is justified; with d=8 and ~12k training
  points the extra cost (Cholesky of an 8x8 matrix per component) is negligible.
* Initialization: k-means++ seeding -> a few Lloyd iterations -> hard assignments define the first M-step.
* Numerical safeguards: log-space E-step with log-sum-exp, covariance regularization (reg_covar * I),
  Cholesky-based densities, and re-initialization of components that collapse (tiny effective count).
* Convergence: stop when the improvement in mean log-likelihood < tol, or at max_iter.
"""
import numpy as np
from scipy.linalg import solve_triangular


def logsumexp(a, axis=1):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


# ----------------------------------------------------------------------------- K-means
def kmeans_pp_init(X, k, rng):
    n = len(X)
    centers = [X[rng.integers(n)]]
    d2 = ((X - centers[0]) ** 2).sum(1)
    for _ in range(1, k):
        c = X[rng.choice(n, p=d2 / d2.sum())]
        centers.append(c)
        d2 = np.minimum(d2, ((X - c) ** 2).sum(1))
    return np.array(centers)


class KMeans:
    def __init__(self, n_clusters, max_iter=100, seed=0):
        self.k, self.max_iter, self.seed = n_clusters, max_iter, seed

    def _assign(self, X, C):
        d2 = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None]
        return d2.argmin(1), d2.min(1)

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        C = kmeans_pp_init(X, self.k, rng)
        labels = None
        for _ in range(self.max_iter):
            new_labels, _ = self._assign(X, C)
            if labels is not None and np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for j in range(self.k):
                members = X[labels == j]
                C[j] = members.mean(0) if len(members) else X[rng.integers(len(X))]
        self.centers_ = C
        self.labels_, d2 = self._assign(X, C)
        self.inertia_ = d2.sum()
        return self

    def predict(self, X):
        return self._assign(X, self.centers_)[0]


# ----------------------------------------------------------------------------- GMM
class GaussianMixture:
    def __init__(self, n_components, covariance_type="full", max_iter=200, tol=1e-5,
                 reg_covar=1e-4, n_init=1, seed=0):
        assert covariance_type in ("full", "diag")
        self.K, self.cov_type = n_components, covariance_type
        self.max_iter, self.tol, self.reg, self.n_init, self.seed = max_iter, tol, reg_covar, n_init, seed

    # ---- densities
    def _log_gauss(self, X, means, covs):
        n, d = X.shape
        out = np.empty((n, self.K))
        for k in range(self.K):
            diff = X - means[k]
            if self.cov_type == "full":
                jitter = 0.0
                while True:  # safeguard: add jitter if Cholesky fails
                    try:
                        L = np.linalg.cholesky(covs[k] + jitter * np.eye(d))
                        break
                    except np.linalg.LinAlgError:
                        jitter = max(10 * jitter, 1e-6)
                z = solve_triangular(L, diff.T, lower=True)
                maha, logdet = (z ** 2).sum(0), 2 * np.log(np.diag(L)).sum()
            else:
                maha, logdet = (diff ** 2 / covs[k]).sum(1), np.log(covs[k]).sum()
            out[:, k] = -0.5 * (d * np.log(2 * np.pi) + logdet + maha)
        return out

    def _weighted_log_prob(self, X):
        return self._log_gauss(X, self.means_, self.covs_) + np.log(self.weights_)

    # ---- EM steps
    def _e_step(self, X):
        lw = self._weighted_log_prob(X)
        ll = logsumexp(lw)
        return np.exp(lw - ll[:, None]), ll.mean()

    def _m_step(self, X, R, rng):
        n, d = X.shape
        Nk = R.sum(0)
        self.weights_ = np.maximum(Nk, 1e-10) / n
        self.means_ = (R.T @ X) / np.maximum(Nk, 1e-10)[:, None]
        covs = []
        for k in range(self.K):
            diff = X - self.means_[k]
            if self.cov_type == "full":
                c = (R[:, k, None] * diff).T @ diff / max(Nk[k], 1e-10) + self.reg * np.eye(d)
            else:
                c = (R[:, k, None] * diff ** 2).sum(0) / max(Nk[k], 1e-10) + self.reg
            covs.append(c)
        self.covs_ = np.array(covs)
        # safeguard: re-initialize collapsed components (< ~d+1 effective points)
        for k in np.where(Nk < d + 1)[0]:
            self.means_[k] = X[rng.integers(n)]
            glob = np.cov(X.T) + self.reg * np.eye(d)
            self.covs_[k] = glob if self.cov_type == "full" else np.diag(glob).copy()
            self.weights_[k] = 1.0 / n
        self.weights_ /= self.weights_.sum()

    def _init_params(self, X, rng):
        km = KMeans(self.K, max_iter=10, seed=int(rng.integers(1 << 30))).fit(X)
        R = np.eye(self.K)[km.labels_]
        self._m_step(X, R, rng)

    def _fit_once(self, X, rng):
        self._init_params(X, rng)
        history, prev, converged = [], -np.inf, False
        for it in range(self.max_iter):
            R, ll = self._e_step(X)
            history.append(ll)
            if ll - prev < self.tol:
                converged = True
                break
            prev = ll
            self._m_step(X, R, rng)
        return history, converged

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        best = None
        for _ in range(self.n_init):
            history, conv = self._fit_once(X, rng)
            if best is None or history[-1] > best[0][-1]:
                best = (history, conv, (self.weights_.copy(), self.means_.copy(), self.covs_.copy()))
        self.history_, self.converged_ = best[0], best[1]
        self.weights_, self.means_, self.covs_ = best[2]
        self.n_iter_ = len(self.history_)
        return self

    # ---- inference / scoring
    def predict_proba(self, X):
        return self._e_step(X)[0]

    def predict(self, X):
        return self._weighted_log_prob(X).argmax(1)

    def score_samples(self, X):
        return logsumexp(self._weighted_log_prob(X))

    def score(self, X):
        return self.score_samples(X).mean()

    def n_parameters(self, d):
        per_cov = d * (d + 1) // 2 if self.cov_type == "full" else d
        return self.K * d + self.K * per_cov + (self.K - 1)

    def bic(self, X):
        return -2 * self.score(X) * len(X) + self.n_parameters(X.shape[1]) * np.log(len(X))

    def aic(self, X):
        return -2 * self.score(X) * len(X) + 2 * self.n_parameters(X.shape[1])

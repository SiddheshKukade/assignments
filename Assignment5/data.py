"""Data loading, labeling, splitting and preprocessing.

Dataset: California Housing (1990 US census block groups), via scikit-learn's
`fetch_california_housing` (downloads once from the scikit-learn servers).

One observation = one census block group (~1,500 people).
Task: predict whether the block group's median house value is in the TOP QUARTILE
(binary, ~25% positive -> mildly imbalanced).
"""
import numpy as np

LOG_FEATURES = ["AveRooms", "AveBedrms", "Population", "AveOccup"]  # heavily right-skewed
LAT_IDX, LON_IDX = 6, 7  # column positions of Latitude / Longitude


def _synthetic(n=20640, seed=0):
    """Fake data with the same schema. ONLY for smoke-testing the code offline."""
    rng = np.random.default_rng(seed)
    centers = np.array([[34.0, -118.3], [37.7, -122.3], [32.8, -117.1], [36.7, -119.8]])
    comp = rng.integers(0, 4, n)
    latlon = centers[comp] + rng.normal(0, 0.35, (n, 2))
    inc = rng.lognormal(1.2, 0.5, n) + 0.8 * (comp == 1)
    age = rng.uniform(1, 52, n)
    rooms = rng.lognormal(1.6, 0.25, n)
    bed = rng.lognormal(0.0, 0.12, n)
    pop = rng.lognormal(7.1, 0.6, n)
    occ = rng.lognormal(1.0, 0.3, n)
    X = np.column_stack([inc, age, rooms, bed, pop, occ, latlon[:, 0], latlon[:, 1]])
    value = np.clip(0.4 * inc + 0.4 * (comp == 1) + 0.2 * (comp == 0) + rng.normal(0, 0.4, n), 0.15, 5.0)
    names = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]
    return X, value, names


def load_raw(synthetic=False, seed=0):
    if synthetic:
        return _synthetic(seed=seed)
    from sklearn.datasets import fetch_california_housing
    d = fetch_california_housing()
    return d.data.astype(np.float64), d.target.astype(np.float64), list(d.feature_names)


def make_labels(value, quantile=0.75):
    """Binary label: median house value in the top quartile (defines the task; not a tuned choice)."""
    return (value >= np.quantile(value, quantile)).astype(int)


def stratified_split(y, fracs=(0.6, 0.2, 0.2), seed=0):
    """Stratified train/val/test index split implemented with numpy only."""
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        n_tr, n_va = int(fracs[0] * len(idx)), int(fracs[1] * len(idx))
        tr.append(idx[:n_tr]); va.append(idx[n_tr:n_tr + n_va]); te.append(idx[n_tr + n_va:])
    return tuple(rng.permutation(np.concatenate(p)) for p in (tr, va, te))


class Preprocessor:
    """log-transform skewed features -> winsorize (0.5/99.5 pct) -> standardize.
    ALL statistics are fit on the training split only (no leakage)."""

    def __init__(self, names):
        self.log_idx = [names.index(n) for n in LOG_FEATURES]

    def _log(self, X):
        X = X.copy()
        X[:, self.log_idx] = np.log1p(X[:, self.log_idx])
        return X

    def fit(self, X):
        Xl = self._log(X)
        self.lo, self.hi = np.percentile(Xl, 0.5, axis=0), np.percentile(Xl, 99.5, axis=0)
        Xc = np.clip(Xl, self.lo, self.hi)
        self.mu, self.sd = Xc.mean(0), Xc.std(0) + 1e-12
        return self

    def transform(self, X):
        return (np.clip(self._log(X), self.lo, self.hi) - self.mu) / self.sd

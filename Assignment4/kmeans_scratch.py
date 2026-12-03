import numpy as np

def _sqdist(X, C):
    return (X**2).sum(1)[:, None] - 2 * X @ C.T + (C**2).sum(1)[None, :]

def init_centroids(X, k, rng):
    n = X.shape[0]
    C = [X[rng.integers(n)]]
    d2 = np.maximum(_sqdist(X, np.array(C))[:, 0], 0)
    for _ in range(1, k):
        tot = d2.sum()
        p = d2 / tot if tot > 0 else np.full(n, 1.0 / n)
        C.append(X[rng.choice(n, p=p)])
        d2 = np.minimum(d2, np.maximum(_sqdist(X, np.array(C[-1:]))[:, 0], 0))
    return np.array(C)

def kmeans_single(X, k, rng, max_iter=300, tol=1e-6):
    C = init_centroids(X, k, rng)
    labels = np.full(len(X), -1)
    for it in range(1, max_iter + 1):
        D = np.maximum(_sqdist(X, C), 0)
        new = D.argmin(1)
        newC = C.copy()
        d_assigned = D[np.arange(len(X)), new].copy()
        for j in range(k):
            m = new == j
            if m.any():
                newC[j] = X[m].sum(0) / len(X[m])
            else:
                far = d_assigned.argmax()
                newC[j] = X[far]
                new[far] = j
                d_assigned[far] = 0.0
        shift = np.abs(newC - C).max()
        C = newC
        if (new == labels).all() or shift < tol:
            labels = new
            break
        labels = new
    D = np.maximum(_sqdist(X, C), 0)
    labels = D.argmin(1)
    return C, labels, D[np.arange(len(X)), labels].sum(), it

def kmeans(X, k, n_init=10, seed=0, **kw):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        res = kmeans_single(X, k, rng, **kw)
        if best is None or res[2] < best[2]:
            best = res
    return best

# Siddhesh used the Digits dataset from Scikit-learn. 
import numpy as np, itertools
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
# Using the local definition instead of importing from kmeans_scratch
# from kmeans_scratch import kmeans

SEED, N_SEEDS, NC = 0, 10, 10
d = load_digits(); X = d.data / 16.0; y = d.target
Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)
Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp, random_state=SEED)

# tune on validation only
best = (-1, None)
for C, g in itertools.product([0.1, 1, 10, 100], [0.003, 0.01, 0.03, 0.1]):
    a = accuracy_score(yva, SVC(C=C, gamma=g).fit(Xtr, ytr).predict(Xva))
    if a > best[0]: best = (a, (C, g))
C0, G0 = best[1]
svm = lambda: SVC(C=C0, gamma=G0)
print("clean test acc", accuracy_score(yte, svm().fit(Xtr, ytr).predict(Xte)))

PAIRS = {4: 9, 9: 4, 3: 8, 8: 3, 1: 7, 7: 1, 5: 6, 6: 5}
def corrupt(y, setting, rng):
    yn = y.copy(); kind, p = setting
    if kind == "sym":
        m = rng.random(len(y)) < p
        yn[m] = (y[m] + rng.integers(1, NC, m.sum())) % NC
    else:
        for a, b in PAIRS.items():
            idx = np.where(y == a)[0]
            yn[idx[rng.random(len(idx)) < p]] = b
    return yn
SETTINGS = {"sym20": ("sym", .2), "sym40": ("sym", .4), "sym60": ("sym", .6),
            "asym30": ("asym", .3), "asym45": ("asym", .45)}

# repair: features are PCA(30) of training pixels (no labels)
pca = PCA(30, random_state=SEED).fit(Xtr); Ptr = pca.transform(Xtr)
NBR = NearestNeighbors(n_neighbors=16).fit(Ptr).kneighbors(Ptr)[1][:, 1:]   # drop self

def knn_dist(yn, k):
    Q = np.zeros((len(yn), NC))
    for j in range(k): Q[np.arange(len(yn)), yn[NBR[:, j]]] += 1
    return Q / k

_cache = {}
def cluster_dist(yn, K, seed):
    if (K, seed) not in _cache: _cache[(K, seed)] = kmeans(Ptr, K, n_init=3, seed=seed)[1]
    lab = _cache[(K, seed)]; Q = np.zeros((len(yn), NC))
    for c in range(K):
        m = lab == c
        Q[m] = np.bincount(yn[m], minlength=NC) / max(m.sum(), 1)
    return Q

def repair(yn, method, k, tau, seed, K=40, alpha=0.5):
    Q = knn_dist(yn, k)
    if method == "combo": Q = alpha * Q + (1 - alpha) * cluster_dist(yn, K, seed)
    pred, conf = Q.argmax(1), Q.max(1)
    flag = (pred != yn) & (conf >= tau)
    n = len(yn); ones = np.ones(n); allk = np.ones(n, bool)
    if method in ("knn_relabel", "combo"):
        y2 = yn.copy(); y2[flag] = pred[flag]; return y2, ones, allk
    if method == "knn_filter": return yn, ones, ~flag
    if method == "soft_weight": return yn, Q[np.arange(n), yn] + 1e-3, allk

def fit_eval(ya, w, keep, Xe, ye):
    return accuracy_score(ye, svm().fit(Xtr[keep], ya[keep], sample_weight=w[keep]).predict(Xe))

METHODS = ["knn_relabel", "knn_filter", "soft_weight", "combo"]
HP = {"knn_relabel": [(k, t) for k in (5, 10, 15) for t in (.5, .7, .9)],
      "knn_filter":  [(k, t) for k in (5, 10, 15) for t in (.5, .7, .9)],
      "combo":       [(k, t) for k in (5, 10, 15) for t in (.4, .5, .6)],
      "soft_weight": [(k, 0) for k in (5, 10, 15)]}

for sname, sett in SETTINGS.items():
    out = {m: [] for m in ["noisy"] + METHODS}
    for seed in range(N_SEEDS):
        yn = corrupt(ytr, sett, np.random.default_rng(1000 + seed))
        yvn = corrupt(yva, sett, np.random.default_rng(5000 + seed))   # noisy validation
        out["noisy"].append(fit_eval(yn, np.ones(len(yn)), np.ones(len(yn), bool), Xte, yte))
        for m in METHODS:
            # choose (k, tau) with noisy labels only
            bhp = max(HP[m], key=lambda hp: fit_eval(*repair(yn, m, hp[0], hp[1], seed), Xva, yvn))
            out[m].append(fit_eval(*repair(yn, m, bhp[0], bhp[1], seed), Xte, yte))
    print(sname, {m: "%.3f±%.3f" % (np.mean(v), np.std(v, ddof=1)) for m, v in out.items()})

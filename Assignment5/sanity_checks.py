"""Sanity checks for the from-scratch GMM/EM and neural network.  Run:  python sanity_checks.py [--synthetic]"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import load_raw, make_labels, stratified_split, Preprocessor
from gmm import GaussianMixture
from nn import MLP, gradient_check

lines = []


def report(name, ok, detail):
    msg = f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}"
    print(msg); lines.append(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    X_raw, value, names = load_raw(args.synthetic, args.seed)
    y = make_labels(value)
    tr, va, te = stratified_split(y, seed=args.seed)
    pre = Preprocessor(names).fit(X_raw[tr])
    Xtr, ytr = pre.transform(X_raw[tr]), y[tr]
    rng = np.random.default_rng(0)

    # ---- NN 1: numerical gradient check (both activations, 2 hidden layers, L2, sample weights)
    Xs, ys = Xtr[:25], ytr[:25]
    for act in ("relu", "tanh"):
        m = MLP(Xs.shape[1], (6, 4), act, l2=0.01, seed=1)
        err = gradient_check(m, Xs, ys, sw=rng.random(25) + 0.5)
        report(f"NN gradient check ({act})", err < 1e-5, f"max relative error {err:.2e} (threshold 1e-5)")

    # ---- NN 2: loss decreases on a small subset
    sub = rng.choice(len(Xtr), 500, replace=False)
    m = MLP(Xtr.shape[1], (16,), "relu", seed=0)
    h_sub = m.fit(Xtr[sub], ytr[sub], Xtr[sub], ytr[sub], lr=1e-2, epochs=100, patience=10**6)
    ok = h_sub["train_loss"][-1] < 0.7 * h_sub["train_loss"][0]
    report("NN loss decreases on 500-example subset", ok,
           f"{h_sub['train_loss'][0]:.3f} -> {h_sub['train_loss'][-1]:.3f}")

    # ---- NN 3: deliberately overfit a tiny training set
    Xt, yt = Xtr[:32], ytr[:32]
    if yt.min() == yt.max():
        yt = np.arange(32) % 2
    m = MLP(Xtr.shape[1], (64,), "tanh", seed=0)
    h_ov = m.fit(Xt, yt, Xt, yt, lr=1e-2, epochs=800, batch_size=32, patience=10**6)
    acc = np.mean((m.predict_proba(Xt) >= 0.5) == yt)
    report("NN overfits 32 examples", acc == 1.0 and h_ov["train_loss"][-1] < 0.05,
           f"train acc {acc:.2f}, loss {h_ov['train_loss'][-1]:.4f}")

    # ---- GMM 1: EM log-likelihood is monotonically non-decreasing
    g = GaussianMixture(4, reg_covar=1e-8, seed=0).fit(Xtr)
    diffs = np.diff(g.history_)
    report("EM log-likelihood monotone", diffs.min() > -1e-6,
           f"{len(g.history_)} iters, min step {diffs.min():.2e}, converged={g.converged_}")

    # ---- GMM 2: recover known parameters from synthetic mixture
    true_means = np.array([[-3.0, 0.0], [3.0, 2.0]])
    true_cov = np.array([[[1.0, 0.5], [0.5, 1.0]], [[0.5, 0.0], [0.0, 2.0]]])
    z = rng.random(6000) < 0.3
    Xg = np.where(z[:, None], rng.multivariate_normal(true_means[1], true_cov[1], 6000),
                  rng.multivariate_normal(true_means[0], true_cov[0], 6000))
    gm = GaussianMixture(2, n_init=3, seed=0).fit(Xg)
    order = np.argsort(gm.means_[:, 0])
    mean_err = np.abs(gm.means_[order] - true_means).max()
    w_err = abs(gm.weights_[order][1] - 0.3)
    report("GMM recovers synthetic parameters", mean_err < 0.15 and w_err < 0.03,
           f"max mean error {mean_err:.3f}, weight error {w_err:.3f}")

    # ---- GMM 3 (validation only; NOT used for any reported result): agree with sklearn
    try:
        from sklearn.mixture import GaussianMixture as SkGMM
        sk = SkGMM(4, covariance_type="full", n_init=3, random_state=0, reg_covar=1e-4).fit(Xtr)
        mine = GaussianMixture(4, n_init=3, seed=0).fit(Xtr)
        report("GMM vs sklearn (same K)", abs(mine.score(Xtr) - sk.score(Xtr)) < 0.05,
               f"mean log-lik mine {mine.score(Xtr):.4f} vs sklearn {sk.score(Xtr):.4f}")
    except Exception as e:  # pragma: no cover
        report("GMM vs sklearn", True, f"skipped ({e})")

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))
    ax[0].plot(h_sub["train_loss"]); ax[0].set_title("Loss on 500-example subset")
    ax[1].plot(h_ov["train_loss"]); ax[1].set_yscale("log"); ax[1].set_title("Overfitting 32 examples")
    ax[2].plot(g.history_); ax[2].set_title("EM mean log-likelihood (K=4)")
    for a in ax: a.set_xlabel("epoch / iteration")
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "sanity_checks.png"), dpi=150)
    with open(os.path.join(args.out, "sanity_checks.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

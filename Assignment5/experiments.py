"""Main experiments for CSE 242 Assignment 5.

Project question
    Do the latent subpopulations found by an unsupervised GMM (fit WITHOUT labels) explain where a
    neural network succeeds/fails at predicting high-value California census block groups, and does
    giving the network the GMM's soft responsibilities as features help?

Usage:   python experiments.py                # full run  (~10-20 min on a laptop)
         python experiments.py --quick        # fast smoke run
         python experiments.py --synthetic    # offline smoke test with fake data (no download)
Model selection uses TRAIN/VALIDATION only. The TEST split is touched only to report final numbers.
"""
import argparse, csv, json, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from data import load_raw, make_labels, stratified_split, Preprocessor, LAT_IDX, LON_IDX
from gmm import GaussianMixture, KMeans
from nn import MLP
from utils import evaluate

METRICS = ["acc", "bal_acc", "f1", "auc", "bce"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def savefig(out, name):
    plt.tight_layout(); plt.savefig(os.path.join(out, name), dpi=150); plt.close()


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


# ===================================================================== data
def prepare(args):
    X_raw, value, names = load_raw(args.synthetic, args.seed)
    y = make_labels(value)
    tr, va, te = stratified_split(y, seed=args.seed)
    pre = Preprocessor(names).fit(X_raw[tr])
    D = dict(names=names, y=dict(tr=y[tr], va=y[va], te=y[te]),
             raw=dict(tr=X_raw[tr], va=X_raw[va], te=X_raw[te]),
             X={k: pre.transform(X_raw[i]) for k, i in (("tr", tr), ("va", va), ("te", te))})
    log(f"data: train {len(tr)}, val {len(va)}, test {len(te)}; positive rate {y.mean():.3f}")
    return D


# ===================================================================== Part 2: GMM
def gmm_analysis(D, args, out):
    Xtr, Xva, Xte = D["X"]["tr"], D["X"]["va"], D["X"]["te"]
    Ks = [1, 2, 4, 8] if args.quick else [1, 2, 3, 4, 5, 6, 8, 10, 12]
    rows, n_stab = [], (3 if args.quick else 5)
    for K in Ks:
        g = GaussianMixture(K, args.cov, n_init=3, seed=args.seed).fit(Xtr)
        labs = [GaussianMixture(K, args.cov, n_init=1, seed=100 + s).fit(Xtr).predict(Xva) for s in range(n_stab)]
        aris = [adjusted_rand_score(labs[i], labs[j]) for i in range(n_stab) for j in range(i + 1, n_stab)]
        rows.append(dict(K=K, train_ll=g.score(Xtr), val_ll=g.score(Xva), bic=g.bic(Xtr), aic=g.aic(Xtr),
                         ari_mean=float(np.mean(aris)), ari_std=float(np.std(aris)), n_iter=g.n_iter_))
        log(f"GMM K={K:2d}: val_ll {rows[-1]['val_ll']:.4f} BIC {rows[-1]['bic']:.0f} stability ARI {rows[-1]['ari_mean']:.3f}")
    write_csv(os.path.join(out, "gmm_model_selection.csv"), list(rows[0]),
              [list(r.values()) for r in rows])

    k_bic = Ks[int(np.argmin([r["bic"] for r in rows]))]
    k_val = Ks[int(np.argmax([r["val_ll"] for r in rows]))]
    K = args.k or k_bic
    log(f"GMM selection: BIC picks K={k_bic}, held-out log-lik picks K={k_val}; using K={K}")

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].plot(Ks, [r["bic"] for r in rows], "o-", label="BIC (train)")
    ax[0].plot(Ks, [r["aic"] for r in rows], "s-", label="AIC (train)")
    ax[0].set_xlabel("K"); ax[0].set_ylabel("criterion (lower = better)"); ax[0].legend()
    ax[1].plot(Ks, [r["train_ll"] for r in rows], "o-", label="train")
    ax[1].plot(Ks, [r["val_ll"] for r in rows], "s-", label="validation")
    ax[1].set_xlabel("K"); ax[1].set_ylabel("mean log-likelihood"); ax[1].legend()
    ax[2].errorbar(Ks, [r["ari_mean"] for r in rows], [r["ari_std"] for r in rows], fmt="o-", capsize=3)
    ax[2].set_xlabel("K"); ax[2].set_ylabel(f"pairwise ARI across {n_stab} inits (val)")
    ax[2].set_title("Stability of hard assignments")
    savefig(out, "gmm_model_selection.png")

    # ---- final GMM (unsupervised: fit on training features only, labels never used)
    gmm = GaussianMixture(K, args.cov, n_init=5, seed=args.seed).fit(Xtr)
    R = {k: gmm.predict_proba(D["X"][k]) for k in ("tr", "va", "te")}
    comp = {k: R[k].argmax(1) for k in R}

    # ---- interpretation table (labels used only AFTER fitting, for description)
    names, raw, ytr = D["names"], D["raw"]["tr"], D["y"]["tr"]
    order = np.argsort(-np.bincount(comp["tr"], minlength=K))
    header = ["component", "weight", "n_train", "pos_rate"] + [f"median_{n}" for n in names]
    tab = []
    for k in order:
        m = comp["tr"] == k
        if m.sum() == 0:
            continue
        tab.append([k, f"{gmm.weights_[k]:.3f}", int(m.sum()), f"{ytr[m].mean():.3f}"] +
                   [f"{np.median(raw[m, j]):.2f}" for j in range(raw.shape[1])])
    write_csv(os.path.join(out, "gmm_components.csv"), header, tab)

    # ---- GMM vs K-means
    km = KMeans(K, seed=args.seed).fit(Xtr)
    ari = adjusted_rand_score(comp["tr"], km.labels_)
    maxr = R["tr"].max(1)
    soft = dict(ari_gmm_vs_kmeans=float(ari), mean_max_resp=float(maxr.mean()),
                frac_max_resp_below_0_9=float((maxr < 0.9).mean()), frac_max_resp_below_0_7=float((maxr < 0.7).mean()))
    log(f"GMM vs KMeans (K={K}): ARI {ari:.3f}; mean max-responsibility {maxr.mean():.3f}; "
        f"{100 * soft['frac_max_resp_below_0_9']:.1f}% of points have max resp < 0.9")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    lat, lon = raw[:, LAT_IDX], raw[:, LON_IDX]
    sc = ax[0].scatter(lon, lat, c=comp["tr"], s=3, cmap="tab20"); ax[0].set_title(f"GMM components (K={K}), train")
    ax[1].scatter(lon, lat, c=km.labels_, s=3, cmap="tab20"); ax[1].set_title("K-means clusters (hard)")
    ax[2].hist(maxr, bins=40); ax[2].set_xlabel("max responsibility per point"); ax[2].set_ylabel("count")
    ax[2].set_title("GMM assignment certainty (K-means = always 1)")
    for a in ax[:2]: a.set_xlabel("Longitude"); a.set_ylabel("Latitude")
    savefig(out, "gmm_components_map.png")

    # component profile heat-map (standardized component means)
    fig, ax = plt.subplots(figsize=(8, 0.5 * K + 2))
    im = ax.imshow(gmm.means_[order], aspect="auto", cmap="coolwarm", vmin=-2, vmax=2)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticks(range(K)); ax.set_yticklabels([f"comp {k}" for k in order])
    plt.colorbar(im, label="standardized mean"); ax.set_title("GMM component profiles")
    savefig(out, "gmm_component_profiles.png")

    # label vs component cross-tab (post-hoc)
    write_csv(os.path.join(out, "gmm_vs_kmeans_crosstab.csv"), ["gmm_comp"] + [f"kmeans_{j}" for j in range(K)],
              [[i] + [int(((comp["tr"] == i) & (km.labels_ == j)).sum()) for j in range(K)] for i in range(K)])
    return dict(gmm=gmm, K=K, R=R, comp=comp, rows=rows, soft=soft, k_bic=k_bic, k_val=k_val)


# ===================================================================== Part 3/4: supervised
def features(kind, D, R, split):
    X = D["X"][split]
    return {"base": X, "aug": np.hstack([X, R[split]]), "resp": R[split]}[kind]


def run_nn(cfg, D, R, seed, lr, epochs, patience):
    Ftr, Fva, Fte = (features(cfg.get("feats", "base"), D, R, s) for s in ("tr", "va", "te"))
    model = MLP(Ftr.shape[1], cfg.get("hidden", (32,)), cfg.get("activation", "relu"), cfg.get("l2", 0.0), seed)
    hist = model.fit(Ftr, D["y"]["tr"], Fva, D["y"]["va"], lr=lr, epochs=epochs, batch_size=128,
                     class_weight=cfg.get("class_weight"), patience=patience, seed=seed)
    return model, hist, model.predict_proba(Fte), model.predict_proba(Fva)


def summarize(rows):
    return {m: (float(np.mean([r[m] for r in rows])), float(np.std([r[m] for r in rows]))) for m in rows[0]}


def select_lr(D, R, args, epochs, patience):
    """Pick learning rate by VALIDATION loss of the base architecture."""
    res = {}
    for lr in (1e-3, 3e-3, 1e-2):
        vals = []
        for s in range(2):
            m, h, _, pva = run_nn({}, D, R, s, lr, epochs, patience)
            vals.append(m.bce(D["X"]["va"], D["y"]["va"]))
        res[lr] = float(np.mean(vals)); log(f"lr={lr:g}: mean val BCE {res[lr]:.4f}")
    return min(res, key=res.get), res


def baselines(D, R, comp, seeds_unused=None):
    yte, ytr = D["y"]["te"], D["y"]["tr"]
    out = {}
    out["Majority class"] = evaluate(yte, np.full(len(yte), ytr.mean()))
    for name, kind in (("Logistic regression", "base"), ("Logistic regression + GMM resp.", "aug")):
        lr = LogisticRegression(max_iter=2000).fit(features(kind, D, R, "tr"), ytr)
        out[name] = evaluate(yte, lr.predict_proba(features(kind, D, R, "te"))[:, 1])
    K = R["tr"].shape[1]
    rate = np.array([ytr[comp["tr"] == k].mean() if (comp["tr"] == k).any() else ytr.mean() for k in range(K)])
    out["GMM-component majority"] = evaluate(yte, rate[comp["te"]])
    return {k: {m: (v[m], 0.0) for m in v} for k, v in out.items()}


def supervised_experiments(D, G, args, out):
    R, comp = G["R"], G["comp"]
    epochs, patience = (40, 6) if args.quick else (150, 15)
    seeds = list(range(3 if args.quick else args.n_seeds))
    lr, lr_res = select_lr(D, R, args, epochs, patience)
    log(f"selected lr={lr:g}")

    configs = [
        ("NN base (32 ReLU)", {}),
        ("NN width 8", dict(hidden=(8,))),
        ("NN width 128", dict(hidden=(128,))),
        ("NN depth 2 (32-32)", dict(hidden=(32, 32))),
        ("NN tanh", dict(activation="tanh")),
        ("NN L2 1e-3", dict(l2=1e-3)),
        ("NN class-weighted", dict(class_weight="balanced")),
        ("NN + GMM resp. features", dict(feats="aug")),
        ("NN GMM resp. only", dict(feats="resp")),
    ]
    if args.quick:
        configs = [c for c in configs if c[0] in ("NN base (32 ReLU)", "NN width 8", "NN + GMM resp. features")]

    results = baselines(D, R, comp)
    probs, hists = {}, {}
    for name, cfg in configs:
        rows, best_eps = [], []
        probs[name], hists[name] = [], []
        for s in seeds:
            model, hist, pte, _ = run_nn(cfg, D, R, s, lr, epochs, patience)
            rows.append(evaluate(D["y"]["te"], pte)); best_eps.append(hist["best_epoch"] + 1)
            probs[name].append(pte); hists[name].append(hist)
        results[name] = summarize(rows); results[name]["best_epoch"] = (float(np.mean(best_eps)), float(np.std(best_eps)))
        log(f"{name:28s} AUC {results[name]['auc'][0]:.4f}±{results[name]['auc'][1]:.4f}  acc {results[name]['acc'][0]:.4f}")

    # library comparison (same architecture) -- comparison only
    rows = []
    for s in seeds:
        sk = MLPClassifier((32,), activation="relu", early_stopping=True, max_iter=300, random_state=s)
        sk.fit(D["X"]["tr"], D["y"]["tr"]); rows.append(evaluate(D["y"]["te"], sk.predict_proba(D["X"]["te"])[:, 1]))
    results["sklearn MLP (32 ReLU) [comparison]"] = summarize(rows)
    for k in results:
        results[k].setdefault("best_epoch", (float("nan"), 0.0))

    # ---- results table
    cols = METRICS + ["best_epoch"]
    with open(os.path.join(out, "results_table.md"), "w") as f:
        f.write("| Model | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n")
        for k, v in results.items():
            f.write(f"| {k} | " + " | ".join(f"{v[c][0]:.4f} ± {v[c][1]:.4f}" if v[c][1] > 0 else f"{v[c][0]:.4f}" for c in cols) + " |\n")
    json.dump(dict(results=results, lr_selection={str(k): v for k, v in lr_res.items()}, lr=lr),
              open(os.path.join(out, "results.json"), "w"), indent=2)

    # ---- training curves
    base = "NN base (32 ReLU)"
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for s, h in enumerate(hists[base]):
        ax[0].plot(h["train_loss"], c="C0", alpha=.5, label="train" if s == 0 else None)
        ax[0].plot(h["val_loss"], c="C1", alpha=.5, label="validation" if s == 0 else None)
        ax[1].plot(h["val_acc"], c="C2", alpha=.6)
    ax[0].set_title(f"{base}: BCE per epoch (one line per seed)"); ax[0].legend(); ax[0].set_xlabel("epoch")
    ax[1].set_title("validation accuracy"); ax[1].set_xlabel("epoch")
    for name in hists:
        ax[2].plot(hists[name][0]["val_loss"], label=name)
    ax[2].set_title("validation BCE (seed 0), all variants"); ax[2].set_xlabel("epoch"); ax[2].legend(fontsize=6)
    savefig(out, "training_curves.png")

    # ---- bar chart of AUC
    names = list(results)
    fig, ax = plt.subplots(figsize=(9, 0.4 * len(names) + 1.5))
    ax.barh(names, [results[n]["auc"][0] for n in names], xerr=[results[n]["auc"][1] for n in names])
    lo = min(results[n]["auc"][0] for n in names)
    ax.set_xlim(max(0.45, lo - 0.02), 1.0); ax.set_xlabel("test AUC (mean ± std over seeds)"); ax.invert_yaxis()
    savefig(out, "results_auc.png")
    return dict(results=results, probs=probs, lr=lr, epochs=epochs, patience=patience, seeds=seeds)


def data_fraction_experiment(D, G, S, args, out):
    R = G["R"]
    fracs = [0.05, 0.1, 0.25, 0.5, 1.0] if not args.quick else [0.1, 1.0]
    seeds = list(range(2 if args.quick else 3))
    series = {"NN base": [], "NN + GMM resp.": [], "Logistic regression": []}
    for f in fracs:
        accum = {k: [] for k in series}
        for s in seeds:
            rng = np.random.default_rng(1000 + s)
            idx = rng.choice(len(D["y"]["tr"]), max(50, int(f * len(D["y"]["tr"]))), replace=False)
            for name, kind in (("NN base", "base"), ("NN + GMM resp.", "aug")):
                Ftr, Fva, Fte = (features(kind, D, R, sp) for sp in ("tr", "va", "te"))
                m = MLP(Ftr.shape[1], (32,), "relu", 0.0, s)
                m.fit(Ftr[idx], D["y"]["tr"][idx], Fva, D["y"]["va"], lr=S["lr"], epochs=S["epochs"], patience=S["patience"], seed=s)
                accum[name].append(roc_auc_score(D["y"]["te"], m.predict_proba(Fte)))
            lrm = LogisticRegression(max_iter=2000).fit(D["X"]["tr"][idx], D["y"]["tr"][idx])
            accum["Logistic regression"].append(roc_auc_score(D["y"]["te"], lrm.predict_proba(D["X"]["te"])[:, 1]))
        for k in series:
            series[k].append((float(np.mean(accum[k])), float(np.std(accum[k]))))
        log(f"train fraction {f:.2f}: " + ", ".join(f"{k} {series[k][-1][0]:.4f}" for k in series))
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, v in series.items():
        ax.errorbar(fracs, [a for a, _ in v], [b for _, b in v], marker="o", capsize=3, label=k)
    ax.set_xscale("log"); ax.set_xlabel("fraction of labeled training data"); ax.set_ylabel("test AUC"); ax.legend()
    savefig(out, "data_fraction.png")
    json.dump(dict(fractions=fracs, series=series), open(os.path.join(out, "data_fraction.json"), "w"), indent=2)


# ===================================================================== Part 4.2: error analysis
def subgroup_analysis(D, G, S, out):
    gmm, K, comp = G["gmm"], G["K"], G["comp"]
    yte = D["y"]["te"]
    P = np.array(S["probs"]["NN base (32 ReLU)"])           # (seeds, n_test)
    err = ((P >= 0.5) != yte[None]).astype(float)           # per-seed error indicators
    ytr = D["y"]["tr"]

    rows, header = [], ["component", "n_test", "pos_rate_test", "NN_error_mean", "NN_error_std", "comp_majority_error", "within_comp_AUC"]
    for k in range(K):
        m = comp["te"] == k
        if m.sum() < 5:
            continue
        per_seed = err[:, m].mean(1)
        tr_rate = ytr[comp["tr"] == k].mean() if (comp["tr"] == k).any() else ytr.mean()
        maj_err = float(np.mean((tr_rate >= 0.5) != yte[m]))
        auc = roc_auc_score(yte[m], P[:, m].mean(0)) if len(np.unique(yte[m])) > 1 else float("nan")
        rows.append([k, int(m.sum()), f"{yte[m].mean():.3f}", f"{per_seed.mean():.4f}", f"{per_seed.std():.4f}", f"{maj_err:.4f}", f"{auc:.4f}"])
    write_csv(os.path.join(out, "subgroup_by_component.csv"), header, rows)

    # density quartiles (thresholds from TRAIN log-density): are errors concentrated in unusual regions?
    ld_tr, ld_te = gmm.score_samples(D["X"]["tr"]), gmm.score_samples(D["X"]["te"])
    edges = np.quantile(ld_tr, [0.25, 0.5, 0.75])
    q = np.digitize(ld_te, edges)
    dens_err = [(err[:, q == i].mean(1).mean(), err[:, q == i].mean(1).std(), int((q == i).sum())) for i in range(4)]
    write_csv(os.path.join(out, "subgroup_by_density.csv"), ["density_quartile(0=lowest)", "error_mean", "error_std", "n"],
              [[i, *d] for i, d in enumerate(dens_err)])

    # confidence calibration of the (seed-0) model
    p0 = P[0]; conf = np.maximum(p0, 1 - p0); correct = ((p0 >= 0.5) == yte)
    bins = np.linspace(0.5, 1.0, 6); bi = np.clip(np.digitize(conf, bins) - 1, 0, 4)
    conf_acc = [(float(correct[bi == i].mean()) if (bi == i).any() else np.nan, int((bi == i).sum())) for i in range(5)]

    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    r = np.array([[float(x) for x in row[3:6]] for row in rows]); ks = [row[0] for row in rows]
    x = np.arange(len(ks))
    ax[0, 0].bar(x - .2, r[:, 0], .4, yerr=r[:, 1], label="NN (mean ± std over seeds)")
    ax[0, 0].bar(x + .2, r[:, 2], .4, label="component-majority baseline")
    ax[0, 0].set_xticks(x); ax[0, 0].set_xticklabels(ks); ax[0, 0].set_xlabel("GMM component"); ax[0, 0].set_ylabel("test error"); ax[0, 0].legend()
    ax[0, 0].set_title("Error by GMM component")
    ax[0, 1].bar(range(4), [d[0] for d in dens_err], yerr=[d[1] for d in dens_err])
    ax[0, 1].set_xticks(range(4)); ax[0, 1].set_xticklabels(["Q1 (rarest)", "Q2", "Q3", "Q4 (densest)"])
    ax[0, 1].set_ylabel("test error"); ax[0, 1].set_title("Error by GMM log-density quartile")
    ax[1, 0].bar(range(5), [a for a, _ in conf_acc]); ax[1, 0].plot([-.5, 4.5], [.5, 1.0], "k--", label="ideal")
    ax[1, 0].set_xticks(range(5)); ax[1, 0].set_xticklabels([f"{bins[i]:.1f}-{bins[i + 1]:.1f}\n(n={conf_acc[i][1]})" for i in range(5)])
    ax[1, 0].set_xlabel("model confidence max(p, 1-p)"); ax[1, 0].set_ylabel("accuracy"); ax[1, 0].legend(); ax[1, 0].set_title("Accuracy vs confidence (seed 0)")
    raw = D["raw"]["te"]; wrong = (p0 >= 0.5) != yte
    ax[1, 1].scatter(raw[~wrong, LON_IDX], raw[~wrong, LAT_IDX], s=2, c="lightgray", label="correct")
    ax[1, 1].scatter(raw[wrong, LON_IDX], raw[wrong, LAT_IDX], s=5, c="red", label="misclassified")
    ax[1, 1].set_xlabel("Longitude"); ax[1, 1].set_ylabel("Latitude"); ax[1, 1].legend(); ax[1, 1].set_title("Where the model errs (test, seed 0)")
    savefig(out, "error_analysis.png")
    log("subgroup analysis written")


# ===================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="fake data, offline smoke test only")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0, help="seed for the data split / GMM")
    ap.add_argument("--n_seeds", type=int, default=5, help="network seeds per configuration")
    ap.add_argument("--cov", default="full", choices=["full", "diag"])
    ap.add_argument("--k", type=int, default=None, help="override number of GMM components (default: BIC choice)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    np.random.seed(args.seed)

    D = prepare(args)
    G = gmm_analysis(D, args, args.out)
    json.dump(dict(K=G["K"], k_bic=G["k_bic"], k_val=G["k_val"], soft=G["soft"], test_ll=float(G["gmm"].score(D["X"]["te"])),
                   gmm_converged=bool(G["gmm"].converged_), gmm_iters=int(G["gmm"].n_iter_)),
              open(os.path.join(args.out, "gmm_summary.json"), "w"), indent=2)
    S = supervised_experiments(D, G, args, args.out)
    data_fraction_experiment(D, G, S, args, args.out)
    subgroup_analysis(D, G, S, args.out)
    log(f"done. outputs in {args.out}/")


if __name__ == "__main__":
    main()

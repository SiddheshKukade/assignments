"""Feed-forward neural network for binary classification, from scratch (numpy only).

Architecture (H hidden layers, sizes h_1..h_H):
    A_0 = X                                   (n, d)
    Z_l = A_{l-1} W_l + b_l,  A_l = act(Z_l)  W_l: (h_{l-1}, h_l), b_l: (h_l,)    l = 1..H
    z   = A_H w_out + b_out                   w_out: (h_H, 1)
    p   = sigmoid(z)
Loss (weighted binary cross-entropy + optional L2 on weights, not biases):
    L = sum_i s_i * [ softplus(z_i) - y_i z_i ] / sum_i s_i  +  (lambda/2) * sum ||W||^2
    s_i = per-sample weight (1, or class-balanced weights)

Backprop (matrix form):
    dz      = s * (p - y) / sum(s)                       (n, 1)   [softplus/sigmoid + BCE simplify]
    dW_out  = A_H^T dz + lambda W_out,   db_out = sum_rows dz
    dA_H    = dz W_out^T
    for l = H..1:
        dZ_l = dA_l * act'(Z_l)                          (elementwise)
        dW_l = A_{l-1}^T dZ_l + lambda W_l,  db_l = sum_rows dZ_l
        dA_{l-1} = dZ_l W_l^T
"""
import numpy as np


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))  # numerically stable


ACTIVATIONS = {
    "relu": (lambda z: np.maximum(z, 0.0), lambda z, a: (z > 0).astype(z.dtype)),
    "tanh": (np.tanh, lambda z, a: 1.0 - a ** 2),
}


class MLP:
    def __init__(self, n_in, hidden=(32,), activation="relu", l2=0.0, seed=0):
        self.act, self.act_grad = ACTIVATIONS[activation]
        self.activation, self.l2, self.hidden = activation, l2, tuple(hidden)
        rng = np.random.default_rng(seed)
        sizes = [n_in, *hidden, 1]
        self.W, self.b = [], []
        for i in range(len(sizes) - 1):
            fan_in, fan_out = sizes[i], sizes[i + 1]
            hidden_layer = i < len(sizes) - 2
            # He init for ReLU hidden layers, Xavier otherwise
            std = np.sqrt(2.0 / fan_in) if (hidden_layer and activation == "relu") else np.sqrt(2.0 / (fan_in + fan_out))
            self.W.append(rng.normal(0, std, (fan_in, fan_out)))
            self.b.append(np.zeros(fan_out))

    # ---------------------------------------------------------------- forward
    def forward(self, X):
        A, Z = [X], []
        for l in range(len(self.W) - 1):
            Z.append(A[-1] @ self.W[l] + self.b[l])
            A.append(self.act(Z[-1]))
        logit = (A[-1] @ self.W[-1] + self.b[-1]).ravel()
        return logit, A, Z

    def predict_proba(self, X):
        return sigmoid(self.forward(np.asarray(X, dtype=np.float64))[0])

    # ---------------------------------------------------------------- loss
    def bce(self, X, y):
        """Plain (unweighted, unregularized) mean BCE -- used for monitoring/early stopping."""
        z = self.forward(X)[0]
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    def loss(self, X, y, sw=None):
        """Full training objective (weighted BCE + L2)."""
        sw = np.ones(len(y)) if sw is None else sw
        z = self.forward(X)[0]
        data = np.sum(sw * (np.logaddexp(0.0, z) - y * z)) / sw.sum()
        return float(data + 0.5 * self.l2 * sum((W ** 2).sum() for W in self.W))

    # ---------------------------------------------------------------- backprop
    def gradients(self, X, y, sw=None):
        sw = np.ones(len(y)) if sw is None else sw
        logit, A, Z = self.forward(X)
        p = sigmoid(logit)
        dz = (sw * (p - y) / sw.sum())[:, None]                      # (n,1)
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        gW[-1] = A[-1].T @ dz + self.l2 * self.W[-1]
        gb[-1] = dz.sum(0)
        dA = dz @ self.W[-1].T
        for l in reversed(range(len(self.W) - 1)):
            dZ = dA * self.act_grad(Z[l], A[l + 1])
            gW[l] = A[l].T @ dZ + self.l2 * self.W[l]
            gb[l] = dZ.sum(0)
            dA = dZ @ self.W[l].T
        return gW, gb

    # ---------------------------------------------------------------- training
    def fit(self, Xtr, ytr, Xva, yva, lr=3e-3, epochs=100, batch_size=128, optimizer="adam",
            class_weight=None, patience=10, seed=0, verbose=False):
        """Mini-batch training with early stopping on validation BCE (best weights restored)."""
        Xtr, Xva = np.asarray(Xtr, float), np.asarray(Xva, float)
        rng = np.random.default_rng(seed)
        n = len(Xtr)
        if class_weight == "balanced":
            sw_all = (n / (2.0 * np.bincount(ytr, minlength=2)))[ytr]
        else:
            sw_all = np.ones(n)
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        hist = dict(train_loss=[], val_loss=[], val_acc=[])
        best, best_params, best_ep, bad = np.inf, None, 0, 0
        for ep in range(epochs):
            perm = rng.permutation(n)
            for s in range(0, n, batch_size):
                idx = perm[s:s + batch_size]
                gW, gb = self.gradients(Xtr[idx], ytr[idx], sw_all[idx])
                grads = gW + gb
                t += 1
                for i, (p, g) in enumerate(zip(params, grads)):
                    if optimizer == "adam":
                        m[i] = 0.9 * m[i] + 0.1 * g
                        v[i] = 0.999 * v[i] + 0.001 * g * g
                        p -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
                    else:  # SGD with momentum
                        m[i] = 0.9 * m[i] - lr * g
                        p += m[i]
            tr, va = self.bce(Xtr, ytr), self.bce(Xva, yva)
            hist["train_loss"].append(tr); hist["val_loss"].append(va)
            hist["val_acc"].append(float(np.mean((self.predict_proba(Xva) >= 0.5) == yva)))
            if verbose and ep % 10 == 0:
                print(f"  epoch {ep:3d} train {tr:.4f} val {va:.4f}")
            if va < best - 1e-5:
                best, best_ep, bad = va, ep, 0
                best_params = [p.copy() for p in params]
            else:
                bad += 1
                if bad >= patience:
                    break
        for p, bp in zip(params, best_params):  # restore best weights (in-place; W/b share storage)
            p[...] = bp
        hist["best_epoch"] = best_ep
        return hist


def gradient_check(model, X, y, sw=None, eps=1e-5):
    """Max relative error between analytic and central-difference gradients over ALL parameters."""
    gW, gb = model.gradients(X, y, sw)
    analytic = gW + gb
    params = model.W + model.b
    worst = 0.0
    for p, g in zip(params, analytic):
        it = np.nditer(p, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = p[i]
            p[i] = old + eps; lp = model.loss(X, y, sw)
            p[i] = old - eps; lm = model.loss(X, y, sw)
            p[i] = old
            num = (lp - lm) / (2 * eps)
            worst = max(worst, abs(num - g[i]) / max(1e-8, abs(num) + abs(g[i])))
    return worst

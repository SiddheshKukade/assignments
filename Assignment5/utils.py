"""Evaluation metrics shared by all scripts."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score, log_loss)


def evaluate(y, p, thr=0.5):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    pred = (p >= thr).astype(int)
    return dict(acc=accuracy_score(y, pred),
                bal_acc=balanced_accuracy_score(y, pred),
                f1=f1_score(y, pred, zero_division=0),
                auc=roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan"),
                bce=log_loss(y, p, labels=[0, 1]))

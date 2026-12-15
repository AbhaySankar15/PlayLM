"""Probabilistic classification metrics for binary run(0)/pass(1) prediction."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

EPS = 1e-6


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """ECE with equal-width bins: sum_b (n_b / n) * |mean(y_b) - mean(p_b)|."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            rows.append(
                {
                    "bin": b,
                    "n": int(m.sum()),
                    "mean_pred": float(p[m].mean()),
                    "frac_pass": float(y[m].mean()),
                }
            )
    return rows


def evaluate(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, int)
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    pred = (p >= 0.5).astype(int)
    prec, rec, f1, sup = precision_recall_fscore_support(
        y, pred, labels=[0, 1], average=None, zero_division=0
    )
    base = y.mean()
    ll = log_loss(y, p, labels=[0, 1])
    ll_base = log_loss(y, np.full_like(p, base), labels=[0, 1])
    return {
        "n": int(len(y)),
        "pass_rate": float(base),
        "accuracy": float(accuracy_score(y, pred)),
        "log_loss": float(ll),
        # 1 - LL/LL(constant at this set's own base rate): share of uncertainty explained.
        "pseudo_r2": float(1 - ll / ll_base),
        "brier": float(brier_score_loss(y, p)),
        "auc": float(roc_auc_score(y, p)) if 0 < base < 1 else float("nan"),
        "ece": expected_calibration_error(y, p),
        "per_class": {
            name: {
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
                "support": int(sup[i]),
            }
            for i, name in enumerate(["run", "pass"])
        },
    }

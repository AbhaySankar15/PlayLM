"""Uncertainty for model comparisons: paired bootstrap over games.

Plays within a game are correlated (same opponent, script, score state), so we resample
whole *games* (a cluster bootstrap) rather than individual plays. Resampling plays would
understate the uncertainty.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6


def _per_play_log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def paired_bootstrap(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Bootstrap the difference in mean log loss and accuracy, ``a - b``, over groups.

    A negative log-loss difference means model ``a`` is better.
    """
    y = np.asarray(y, float)
    ll_diff = _per_play_log_loss(y, p_a) - _per_play_log_loss(y, p_b)
    acc_diff = ((p_a >= 0.5) == y).astype(float) - ((p_b >= 0.5) == y).astype(float)
    df = pd.DataFrame({"g": groups, "ll": ll_diff, "acc": acc_diff})
    agg = df.groupby("g").agg(ll=("ll", "sum"), acc=("acc", "sum"), n=("ll", "size"))
    sums = agg.to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(agg), size=(n_boot, len(agg)))
    boot = sums[idx].sum(axis=1)  # (n_boot, 3): ll_sum, acc_sum, n
    ll_b = boot[:, 0] / boot[:, 2]
    acc_b = boot[:, 1] / boot[:, 2]
    return {
        "n_groups": int(len(agg)),
        "log_loss_diff": float(ll_diff.mean()),
        "log_loss_diff_ci": [float(np.quantile(ll_b, 0.025)), float(np.quantile(ll_b, 0.975))],
        "p_a_not_better": float((ll_b >= 0).mean()),
        "accuracy_diff": float(acc_diff.mean()),
        "accuracy_diff_ci": [float(np.quantile(acc_b, 0.025)), float(np.quantile(acc_b, 0.975))],
    }


def bootstrap_log_loss(
    y: np.ndarray, p: np.ndarray, groups: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean log loss and its 95% game-bootstrap interval."""
    ll = _per_play_log_loss(np.asarray(y, float), np.asarray(p, float))
    agg = pd.DataFrame({"g": groups, "ll": ll}).groupby("g")["ll"].agg(["sum", "size"])
    sums = agg.to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(agg), size=(n_boot, len(agg)))
    b = sums[idx].sum(axis=1)
    boot = b[:, 0] / b[:, 1]
    return float(ll.mean()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))

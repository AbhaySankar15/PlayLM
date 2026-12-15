"""Regime-aware adaptation: recency/regime sample weights and an in-season offset.

Two ways to let a model trained on 27 seasons react to the *current* offense:

1. **Sample weights** (re-training): each training play gets a weight
       w = 0.5 ** (age / half_life) * (same_hc if same head coach)
                                    * (same_regime if same head coach + OC)
   where ``age`` = target season - play season (0 for earlier games this season).
   Games already played this season share the target's regime, so ``same_regime`` is
   also the "earlier games this season" boost when a coordinator is new.

2. **In-season offset** (post-hoc, 1 parameter): shift the model's log-odds by ``b``,
   fitted on this season's earlier games, using the predictions the model *actually made*
   for those games. A Gaussian prior ``b ~ N(0, tau^2)`` shrinks ``b`` toward 0 when few
   games have been played. This targets the "this offense passes less than history says"
   bias seen in early 2025 with a single number, so it cannot overfit much.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from playlm.data.regimes import head_coach, regime

EPS = 1e-6


@dataclass(frozen=True)
class RegimeWeights:
    half_life: float | None = None  # seasons; None = no decay
    same_hc: float = 1.0
    same_regime: float = 1.0

    @property
    def is_uniform(self) -> bool:
        return self.half_life is None and self.same_hc == 1.0 and self.same_regime == 1.0

    def weights(self, train_seasons: pd.Series, target_season: int) -> np.ndarray:
        seasons = train_seasons.to_numpy()
        age = (target_season - seasons).astype(float)
        if (age < 0).any():
            raise ValueError("training data must not come from a later season")
        w = np.ones(len(seasons))
        if self.half_life is not None:
            w *= 0.5 ** (age / self.half_life)
        uniq = np.unique(seasons)
        if self.same_hc != 1.0:
            hc = head_coach(target_season)
            same = {s: head_coach(int(s)) == hc for s in uniq}
            w *= np.where([same[s] for s in seasons], self.same_hc, 1.0)
        if self.same_regime != 1.0:
            rg = regime(target_season)
            same = {s: regime(int(s)) == rg for s in uniq}
            w *= np.where([same[s] for s in seasons], self.same_regime, 1.0)
        return w * len(w) / w.sum()  # mean 1, so regularization strength is unchanged

    def label(self) -> str:
        hl = "inf" if self.half_life is None else f"{self.half_life:g}"
        return f"hl{hl}_hc{self.same_hc:g}_rg{self.same_regime:g}"


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_offset(p_prev: np.ndarray, y_prev: np.ndarray, tau: float, n_iter: int = 25) -> float:
    """MAP estimate of a log-odds shift ``b`` given earlier predictions and outcomes."""
    if len(p_prev) == 0 or tau <= 0:
        return 0.0
    z = _logit(np.asarray(p_prev, float))
    y = np.asarray(y_prev, float)
    b = 0.0
    for _ in range(n_iter):  # Newton's method on a concave objective
        q = 1 / (1 + np.exp(-(z + b)))
        grad = np.sum(y - q) - b / tau**2
        hess = -np.sum(q * (1 - q)) - 1 / tau**2
        step = grad / hess
        b -= step
        if abs(step) < 1e-8:
            break
    return float(b)


def apply_offset(p: np.ndarray, b: float) -> np.ndarray:
    return 1 / (1 + np.exp(-(_logit(np.asarray(p, float)) + b)))


def in_season_offsets(pred: pd.DataFrame, tau: float, p_col: str = "p_pass") -> np.ndarray:
    """Apply the in-season offset game by game.

    ``pred`` holds walk-forward predictions with columns season, week, y and ``p_col``.
    For each game, ``b`` is fitted on that season's strictly earlier weeks only.
    """
    out = np.empty(len(pred))
    for _season, g in pred.groupby("season", sort=False):
        for wk in sorted(g["week"].unique()):
            now = g["week"] == wk
            prev = g["week"] < wk
            b = fit_offset(g.loc[prev, p_col].to_numpy(), g.loc[prev, "y"].to_numpy(), tau)
            out[pred.index.get_indexer(g.index[now])] = apply_offset(
                g.loc[now, p_col].to_numpy(), b
            )
    return out

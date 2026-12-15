"""n-gram ("Markov") models over play tokens: next-token prediction without neural nets.

P(pass | last n-1 tokens[, situation]) is estimated from counts with hierarchical
(Dirichlet / m-estimate) back-off: each order's estimate is shrunk toward the estimate
of the next-shorter context,

    p_k(ctx) = (passes(ctx_k) + m * p_{k-1}(ctx)) / (count(ctx_k) + m),

down to p_0 = the training pass rate. Long contexts with little data fall back smoothly
to shorter ones — the same idea as smoothing in classical language models.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from playlm.models.baselines import situation_key


class NGramModel:
    def __init__(
        self, order: int = 3, m: float = 10.0, scope: str = "game", situation: bool = False
    ) -> None:
        if order < 1:
            raise ValueError("order must be >= 1")
        self.order = order
        self.m = m
        self.col = {
            "game": "hist_game",
            "drive": "hist_drive",
            "game_outcome": "hist_game_outcome",
            "drive_outcome": "hist_drive_outcome",
        }[scope]
        self.situation = situation

    def _contexts(self, X: pd.DataFrame) -> list[list[str]]:
        """For each row, context keys of increasing length (0 .. order-1 tokens)."""
        hist = X[self.col].astype(str).to_numpy()
        sit = situation_key(X).to_numpy() if self.situation else None
        out = []
        for i, h in enumerate(hist):
            prefix = f"{sit[i]}|" if sit is not None else ""
            keys = [prefix + (h[len(h) - k :] if k else "") for k in range(self.order)]
            out.append(keys)
        return out

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> NGramModel:
        self.prior_ = float(np.mean(y))
        self.counts_ = defaultdict(lambda: [0.0, 0.0])  # key -> [passes, total]
        for keys, label in zip(self._contexts(X), y, strict=True):
            for k, key in enumerate(keys):
                c = self.counts_[(k, key)]
                c[0] += label
                c[1] += 1
        return self

    def _predict_one(self, keys: list[str]) -> float:
        p = self.prior_
        for k, key in enumerate(keys):
            passes, total = self.counts_.get((k, key), (0.0, 0.0))
            p = (passes + self.m * p) / (total + self.m)
        return p

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.array([self._predict_one(k) for k in self._contexts(X)])

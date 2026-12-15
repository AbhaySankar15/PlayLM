"""Non-learned / count-based baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd

from playlm.analysis.profile import distance_bucket


class PriorModel:
    """Predicts the training pass rate for every play (the 'know nothing' baseline)."""

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> PriorModel:
        self.p_ = float(np.mean(y))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.p_)


def situation_key(X: pd.DataFrame, use_field_zone: bool = False) -> pd.Series:
    down = X["down"].astype(int).astype(str)
    dist = distance_bucket(X["ydstogo"]).astype(str)
    key = down + "|" + dist
    if use_field_zone:
        zone = pd.cut(
            X["yardline_100"], [0, 10, 20, 80, 100], labels=["gl", "rz", "mid", "own"]
        ).astype(str)
        key = key + "|" + zone
    return key


class SituationLookup:
    """Empirical pass rate per (down, distance bucket[, field zone]) cell.

    Uses an m-estimate (additive smoothing toward the global prior with strength ``m``)
    so that rare cells do not produce extreme probabilities.
    """

    def __init__(self, m: float = 20.0, use_field_zone: bool = False) -> None:
        self.m = m
        self.use_field_zone = use_field_zone

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> SituationLookup:
        self.prior_ = float(np.mean(y))
        df = pd.DataFrame({"k": situation_key(X, self.use_field_zone).to_numpy(), "y": y})
        agg = df.groupby("k")["y"].agg(["sum", "count"])
        self.table_ = ((agg["sum"] + self.m * self.prior_) / (agg["count"] + self.m)).to_dict()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        keys = situation_key(X, self.use_field_zone)
        return keys.map(self.table_).fillna(self.prior_).to_numpy(float)

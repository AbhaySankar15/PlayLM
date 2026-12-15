"""Error analysis helpers: slice metrics and confident mistakes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from playlm.analysis.profile import distance_bucket
from playlm.evaluation.metrics import EPS


def add_slices(df: pd.DataFrame) -> pd.DataFrame:
    """Add human-readable situation slices (requires the feature-table columns)."""
    out = df.copy()
    out["dist"] = distance_bucket(out["ydstogo"]).astype(str)
    out["down_dist"] = out["down"].astype(int).astype(str) + " & " + out["dist"]
    out["field"] = pd.cut(
        out["yardline_100"],
        [0, 10, 20, 50, 80, 100],
        labels=["goal line (≤10)", "red zone (11–20)", "opp half", "own 20–50", "own ≤20"],
    ).astype(str)
    sd = out["score_differential"]
    out["score_state"] = np.select(
        [sd <= -9, sd < 0, sd == 0, sd < 9],
        ["trail 9+", "trail 1–8", "tied", "lead 1–8"],
        "lead 9+",
    )
    out["phase"] = np.select(
        [out["half_seconds_remaining"] <= 120, out["qtr"] <= 2],
        ["final 2 min of half", "1st half"],
        "2nd half",
    )
    return out


def slice_metrics(df: pd.DataFrame, by: str, min_n: int = 30) -> pd.DataFrame:
    p = df["p_pass"].clip(EPS, 1 - EPS)
    y = df["y"]
    d = df.assign(
        correct=((p >= 0.5).astype(int) == y).astype(float),
        ll=-(y * np.log(p) + (1 - y) * np.log(1 - p)),
        base_correct=np.maximum(y.mean(), 1 - y.mean()),
    )
    g = d.groupby(by, observed=True)
    out = pd.DataFrame(
        {
            "n": g.size(),
            "pass_rate": g["y"].mean(),
            "mean_pred": g["p_pass"].mean(),
            "accuracy": g["correct"].mean(),
            # accuracy of always predicting the majority class *within this slice*
            "slice_majority_acc": g["y"].mean().map(lambda r: max(r, 1 - r)),
            "log_loss": g["ll"].mean(),
        }
    )
    out["gain_vs_slice_majority"] = out["accuracy"] - out["slice_majority_acc"]
    return out[out["n"] >= min_n]


def confident_mistakes(df: pd.DataFrame, k: int = 15) -> pd.DataFrame:
    conf = np.where(df["y"] == 1, 1 - df["p_pass"], df["p_pass"])  # prob. on wrong class
    return df.assign(confidence_wrong=conf).sort_values("confidence_wrong", ascending=False).head(k)

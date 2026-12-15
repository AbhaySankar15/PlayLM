"""Walk-forward evaluation: re-train before every game, as you would in a real season.

The M3 benchmark trains once (on seasons up to 2023) and predicts all of 2024-25. In real
use you would update the model each week, so by week 10 it has seen weeks 1-9 of the
current offense. Walk-forward reproduces that:

    for each target game (season s, week w), in order:
        train on every play from (season < s) or (season == s and week < w)
        predict the target game

``update="season"`` trains once per season on seasons < s (no in-season updates). It
isolates how much the in-season updates themselves add.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from playlm.experiments import ExperimentConfig, fit_predict
from playlm.models.adaptation import RegimeWeights

FitFn = Callable[[ExperimentConfig, pd.DataFrame, pd.DataFrame, np.ndarray | None], np.ndarray]
KEEP = ["game_id", "play_id", "season", "week", "y"]


def walk_forward(
    cfg: ExperimentConfig,
    df: pd.DataFrame,
    seasons: list[int],
    weights: RegimeWeights | None = None,
    update: str = "game",
    fit_fn: FitFn = fit_predict,
) -> pd.DataFrame:
    """Return out-of-sample predictions (``p_pass``) for every target play in ``seasons``."""
    if update not in ("game", "season"):
        raise ValueError(update)
    parts = []
    for s in seasons:
        target = df[df["season"] == s]
        blocks = [target] if update == "season" else [g for _, g in target.groupby("week")]
        for block in blocks:
            w0 = block["week"].min()
            past = (df["season"] < s) | ((df["season"] == s) & (df["week"] < w0))
            if update == "season":
                past = df["season"] < s
            train = df[past]
            sw = None
            if weights is not None and not weights.is_uniform:
                sw = weights.weights(train["season"], s)
            p = fit_fn(cfg, train, block, sw)
            parts.append(block[KEEP].assign(p_pass=p))
    return pd.concat(parts).reset_index(drop=True)

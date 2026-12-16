"""Pipeline: do new play-callers make offenses harder to predict? (H15-H17, D18-D20)

For every team-season 2019-2026 and every game:
* ``own``: boosted trees (``m3_gbm_A_full`` settings) trained on that team's own plays before
  the game. Re-trained before each of weeks 1-4, then once before week 5 (weeks 5-8) and once
  before week 9 (weeks 9+). D20: keep compute small.
* ``ref``: a pooled league model with situation features only (``m3_gbm_A`` settings), trained
  once per season on all teams' earlier seasons.

The per-play log-loss difference ``own - ref`` measures how useful the team's own history is,
on the same plays, so the situation mix cancels out (D19). A new play-caller should make that
history less useful early in the season.

Usage:
    uv run python -m playlm.pipelines.playcaller_study [--stage predict|pooled|report]
"""

from __future__ import annotations

import argparse
from importlib.resources import files

import numpy as np
import pandas as pd

from playlm.config import PROCESSED_DIR, PROJECT_ROOT
from playlm.data.league import load_league_features
from playlm.experiments import ExperimentConfig, fit_predict

CFG_OWN = ExperimentConfig.from_toml(PROJECT_ROOT / "experiments/configs/m3/m3_gbm_A_full.toml")
CFG_REF = ExperimentConfig.from_toml(PROJECT_ROOT / "experiments/configs/m3/m3_gbm_A.toml")
SEASONS = list(range(2019, 2027))
BLOCK_STARTS = [1, 2, 3, 4, 5, 9]  # a model is trained before each block
PRED_DIR = PROCESSED_DIR / "predictions" / "playcaller"
EPS = 1e-6


def _ll(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def predict_season(df: pd.DataFrame, s: int) -> pd.DataFrame:
    reg = df[(df["season"] == s) & (df["season_type"] == "REG")]
    ref_train = df[df["season"] < s]
    ref = fit_predict(CFG_REF, ref_train, reg)
    out = reg[["game_id", "play_id", "team", "season", "week", "y"]].assign(p_ref=ref)
    out["p_own"] = np.nan
    for team, g in reg.groupby("team"):
        hist = df[df["team"] == team]
        ends = [*BLOCK_STARTS[1:], 99]
        for w0, w1 in zip(BLOCK_STARTS, ends, strict=True):
            mask = (g["week"] >= w0) & (g["week"] < w1)
            if not mask.any():
                continue
            train = hist[(hist["season"] < s) | ((hist["season"] == s) & (hist["week"] < w0))]
            out.loc[g.index[mask], "p_own"] = fit_predict(CFG_OWN, train, g[mask])
    return out


def predict(rebuild: bool = False) -> None:
    df = load_league_features(range(1999, 2027))
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    for s in SEASONS:
        path = PRED_DIR / f"{s}.parquet"
        if path.exists() and not rebuild:
            continue  # resumable
        predict_season(df, s).to_parquet(path, index=False)
        print(f"season {s} done", flush=True)


def predict_pooled(rebuild: bool = False) -> None:
    """D19 as specified: one pooled league model with team-history features (``A_full``),
    trained once per season on all teams' earlier seasons. Same plays as ``ref``."""
    df = load_league_features(range(1999, 2027))
    for s in SEASONS:
        path = PRED_DIR / f"pooled_{s}.parquet"
        if path.exists() and not rebuild:
            continue
        reg = df[(df["season"] == s) & (df["season_type"] == "REG")]
        p = fit_predict(CFG_OWN, df[df["season"] < s], reg)
        reg[["game_id", "play_id", "team"]].assign(p_pool=p).to_parquet(path, index=False)
        print(f"pooled {s} done", flush=True)


def playcaller_status() -> pd.DataFrame:
    """One row per team-season: week-1 caller, whether it is new, and exclusion flags."""
    d = pd.read_csv(files("playlm.data") / "playcallers_2018_2026.csv")
    d = d.sort_values(["team", "season", "from_week"])
    g = d.groupby(["team", "season"])
    st = pd.DataFrame(
        {
            "caller": g["play_caller"].first(),
            "last_caller": g["play_caller"].last(),
            "midseason_change": g.size() > 1,
            "uncertain": g["confidence"].agg(lambda c: c.isin(["low"]).any())
            | g["play_caller"].agg(lambda c: (c == "unknown").any()),
        }
    ).reset_index()
    prev = st[["team", "season", "last_caller"]].assign(season=st["season"] + 1)
    st = st.merge(prev.rename(columns={"last_caller": "prev_caller"}), on=["team", "season"],
                  how="left")  # fmt: skip
    st["new_caller"] = st["caller"] != st["prev_caller"]
    return st


def load_predictions() -> pd.DataFrame:
    pred = pd.concat(pd.read_parquet(PRED_DIR / f"{s}.parquet") for s in SEASONS)
    pool = pd.concat(pd.read_parquet(PRED_DIR / f"pooled_{s}.parquet") for s in SEASONS)
    pred = pred.merge(pool, on=["game_id", "play_id", "team"], how="left", validate="1:1")
    pred["ll_own"] = _ll(pred["y"].to_numpy(), pred["p_own"].to_numpy())
    pred["ll_ref"] = _ll(pred["y"].to_numpy(), pred["p_ref"].to_numpy())
    pred["ll_pool"] = _ll(pred["y"].to_numpy(), pred["p_pool"].to_numpy())
    pred["excess"] = pred["ll_pool"] - pred["ll_ref"]  # D19: < 0 means team history helps
    pred["excess_own"] = pred["ll_own"] - pred["ll_ref"]  # team-only model (data-limited)
    return pred


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["predict", "pooled", "report"], default="predict")
    p.add_argument("--rebuild", action="store_true")
    args = p.parse_args(argv)
    if args.stage == "predict":
        predict(args.rebuild)
    elif args.stage == "pooled":
        predict_pooled(args.rebuild)
    else:
        from playlm.pipelines.playcaller_report import main as report_main

        report_main()


if __name__ == "__main__":
    main()

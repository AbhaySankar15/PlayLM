"""Pre-snap feature construction for run/pass prediction.

Leakage rule: the features for event *i* may use (a) the pre-snap state of event *i*,
(b) pre-game context, and (c) *outcomes* of events strictly before *i* in the same game.
History features are therefore always computed with a ``shift(1)`` inside each game.

Feature tiers (DECISIONS D3):
  * Tier A — situation + pre-game context + previous-play history.
  * Tier B — Tier A + observable alignment (shotgun, no-huddle).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from playlm.features.engineered import ENGINEERED, tendency_features, within_game_features
from playlm.features.tokens import add_token_histories

SITUATION_FEATURES = [
    "down",
    "ydstogo",
    "yardline_100",
    "goal_to_go",
    "qtr",
    "half_seconds_remaining",
    "game_seconds_remaining",
    "score_differential",
    "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
    "is_home",
    "is_postseason",
    "sea_spread",
    "total_line",
]
HISTORY_FEATURES = [
    "prev_call_pass",
    "prev_call_run",
    "prev_call_none",
    "prev_yards",
    "prev_first_down",
    "prev_same_drive",
    "game_pass_rate_so_far",
    "game_plays_so_far",
    "drive_plays_so_far",
]
ALIGNMENT_FEATURES = ["shotgun", "no_huddle"]

TIER_A = SITUATION_FEATURES + HISTORY_FEATURES
TIER_B = TIER_A + ALIGNMENT_FEATURES
TIER_A_FULL = TIER_A + ENGINEERED
TIER_B_FULL = TIER_B + ENGINEERED
# "A"/"B" are the M2 feature sets (kept frozen so M2 results stay reproducible).
TIERS = {"A": TIER_A, "B": TIER_B, "A_full": TIER_A_FULL, "B_full": TIER_B_FULL}


def add_situation_features(ev: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=ev.index)
    for c in [
        "down",
        "ydstogo",
        "yardline_100",
        "goal_to_go",
        "qtr",
        "half_seconds_remaining",
        "game_seconds_remaining",
        "score_differential",
        "posteam_timeouts_remaining",
        "defteam_timeouts_remaining",
        "total_line",
    ]:
        out[c] = ev[c].astype(float)
    out["is_home"] = ev["posteam_type"].eq("home").astype(float)
    out["is_postseason"] = ev["season_type"].eq("POST").astype(float)
    # nflverse spread_line > 0 means the home team is favored: convert to SEA's expected margin.
    out["sea_spread"] = np.where(
        ev["posteam_type"].eq("home"), ev["spread_line"], -ev["spread_line"]
    ).astype(float)
    return out


def add_history_features(ev: pd.DataFrame) -> pd.DataFrame:
    """Features from strictly earlier events in the same game. ``ev`` must be game-ordered."""
    g = ev.groupby("game_id", sort=False)
    prev_call = g["call"].shift(1)
    out = pd.DataFrame(index=ev.index)
    out["prev_call_pass"] = prev_call.eq("pass").astype(float)
    out["prev_call_run"] = prev_call.eq("run").astype(float)
    out["prev_call_none"] = prev_call.isna().astype(float)  # first SEA snap of the game
    out["prev_yards"] = g["yards_gained"].shift(1).fillna(0.0).astype(float)
    out["prev_first_down"] = g["first_down"].shift(1).fillna(0.0).astype(float)
    prev_drive = g["fixed_drive"].shift(1)
    out["prev_same_drive"] = prev_drive.eq(ev["fixed_drive"]).astype(float)

    is_pass = ev["call"].eq("pass").astype(float)
    is_rp = ev["call"].isin(["pass", "run"]).astype(float)
    passes_before = is_pass.groupby(ev["game_id"]).cumsum() - is_pass
    rp_before = is_rp.groupby(ev["game_id"]).cumsum() - is_rp
    # Before any run/pass in the game, fall back to a neutral prior of 0.5 (league-ish).
    out["game_pass_rate_so_far"] = np.where(
        rp_before > 0, passes_before / rp_before.where(rp_before > 0, 1), 0.5
    )
    out["game_plays_so_far"] = g.cumcount().astype(float)
    out["drive_plays_so_far"] = (
        ev.groupby(["game_id", "fixed_drive"], sort=False).cumcount().astype(float)
    )
    return out


def build_features(events: pd.DataFrame) -> pd.DataFrame:
    """Return a frame aligned to *target* events with ids, label and all feature columns."""
    ev = events.sort_values(["game_id", "play_id"], kind="stable").reset_index(drop=True)
    feats = pd.concat(
        [
            add_situation_features(ev),
            add_history_features(ev),
            within_game_features(ev),
            tendency_features(ev),
            add_token_histories(ev),
            ev[ALIGNMENT_FEATURES].astype(float),
        ],
        axis=1,
    )
    meta = ev[
        ["game_id", "play_id", "season", "week", "season_type", "coach", "opponent", "event_index"]
    ]
    out = pd.concat([meta, feats], axis=1)
    out["y"] = ev["call"].eq("pass").astype(int)
    return out[ev["is_target"].to_numpy()].reset_index(drop=True)

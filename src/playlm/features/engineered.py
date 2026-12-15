"""Engineered football features (M3). All are pre-snap or derived from earlier plays/games.

Within-game features use ``shift(1)`` inside each game. Cross-game tendency features are
computed from per-game aggregates ordered by date and shifted by one game, so the current
game never contributes to its own tendencies.

Feature groups are exposed in ``GROUPS`` so ablations can remove one group at a time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def play_success(ev: pd.DataFrame) -> pd.Series:
    """Classic success rule: >=40% of yards-to-go on 1st down, >=60% on 2nd, 100% on 3rd/4th.

    Used only as an *outcome* of earlier plays (never for the current play).
    """
    need = np.select([ev["down"] == 1, ev["down"] == 2], [0.4, 0.6], 1.0) * ev["ydstogo"]
    ok = (ev["yards_gained"].fillna(0) >= need) | (ev["first_down"].fillna(0) == 1)
    return ok.astype(float).where(ev["down"].notna())


def _streak(calls: pd.Series, game: pd.Series, value: str) -> pd.Series:
    """Length of the run of consecutive ``value`` calls ending at the *previous* event."""
    hit = calls.eq(value)
    # cumulative count reset whenever the call differs; then shift to exclude current play
    block = (~hit).groupby(game).cumsum()
    run_len = hit.groupby([game, block]).cumsum()
    return run_len.groupby(game).shift(1).fillna(0).astype(float)


def within_game_features(ev: pd.DataFrame) -> pd.DataFrame:
    g = ev.groupby("game_id", sort=False)
    out = pd.DataFrame(index=ev.index)
    calls = ev["call"]

    # --- sequence: the last few calls ---
    for k in (2, 3):
        prev = g["call"].shift(k)
        out[f"prev{k}_call_pass"] = prev.eq("pass").astype(float)
        out[f"prev{k}_call_run"] = prev.eq("run").astype(float)
    out["pass_streak"] = _streak(calls, ev["game_id"], "pass")
    out["run_streak"] = _streak(calls, ev["game_id"], "run")

    # --- reaction to previous outcomes ---
    succ = play_success(ev)
    out["prev_success"] = succ.groupby(ev["game_id"]).shift(1).fillna(0.0)
    out["prev_sack"] = g["sack"].shift(1).fillna(0.0).astype(float)
    out["prev_penalty"] = g["penalty"].shift(1).fillna(0.0).astype(float)
    out["prev_is_no_play"] = g["is_no_play"].shift(1).fillna(False).astype(float)

    # --- in-game efficiency by call type (cumulative, strictly before this play) ---
    for kind in ("run", "pass"):
        is_k = calls.eq(kind).astype(float)
        n_before = is_k.groupby(ev["game_id"]).cumsum() - is_k
        s = succ.fillna(0) * is_k
        s_before = s.groupby(ev["game_id"]).cumsum() - s
        y = ev["yards_gained"].fillna(0) * is_k
        y_before = y.groupby(ev["game_id"]).cumsum() - y
        out[f"game_{kind}_n"] = n_before
        out[f"game_{kind}_success_rate"] = (s_before / n_before).where(n_before > 0)
        out[f"game_{kind}_ypp"] = (y_before / n_before).where(n_before > 0)

    # --- drive context ---
    dkey = [ev["game_id"], ev["fixed_drive"]]
    start = ev.groupby(dkey, sort=False)["yardline_100"].transform("first")
    out["drive_start_yardline"] = start.astype(float)
    out["drive_yards_so_far"] = (start - ev["yardline_100"]).astype(float)

    # --- clock / score context ---
    hsr = ev["half_seconds_remaining"]
    sd = ev["score_differential"]
    out["two_minute"] = (hsr <= 120).astype(float)
    out["four_minute_lead"] = ((ev["qtr"] >= 4) & (hsr <= 300) & (sd > 0)).astype(float)
    out["trailing_two_scores"] = (sd <= -9).astype(float)
    out["leading_two_scores"] = (sd >= 9).astype(float)
    out["score_time_ratio"] = sd / np.sqrt(ev["game_seconds_remaining"].clip(lower=1) / 60 + 1)
    return out


def _neutral(ev: pd.DataFrame) -> pd.Series:
    """Neutral game state: downs 1-2, quarters 1-3, score within one score."""
    return ev["down"].isin([1, 2]) & (ev["qtr"] <= 3) & ev["score_differential"].abs().le(8)


def tendency_features(ev: pd.DataFrame, window: int = 8) -> pd.DataFrame:
    """Team tendencies from *earlier games only* (season-to-date, last N games, last season)."""
    tgt = ev[ev["is_target"]].assign(
        is_pass=lambda d: d["call"].eq("pass").astype(float),
        neutral=lambda d: _neutral(d).astype(float),
    )
    tgt["neutral_pass"] = tgt["is_pass"] * tgt["neutral"]
    games = (
        tgt.groupby("game_id")
        .agg(
            season=("season", "first"),
            game_date=("game_date", "first"),
            passes=("is_pass", "sum"),
            plays=("is_pass", "size"),
            n_passes=("neutral_pass", "sum"),
            n_plays=("neutral", "sum"),
        )
        .sort_values(["game_date", "game_id"])
    )
    # season-to-date (earlier games of the same season)
    cs = games.groupby("season")[["passes", "plays", "n_passes", "n_plays"]].cumsum()
    prev = cs - games[["passes", "plays", "n_passes", "n_plays"]]
    games["std_pass_rate"] = (prev["passes"] / prev["plays"]).where(prev["plays"] > 0)
    games["std_neutral_pass_rate"] = (prev["n_passes"] / prev["n_plays"]).where(
        prev["n_plays"] >= 20
    )
    games["games_played_season"] = games.groupby("season").cumcount().astype(float)
    # rolling last-N games across seasons, excluding the current game
    for col in ("passes", "plays", "n_passes", "n_plays"):
        games[f"r_{col}"] = games[col].rolling(window, min_periods=1).sum().shift(1)
    games[f"last{window}_pass_rate"] = games["r_passes"] / games["r_plays"]
    games[f"last{window}_neutral_pass_rate"] = games["r_n_passes"] / games["r_n_plays"]
    # full previous season
    season_rate = tgt.groupby("season")["is_pass"].mean()
    season_neutral = tgt[tgt["neutral"] == 1].groupby("season")["is_pass"].mean()
    games["prev_season_pass_rate"] = games["season"].map(lambda s: season_rate.get(s - 1))
    games["prev_season_neutral_pass_rate"] = games["season"].map(
        lambda s: season_neutral.get(s - 1)
    )
    cols = [
        "std_pass_rate",
        "std_neutral_pass_rate",
        "games_played_season",
        f"last{window}_pass_rate",
        f"last{window}_neutral_pass_rate",
        "prev_season_pass_rate",
        "prev_season_neutral_pass_rate",
    ]
    return ev[["game_id"]].join(games[cols].astype(float), on="game_id").drop(columns="game_id")


GROUPS: dict[str, list[str]] = {
    "sequence": [
        "prev2_call_pass",
        "prev2_call_run",
        "prev3_call_pass",
        "prev3_call_run",
        "pass_streak",
        "run_streak",
    ],
    "reaction": ["prev_success", "prev_sack", "prev_penalty", "prev_is_no_play"],
    "game_efficiency": [
        f"game_{k}_{m}" for k in ("run", "pass") for m in ("n", "success_rate", "ypp")
    ],
    "drive": ["drive_start_yardline", "drive_yards_so_far"],
    "clock_score": [
        "two_minute",
        "four_minute_lead",
        "trailing_two_scores",
        "leading_two_scores",
        "score_time_ratio",
    ],
    "tendency": [
        "std_pass_rate",
        "std_neutral_pass_rate",
        "games_played_season",
        "last8_pass_rate",
        "last8_neutral_pass_rate",
        "prev_season_pass_rate",
        "prev_season_neutral_pass_rate",
    ],
}
ENGINEERED = [f for fs in GROUPS.values() for f in fs]

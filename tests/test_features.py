"""Leakage tests: features of a play may depend only on its pre-snap state and on
strictly earlier plays of the same game."""

import numpy as np
import pandas as pd
import pytest

from playlm.features.build import TIER_A, TIER_B, TIER_B_FULL, build_features
from playlm.features.engineered import GROUPS, _streak, play_success


def _events(n_games: int = 2, n: int = 8, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_games):
        for i in range(n):
            rows.append(
                {
                    "game_id": f"2020_0{g}_SEA_X",
                    "play_id": float(10 * (i + 1)),
                    "season": 2020,
                    "week": g + 1,
                    "season_type": "REG",
                    "coach": "C",
                    "opponent": "X",
                    "event_index": i,
                    "posteam_type": "home" if g == 0 else "away",
                    "down": float(1 + i % 3),
                    "ydstogo": 10.0,
                    "yardline_100": 70.0 - i,
                    "goal_to_go": 0.0,
                    "qtr": 1.0,
                    "half_seconds_remaining": 1800.0 - 30 * i,
                    "game_seconds_remaining": 3600.0 - 30 * i,
                    "score_differential": 0.0,
                    "posteam_timeouts_remaining": 3.0,
                    "defteam_timeouts_remaining": 3.0,
                    "spread_line": 3.0,
                    "total_line": 44.0,
                    "fixed_drive": float(1 + i // 4),
                    "call": "pass" if rng.random() < 0.5 else "run",
                    "yards_gained": float(rng.integers(-3, 15)),
                    "first_down": float(rng.random() < 0.3),
                    "shotgun": 1.0,
                    "game_date": f"2020-09-{10 + g:02d}",
                    "sack": 0.0,
                    "penalty": 0.0,
                    "is_no_play": False,
                    "no_huddle": 0.0,
                    "is_target": True,
                }
            )
    ev = pd.DataFrame(rows)
    ev.loc[3, ["call", "is_target"]] = ["kneel", False]  # a non-target event
    return ev


def test_one_row_per_target_with_label():
    ev = _events()
    f = build_features(ev)
    assert len(f) == ev["is_target"].sum()
    assert set(f["y"]) <= {0, 1}
    assert set(TIER_B) <= set(f.columns)


@pytest.mark.parametrize("k", [0, 2, 5, 7])
def test_changing_a_play_outcome_never_changes_its_own_or_earlier_features(k):
    ev = _events()
    base = build_features(ev).set_index(["game_id", "play_id"])[TIER_B_FULL]
    mutated = ev.copy()
    mutated.loc[k, "call"] = "run" if ev.loc[k, "call"] == "pass" else "pass"
    mutated.loc[k, "yards_gained"] += 37
    mutated.loc[k, "first_down"] = 1 - mutated.loc[k, "first_down"]
    mutated.loc[k, "sack"] = 1.0
    mutated.loc[k, "penalty"] = 1.0
    after = build_features(mutated).set_index(["game_id", "play_id"])[TIER_B_FULL]
    key = (ev.loc[k, "game_id"], ev.loc[k, "play_id"])
    earlier_or_self = [i for i in base.index if i[0] == key[0] and i[1] <= key[1]]
    pd.testing.assert_frame_equal(base.loc[earlier_or_self], after.loc[earlier_or_self])


def test_history_does_not_cross_games():
    f = build_features(_events())
    first = f.groupby("game_id").head(1)
    assert (first["prev_call_none"] == 1).all()
    assert (first["game_plays_so_far"] == 0).all()
    assert (first["game_pass_rate_so_far"] == 0.5).all()


def test_history_values():
    ev = _events(n_games=1)
    ev["call"] = ["pass", "run", "pass", "kneel", "pass", "run", "run", "pass"]
    ev["is_target"] = ev["call"].isin(["pass", "run"])
    f = build_features(ev)
    # 4th target (play_id 50) follows the kneel: 2 passes out of 3 run/pass plays before it
    row = f[f.play_id == 50].iloc[0]
    assert row["prev_call_none"] == 0 and row["prev_call_pass"] == 0
    assert row["game_pass_rate_so_far"] == pytest.approx(2 / 3)
    assert row["game_plays_so_far"] == 4


def test_tier_a_excludes_alignment():
    assert "shotgun" not in TIER_A and "no_huddle" not in TIER_A


def test_sea_spread_sign():
    f = build_features(_events())
    # spread_line +3 = home favored; game 0 SEA home -> +3, game 1 SEA away -> -3
    assert set(f.groupby("game_id")["sea_spread"].first()) == {3.0, -3.0}


@pytest.mark.parametrize("k", [0, 4, 7])
def test_tendency_features_ignore_the_current_game(k):
    ev = _events(n_games=3, seed=1)
    tcols = GROUPS["tendency"]
    base = build_features(ev)
    # constant within a game
    assert (base.groupby("game_id")[tcols].nunique(dropna=False) <= 1).all().all()  # noqa: PD101
    mutated = ev.copy()
    idx = ev.index[ev["game_id"] == ev["game_id"].iloc[8]][k]  # a play in game 1
    mutated.loc[idx, "call"] = "run" if ev.loc[idx, "call"] == "pass" else "pass"
    after = build_features(mutated)
    g0g1 = base["game_id"].isin(ev["game_id"].unique()[:2])
    pd.testing.assert_frame_equal(base.loc[g0g1, tcols], after.loc[g0g1, tcols])


def test_first_game_has_no_tendency_history():
    f = build_features(_events(n_games=2))
    first = f[f["game_id"] == f["game_id"].iloc[0]]
    assert first[["std_pass_rate", "last8_pass_rate", "prev_season_pass_rate"]].isna().all().all()


def test_streak_counts_previous_consecutive_calls():
    calls = pd.Series(["pass", "pass", "run", "pass", "pass", "pass"])
    game = pd.Series(["g"] * 6)
    assert _streak(calls, game, "pass").tolist() == [0, 1, 2, 0, 1, 2]
    assert _streak(calls, game, "run").tolist() == [0, 0, 0, 1, 0, 0]


def test_play_success_rule():
    ev = pd.DataFrame(
        {
            "down": [1, 1, 2, 3, 3],
            "ydstogo": [10, 10, 10, 5, 5],
            "yards_gained": [4, 3, 6, 4, 0],
            "first_down": [0, 0, 0, 0, 1],
        }
    )
    assert play_success(ev).tolist() == [1, 0, 1, 0, 1]

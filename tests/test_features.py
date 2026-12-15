"""Leakage tests: features of a play may depend only on its pre-snap state and on
strictly earlier plays of the same game."""

import numpy as np
import pandas as pd
import pytest

from playlm.features.build import TIER_A, TIER_B, build_features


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
    base = build_features(ev).set_index(["game_id", "play_id"])[TIER_B]
    mutated = ev.copy()
    mutated.loc[k, "call"] = "run" if ev.loc[k, "call"] == "pass" else "pass"
    mutated.loc[k, "yards_gained"] += 37
    mutated.loc[k, "first_down"] = 1 - mutated.loc[k, "first_down"]
    after = build_features(mutated).set_index(["game_id", "play_id"])[TIER_B]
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

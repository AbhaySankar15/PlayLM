import pandas as pd

from playlm.analysis import profile
from playlm.reporting import md_table


def _events():
    return pd.DataFrame(
        {
            "season": [2020, 2020, 2020, 2021],
            "game_id": ["a", "a", "a", "b"],
            "season_type": ["REG", "REG", "POST", "REG"],
            "call": ["pass", "run", "kneel", "pass"],
            "is_target": [True, True, False, True],
            "down": [1.0, 3.0, 1.0, 2.0],
            "ydstogo": [10.0, 2.0, 10.0, 7.0],
            "shotgun": [1.0, 0.0, 0.0, 1.0],
            "no_huddle": [0.0, 0.0, 0.0, 0.0],
            "coach": ["X", "X", "X", "Y"],
            "passer_player_name": ["A", None, None, "B"],
            "run_location": [None, "left", None, None],
        }
    )


def test_season_summary_counts_targets_only():
    s = profile.season_summary(_events())
    assert s.loc[2020, "targets"] == 2
    assert s.loc[2020, "pass_rate"] == 0.5
    assert s.loc[2021, "primary_qb"] == "B"


def test_distance_bucket_edges():
    b = profile.distance_bucket(pd.Series([1, 2, 3, 6, 7, 10, 11]))
    assert b.astype(str).tolist() == ["1-2", "1-2", "3-6", "3-6", "7-10", "7-10", "11+"]


def test_md_table_renders():
    out = md_table(pd.DataFrame({"a": [1.0, None]}), index=False)
    assert out.splitlines()[0] == "| a |" and out.splitlines()[2] == "| 1.000 |"


def test_pass_rate_by_alignment():
    e = _events()
    e["season"] = 2020
    out = profile.pass_rate_by_alignment(e, first_season=2020)
    assert out.loc[2020, "pass_rate_shotgun"] == 1.0  # both shotgun targets are passes
    assert out.loc[2020, "pass_rate_under_center"] == 0.0

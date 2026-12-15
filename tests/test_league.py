"""League table: Seattle's rows must be identical to the Seattle-only pipeline (D17)."""

import pandas as pd
import pytest

from playlm.data.league import LEAGUE_PATH
from playlm.data.plays import events_path


@pytest.mark.skipif(
    not (LEAGUE_PATH.exists() and events_path().exists()), reason="needs built data"
)
def test_league_seattle_rows_match_seattle_pipeline():
    from playlm.experiments import load_feature_table

    league = pd.read_parquet(LEAGUE_PATH)
    sea = league[league["team"] == "SEA"].drop(columns="team").reset_index(drop=True)
    ref = load_feature_table().reset_index(drop=True)
    pd.testing.assert_frame_equal(sea[ref.columns], ref, check_dtype=False)


def test_playcaller_table_has_sources():
    from importlib.resources import files

    d = pd.read_csv(files("playlm.data") / "playcallers_2018_2026.csv")
    assert set(d["season"]) == set(range(2018, 2027))
    assert d.groupby("season")["team"].nunique().eq(32).all()
    known = d[d["play_caller"] != "unknown"]
    assert known["source_url"].notna().all()

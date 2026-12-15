"""Shared synthetic play-by-play fixtures (no network, no real data)."""

from __future__ import annotations

import polars as pl
import pytest

from playlm.data.plays import ALIGNMENT_COLUMNS, ID_COLUMNS, OUTCOME_COLUMNS, PRESNAP_COLUMNS


def make_raw(rows: list[dict]) -> pl.DataFrame:
    """Build a raw-pbp-like frame; unspecified columns get neutral defaults."""
    defaults: dict = {
        c: None for c in ID_COLUMNS + PRESNAP_COLUMNS + ALIGNMENT_COLUMNS + OUTCOME_COLUMNS
    }
    defaults.update(
        game_id="2020_01_SEA_ATL",
        season=2020,
        week=1,
        season_type="REG",
        game_date="2020-09-13",
        home_team="ATL",
        away_team="SEA",
        posteam="SEA",
        defteam="ATL",
        home_coach="Dan Quinn",
        away_coach="Pete Carroll",
        qtr=1,
        down=1.0,
        ydstogo=10.0,
        yardline_100=75.0,
        game_seconds_remaining=3600.0,
        **{"pass": 0.0, "rush": 0.0},
        two_point_attempt=0.0,
        aborted_play=0.0,
        play_type="run",
        desc="x",
        shotgun=0.0,
        no_huddle=0.0,
        yards_gained=0.0,
        timeout=0.0,
        timeout_team=None,
        posteam_timeouts_remaining=3.0,
        defteam_timeouts_remaining=3.0,
    )
    out = []
    for i, r in enumerate(rows):
        d = dict(defaults)
        d["play_id"] = float(r.get("play_id", (i + 1) * 10))
        d.update(r)
        out.append(d)
    return pl.DataFrame(out, infer_schema_length=None)


@pytest.fixture
def raw_small() -> pl.DataFrame:
    return make_raw(
        [
            {"play_type": "pass", "pass": 1.0, "play_id": 30},
            {"play_type": "run", "rush": 1.0, "play_id": 10},
            {"play_type": "run", "pass": 1.0, "qb_scramble": 1.0, "play_id": 20},  # scramble
            {"play_type": "no_play", "pass": 1.0, "play_id": 40},  # holding on a pass
            {"play_type": "no_play", "play_id": 50},  # false start: no identifiable call
            {"play_type": "qb_kneel", "play_id": 60},
            {"play_type": "qb_spike", "play_id": 70},
            {
                "play_type": "pass",
                "pass": 1.0,
                "two_point_attempt": 1.0,
                "down": None,
                "play_id": 80,
            },
            {"play_type": "run", "rush": 1.0, "aborted_play": 1.0, "play_id": 90},
            {"play_type": "punt", "rush": 1.0, "play_id": 100},  # fake punt: excluded
            {
                "play_type": "pass",
                "pass": 1.0,
                "posteam": "ATL",
                "defteam": "SEA",
                "play_id": 110,
            },  # opponent's play
        ]
    )

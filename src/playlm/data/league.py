"""League-wide feature table: the Seattle pipeline applied to every offense (D17).

Each team's events and features are built separately with the same code as Seattle's, so
cross-game tendency features only ever look at that team's own earlier games.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from playlm.config import PROCESSED_DIR
from playlm.data.plays import (
    ALIGNMENT_COLUMNS,
    ID_COLUMNS,
    OUTCOME_COLUMNS,
    PRESNAP_COLUMNS,
    build_events_from_frame,
    load_raw_seasons,
)
from playlm.features.build import build_features

LEAGUE_PATH = PROCESSED_DIR / "league_features.parquet"
_EXTRA = [
    "posteam",
    "defteam",
    "home_team",
    "home_coach",
    "away_coach",
    "play_type",
    "pass",
    "rush",
    "two_point_attempt",
    "aborted_play",
    "timeout",
    "timeout_team",
]


def build_league_features(
    seasons: Iterable[int], overrides: dict[int, Path] | None = None
) -> pd.DataFrame:
    lf = load_raw_seasons(seasons, overrides=overrides)
    have = set(lf.collect_schema().names())
    cols = [
        c
        for c in dict.fromkeys(
            ID_COLUMNS + PRESNAP_COLUMNS + ALIGNMENT_COLUMNS + OUTCOME_COLUMNS + _EXTRA
        )
        if c in have
    ]
    raw = lf.select(cols).collect()  # only the columns the builder reads (memory)
    teams = sorted(t for t in raw["posteam"].drop_nulls().unique().to_list() if t)
    parts = []
    for team in teams:
        events = build_events_from_frame(raw, team).to_pandas()
        parts.append(build_features(events).assign(team=team))
    return pd.concat(parts, ignore_index=True)


def load_league_features(seasons: Iterable[int], rebuild: bool = False) -> pd.DataFrame:
    if rebuild or not LEAGUE_PATH.exists():
        LEAGUE_PATH.parent.mkdir(parents=True, exist_ok=True)
        build_league_features(seasons).to_parquet(LEAGUE_PATH, index=False)
    return pd.read_parquet(LEAGUE_PATH)

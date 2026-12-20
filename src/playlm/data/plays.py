"""Build the Seahawks offensive play table from raw league-wide play-by-play.

Two concepts are kept separate:

* **events** — every SEA offensive scrimmage snap where a call can be identified
  (pass, run, kneel, spike), in game order. These form the play *sequence* that
  history features and sequence models consume.
* **targets** — the subset of events we try to predict (``is_target``): real run/pass
  calls on downs 1-4. See ``docs/data_dictionary.md`` for the label definition.

Columns are grouped by when they are known (see ``PRESNAP_COLUMNS`` vs
``OUTCOME_COLUMNS``). Outcome columns describe the play itself and may only be used
for *later* plays.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import polars as pl

from playlm.config import INTERIM_DIR, RAW_DIR, TEAM
from playlm.data.acquire import raw_pbp_path

ID_COLUMNS = ["game_id", "play_id", "season", "week", "season_type", "game_date"]

# Known before the snap of the play (game state, context, pre-game information).
PRESNAP_COLUMNS = [
    "home_team",
    "away_team",
    "defteam",
    "posteam_type",
    "qtr",
    "game_half",
    "quarter_seconds_remaining",
    "half_seconds_remaining",
    "game_seconds_remaining",
    "down",
    "ydstogo",
    "yardline_100",
    "goal_to_go",
    "fixed_drive",
    "posteam_score",
    "defteam_score",
    "score_differential",
    "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
    "spread_line",
    "total_line",
    "div_game",
    "roof",
    "surface",
    "temp",
    "wind",
]
# Observable pre-snap alignment: partly the offense's own decision (Tier B features).
ALIGNMENT_COLUMNS = ["shotgun", "no_huddle"]
# Describe the play itself / its result: only usable for *subsequent* plays.
OUTCOME_COLUMNS = [
    "desc",
    "play_type",
    "yards_gained",
    "first_down",
    "touchdown",
    "interception",
    "fumble_lost",
    "sack",
    "qb_scramble",
    "penalty",
    "penalty_team",
    "penalty_yards",
    "complete_pass",
    "air_yards",
    "pass_length",
    "pass_location",
    "run_location",
    "run_gap",
    "passer_player_name",
    "rusher_player_name",
    "receiver_player_name",
    "qb_dropback",
]
# Never use as features: post-game, future-of-drive, or league-model outputs trained on
# data that includes future seasons.
BANNED_COLUMNS = [
    "result",
    "total",
    "home_score",
    "away_score",
    "xpass",
    "pass_oe",
    "drive_play_count",
    "drive_ended_with_score",
    "fixed_drive_result",
    "series_result",
    "series_success",
    "ep",
    "epa",
    "wp",
    "wpa",
    "success",
    "cp",
    "cpoe",
]

SCRIMMAGE_PLAY_TYPES = ["pass", "run", "no_play", "qb_kneel", "qb_spike"]


def _team_coach(team: str = TEAM) -> pl.Expr:
    return (
        pl.when(pl.col("home_team") == team)
        .then(pl.col("home_coach"))
        .otherwise(pl.col("away_coach"))
        .alias("coach")
    )


def build_events_from_frame(raw: pl.DataFrame | pl.LazyFrame, team: str = TEAM) -> pl.DataFrame:
    """Pure transformation: raw pbp rows -> ordered offensive events of ``team`` with labels."""
    lf = raw.lazy() if isinstance(raw, pl.DataFrame) else raw
    is_pass = pl.col("pass") == 1
    is_rush = pl.col("rush") == 1
    play_type = pl.col("play_type")
    call = (
        pl.when(play_type == "qb_kneel")
        .then(pl.lit("kneel"))
        .when(play_type == "qb_spike")
        .then(pl.lit("spike"))
        .when(is_pass)
        .then(pl.lit("pass"))
        .when(is_rush)
        .then(pl.lit("run"))
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("call")
    )
    two_point = (pl.col("two_point_attempt").fill_null(0) == 1).alias("is_two_point")
    aborted = (pl.col("aborted_play").fill_null(0) == 1).alias("is_aborted")
    noplay = (play_type == "no_play").alias("is_no_play")

    keep = ID_COLUMNS + PRESNAP_COLUMNS + ALIGNMENT_COLUMNS + OUTCOME_COLUMNS
    # nflverse records a timeout/challenge charged on the same row as a snap *after* the
    # decrement, so the row's timeout counts are post-play. Add the charged timeout back to
    # restore the pre-snap value (found by independent review; 92 SEA rows 1999-2025).
    charged = pl.col("timeout").fill_null(0) == 1
    presnap_timeouts = [
        (
            pl.col(f"{side}_timeouts_remaining")
            + (charged & (pl.col("timeout_team") == pl.col(side))).cast(pl.Float64)
        ).alias(f"{side}_timeouts_remaining")
        for side in ("posteam", "defteam")
    ]
    events = (
        lf.filter((pl.col("posteam") == team) & play_type.is_in(SCRIMMAGE_PLAY_TYPES))
        .with_columns(*presnap_timeouts)
        .with_columns(call, two_point, aborted, noplay, _team_coach(team))
        .filter(pl.col("call").is_not_null())  # drops pre-snap penalties with no call
        .with_columns(
            (
                pl.col("call").is_in(["pass", "run"])
                & ~pl.col("is_two_point")
                & ~pl.col("is_aborted")
                & pl.col("down").is_not_null()
            ).alias("is_target"),
            pl.col("defteam").alias("opponent"),
        )
        .select(
            [
                *keep,
                "coach",
                "opponent",
                "call",
                "is_target",
                "is_two_point",
                "is_aborted",
                "is_no_play",
            ]
        )
        .sort(["game_id", "play_id"])
        .with_columns(
            pl.int_range(pl.len()).over("game_id").alias("event_index"),
        )
        .collect()
    )
    return events


def load_raw_seasons(
    seasons: Iterable[int], raw_dir: Path = RAW_DIR, overrides: dict[int, Path] | None = None
) -> pl.LazyFrame:
    """Lazy-concatenate raw seasons; ``overrides`` swaps in a file (e.g. a dated snapshot)."""
    frames = []
    for s in seasons:
        path = (overrides or {}).get(s) or raw_pbp_path(s, raw_dir)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run the acquire step first")
        frames.append(pl.scan_parquet(path))
    return pl.concat(frames, how="diagonal_relaxed")


def build_events(
    seasons: Iterable[int], raw_dir: Path = RAW_DIR, overrides: dict[int, Path] | None = None
) -> pl.DataFrame:
    return build_events_from_frame(load_raw_seasons(seasons, raw_dir, overrides))


def events_path(interim_dir: Path = INTERIM_DIR) -> Path:
    return interim_dir / "sea_offense_events.parquet"


def load_events(interim_dir: Path = INTERIM_DIR) -> pd.DataFrame:
    """Load the built events table as pandas (analysis/modeling format)."""
    return pd.read_parquet(events_path(interim_dir))

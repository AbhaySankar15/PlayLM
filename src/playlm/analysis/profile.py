"""Descriptive profiling of the SEA events table (Sprint 1, data understanding)."""

from __future__ import annotations

import pandas as pd

# Fields whose availability we track by season; value = which events it applies to.
AVAILABILITY_FIELDS = {
    "shotgun": "target",
    "no_huddle": "target",
    "run_location": "run",
    "run_gap": "run",
    "pass_location": "pass",
    "pass_length": "pass",
    "air_yards": "pass",
    "spread_line": "target",
    "temp": "target",
    "wind": "target",
    "passer_player_name": "pass",
    "rusher_player_name": "run",
}


def targets(events: pd.DataFrame) -> pd.DataFrame:
    return events[events["is_target"]].copy()


def season_summary(events: pd.DataFrame) -> pd.DataFrame:
    t = targets(events)
    t["is_pass"] = t["call"].eq("pass")
    g = t.groupby("season")
    out = pd.DataFrame(
        {
            "games": g["game_id"].nunique(),
            "targets": g.size(),
            "postseason_targets": g["season_type"].apply(lambda s: int((s == "POST").sum())),
            "pass_rate": g["is_pass"].mean(),
            "shotgun_rate": g["shotgun"].mean(),
            "no_huddle_rate": g["no_huddle"].mean(),
            "coach": g["coach"].agg(lambda s: "/".join(sorted(s.dropna().unique()))),
        }
    )
    out["primary_qb"] = primary_qb(events)
    return out


def primary_qb(events: pd.DataFrame) -> pd.Series:
    """Passer with the most pass targets in each season (data-derived, not curated)."""
    p = targets(events)
    p = p[p["call"].eq("pass") & p["passer_player_name"].notna()]
    return p.groupby("season")["passer_player_name"].agg(lambda s: s.value_counts().index[0])


def field_availability(events: pd.DataFrame) -> pd.DataFrame:
    """Share of applicable target plays with a non-null value, per season x field."""
    t = targets(events)
    cols = {}
    for field, scope in AVAILABILITY_FIELDS.items():
        sub = t if scope == "target" else t[t["call"] == scope]
        cols[field] = sub.groupby("season")[field].apply(lambda s: s.notna().mean())
    return pd.DataFrame(cols)


def distance_bucket(ydstogo: pd.Series) -> pd.Series:
    return pd.cut(ydstogo, [0, 2, 6, 10, 100], labels=["1-2", "3-6", "7-10", "11+"])


def pass_rate_by_situation(events: pd.DataFrame, by: str = "coach") -> pd.DataFrame:
    t = targets(events)
    t = t[t["down"].between(1, 3)]
    t["dist"] = distance_bucket(t["ydstogo"])
    t["is_pass"] = t["call"].eq("pass")
    return (
        t.groupby([by, "down", "dist"], observed=True)["is_pass"]
        .agg(pass_rate="mean", n="size")
        .reset_index()
    )


def pass_rate_by_alignment(events: pd.DataFrame, first_season: int = 2009) -> pd.DataFrame:
    """Pass rate under center vs shotgun per season, and share of runs from shotgun."""
    t = targets(events)
    t = t[t["season"] >= first_season]
    is_pass = t["call"].eq("pass")
    out = pd.DataFrame(
        {
            "pass_rate_under_center": is_pass[t["shotgun"] == 0].groupby(t["season"]).mean(),
            "pass_rate_shotgun": is_pass[t["shotgun"] == 1].groupby(t["season"]).mean(),
            "shotgun_share": t.groupby("season")["shotgun"].mean(),
            "share_of_runs_from_shotgun": t[t["call"] == "run"].groupby("season")["shotgun"].mean(),
        }
    )
    return out

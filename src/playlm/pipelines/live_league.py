"""Pipeline: live league-wide forecast of one NFL week (Sprint 6, D21 add-on).

Same freeze-then-score protocol as ``playlm.pipelines.live``, but for every offense in a
week, using the pooled league models from Sprint 5 (D19 settings, no new tuning):

* ``league_situation``: boosting, situation features only (``m3_gbm_A``).
* ``league_team_history``: boosting + each team's own-history features (``m3_gbm_A_full``).
* baselines: base rate, down x distance.

All are trained on every team's plays before the week. Each game is tagged with its status
at freeze time, decided from schedule dates/times only (scores are never read):
``pre_kickoff`` (cleanest), ``played_unpublished``, ``published``.

Usage:
    uv run python -m playlm.pipelines.live_league --stage freeze --season 2026 --week 15
    uv run python -m playlm.pipelines.live_league --stage score --season 2026 --week 15
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from playlm.config import PROJECT_ROOT
from playlm.data.acquire import snapshot_pbp_season
from playlm.data.league import build_league_features, load_league_features
from playlm.evaluation.metrics import evaluate
from playlm.evaluation.significance import paired_bootstrap
from playlm.experiments import ExperimentConfig, _git_commit, prepare_data
from playlm.live import CONFIGS, load_verified, save_model, sha256, week_training_rows
from playlm.models.registry import make_model
from playlm.reporting import md_table

MODEL_DIR = PROJECT_ROOT / "data" / "live"
MANIFEST_DIR = PROJECT_ROOT / "experiments" / "live"
REPORT_DIR = PROJECT_ROOT / "reports" / "live"
LINEUP = {
    "base_rate": "m2/prior.toml",
    "down_distance": "m2/lookup_dd.toml",
    "league_situation": "m3/m3_gbm_A.toml",
    "league_team_history": "m3/m3_gbm_A_full.toml",
}
EASTERN = ZoneInfo("America/New_York")  # nflverse schedule times are US Eastern
STATUS_ORDER = ["pre_kickoff", "played_unpublished", "published"]


def week_key(season: int, week: int) -> str:
    return f"{season}_{week:02d}_LEAGUE"


def game_status(season: int, week: int, now: datetime) -> pd.DataFrame:
    """Status of each game at ``now``, from kickoff times and nflverse pbp presence only."""
    import nflreadpy
    import polars as pl

    sched = (
        nflreadpy.load_schedules(season)
        .filter(pl.col("week") == week)
        .select("game_id", "gameday", "gametime")  # no score columns, deliberately
        .to_pandas()
    )
    kick = pd.to_datetime(sched["gameday"] + " " + sched["gametime"]).dt.tz_localize(EASTERN)
    published = set(nflreadpy.load_pbp(season)["game_id"].unique().to_list())
    sched["kickoff_utc"] = kick.dt.tz_convert(UTC).astype(str)
    sched["status"] = np.where(
        sched["game_id"].isin(published),
        "published",
        np.where(kick.dt.tz_convert(UTC) > pd.Timestamp(now), "pre_kickoff", "played_unpublished"),
    )
    return sched[["game_id", "kickoff_utc", "status"]]


def freeze(season: int, week: int) -> dict:
    now = datetime.now(UTC)
    feats = load_league_features(range(1999, season + 1))
    if ((feats["season"] == season) & (feats["week"] >= week)).any():
        raise SystemExit("league table already contains this week or later")
    status = game_status(season, week, now)
    key = week_key(season, week)
    members = []
    for name, cfg_path in LINEUP.items():
        print(f"fitting {name} ...", flush=True)
        cfg = ExperimentConfig.from_toml(CONFIGS / cfg_path)
        train = week_training_rows(prepare_data(cfg, feats), season, week)
        model = make_model(cfg.model, cfg.feature_list(), cfg.params, cfg.seed)
        model.fit(train, train["y"].to_numpy())
        sha = save_model(model, MODEL_DIR / key / f"{name}.pkl")
        members.append({"name": name, "config": cfg_path, "n_train": len(train), "sha256": sha})
    manifest = {
        "week": key,
        "frozen_at": now.isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "league_table_sha": sha256(PROJECT_ROOT / "data/processed/league_features.parquet")[:16],
        "latest_training_week": f"{season} week {week - 1}",
        "games": status.to_dict(orient="records"),
        "members": members,
    }
    path = MANIFEST_DIR / key / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(status.groupby("status").size().to_string())
    print(f"wrote {path}")
    return manifest


def _target(season: int, week: int, stamp: str | None) -> tuple[pd.DataFrame, str]:
    snap = snapshot_pbp_season(season, stamp)
    feats = build_league_features([season - 1, season], overrides={season: snap})
    # Consistency check: rebuilt earlier-week features must match the frozen training table.
    old = load_league_features(range(1999, season + 1))
    old = old[(old["season"] == season) & (old["week"] < week)]
    new = feats[(feats["season"] == season) & (feats["week"] < week)]
    cols = ExperimentConfig.from_toml(CONFIGS / LINEUP["league_team_history"]).feature_list()
    m = old.merge(new, on=["game_id", "play_id", "team"], suffixes=("_o", "_n"))
    diff = max(
        float(np.nanmax(np.abs(m[f"{c}_o"].astype(float) - m[f"{c}_n"].astype(float))))
        if len(m)
        else 0.0
        for c in cols
    )
    tgt = feats[(feats["season"] == season) & (feats["week"] == week)]
    note = (
        f"{snap.name} (rebuild check: {len(m)}/{len(old)} earlier rows matched, "
        f"max feature diff {diff:.2g})"
    )
    return tgt.reset_index(drop=True), note


def score(season: int, week: int, stamp: str | None) -> dict:
    key = week_key(season, week)
    manifest = json.loads((MANIFEST_DIR / key / "manifest.json").read_text())
    target, snap_note = _target(season, week, stamp)
    status = pd.DataFrame(manifest["games"])[["game_id", "status"]]
    target = target.merge(status, on="game_id", how="left")
    missing = sorted(status.loc[~status["game_id"].isin(target["game_id"]), "game_id"])
    preds = target[["game_id", "play_id", "team", "status", "y"]].copy()
    for rec in manifest["members"]:
        cfg = ExperimentConfig.from_toml(CONFIGS / rec["config"])
        model = load_verified(MODEL_DIR / key / f"{rec['name']}.pkl", rec["sha256"])
        preds[rec["name"]] = model.predict_proba(prepare_data(cfg, target))
    subsets = {"all": preds, **{s: preds[preds["status"] == s] for s in STATUS_ORDER}}
    results: dict = {}
    for sub, d in subsets.items():
        if d.empty:
            continue
        y = d["y"].to_numpy()
        results[sub] = {
            "n_plays": int(len(d)),
            "n_games": int(d["game_id"].nunique()),
            "models": {n: evaluate(y, d[n].to_numpy()) for n in LINEUP},
            "history_vs_situation": paired_bootstrap(
                y,
                d["league_team_history"].to_numpy(),
                d["league_situation"].to_numpy(),
                (d["game_id"] + "_" + d["team"]).to_numpy(),  # cluster = one offense-game
            ),
        }
    out = {
        "week": key,
        "scored_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "snapshot": snap_note,
        "git_commit": _git_commit(),
        "manifest_frozen_at": manifest["frozen_at"],
        "games_not_yet_in_snapshot": missing,
        "results": results,
    }
    (MANIFEST_DIR / key / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    preds.to_parquet(MODEL_DIR / key / "predictions.parquet", index=False)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"{key}.md").write_text(report(out, preds))
    print(f"wrote reports/live/{key}.md")
    return out


def _per_game(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (g, team), d in preds.groupby(["game_id", "team"]):
        y = d["y"].to_numpy()
        r = {"Game": g, "Offense": team, "Status": d["status"].iloc[0], "Plays": len(d),
             "Pass rate": f"{y.mean():.2f}"}  # fmt: skip
        for n in ("down_distance", "league_situation", "league_team_history"):
            r[n] = f"{evaluate(y, d[n].to_numpy())['log_loss']:.3f}"
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["Status", "Game", "Offense"])


def report(out: dict, preds: pd.DataFrame) -> str:
    blocks = []
    for sub, r in out["results"].items():
        rows = [
            {
                "Model": n,
                "Acc": f"{m['accuracy']:.3f}",
                "Log loss": f"{m['log_loss']:.3f}",
                "Brier": f"{m['brier']:.3f}",
                "AUC": f"{m['auc']:.3f}",
                "ECE": f"{m['ece']:.3f}",
                "Run recall": f"{m['per_class']['run']['recall']:.2f}",
                "Pass recall": f"{m['per_class']['pass']['recall']:.2f}",
            }  # fmt: skip
            for n, m in r["models"].items()
        ]
        b = r["history_vs_situation"]
        blocks.append(
            f"### {sub} ({r['n_games']} games, {r['n_plays']} plays)\n\n"
            f"{md_table(pd.DataFrame(rows), index=False)}\n\n"
            f"Team history minus situation-only, log loss: {b['log_loss_diff']:+.4f} "
            f"[{b['log_loss_diff_ci'][0]:+.4f}, {b['log_loss_diff_ci'][1]:+.4f}] "
            f"(bootstrap over {b['n_groups']} offense-games)\n"
        )
    missing = ", ".join(out["games_not_yet_in_snapshot"]) or "none"
    return f"""# Live league report: {out["week"]}

_Generated by `playlm.pipelines.live_league --stage score`. Models frozen at
{out["manifest_frozen_at"]} (`experiments/live/{out["week"]}/manifest.json`); scored at
{out["scored_at"]}. Snapshot: {out["snapshot"]}._

Game status at freeze time: **pre_kickoff** = frozen before kickoff (cleanest evidence);
**played_unpublished** = played but not on nflverse; **published** = already on nflverse.
The models never saw any week-{out["week"][5:7]} play in any case (trained on earlier weeks).

Games not yet in the snapshot: {missing}.

## Results by status

{chr(10).join(blocks)}

## Per offense-game log loss

{md_table(_per_game(preds), index=False)}
"""


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["freeze", "score"], required=True)
    p.add_argument("--season", type=int, required=True)
    p.add_argument("--week", type=int, required=True)
    p.add_argument("--snapshot", help="snapshot date stamp (default: today, UTC)")
    a = p.parse_args(argv)
    if a.stage == "freeze":
        freeze(a.season, a.week)
    else:
        score(a.season, a.week, a.snapshot)


if __name__ == "__main__":
    main()

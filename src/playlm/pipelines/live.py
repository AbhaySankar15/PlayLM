"""Pipeline: live forecasting of one Seattle game (Sprint 6, D21).

Two stages, run at different times:

* ``freeze`` (before the game's play-by-play is published): train the lineup on every
  play before the game, pickle the models under ``data/live/<game>/`` and write a manifest
  of SHA-256 hashes to ``experiments/live/<game>/manifest.json``. Commit the manifest
  *before* scoring: the commit time proves the models were fixed first.
* ``score`` (after publication): download a dated raw snapshot, rebuild features, verify
  every model hash, predict the game, and write ``reports/live/<game>.md`` plus the
  running leaderboard ``reports/live/leaderboard.md``.

Usage:
    uv run python -m playlm.pipelines.live --stage freeze --game 2026_15_SEA_PHI
    uv run python -m playlm.pipelines.live --stage score --game 2026_15_SEA_PHI
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from playlm.config import FIRST_SEASON, PROCESSED_DIR, PROJECT_ROOT
from playlm.data.acquire import snapshot_pbp_season
from playlm.data.plays import build_events, events_path
from playlm.evaluation.metrics import evaluate
from playlm.evaluation.significance import paired_bootstrap
from playlm.experiments import _file_hash, _git_commit, load_feature_table
from playlm.features.build import build_features
from playlm.live import (
    GameRef,
    Member,
    fit_member,
    game_profile,
    load_verified,
    percentile_of,
    predict_member,
    save_model,
    training_rows,
)
from playlm.models.adaptation import RegimeWeights
from playlm.reporting import md_table

MODEL_DIR = PROJECT_ROOT / "data" / "live"
MANIFEST_DIR = PROJECT_ROOT / "experiments" / "live"
REPORT_DIR = PROJECT_ROOT / "reports" / "live"
REGIME_PRED = PROCESSED_DIR / "predictions" / "regime"
REFERENCE = "gbm_A_static"  # paired comparisons are against the no-update model

# Settings come from earlier sprints, chosen on selection/validation seasons only:
# regime weights from reports/regime_adaptation.md (D15), GRU from experiments/results/m4.
GRU_HP = dict(
    arch="gru", d_model=32, layers=1, dropout=0.3, lr=0.004, weight_decay=0.001,
    batch_games=8, epochs=16,
)  # fmt: skip


def lineup(include_gru: bool = True) -> list[Member]:
    m = [
        Member("base_rate", "m2/prior.toml"),
        Member("down_distance", "m2/lookup_dd.toml"),
        Member("spline_logistic_A", "m3/m3_logreg_spline_A_full.toml"),
        Member("gbm_A_static", "m3/m3_gbm_A_full.toml", cutoff="season"),
        Member("gbm_A_adaptive", "m3/m3_gbm_A_full.toml", weights=RegimeWeights(same_regime=3.0)),
        Member("gbm_B_static", "m3/m3_gbm_B_full_mask1999.toml", cutoff="season"),
        Member(
            "gbm_B_adaptive", "m3/m3_gbm_B_full_mask1999.toml", weights=RegimeWeights(same_hc=2.0)
        ),
    ]
    if include_gru:
        from playlm.models.sequence import SEQ_RAW_A

        m.append(
            Member(
                "gru_A",
                "m2/prior.toml",
                kind="sequence",
                seeds=(0, 1, 2, 3, 4),
                seq={"features": SEQ_RAW_A, **GRU_HP},
            )  # fmt: skip
        )
    return m


# Earlier 2026 games scored by the same walk-forward protocol (not frozen in advance).
BACKTEST_REF = {
    "gbm_A_static": ("final_m3_gbm_A_full", "static"),
    "gbm_A_adaptive": ("final_m3_gbm_A_full", "weighted"),
    "gbm_B_static": ("final_m3_gbm_B_full_mask1999", "static"),
    "gbm_B_adaptive": ("final_m3_gbm_B_full_mask1999", "weighted"),
}


def _member_json(m: Member) -> dict:
    d = asdict(m)
    d["seq"] = {k: v for k, v in m.seq.items() if k != "features"}
    return d


def _remote_has_game(game: GameRef) -> bool | None:
    try:
        import nflreadpy

        pbp = nflreadpy.load_pbp(game.season)
        return bool((pbp["game_id"] == game.game_id).any())
    except Exception:
        return None


def freeze(game: GameRef, include_gru: bool, check_remote: bool) -> dict:
    feats = load_feature_table()
    if (feats["game_id"] == game.game_id).any():
        raise SystemExit(f"{game.game_id} is already in the feature table: too late to freeze")
    remote = _remote_has_game(game) if check_remote else None
    if remote:
        raise SystemExit(f"{game.game_id} is already published on nflverse: not a live test")
    out_dir = MODEL_DIR / game.game_id
    members = []
    for m in lineup(include_gru):
        print(f"fitting {m.name} ...", flush=True)
        model = fit_member(m, feats, game)
        sha = save_model(model, out_dir / f"{m.name}.pkl")
        n = len(training_rows(feats, game, m.cutoff))
        members.append(_member_json(m) | {"sha256": sha, "n_train_rows_max": n})
    manifest = {
        "game_id": game.game_id,
        "frozen_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "events_sha": _file_hash(events_path()),
        "latest_training_game": feats.sort_values(["season", "week"])["game_id"].iloc[-1],
        "game_on_nflverse_at_freeze": remote,
        "members": members,
    }
    path = MANIFEST_DIR / game.game_id / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {path}")
    return manifest


def _target_features(game: GameRef, stamp: str | None) -> tuple[pd.DataFrame, str]:
    snap = snapshot_pbp_season(game.season, stamp)
    seasons = list(range(FIRST_SEASON, game.season + 1))
    events = build_events(seasons, overrides={game.season: snap}).to_pandas()
    feats = build_features(events)
    target = feats[feats["game_id"] == game.game_id]
    if target.empty:
        raise SystemExit(f"{game.game_id} not in snapshot {snap.name}; try again later")
    # Sequence models need the game's plays in order; nothing after the game is needed.
    return target.sort_values("event_index").reset_index(drop=True), snap.name


def _reference_games(member: str) -> np.ndarray | None:
    if member not in BACKTEST_REF:
        return None
    file, col = BACKTEST_REF[member]
    d = pd.read_parquet(REGIME_PRED / f"{file}.parquet")
    d = d[d["season"] == 2026]
    p = np.clip(d[col].to_numpy(), 1e-6, 1 - 1e-6)
    ll = -(d["y"] * np.log(p) + (1 - d["y"]) * np.log(1 - p))
    return ll.groupby(d["game_id"]).mean().to_numpy()


def score(game: GameRef, stamp: str | None) -> dict:
    manifest = json.loads((MANIFEST_DIR / game.game_id / "manifest.json").read_text())
    target, snap = _target_features(game, stamp)
    y = target["y"].to_numpy()
    by_name = {m.name: m for m in lineup(include_gru=True)}
    preds = target[["game_id", "play_id", "qtr", "down", "ydstogo", "score_differential", "y"]]
    preds = preds.copy()
    results: dict[str, dict] = {}
    for rec in manifest["members"]:
        m = by_name[rec["name"]]
        model = load_verified(MODEL_DIR / game.game_id / f"{m.name}.pkl", rec["sha256"])
        p = predict_member(m, model, target)
        preds[m.name] = p
        ref = _reference_games(m.name)
        res = evaluate(y, p) | game_profile(y, p)
        if ref is not None:
            res["percentile_vs_2026"] = percentile_of(res["log_loss"], ref)
            res["ref_2026"] = {"n_games": len(ref), "mean": float(ref.mean()),
                               "min": float(ref.min()), "max": float(ref.max())}  # fmt: skip
        results[m.name] = res
    groups = np.arange(len(y))  # one game: plays are the only units (understates uncertainty)
    for name in results:
        if name != REFERENCE:
            results[name]["vs_reference"] = paired_bootstrap(
                y, preds[name].to_numpy(), preds[REFERENCE].to_numpy(), groups
            )
    out = {
        "game_id": game.game_id,
        "scored_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "snapshot": snap,
        "git_commit": _git_commit(),
        "manifest_frozen_at": manifest["frozen_at"],
        "n_plays": int(len(y)),
        "results": results,
    }
    (MANIFEST_DIR / game.game_id / "results.json").write_text(
        json.dumps(out, indent=2, default=float) + "\n"
    )
    pred_path = MODEL_DIR / game.game_id / "predictions.parquet"
    preds.to_parquet(pred_path, index=False)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"{game.game_id}.md").write_text(report(out, preds))
    (REPORT_DIR / "leaderboard.md").write_text(leaderboard())
    print(f"wrote reports/live/{game.game_id}.md")
    return out


def _miss_rows(preds: pd.DataFrame, col: str, k: int = 8) -> list[dict]:
    p = preds[col].clip(1e-6, 1 - 1e-6)
    loss = -(preds["y"] * np.log(p) + (1 - preds["y"]) * np.log(1 - p))
    top = preds.assign(loss=loss).nlargest(k, "loss")
    return [
        {
            "Q": int(r.qtr),
            "Down": int(r.down),
            "To go": int(r.ydstogo),
            "Score diff": int(r.score_differential),
            "Call": "pass" if r.y else "run",
            "P(pass)": f"{getattr(r, col):.2f}",
        }  # fmt: skip
        for r in top.itertuples()
    ]


def report(out: dict, preds: pd.DataFrame) -> str:
    rows = []
    for name, r in out["results"].items():
        vs = r.get("vs_reference")
        rows.append(
            {
                "Model": name,
                "Acc": f"{r['accuracy']:.3f}",
                "Log loss": f"{r['log_loss']:.3f}",
                "Brier": f"{r['brier']:.3f}",
                "AUC": f"{r['auc']:.3f}",
                "Pred pass": f"{r['mean_pred_pass']:.3f}",
                "Run recall": f"{r['per_class']['run']['recall']:.2f}",
                "Pass recall": f"{r['per_class']['pass']['recall']:.2f}",
                f"LL vs {REFERENCE} [95% CI]": "—"
                if vs is None
                else f"{vs['log_loss_diff']:+.3f} "
                f"[{vs['log_loss_diff_ci'][0]:+.3f}, {vs['log_loss_diff_ci'][1]:+.3f}]",
            }
        )
    typ = [
        {
            "Model": n,
            "This game": f"{r['log_loss']:.3f}",
            "2026 games before (n)": r["ref_2026"]["n_games"],
            "2026 mean [min, max]": f"{r['ref_2026']['mean']:.3f} "
            f"[{r['ref_2026']['min']:.3f}, {r['ref_2026']['max']:.3f}]",
            "Share of earlier games better": f"{r['percentile_vs_2026']:.0%}",
        }
        for n, r in out["results"].items()
        if "ref_2026" in r
    ]
    actual = next(iter(out["results"].values()))["actual_pass"]
    return f"""# Live game report: {out["game_id"]}

_Generated by `playlm.pipelines.live --stage score`. Models frozen at {out["manifest_frozen_at"]}
(see `experiments/live/{out["game_id"]}/manifest.json` and its git commit); scored at
{out["scored_at"]} from raw snapshot `{out["snapshot"]}`._

{out["n_plays"]} Seattle run/pass calls; actual pass rate {actual:.3f}.

## Models on this game

{md_table(pd.DataFrame(rows), index=False)}

**Read this table with care.** One game is ~60 correlated plays. The CI above resamples
plays (the only option with one game), which *understates* uncertainty. From 2024-26
backtests, the per-game log loss SD is ~0.05-0.09 and the adaptive-vs-static gap needs
~8-9 games to reach ~2 SD. Rankings from a single game are not evidence.

## Was this game typical?

Earlier 2026 games come from the walk-forward backtest (`reports/regime_adaptation.md`):
same training rule, but not frozen in advance.

{md_table(pd.DataFrame(typ), index=False) if typ else "_No backtest reference available._"}

## Most confident misses (gbm_A_adaptive)

{md_table(pd.DataFrame(_miss_rows(preds, "gbm_A_adaptive")), index=False)}
"""


def leaderboard() -> str:
    rows: list[dict] = []
    for f in sorted(MANIFEST_DIR.glob("*/results.json")):
        res = json.loads(f.read_text())
        for name, r in res["results"].items():
            ll = r["log_loss"] * r["n"]
            rows.append({"game": res["game_id"], "model": name, "n": r["n"], "ll_sum": ll,
                         "correct": r["accuracy"] * r["n"]})  # fmt: skip
    if not rows:
        return "# Live leaderboard\n\nNo scored games yet.\n"
    d = pd.DataFrame(rows)
    agg = d.groupby("model").agg(games=("game", "nunique"), n=("n", "sum"),
                                 ll=("ll_sum", "sum"), acc=("correct", "sum"))  # fmt: skip
    agg["Log loss"] = agg["ll"] / agg["n"]
    agg["Accuracy"] = agg["acc"] / agg["n"]
    agg = agg.sort_values("Log loss")
    table = [
        {
            "Model": m,
            "Games": int(r.games),
            "Plays": int(r.n),
            "Log loss": f"{r['Log loss']:.3f}",
            "Accuracy": f"{r['Accuracy']:.3f}",
        }  # fmt: skip
        for m, r in agg.iterrows()
    ]
    games = ", ".join(sorted(d["game"].unique()))
    return f"""# Live leaderboard (frozen-model games only)

_Generated by `playlm.pipelines.live --stage score`. Games: {games}._

Only games whose models were frozen and committed before the play-by-play was public.
Pooled over plays. Few games = wide uncertainty; see each game's report.

{md_table(pd.DataFrame(table), index=False)}
"""


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["freeze", "score"], required=True)
    p.add_argument("--game", required=True, help="nflverse game id, e.g. 2026_15_SEA_PHI")
    p.add_argument("--no-gru", action="store_true")
    p.add_argument("--no-remote-check", action="store_true")
    p.add_argument("--snapshot", help="snapshot date stamp (default: today, UTC)")
    a = p.parse_args(argv)
    game = GameRef(a.game)
    if a.stage == "freeze":
        freeze(game, include_gru=not a.no_gru, check_remote=not a.no_remote_check)
    else:
        score(game, a.snapshot)


if __name__ == "__main__":
    main()

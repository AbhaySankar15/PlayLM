"""Pipeline: regime-aware adaptation (recency/regime weights + in-season offset).

Two stages, so test data never influences choices:

* ``--stage select``: walk-forward on *selection seasons* (2010, 2011, 2018, 2021 are the
  first seasons of a new coordinator; 2022-23 are the usual validation seasons). Grid over
  sample weights, then over the offset prior ``tau``. Writes the chosen settings.
* ``--stage final``: with the chosen settings, walk-forward on the test seasons 2024-25 and
  the live 2026 season (new OC), against the no-update baseline. Writes a report.

Usage:
    uv run python -m playlm.pipelines.regime_adaptation --stage select --base m3_gbm_A_full
    uv run python -m playlm.pipelines.regime_adaptation --stage final
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from playlm.config import PROCESSED_DIR, PROJECT_ROOT
from playlm.data.regimes import regime
from playlm.evaluation.metrics import evaluate
from playlm.evaluation.significance import paired_bootstrap
from playlm.evaluation.walkforward import walk_forward
from playlm.experiments import ExperimentConfig, _git_commit, load_feature_table, prepare_data
from playlm.models.adaptation import RegimeWeights, in_season_offsets
from playlm.reporting import md_table

SELECTION_SEASONS = [2010, 2011, 2018, 2021, 2022, 2023]
NEW_OC_SEASONS = [2010, 2011, 2018, 2021]
TEST_SEASONS = [2024, 2025]
LIVE_SEASONS = [2026]
BASES = {
    "m3_gbm_A_full": "experiments/configs/m3/m3_gbm_A_full.toml",
    "m3_gbm_B_full_mask1999": "experiments/configs/m3/m3_gbm_B_full_mask1999.toml",
}
TAUS = [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]  # 0 = no offset
OUT_DIR = PROJECT_ROOT / "experiments" / "results" / "regime"
PRED_DIR = PROCESSED_DIR / "predictions" / "regime"
REPORT = PROJECT_ROOT / "reports" / "regime_adaptation.md"


def _ll(pred: pd.DataFrame, col: str = "p_pass") -> float:
    return evaluate(pred["y"].to_numpy(), pred[col].to_numpy())["log_loss"]


def _score(pred: pd.DataFrame, col: str = "p_pass") -> dict:
    by = {int(s): _ll(g, col) for s, g in pred.groupby("season")}
    return {"mean_ll": _ll(pred, col), "by_season": by}


def select(base: str) -> dict:
    cfg = ExperimentConfig.from_toml(Path(BASES[base]))
    df = prepare_data(cfg, load_feature_table())
    rows: list[dict] = []
    preds: dict[str, pd.DataFrame] = {}

    def run(label: str, weights: RegimeWeights | None, update: str) -> None:
        pred = walk_forward(cfg, df, SELECTION_SEASONS, weights, update=update)
        preds[label] = pred
        rows.append({"label": label, "update": update} | _score(pred))
        print(f"{label:28s} {rows[-1]['mean_ll']:.4f}", flush=True)

    run("static_per_season", None, "season")
    for hl in (None, 6.0, 3.0, 1.5):
        for rg in (1.0, 3.0, 10.0):
            w = RegimeWeights(half_life=hl, same_regime=rg)
            run(w.label(), w, "game")
    best = min((r for r in rows if r["update"] == "game"), key=lambda r: r["mean_ll"])
    hl_s, rg_s = best["label"].split("_")[0][2:], best["label"].split("_")[2][2:]
    hl_best = None if hl_s == "inf" else float(hl_s)
    w_hc = RegimeWeights(half_life=hl_best, same_hc=2.0, same_regime=float(rg_s))
    run(w_hc.label(), w_hc, "game")
    best = min((r for r in rows if r["update"] == "game"), key=lambda r: r["mean_ll"])

    # offset prior: tuned on top of the uniform walk-forward and the best weighted run
    offset_rows = []
    for label in ("hlinf_hc1_rg1", best["label"]):
        for tau in TAUS:
            pred = preds[label].copy()
            pred["p_off"] = in_season_offsets(pred, tau)
            offset_rows.append({"label": label, "tau": tau} | _score(pred, "p_off"))
    best_tau = min(
        (r for r in offset_rows if r["label"] == best["label"]), key=lambda r: r["mean_ll"]
    )["tau"]
    out = {
        "base": base,
        "selection_seasons": SELECTION_SEASONS,
        "git_commit": _git_commit(),
        "grid": rows,
        "offset_grid": offset_rows,
        "chosen": {"weights": best["label"], "tau": best_tau},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"select_{base}.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def _parse(label: str) -> RegimeWeights:
    hl, hc, rg = (p[2:] for p in label.split("_"))
    return RegimeWeights(None if hl == "inf" else float(hl), float(hc), float(rg))


def final(base: str) -> dict:
    chosen = json.loads((OUT_DIR / f"select_{base}.json").read_text())["chosen"]
    cfg = ExperimentConfig.from_toml(Path(BASES[base]))
    df = prepare_data(cfg, load_feature_table())
    seasons = TEST_SEASONS + LIVE_SEASONS
    w = _parse(chosen["weights"])
    pred = walk_forward(cfg, df, seasons, None, update="season").rename(
        columns={"p_pass": "static"}
    )
    pred["update"] = walk_forward(cfg, df, seasons, None, update="game")["p_pass"].to_numpy()
    pred["weighted"] = walk_forward(cfg, df, seasons, w, update="game")["p_pass"].to_numpy()
    pred["weighted_offset"] = in_season_offsets(pred, chosen["tau"], p_col="weighted")
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(PRED_DIR / f"final_{base}.parquet", index=False)
    return {"base": base, "chosen": chosen, "git_commit": _git_commit(), "pred": pred}


VARIANTS = {
    "static": "No in-season updates (train once on earlier seasons)",
    "update": "Re-train before every game",
    "weighted": "Re-train + recency/regime weights",
    "weighted_offset": "Re-train + weights + in-season offset",
}


def _rows(pred: pd.DataFrame, by: str) -> list[dict]:
    rows = []
    for key, g in pred.groupby(by, sort=True):
        r = {by: key, "n": len(g), "pass_rate": round(g["y"].mean(), 3)}
        for v in VARIANTS:
            m = evaluate(g["y"].to_numpy(), g[v].to_numpy())
            r[f"{v} ll"] = round(m["log_loss"], 4)
            r[f"{v} mean_pred"] = round(g[v].mean(), 3)
        rows.append(r)
    return rows


def report(results: list[dict]) -> str:
    lines = [
        "# Regime-aware adaptation (generated)",
        "",
        "Generated by `uv run python -m playlm.pipelines.regime_adaptation --stage final`. "
        "Settings were chosen on selection seasons "
        f"{SELECTION_SEASONS} only (`experiments/results/regime/select_*.json`). "
        "2024-25 are the test seasons; 2026 (new OC Brian Fleury) is the live holdout, "
        "scored here for the first time.",
        "",
        "Variants (every prediction is made before the game, using only earlier games):",
        "",
    ]
    lines += [f"- `{k}`: {v}" for k, v in VARIANTS.items()]
    for res in results:
        pred = res["pred"].copy()
        pred["phase"] = np.where(pred["week"] <= 4, "weeks 1-4", "weeks 5+")
        pred["season_phase"] = pred["season"].astype(str) + " " + pred["phase"]
        lines += [
            "",
            f"## Base model `{res['base']}`",
            "",
            f"Chosen on selection seasons: weights `{res['chosen']['weights']}`, "
            f"offset tau = {res['chosen']['tau']}.",
            "",
            "### Log loss by season (lower is better)",
            "",
            md_table(pd.DataFrame(_rows(pred, "season"))),
            "",
            "### Early vs later weeks (mean_pred vs pass_rate shows bias)",
            "",
            md_table(pd.DataFrame(_rows(pred, "season_phase"))),
            "",
            "### Paired game bootstrap vs `static` (negative = better than static)",
            "",
        ]
        rows = []
        for v in ("update", "weighted", "weighted_offset"):
            for label, g in [("2024-25", pred[pred.season.isin(TEST_SEASONS)])] + [
                (str(s), pred[pred.season == s]) for s in TEST_SEASONS + LIVE_SEASONS
            ]:
                bs = paired_bootstrap(
                    g["y"].to_numpy(), g[v].to_numpy(), g["static"].to_numpy(), g["game_id"]
                )
                rows.append(
                    {
                        "variant": v,
                        "seasons": label,
                        "regime": regime(int(label[:4])) if len(label) == 4 else "mixed",
                        "Δ log loss": round(bs["log_loss_diff"], 4),
                        "95% CI": "[{:+.4f}, {:+.4f}]".format(*bs["log_loss_diff_ci"]),
                        "Δ accuracy": round(bs["accuracy_diff"], 4),
                    }
                )
        lines += [md_table(pd.DataFrame(rows))]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["select", "final"], required=True)
    ap.add_argument("--base", choices=list(BASES), action="append")
    args = ap.parse_args(argv)
    bases = args.base or list(BASES)
    if args.stage == "select":
        for b in bases:
            print(json.dumps(select(b)["chosen"]))
        return
    results = [final(b) for b in bases]
    REPORT.write_text(report(results))
    summary = {
        r["base"]: {
            "chosen": r["chosen"],
            "git_commit": r["git_commit"],
            "by_season": {
                v: {int(s): _ll(g, v) for s, g in r["pred"].groupby("season")} for v in VARIANTS
            },
        }
        for r in results
    }
    (OUT_DIR / "final.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()

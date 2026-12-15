"""Pipeline: M4 sequence models (GRU / causal transformer) vs boosting.

Stages (run in order; test data is touched only by ``final``):

* ``tune``: random search (same budget per family) on train 1999-2021 -> val 2022-23.
  The number of epochs is chosen from the per-epoch validation curve.
* ``variants``: the best architecture with 5 seeds, in four input variants:
  raw (A), raw + hand-built features (A_full), previous-play *token* (A2), raw Tier B.
* ``curve``: learning curve. Train from 2015 / 2009 / 1999 and score validation, for the
  best sequence model and for boosting.
* ``final``: refit each variant on 1999-2023 (5 seeds, epochs from ``variants``) and
  score 2024-25 once, vs the M3 boosting predictions. Writes ``reports/benchmark_m4.md``.

Usage: uv run python -m playlm.pipelines.m4_sequence --stage tune|variants|curve|final
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from playlm.config import PROCESSED_DIR, PROJECT_ROOT
from playlm.evaluation.metrics import evaluate
from playlm.evaluation.significance import paired_bootstrap
from playlm.experiments import ExperimentConfig, _git_commit, fit_predict, load_feature_table
from playlm.experiments import prepare_data as _prep
from playlm.features.build import TIER_A_FULL
from playlm.models.sequence import SEQ_RAW_A, SEQ_RAW_B, SEQ_TOKEN_A, SequenceModel
from playlm.reporting import md_table

OUT = PROJECT_ROOT / "experiments" / "results" / "m4"
PRED_DIR = PROCESSED_DIR / "predictions"
REPORT = PROJECT_ROOT / "reports" / "benchmark_m4.md"
N_TRIALS = 30
MAX_EPOCHS = 40
SEEDS = [0, 1, 2, 3, 4]
VARIANTS = {
    "raw_A": {"features": SEQ_RAW_A, "use_token": False, "mask": False},
    "full_A": {"features": TIER_A_FULL, "use_token": False, "mask": False},
    "token_A": {"features": SEQ_TOKEN_A, "use_token": True, "mask": False},
    "raw_B": {"features": SEQ_RAW_B, "use_token": False, "mask": True},
}
GBM_REF = {"raw_A": "m3_gbm_A_full", "full_A": "m3_gbm_A_full", "token_A": "m3_gbm_A_full",
           "raw_B": "m3_gbm_B_full_mask1999"}  # fmt: skip


def _data(mask: bool) -> pd.DataFrame:
    cfg = ExperimentConfig("x", "boosting", mask_alignment_before=2009 if mask else None)
    return _prep(cfg, load_feature_table())


def _ll(y: np.ndarray, p: np.ndarray) -> float:
    return evaluate(np.asarray(y), np.asarray(p))["log_loss"]


def _save(name: str, obj: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    obj = {"git_commit": _git_commit()} | obj
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n")


def _load(name: str) -> dict:
    return json.loads((OUT / f"{name}.json").read_text())


def _sample(arch: str, rng: np.random.Generator) -> dict:
    hp = {
        "arch": arch,
        "d_model": int(rng.choice([16, 32, 48, 64])),
        "layers": int(rng.choice([1, 2] if arch == "gru" else [1, 2, 3])),
        "dropout": float(rng.choice([0.0, 0.1, 0.2, 0.3])),
        "lr": float(rng.choice([5e-4, 1e-3, 2e-3, 4e-3])),
        "weight_decay": float(rng.choice([1e-3, 1e-2, 1e-1])),
        "batch_games": int(rng.choice([8, 16, 32])),
    }
    if arch == "transformer":
        hp["heads"] = int(rng.choice([2, 4]))
    return hp


def _curve(hp: dict, feats: list[str], tr: pd.DataFrame, va: pd.DataFrame, seed: int,
           use_token: bool = False, epochs: int = MAX_EPOCHS) -> list[float]:  # fmt: skip
    m = SequenceModel(feats, epochs=epochs, seed=seed, use_token=use_token, **hp)
    m.fit(tr, tr["y"].to_numpy(), eval_X=va, eval_y=va["y"].to_numpy())
    return m.history_


def tune() -> dict:
    df = _data(False)
    tr, va = df[df.season <= 2021], df[df.season.between(2022, 2023)]
    trials = []
    for arch in ("gru", "transformer"):
        rng = np.random.default_rng({"gru": 0, "transformer": 1}[arch])
        for i in range(N_TRIALS):
            hp = _sample(arch, rng)
            hist = _curve(hp, SEQ_RAW_A, tr, va, seed=0)
            best = int(np.argmin(hist))
            trials.append({"hp": hp, "best_epoch": best + 1, "val_ll": hist[best], "curve": hist})
            print(f"{arch} {i:2d} {hist[best]:.4f} ep{best + 1} {hp}", flush=True)
    best = {
        a: min((t for t in trials if t["hp"]["arch"] == a), key=lambda t: t["val_ll"])
        for a in ("gru", "transformer")
    }
    out = {"trials": trials, "best": best}
    _save("tune", out)
    return out


def variants() -> dict:
    best = _load("tune")["best"]
    arch = min(best, key=lambda a: best[a]["val_ll"])
    out: dict = {"arch_search": {a: best[a]["val_ll"] for a in best}, "chosen_arch": arch}
    runs = {}
    # both architectures on raw inputs (5 seeds), then other inputs for the best one
    plan = [(f"{a}_raw_A", best[a]["hp"], "raw_A") for a in ("gru", "transformer")]
    plan += [(f"{arch}_{v}", best[arch]["hp"], v) for v in ("full_A", "token_A", "raw_B")]
    # reference: same settings as the best model but no sequence mixing at all
    plan += [("mlp_raw_A", best[arch]["hp"] | {"arch": "mlp"}, "raw_A")]
    for name, hp, v in plan:
        spec = VARIANTS[v]
        df = _data(spec["mask"])
        tr, va = df[df.season <= 2021], df[df.season.between(2022, 2023)]
        curves = np.array(
            [_curve(hp, spec["features"], tr, va, s, spec["use_token"]) for s in SEEDS]
        )
        mean = curves.mean(axis=0)
        ep = int(np.argmin(mean))
        runs[name] = {
            "hp": hp, "variant": v, "epochs": ep + 1,
            "val_ll_mean": float(mean[ep]), "val_ll_sd": float(curves[:, ep].std()),
        }  # fmt: skip
        print(name, runs[name], flush=True)
    out["runs"] = runs
    _save("variants", out)
    return out


def curve() -> dict:
    var = _load("variants")
    name = f"{var['chosen_arch']}_raw_A"
    run = var["runs"][name]
    gbm = ExperimentConfig.from_toml(Path("experiments/configs/m3/m3_gbm_A_full.toml"))
    df = _data(False)
    va = df[df.season.between(2022, 2023)]
    rows = []
    for first in (2015, 2009, 1999):
        tr = df[df.season.between(first, 2021)]
        curves = np.array([_curve(run["hp"], SEQ_RAW_A, tr, va, s) for s in SEEDS[:3]])
        mean = curves.mean(axis=0)
        rows.append({
            "train_from": first, "n_train": len(tr),
            "seq_val_ll": float(mean.min()), "seq_best_epoch": int(np.argmin(mean)) + 1,
            "gbm_val_ll": _ll(va["y"], fit_predict(gbm, tr, va)),
        })  # fmt: skip
        print(rows[-1], flush=True)
    _save("curve", {"model": name, "rows": rows})
    return {"rows": rows}


def final() -> dict:
    var = _load("variants")
    out = {}
    for name, run in var["runs"].items():
        spec = VARIANTS[run["variant"]]
        df = _data(spec["mask"])
        trva, te = df[df.season <= 2023], df[df.season.between(2024, 2025)]
        ps = []
        for s in SEEDS:
            m = SequenceModel(
                spec["features"], epochs=run["epochs"], seed=s, use_token=spec["use_token"],
                **run["hp"],
            )  # fmt: skip
            ps.append(m.fit(trva, trva["y"].to_numpy()).predict_proba(te))
        ps = np.array(ps)
        y = te["y"].to_numpy()
        ens = ps.mean(axis=0)
        per_seed = [_ll(y, p) for p in ps]
        out[name] = {
            "variant": run["variant"],
            "test_ll_seed_mean": float(np.mean(per_seed)),
            "test_ll_seed_sd": float(np.std(per_seed)),
            "test_ensemble": evaluate(y, ens),
            "test_by_season": {
                int(s): evaluate(y[te.season == s], ens[te.season == s]) for s in (2024, 2025)
            },
        }
        PRED_DIR.mkdir(parents=True, exist_ok=True)
        te[["game_id", "play_id", "season", "week", "y"]].assign(p_pass=ens).to_parquet(
            PRED_DIR / f"m4_{name}.test.parquet", index=False
        )
        print(name, out[name]["test_ensemble"]["log_loss"], flush=True)
    _save("final", {"results": out})
    REPORT.write_text(report(var, out))
    return out


def report(var: dict, fin: dict) -> str:
    curve_rows = _load("curve")["rows"] if (OUT / "curve.json").exists() else []
    lines = [
        "# M4 benchmark: sequence models vs boosting (generated)",
        "",
        "Generated by `uv run python -m playlm.pipelines.m4_sequence --stage final`. "
        f"Search: {N_TRIALS} random configs per architecture (raw Tier A inputs), "
        f"train 1999-2021 / val 2022-23. Each variant: {len(SEEDS)} seeds; epochs chosen "
        "on the mean validation curve. Final: refit on 1999-2023, test 2024-25 scored once. "
        "The test prediction is the 5-seed average (ensemble).",
        "",
        "Variants: `raw_A` = situation + previous-play outcome only (no hand-built features); "
        "`full_A` = all M3 Tier A features; `token_A` = situation + a word-like token for the "
        "previous play (call × success); `raw_B` = raw + shotgun/no-huddle (masked < 2009).",
        "",
        "## Validation",
        "",
        md_table(
            pd.DataFrame(
                [
                    {
                        "model": k,
                        "epochs": r["epochs"],
                        "val log loss (mean of 5 seeds)": round(r["val_ll_mean"], 4),
                        "sd": round(r["val_ll_sd"], 4),
                    }
                    for k, r in var["runs"].items()
                ]
            )
        ),  # fmt: skip
        "",
        "Boosting reference (validation): `m3_gbm_A_full` 0.5168, `m3_gbm_B_full_mask1999` 0.4907.",
        "",
        "## Test 2024-25",
        "",
    ]
    rows = []
    for name, r in fin.items():
        ref = GBM_REF[r["variant"]]
        g = pd.read_parquet(PRED_DIR / f"{ref}.test.parquet")
        s = pd.read_parquet(PRED_DIR / f"m4_{name}.test.parquet")
        mrg = s.merge(g[["game_id", "play_id", "p_pass"]], on=["game_id", "play_id"],
                      suffixes=("", "_gbm"))  # fmt: skip
        bs = paired_bootstrap(mrg["y"], mrg["p_pass"], mrg["p_pass_gbm"], mrg["game_id"])
        e = r["test_ensemble"]
        rows.append({
            "model": name, "accuracy": round(e["accuracy"], 4), "log loss": round(e["log_loss"], 4),
            "seed mean ± sd": f"{r['test_ll_seed_mean']:.4f} ± {r['test_ll_seed_sd']:.4f}",
            "AUC": round(e["auc"], 4), "ECE": round(e["ece"], 4), "vs": ref,
            "Δ log loss": round(bs["log_loss_diff"], 4),
            "95% CI": "[{:+.4f}, {:+.4f}]".format(*bs["log_loss_diff_ci"]),
        })  # fmt: skip
    lines += [md_table(pd.DataFrame(rows)), ""]
    lines += ["## 2025 weeks 1-4 vs boosting (H9)", ""]
    early = []
    for name, r in fin.items():
        ref = GBM_REF[r["variant"]]
        g = pd.read_parquet(PRED_DIR / f"{ref}.test.parquet")
        s = pd.read_parquet(PRED_DIR / f"m4_{name}.test.parquet")
        m = s.merge(g[["game_id", "play_id", "p_pass"]], on=["game_id", "play_id"],
                    suffixes=("", "_gbm"))  # fmt: skip
        m = m[(m.season == 2025) & (m.week <= 4)]
        early.append({
            "model": name, "n": len(m), "pass_rate": round(m.y.mean(), 3),
            "mean_pred": round(m.p_pass.mean(), 3), "log loss": round(_ll(m.y, m.p_pass), 4),
            f"{ref} mean_pred": round(m.p_pass_gbm.mean(), 3),
            f"{ref} log loss": round(_ll(m.y, m.p_pass_gbm), 4),
        })  # fmt: skip
    lines += [md_table(pd.DataFrame(early)), ""]
    if curve_rows:
        lines += ["## Learning curve (validation 2022-23, H10)", "",
                  md_table(pd.DataFrame(curve_rows)), ""]  # fmt: skip
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "variants", "curve", "final"], required=True)
    args = ap.parse_args(argv)
    torch.set_num_threads(2)
    {"tune": tune, "variants": variants, "curve": curve, "final": final}[args.stage]()


if __name__ == "__main__":
    main()

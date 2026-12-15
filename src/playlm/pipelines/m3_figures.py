"""Pipeline: summary figures for the M3 benchmark (model ladder, ablations).

Usage:
    uv run python -m playlm.pipelines.m3_figures
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from playlm.config import FIGURES_DIR  # noqa: E402
from playlm.evaluation.significance import bootstrap_log_loss, paired_bootstrap  # noqa: E402
from playlm.experiments import PRED_DIR, RESULTS_DIR  # noqa: E402
from playlm.viz import style  # noqa: E402

LADDER = [
    ("m2_prior", "Base rate", "A"),
    ("m2_lookup_dd", "Down × distance table", "A"),
    ("m2_logreg_A", "Logistic regression", "A"),
    ("m2_logreg_spline_A", "Spline logistic", "A"),
    ("m3_gbm_A", "Boosted trees", "A"),
    ("m3_gbm_A_full", "Boosted trees + football features", "A"),
    ("m3_gbm_B_full_mask1999", "… + shotgun / no-huddle (Tier B)", "B"),
]
ABLATIONS = {
    "sequence": "Last 2–3 calls, streaks",
    "clock_score": "Clock & score context",
    "m2history": "Previous play, game pass rate",
    "game_efficiency": "In-game run/pass efficiency",
    "reaction": "Previous play outcome",
    "tendency": "Cross-game tendencies",
    "drive": "Drive context",
    "pregame": "Spread, total, home",
}


def _test_preds(name: str) -> pd.DataFrame:
    return pd.read_parquet(PRED_DIR / f"{name}.test.parquet")


def fig_ladder(path) -> None:
    rows = []
    for name, label, tier in LADDER:
        d = _test_preds(name)
        m, lo, hi = bootstrap_log_loss(d["y"], d["p_pass"], d["game_id"])
        acc = json.loads((RESULTS_DIR / f"{name}.final.json").read_text())["test"]["accuracy"]
        rows.append((label, tier, m, lo, hi, acc))
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for i, (_label, tier, m, lo, hi, acc) in enumerate(rows):
        color = style.SERIES[0] if tier == "A" else style.SERIES[1]
        ax.plot([lo, hi], [i, i], color=color, lw=2, solid_capstyle="round")
        ax.plot(m, i, "o", color=color, ms=8)
        ax.text(
            hi + 0.004, i, f"{m:.3f}  ·  acc {acc:.1%}", va="center", fontsize=9, color=style.TEXT_2
        )
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0.47, 0.72)
    ax.set_xlabel("Test log loss, 2024–2025 (lower is better) · 95% game-bootstrap CI")
    ax.set_title("Predicting Seahawks run vs pass: model ladder")
    ax.plot([], [], "o-", color=style.SERIES[0], label="Tier A: situation + play history")
    ax.plot([], [], "o-", color=style.SERIES[1], label="Tier B: + formation cues")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_ablation(path) -> None:
    ref = _test_preds("m3_gbm_A_full")
    rows = []
    for key, label in ABLATIONS.items():
        d = _test_preds(f"m3abl_A_full_minus_{key}")
        m = ref.merge(
            d[["game_id", "play_id", "p_pass"]], on=["game_id", "play_id"], suffixes=("_ref", "")
        )
        r = paired_bootstrap(
            m["y"].to_numpy(),
            m["p_pass"].to_numpy(),
            m["p_pass_ref"].to_numpy(),
            m["game_id"].to_numpy(),
        )
        rows.append((label, r["log_loss_diff"], *r["log_loss_diff_ci"]))
    rows.sort(key=lambda r: -r[1])
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for i, (_label, m, lo, hi) in enumerate(rows):
        color = style.SERIES[0] if lo > 0 else style.NEUTRAL
        ax.plot([lo, hi], [i, i], color=color, lw=2, solid_capstyle="round")
        ax.plot(m, i, "o", color=color, ms=7)
    ax.axvline(0, color=style.TEXT_2, lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Increase in test log loss when the group is removed (boosted trees, Tier A)")
    ax.set_title("Which information matters? Leave-one-group-out ablation")
    ax.plot([], [], "o-", color=style.SERIES[0], label="95% CI excludes 0")
    ax.plot([], [], "o-", color=style.NEUTRAL, label="Not distinguishable from 0")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    style.apply()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig_ladder(FIGURES_DIR / "m3_model_ladder.png")
    fig_ablation(FIGURES_DIR / "m3_ablation.png")
    print("wrote m3_model_ladder.png, m3_ablation.png")


if __name__ == "__main__":
    main()

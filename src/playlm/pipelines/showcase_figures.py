"""Pipeline: shareable figures for the README and social posts.

Needs the regime-adaptation predictions (`make regime`).

Usage:
    uv run python -m playlm.pipelines.showcase_figures
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from playlm.config import FIGURES_DIR  # noqa: E402
from playlm.pipelines.regime_adaptation import PRED_DIR  # noqa: E402
from playlm.viz import style  # noqa: E402

BASE = "m3_gbm_B_full_mask1999"
VARIANT = "weighted"  # the variant chosen on selection seasons
SEASON = 2026


def _opponent(game_id: str) -> str:
    _, week, away, home = game_id.split("_")
    return f"{'@' if home != 'SEA' else 'vs'} {home if home != 'SEA' else away}"


def per_game(season: int = SEASON) -> pd.DataFrame:
    pred = pd.read_parquet(PRED_DIR / f"final_{BASE}.parquet")
    pred = pred[pred["season"] == season]
    g = (
        pred.groupby(["week", "game_id"])
        .agg(expected=(VARIANT, "mean"), actual=("y", "mean"), plays=("y", "size"))
        .reset_index()
        .sort_values("week")
    )
    g["label"] = [
        f"Wk {w}  {_opponent(gid)}" for w, gid in zip(g["week"], g["game_id"], strict=True)
    ]
    return g


def fleury_dumbbell(g: pd.DataFrame) -> plt.Figure:
    style.apply()
    exp_c, act_c = style.SERIES[0], style.SERIES[1]
    fig, ax = plt.subplots(figsize=(8, 5.6))
    y = np.arange(len(g))[::-1]
    for yi, e, a in zip(y, g["expected"], g["actual"], strict=True):
        ax.plot([e, a], [yi, yi], color=style.NEUTRAL, lw=2, zorder=1, solid_capstyle="round")
    ax.scatter(g["expected"], y, s=60, color=exp_c, zorder=2, edgecolor=style.SURFACE, lw=2)
    ax.scatter(g["actual"], y, s=60, color=act_c, zorder=3, edgecolor=style.SURFACE, lw=2)
    ax.set_yticks(y, g["label"])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0.25, 0.85)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Share of run/pass calls that were passes")
    gap = g["expected"] - g["actual"]
    big_over, big_under = int((gap >= 0.04).sum()), int((gap <= -0.04).sum())
    exp_all = np.average(g["expected"], weights=g["plays"])
    act_all = np.average(g["actual"], weights=g["plays"])
    ax.set_title(
        f"Seahawks {SEASON}: they keep running more than their history predicts",
        pad=38,
    )
    ax.text(
        0,
        1.02,
        f"Pass rate expected before each game {exp_all:.1%} vs actual {act_all:.1%}.\n"
        f"Overestimated passing by 4+ pts in {big_over} games; underestimated in {big_under}.",
        transform=ax.transAxes,
        color=style.TEXT_2,
        fontsize=9,
    )
    ax.legend(
        handles=[
            plt.Line2D([], [], marker="o", ls="", color=exp_c, label="Expected pass rate"),
            plt.Line2D([], [], marker="o", ls="", color=act_c, label="Actual pass rate"),
        ],
        loc="lower right",
        fontsize=8,
    )
    fig.text(
        0.01,
        0.01,
        "PlayLM · gradient-boosted model, re-trained before every game on all earlier Seahawks "
        "plays (1999+) · data: nflverse",
        fontsize=7,
        color=style.TEXT_2,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def main() -> None:
    g = per_game()
    print(g.to_string(index=False))
    out = FIGURES_DIR / f"showcase_{SEASON}_expected_vs_actual.png"
    fleury_dumbbell(g).savefig(out, dpi=200)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

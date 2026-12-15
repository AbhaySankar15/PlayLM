"""Pipeline: shareable figures for the README and social posts.

Needs the regime-adaptation predictions (`make regime`).

Usage:
    uv run python -m playlm.pipelines.showcase_figures
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from playlm.config import FIGURES_DIR, PROCESSED_DIR  # noqa: E402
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
    post_images()


if __name__ == "__main__":
    main()


# ---- Phone-friendly post images: Seattle 1st down in league context --------------------

LEAGUE_JSON = (
    PROCESSED_DIR.parents[1] / "experiments" / "results" / "league" / "seattle_context.json"
)
NAMES = {
    "ARI": "Cardinals", "ATL": "Falcons", "BAL": "Ravens", "BUF": "Bills", "CAR": "Panthers",
    "CHI": "Bears", "CIN": "Bengals", "CLE": "Browns", "DAL": "Cowboys", "DEN": "Broncos",
    "DET": "Lions", "GB": "Packers", "HOU": "Texans", "IND": "Colts", "JAX": "Jaguars",
    "KC": "Chiefs", "LA": "Rams", "LAC": "Chargers", "LV": "Raiders", "MIA": "Dolphins",
    "MIN": "Vikings", "NE": "Patriots", "NO": "Saints", "NYG": "Giants", "NYJ": "Jets",
    "PHI": "Eagles", "PIT": "Steelers", "SEA": "Seahawks", "SF": "49ers", "TB": "Buccaneers",
    "TEN": "Titans", "WAS": "Commanders",
}  # fmt: skip
OCS = {2024: "Grubb", 2025: "Kubiak", 2026: "Fleury"}


def _league_table() -> pd.DataFrame:
    t = pd.DataFrame(json.loads(LEAGUE_JSON.read_text()))
    return t[t["model"] == "own_history"]


def _big_fonts() -> None:
    style.apply()
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 20, "xtick.labelsize": 14,
                         "ytick.labelsize": 15})  # fmt: skip


def post_top_shifts(top: int = 8) -> plt.Figure:
    _big_fonts()
    LEFT = 0.46  # noqa: N806
    t = _league_table()
    league_drift = t[t["team"] == "LEAGUE"]["gap"].mean()
    t = t[t["team"] != "LEAGUE"].nsmallest(top, "gap").iloc[::-1]
    labels = [
        f"{s} {NAMES[tm]}" + (" (Barkley yr)" if (s, tm) == (2024, "PHI") else "")
        for s, tm in zip(t["season"], t["team"], strict=True)
    ]
    colors = [style.SERIES[1] if tm == "SEA" else style.NEUTRAL for tm in t["team"]]
    fig, ax = plt.subplots(figsize=(6, 6.6))
    y = np.arange(len(t))
    ax.barh(y, t["gap"] * 100, color=colors, height=0.7, edgecolor=style.SURFACE, lw=2)
    for yi, g in zip(y, t["gap"], strict=True):
        ax.text(g * 100 + 0.4, yi, f"{g * 100:.1f}", va="center", ha="left", fontsize=13,
                color=style.SURFACE, fontweight="bold")  # fmt: skip
    ax.axvline(league_drift * 100, color=style.TEXT_2, ls="--", lw=1.5)
    ax.text(league_drift * 100 - 0.3, -1.3, "league normal", ha="right", va="bottom",
            fontsize=11, color=style.TEXT_2)  # fmt: skip
    ax.set_yticks(y, labels)
    ax.set_xlim(-17.5, 0)
    ax.set_ylim(-1.4, len(t) - 0.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Pass rate vs expected (pts)")
    fig.suptitle("Seattle is running on 1st down\nlike almost no one else", x=0.03, ha="left",
                 fontsize=20, fontweight="bold", y=0.985)  # fmt: skip
    fig.text(0.03, 0.845, "Biggest shifts toward the run, all 96 team-seasons 2024–26",
             fontsize=12, color=style.TEXT_2)  # fmt: skip
    fig.text(0.03, 0.012, "Expected = model trained on each team's own past play-calling · "
             "PlayLM · data: nflverse", fontsize=9, color=style.TEXT_2)  # fmt: skip
    fig.subplots_adjust(left=LEFT, right=0.96, top=0.80, bottom=0.14)
    return fig


def post_seattle_seasons() -> plt.Figure:
    _big_fonts()
    LEFT = 0.15  # noqa: N806
    t = _league_table()
    t = t[t["team"] == "SEA"].sort_values("season")
    fig, ax = plt.subplots(figsize=(6, 6.6))
    x = np.arange(len(t))
    w = 0.38
    ax.bar(x - w / 2, t["expected"] * 100, w, color=style.SERIES[0], label="Expected",
           edgecolor=style.SURFACE, lw=2)  # fmt: skip
    ax.bar(x + w / 2, t["actual"] * 100, w, color=style.SERIES[1], label="Actual",
           edgecolor=style.SURFACE, lw=2)  # fmt: skip
    for xi, e, a in zip(x, t["expected"], t["actual"], strict=True):
        ax.text(xi - w / 2, e * 100 + 1, f"{e * 100:.1f}", ha="center", fontsize=13)
        ax.text(
            xi + w / 2, a * 100 + 1, f"{a * 100:.1f}", ha="center", fontsize=13, fontweight="bold"
        )
    ax.set_xticks(x, [f"{s}\nOC {OCS[s]}" for s in t["season"]])
    ax.set_ylim(0, 72)
    ax.set_ylabel("Pass rate on 1st down (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncol=2, fontsize=13)
    title = "Two years close to history.\nThen Fleury flipped it."
    fig.suptitle(title, x=0.03, ha="left", fontsize=20, fontweight="bold", y=0.985)
    fig.text(0.03, 0.845, "Seahawks 1st-down pass rate: expected from history vs actual",
             fontsize=12, color=style.TEXT_2)  # fmt: skip
    fig.text(0.03, 0.012, "2026 through week 14 · PlayLM · data: nflverse", fontsize=9,
             color=style.TEXT_2)  # fmt: skip
    fig.subplots_adjust(left=LEFT, right=0.96, top=0.80, bottom=0.14)
    return fig


def post_images() -> None:
    for name, fn in [
        ("post_top_shifts", post_top_shifts),
        ("post_seattle_seasons", post_seattle_seasons),
    ]:
        out = FIGURES_DIR / f"{name}.png"
        fn().savefig(out, dpi=200)
        print(f"wrote {out}")

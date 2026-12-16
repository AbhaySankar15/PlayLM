"""Report for the play-caller study (H15-H17). Reads predictions written by ``playcaller_study``.

``excess`` (primary, D19) = per-play log loss of a pooled league model that also sees each team's
own tendency features, minus a pooled situation-only model. Below 0: the team's history helps,
i.e. it has exploitable tendencies. ``excess_own`` (secondary) uses a model trained on that team's
plays alone, re-trained weekly early in the season; it has ~40x less data, so it runs high.
A new play-caller should push both up early in the season (history is stale).

Usage:
    uv run python -m playlm.pipelines.playcaller_study --stage report
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from playlm.config import FIGURES_DIR, PROJECT_ROOT  # noqa: E402
from playlm.data.league import load_league_features  # noqa: E402
from playlm.pipelines.playcaller_study import load_predictions, playcaller_status  # noqa: E402
from playlm.reporting import md_table  # noqa: E402
from playlm.viz import style  # noqa: E402

N_BOOT = 2000
UNITS = {"gt": "game", "ts": "team-season"}
BLOCKS = ["weeks 1-4", "weeks 5-8", "weeks 9+"]
OUT = PROJECT_ROOT / "experiments" / "results" / "league" / "playcaller_study.json"


def _block(week: pd.Series) -> pd.Series:
    return pd.cut(week, [0, 4, 8, 99], labels=BLOCKS).astype(str)


def head_coach_status() -> pd.DataFrame:
    """Week-1 head coach per team-season vs the previous season's last head coach (nflverse)."""
    f = load_league_features(range(1999, 2027))
    f = f[f["season_type"] == "REG"].sort_values(["team", "season", "week"])
    g = f.groupby(["team", "season"])["coach"]
    st = pd.DataFrame({"hc": g.first(), "hc_last": g.last()}).reset_index()
    prev = st[["team", "season", "hc_last"]].assign(season=st["season"] + 1)
    st = st.merge(prev.rename(columns={"hc_last": "hc_prev"}), on=["team", "season"], how="left")
    st["new_hc"] = st["hc"] != st["hc_prev"]
    st["hc_midseason"] = st["hc"] != st["hc_last"]
    return st[["team", "season", "new_hc", "hc_midseason"]]


def analysis_frame() -> pd.DataFrame:
    pred = load_predictions()
    st = playcaller_status()[["team", "season", "caller", "new_caller", "midseason_change",
                              "uncertain"]]  # fmt: skip
    df = pred.merge(st, on=["team", "season"], how="left").merge(
        head_coach_status(), on=["team", "season"], how="left"
    )
    df["block"] = _block(df["week"])
    df["hit_pool"] = ((df["p_pool"] >= 0.5) == (df["y"] == 1)).astype(float)
    return df


def _diff_ci(a: pd.DataFrame, b: pd.DataFrame, unit: str, rng: np.random.Generator, col: str):
    """Mean excess of a minus b, resampling `unit` clusters within each group."""

    def sums(d):
        s = d.groupby(unit)[col].agg(["sum", "size"]).to_numpy()
        idx = rng.integers(0, len(s), size=(N_BOOT, len(s)))
        r = s[idx].sum(axis=1)
        return s[:, 0].sum() / s[:, 1].sum(), r[:, 0] / r[:, 1]

    ma, da = sums(a)
    mb, db = sums(b)
    lo, hi = np.percentile(da - db, [2.5, 97.5])
    return float(ma), float(mb), float(ma - mb), float(lo), float(hi)


def event_study(
    df: pd.DataFrame, flag: str, exclude: list[str], col: str = "excess"
) -> pd.DataFrame:
    d = df[~df[exclude].any(axis=1)]
    d = d.assign(ts=d["team"] + d["season"].astype(str), gt=d["game_id"] + d["team"])
    rng = np.random.default_rng(0)
    rows = []
    for blk in BLOCKS:
        b = d[d["block"] == blk]
        new, cont = b[b[flag]], b[~b[flag]]
        for unit in ["gt", "ts"]:
            m1, m0, diff, lo, hi = _diff_ci(new, cont, unit, rng, col)
            rows.append(
                {"measure": col, "regime": flag, "block": blk, "bootstrap": UNITS[unit],
                 "n_team_seasons_new": new["ts"].nunique(),
                 "n_team_seasons_cont": cont["ts"].nunique(),
                 "excess_new": m1, "excess_cont": m0, "gap": diff, "lo": lo, "hi": hi}
            )  # fmt: skip
    return pd.DataFrame(rows)


def h17(df: pd.DataFrame, col: str) -> dict:
    d = df[df["season"].isin([2024, 2025])]
    s = d.groupby(d["game_id"] + d["team"])[col].agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(1)
    idx = rng.integers(0, len(s), size=(N_BOOT, len(s)))
    r = s[idx].sum(axis=1)
    lo, hi = np.percentile(r[:, 0] / r[:, 1], [2.5, 97.5])
    return {"measure": col, "mean": float(s[:, 0].sum() / s[:, 1].sum()), "lo": float(lo),
            "hi": float(hi), "n_plays": int(s[:, 1].sum())}  # fmt: skip


def predictability(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["team", "season"])
    t = pd.DataFrame(
        {"caller": g["caller"].first(), "new_caller": g["new_caller"].first(),
         "plays": g.size(), "excess": g["excess"].mean(), "excess_own": g["excess_own"].mean(),
         "acc_pool": g["hit_pool"].mean(), "ll_ref": g["ll_ref"].mean()}
    ).reset_index()  # fmt: skip
    return t.sort_values("excess").reset_index(drop=True)


def _sel(es: pd.DataFrame, measure: str, regime: str, bootstrap: str = "game") -> pd.DataFrame:
    e = es[(es["measure"] == measure) & (es["regime"] == regime) & (es["bootstrap"] == bootstrap)]
    return e.set_index("block")


def figure(es: pd.DataFrame) -> None:
    style.apply()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(BLOCKS))
    w = 0.36
    for i, (regime, label) in enumerate([("new_caller", "New play-caller"),
                                          ("new_hc", "New head coach")]):  # fmt: skip
        e = _sel(es, "excess", regime).loc[BLOCKS]
        xi = x + (i - 0.5) * w
        ax.bar(xi, e["gap"], width=w * 0.92, color=style.SERIES[i], label=label)
        ax.errorbar(xi, e["gap"], yerr=[e["gap"] - e["lo"], e["hi"] - e["gap"]], fmt="none",
                    ecolor=style.TEXT, capsize=4, lw=1.2)  # fmt: skip
    ax.axhline(0, color=style.TEXT_2, lw=1)
    ax.set_xticks(x, BLOCKS)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False)
    ax.set_ylabel("Extra log loss vs continuity teams")
    ax.set_title("After a change, how much less does team history help?", pad=12)
    fig.text(0.01, 0.01, "PlayLM · 2019–26 team-seasons · 95% game-bootstrap CIs · data: nflverse",
             fontsize=7, color=style.TEXT_2)  # fmt: skip
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIGURES_DIR / "playcaller_event_study.png", dpi=200)


def _verdicts(es: pd.DataFrame, measure: str, regime: str) -> dict:
    e, t = _sel(es, measure, regime), _sel(es, measure, regime, "team-season")
    early, late = e.loc["weeks 1-4"], e.loc["weeks 9+"]
    return {
        "h15": "confirmed" if early.lo > 0 else "rejected",
        "h15_ts": "confirmed" if t.loc["weeks 1-4"].lo > 0 else "rejected",
        "h16": "confirmed" if early.gap > 0 and late.gap < 0.5 * early.gap else "rejected",
        "early": f"{early.gap:+.4f} [{early.lo:+.4f}, {early.hi:+.4f}]",
        "late": f"{late.gap:+.4f} [{late.lo:+.4f}, {late.hi:+.4f}]",
    }


def report(es: pd.DataFrame, h17s: list[dict], pt: pd.DataFrame, seasons: list[int]) -> str:
    lines = [
        "# New play-callers and predictability (generated)",
        "",
        "Generated by `uv run python -m playlm.pipelines.playcaller_study --stage report`. "
        f"Seasons {seasons[0]}–{seasons[-1]}, regular season, all 32 offenses. Reference: pooled "
        "situation-only league model (`m3_gbm_A`), trained once per season on all teams' "
        "earlier seasons.",
        "",
        "- `excess` (primary, D19): pooled league model **with** each team's causal tendency "
        "features (`m3_gbm_A_full` settings, same training data) minus the reference. Trained "
        "once per season, so in-season tendencies enter only through the features.",
        "- `excess_own` (secondary): a model trained on that team's plays alone, re-trained "
        "before weeks 1, 2, 3, 4, 5 and 9, minus the reference. It has ~40x less data than the "
        "pooled models, so it is worse than the reference on average.",
        "",
        "Below 0 = team history helps. Gap = new minus continuity team-seasons. Excluded: "
        "mid-season caller changes and uncertain callers (play-caller rows), mid-season head "
        "coach changes (head-coach rows). Head coach comes from nflverse; play-caller from the "
        "sourced table `src/playlm/data/playcallers_2018_2026.csv` (D18).",
        "",
        "## Verdicts",
        "",
    ]
    for measure in ["excess", "excess_own"]:
        pc, hc = _verdicts(es, measure, "new_caller"), _verdicts(es, measure, "new_hc")
        lines += [
            f"**Measure `{measure}`**",
            "",
            f"- H15 as written (new head coach, weeks 1–4): **{hc['h15']}** "
            f"(team-season bootstrap: {hc['h15_ts']}). Gap {hc['early']}.",
            f"- H15, play-caller version (D18): **{pc['h15']}** (team-season bootstrap: "
            f"{pc['h15_ts']}). Gap {pc['early']}.",
            f"- H16 (weeks 9+ gap < half of weeks 1–4): head coach **{hc['h16']}** "
            f"(weeks 9+ {hc['late']}); play-caller **{pc['h16']}** (weeks 9+ {pc['late']}).",
            "",
        ]
    for h in h17s:
        ok = "confirmed" if h["hi"] < 0 else "rejected"
        lines.append(
            f"- H17 (team history improves log loss, 2024–25), `{h['measure']}`: "
            f"{h['mean']:+.4f} [{h['lo']:+.4f}, {h['hi']:+.4f}] on {h['n_plays']:,} plays → "
            f"**{ok}**."
        )
    pt_rank = pt.assign(rank=np.arange(1, len(pt) + 1))
    lines += [
        "",
        "## Event study",
        "",
        md_table(es, floatfmt=".4f", index=False),
        "",
        f"## Seattle by season (rank among {len(pt)} team-seasons by `excess`)",
        "",
        md_table(pt_rank[pt_rank["team"] == "SEA"].sort_values("season"), index=False),
        "",
        "## Most predictable team-seasons (most negative `excess`)",
        "",
        md_table(pt_rank.head(10), index=False),
        "",
        "## Least predictable team-seasons",
        "",
        md_table(pt_rank.tail(10), index=False),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    df = analysis_frame()
    es = pd.concat(
        [event_study(df, flag, excl, col)
         for col in ["excess", "excess_own"]
         for flag, excl in [("new_caller", ["midseason_change", "uncertain"]),
                            ("new_hc", ["hc_midseason"])]],
        ignore_index=True,
    )  # fmt: skip
    h17s = [h17(df, c) for c in ["excess", "excess_own"]]
    pt = predictability(df)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"event_study": es.to_dict(orient="records"), "h17": h17s,
                               "team_seasons": pt.to_dict(orient="records")},
                              indent=1, default=str) + "\n")  # fmt: skip
    figure(es)
    md = report(es, h17s, pt, sorted(df["season"].unique().tolist()))
    (PROJECT_ROOT / "reports" / "new_playcaller.md").write_text(md)
    print(md[:3000])


if __name__ == "__main__":
    main()

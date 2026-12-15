# Sprint 5 plan (ACCEPTED 2026-12-15, see DECISIONS D17–D20): Seattle in league context

**Goal.** Turn the Seahawks findings into claims with real statistical power by measuring every
NFL offense the same way. Seattle stays the focus; the league is the comparison group.

**Posting deadline.** Results and figures ready before the playoffs start (early January 2027).
Anything not finished by then is cut, not rushed.

## Questions

1. **Predictability ranking.** Which offenses are easiest and hardest to predict, 1999–2026?
   Where does Seattle rank, and under which coordinators?
2. **New play-caller effect.** When a team changes its play-caller, does it become harder to
   predict? For how many weeks, before weekly re-training catches up?
3. **Seattle 2026 in context.** Seattle under Fleury runs far more on 1st down than its history
   predicts (39.2% pass vs 47.5% expected, 365 plays). Is that unusual, or is the whole league
   doing it in 2026?

## Design decisions (owner to approve)

**D17: Scope.** Extend the pipeline to all 32 offenses as a comparison group. Seattle-only
models and results stay unchanged. *Recommend: yes.* This changes the Seahawks-only scope in
PROJECT.md and supersedes the "defer league data" note for this purpose. League pretraining
of the neural models (M4b) stays out of scope.

**D18: What counts as a regime change.** The real variable is the play-caller, and that is the
hardest to source.

| Option | Source | Coverage | Problem |
|---|---|---|---|
| A. Head-coach change | nflverse (`home_coach`/`away_coach`) | all 893 team-seasons (1999–2026), free, exact | A new HC isn't always a new play-caller |
| B. OC change | hand-curated (Wikipedia team-season pages, spot-checked) | feasible for 2015–2026 (~380 team-seasons) | OC title ≠ play-caller (e.g. HCs who call plays) |
| C. Play-caller | hand-curated from news | patchy | too slow to source reliably by January |

*Recommend:* A as the primary analysis, because it's complete and needs no hand labels.
B as a secondary check on 2015–2026 if time allows, with every row cited. Mid-season coaching
changes count as a regime change from the next game.

**D19: Measuring "predictable."** Raw accuracy is confounded by situation mix: a team that is
often in 3rd-and-long looks predictable for reasons that have nothing to do with play-calling.
*Recommend reporting two things:*
- **Situation-adjusted predictability.** Log loss of a league model that sees the situation plus
  the team's own history, compared with a situation-only league model on the same plays. A bigger
  improvement means the team has more exploitable tendencies.
- **Accuracy**, but only as a plain-language companion for posts.

**D20: Compute.** One league model is re-trained per season for 1999–2023. Week-by-week
re-training is used only where the play-caller question needs it (weeks 1–8 of each team-season).
This keeps run time to hours, not days. Model: the existing Tier A boosted trees (situation-only,
no shotgun), plus team-history features computed per team, causally.

## Pre-registered hypotheses (fixed before any league result is seen)

- **H15** In weeks 1–4, teams with a new head coach are harder to predict than continuity teams.
  The situation-adjusted log-loss gap is > 0, and its game-bootstrap 95% CI excludes 0.
- **H16** The gap shrinks with weekly re-training. By weeks 9+ it is less than half the
  weeks 1–4 gap.
- **H17** Team identity matters: adding team-history features improves league log loss on the
  2024–25 test seasons, with a CI that excludes 0.
- **H18** Seattle's 2026 1st-down gap (actual minus expected pass rate) is in the most-run-leaning
  quarter of the 32 teams.
- **H19** The league as a whole did not shift on 1st down in 2026. The league 1st-down gap is
  within ±2 points.

## Deliverables

1. `plays.py`/`build.py` generalized to any team. A regression test proves Seattle's tables are
   row-for-row identical to today's.
2. A league feature table with the existing causality tests running on multiple teams.
3. `regimes` extended with nflverse head-coach changes; OC table optional, per D18.
4. Pipelines and generated reports:
   - `reports/league_predictability.md`: ranking, Seattle by era;
   - `reports/new_playcaller.md`: event study, weeks-to-recover curve;
   - `reports/seattle_2026_context.md`: 1st-down question.
5. Three figures: predictability ranking, recovery curve, Seattle 2026 vs league.
6. Updated write-up doc, plus a revised post draft built on whichever findings survive.

## Acceptance criteria

- Seattle-only results are reproduced exactly after the refactor; all tests pass.
- Every number traces to a generated report; every comparison has a game-bootstrap CI.
- Hypotheses H15–H19 are marked confirmed/rejected exactly as written above.
- A null result is reported as a result, not buried.

## Risks

- **Head-coach changes may be a weak proxy for play-caller changes**, which would blur H15–H16.
  Mitigation: the OC subset (D18-B).
- **League data quality varies by team and era.** Mitigation: rerun the data-profile checks
  league-wide before modelling.
- **Time.** If the event study runs late, ship questions 1 and 3 and defer 2.

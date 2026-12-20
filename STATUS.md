# STATUS.md — Current State

_Last updated: 2026-12-15 (end of Sprint 5). Reproduce everything: `make all`._

## Sprint 6 in progress: live forecasting (D21), started 2026-12-20
- **Done:** freeze-then-score pipelines (`playlm.pipelines.live`, `live_league`). SEA @ PHI was frozen before nflverse published it (`e3de2b6`) and has been scored: `reports/live/2026_15_SEA_PHI.md`, predictions in `..._prereg.md`.
  - H20, H22 and H23 confirmed. H21 (over-predicts pass) rejected. H24 rejected, because the GRU lost to down × distance.
- **League week 15:** frozen in `cc77fa4`. 13 games were frozen before kickoff and 3 had already been published. The 3 published games are scored (partial `reports/live/2026_15_LEAGUE.md`).
- **Next (Tuesday 2026-12-22, after Monday night is published):**
  1. `make live-league-score SEASON=2026 WEEK=15` (it takes a new dated snapshot).
  2. Sprint-end review: record the outcomes here and in ROADMAP.
  3. **First, fix the freeze so it trains from the latest dated snapshot** (it currently uses the Dec 15 events and league tables, which stop at week 14). Week 16 must train on weeks 1-15. The static models stay at seasons ≤ 2025 as the control.
  4. Freeze week 16 before SEA vs LA on 12/25: `make live-freeze GAME=2026_16_LA_SEA` and the league freeze. Commit and push before kickoff.
- **Sprint 7, recommended to the owner (decide at Tuesday's review):** a Seattle model trained on the whole league (partial pooling, i.e. league data plus Seattle weights or features, and M4b GRU pretraining), with live forecasting continuing weekly. Alternatives: opponent defensive context, M5 richer targets, a showcase write-up.

## Where we are
M0–M4 and **Sprint 5 (Seattle in league context)** are complete. Sprint 5: a league-wide feature table (all 32 offenses), a hand-built sourced play-caller table 2018–26, Seattle's 2026 1st-down shift vs the league (H18/H19), and the new-play-caller study (H15–H17). Public: repo on GitHub, first X post (Seattle 1st-down finding).

Sprint 4 delivered:
- **Owner-requested regime adaptation:** weekly re-training, recency/regime weights, an in-season offset, and a curated head-coach/OC table.
- **Neural sequence models:** GRU, causal transformer and a no-sequence MLP reference.

**Next step needs the owner:** choose the next sprint (see "Recommended next" below).

All numbers below come from generated reports:
- `reports/data_profile.md`
- `reports/benchmark_m2.md`, `reports/benchmark_m3.md`, `reports/benchmark_x1.md`, `reports/benchmark_m4.md`
- `reports/rolling_origin.md`
- `reports/error_analysis.md`
- `reports/regime_adaptation.md`
- `reports/seattle_2026_context.md`, `reports/new_playcaller.md` (Sprint 5)

## Headline results (test = 2024–2025 seasons, 2,297 SEA run/pass calls; train ≤ 2023)
| Model | Accuracy | Log loss | AUC |
|---|---|---|---|
| Base rate (always pass) | 0.595 | 0.675 | 0.500 |
| Down × distance table | 0.626 | 0.623 | 0.675 |
| Spline logistic, Tier A | 0.672 | 0.590 | 0.732 |
| Boosting, Tier A (M2 features) | 0.696 | 0.547 | 0.777 |
| **Boosting + football features, Tier A** | **0.710** | **0.539** | 0.785 |
| **Boosting + features, Tier B (masked, 1999+)** | **0.734** | **0.513** | 0.815 |
| GRU, raw inputs, Tier A (M4, 5-seed avg) | 0.706 | 0.548 | 0.775 |
| Causal transformer, raw inputs, Tier A (M4) | 0.691 | 0.555 | 0.772 |
| GRU, raw inputs, Tier B (M4) | 0.733 | 0.521 | 0.809 |

**Week-by-week re-training** (`reports/regime_adaptation.md`). In this protocol, "static" trains once on all earlier seasons.

| Tier A boosting, log loss | 2024 | 2025 | 2026 (live, new OC Fleury) |
|---|---|---|---|
| Static | 0.501 | 0.575 | 0.542 |
| Re-train every game | 0.501 | 0.567 | 0.536 |
| Re-train + 3× weight on current regime (chosen on selection seasons) | 0.504 | 0.568 | **0.528** |

- 2026, Tier B: accuracy 74.7% (static) vs 75.3% (adaptive).

- **Tier A:** situation + pre-game context + earlier plays.
- **Tier B:** adds shotgun/no-huddle.
- Calibration is good: test ECE 0.025 (A) and 0.032 (B).

## What we learned (with evidence strength)
1. **Interactions matter.** Boosting beats spline logistic regression on test (Tier A: −0.025 log loss, CI excludes 0) and in 16/16 rolling-origin seasons.
2. **More history beats recency.** Chosen on validation: 1999+ gives 0.517, vs 0.520, 0.523 and 0.543 for 2009+, 2012+ and 2016+. Test agrees.
3. **Hand-built football features help only a little**, and the effect is borderline: −0.008 log loss on test, CI [−0.015, +0.000]. They win 11/16 rolling seasons.
   - In leave-one-group-out ablations, only **"last 2–3 calls / streaks"** has a CI excluding 0 (+0.0035).
   - Clock/score and in-game efficiency are borderline.
   - Several of these tiny effects changed significance after a 92-row data fix. **Effects below ~0.005 log loss are fragile; don't over-claim them.**
4. **The play sequence alone is nearly uninformative** (X1).
   - Call-only n-grams explain ~2% of uncertainty (pseudo-R² 0.023).
   - Outcome-aware tokens do better (−0.023 log loss).
   - Once the situation is known, the sequence adds only −0.0065.
   - The next call depends on game *state*, and state comes from earlier *outcomes*.
5. **Formation cues are powerful but brittle.**
   - Tier B is about 2.4 accuracy points better than Tier A on test, and wins 12/16 rolling seasons.
   - It collapses in 2018: its gain over the base rate is 0.038, vs 0.133 for Tier A. The pass rate from shotgun fell to 0.571 (from 0.825 in 2017), and 61% of runs came from shotgun.
   - Masking unreliable pre-2009 shotgun data and training 1999+ beats training on 2009+ only (test −0.0066, CI excludes 0; selected on validation).
6. **The regime shift is visible.** 2025 (pass rate 0.530 vs 0.670 in 2024) is harder in accuracy terms: 0.709 vs 0.761 (Tier B). But the gain over the base rate is larger.
   - Weeks 1–4 of 2025: the model over-predicted passing (0.563 predicted vs 0.483 actual).
   - Weeks 5+: calibrated (0.539 vs 0.541).
   - Cross-game tendency features did **not** fix this (H1 rejected): a lagging measure of last season misleads right after a change.
7. **Where the model earns its keep** (vs always picking each situation's majority call): 1st & 7–10 (+14.1 pts, 41% of plays), 2nd & 3–6 (+12.4), leading by 9+ (+19.9). Its most confident mistakes are mostly shotgun 3rd-down runs (draws).

8. **M4: neural sequence models do not beat boosting** on ~30k Seahawks plays.
   - Tier A: the GRU trails boosting by +0.008 log loss, CI [+0.002, +0.016]. The transformer trails by +0.015.
   - Tier B: the GRU is within the CI (+0.007, [−0.002, +0.017]).
   - The GRU didn't need the hand-built features (0.548 raw vs 0.547 with them), but it is still behind boosting.
9. **Reading the whole game in order adds ~nothing.** A no-sequence MLP that sees only this play's situation plus the previous play's result matches the GRU on validation (0.526 vs 0.527). This is the same conclusion as the n-gram study (X1) and the ablations, reached a third independent way.
10. **Neural models look data-limited** (validation learning curve).
    - GRU: 0.551 → 0.538 → 0.527 as training starts in 2015 → 2009 → 1999.
    - Boosting: 0.537 → 0.520 → 0.517.
    - The neural curve is steeper and still falling, which is evidence for revisiting league-wide pretraining (M4b).
11. **The transformer bug (D16).** Learned position embeddings overfit badly (train 0.48 vs val 0.54). The fixed transformer roughly matches the GRU on validation, but is worse on test.
12. **Weekly re-training is the regime tool that works.**
    - On selection seasons it helps a lot in shift years: 2018 Tier B 0.668 → 0.563 log loss, as the model re-learns what shotgun means mid-season.
    - On test, Tier A gains −0.004, CI [−0.008, −0.001], mostly in 2025.
13. **Recency weighting hurts. A little extra weight on the current regime sometimes helps.**
    - Every season-decay half-life made selection results worse (monotonically).
    - Extra weight on the current regime: ×3 for Tier A helped in 2026 (−0.008 vs plain re-training, CI excludes 0), but not in 2025. ×10 hurts.
    - The football reading: situational logic is shared across eras, while each regime shifts the level a little.
14. **In 2026 the model still over-predicts passing.** Static 0.584 predicted vs 0.537 actual; weekly re-trained + weighted 0.569. Fleury's offense runs more than history implies, continuing 2025. A one-number in-season shift ("offset") reduced bias but did not improve log loss; once "no offset" was added to the grid, Tier A selection chose it (tau 0), Tier B kept tau 0.1.

15. **Seattle 2026 runs far more on 1st down than its history predicts, and that is unusual league-wide.** Own-history model: expected 49.5% pass, actual 39.2%, gap −10.3 pts [−15.8, −4.7], 3rd of 32. The league drifts only ~−2 pts a year. Found by exploration first, then tested (H18/H19).
16. **Team identity adds little to run/pass prediction, and a new play-caller doesn't measurably erase it.** A pooled league model with each team's tendency features beats the situation-only model by only 0.003 log loss (2024–25, CI excludes 0). New play-caller or new head-coach teams show no significant loss of that edge in weeks 1–4 (CIs about ±0.002). Weak evidence of a late-season effect (weeks 9+ gap +0.0013, CI just above 0) was not pre-registered. All effects are below the project's 0.005 "claimable" threshold, so the honest reading is a null: situation dominates, and a team's run/pass habits are mostly the league's habits.
17. **A one-team model is data-starved.** Trained on one team's plays alone (~40x less data), it is worse than the pooled league model for most teams (+0.004). Pool data, then add team features.

## Pre-registered hypotheses (written before each test evaluation) and outcomes
- **M3**
  - H1 (tendency features help more in 2025): **rejected**.
  - H2 (boosting > spline logistic, both tiers): **confirmed**. Tier A −0.025; Tier B: the masked model −0.042, CI [−0.059, −0.027].
  - H3 (features give ~no gain): **not rejected** after the audit fix (borderline gain). Before the fix it was weakly rejected.
  - The masked Tier B variants were added *after* the first M3 test run, selected on validation only.
- **X1**
  - H4 (pure call n-gram pseudo-R² < 0.03): **confirmed**.
  - H5 (outcome tokens > call tokens): **confirmed**.
  - H6 (sequence adds < 0.01 to situation): **confirmed**.
- **M4** (`reports/benchmark_m4.md`)
  - H7 (sequence models within the CI of boosting): **rejected for Tier A**; boosting is significantly better (GRU +0.008, transformer +0.015). Consistent for Tier B (GRU +0.007, CI includes 0).
  - H8 (raw sequence model matches boosting with features): **rejected**. The GRU doesn't need the features, but it is still 0.008 behind.
  - H9 (no better than boosting in 2025 weeks 1–4): **confirmed** (GRU 0.570 vs boosting 0.560).
  - H10 (learning curve still improving): **supported** (validation curve). The neural slope is steeper than boosting's.
- **Regime adaptation** (`reports/regime_adaptation.md`)
  - H11 (re-training before each game beats no-update on 2024–25, gain < 0.01, mostly 2025): **confirmed for Tier A** (−0.004, CI excludes 0; 2025 −0.008). **Not significant for Tier B** (−0.001).
  - H12 (weights beat plain re-training in 2025 and 2026): **mostly not confirmed**. Only Tier A 2026 is significant (−0.008). Tier A 2025 is +0.001; Tier B is −0.003 in both seasons, n.s.
  - H13 (offset reduces early-2025 over-prediction vs no-update): **confirmed as worded**. Bias fell from 0.036 to 0.022 (A) and from 0.081 to 0.041 (B), but most of that came from re-training and the weights, and log loss did not improve. Process flaw (fixed): the selection grid had no "no offset" option. Re-run with tau 0 in the grid: Tier A picks tau 0 (0.5356 vs 0.5361 for 0.1), Tier B keeps 0.1.
  - H14 (adaptive beats static on 2026, smaller gain than 2025): **first part confirmed for Tier A** (−0.014, CI excludes 0), n.s. for Tier B (−0.006). **Second part rejected:** the 2026 gain was larger than 2025's.

- **Sprint 5 league context** (`reports/seattle_2026_context.md`, `reports/new_playcaller.md`; primary measure per D19, see the D19 implementation note)
  - H15 (new head coach harder to predict in weeks 1–4): **rejected** (+0.0006 [−0.0014, +0.0025]). Play-caller version also rejected (−0.0003 [−0.0020, +0.0013]). On the secondary one-team measure the head-coach version is borderline (+0.0048 [+0.0001, +0.0093]; rejected with a team-season bootstrap).
  - H16 (gap halves by weeks 9+): **rejected**. There was no early gap to shrink.
  - H17 (team history improves league log loss, 2024–25): **confirmed**, −0.0032 [−0.0040, −0.0024], small.
  - H18 (Seattle 2026 in the most run-leaning quarter on 1st down): **confirmed**, rank 3/32.
  - H19 (league 1st-down gap within ±2 pts): **confirmed** (2026 −1.7).

## Sprint 4 (done): regime adaptation, then sequence models
Owner additions (2026-12-15): recency weighting by season, regime-aware training (same head coach + OC), and using earlier games of the current season to predict the next game. 2026 has a new OC (Brian Fleury, same HC Macdonald).

**Pre-registered hypotheses (written before any 2024-26 walk-forward result was computed):**
- **H11 (in-season re-training):** re-training before every game beats the no-update model on 2024-25 log loss. The gain is small (< 0.01) and concentrated in 2025 weeks 5+.
- **H12 (recency/regime weights):** the weights chosen on selection seasons improve on plain re-training in the new-OC seasons 2025 and 2026.
- **H13 (in-season offset):** the offset reduces the early-2025 over-prediction of passing. For weeks 1-4, |mean predicted − actual pass rate| is smaller than for the no-update model.
- **H14 (live 2026):** the best adaptive variant beats the no-update model on 2026. The gain is smaller than in 2025, because Fleury reportedly kept much of Kubiak's scheme and 2025 is already recent data.

**Pre-registered M4 hypotheses (agreed in the sprint plan, before any test run):**
- **H7:** GRU/transformer land within the CI of boosting (`m3_gbm_A_full`, test log loss 0.539). Neither is significantly better nor worse.
- **H8:** a raw-input sequence model (no hand-built features) matches boosting *with* features.
- **H9:** in 2025 weeks 1-4, the sequence models are no better than boosting. Game-only context can't adapt across games.
- **H10:** the learning curve (training from 2015 / 2009 / 1999) still improves at full data. If so, the models are data-limited and M4b (league pretraining) is worth revisiting.

## Built so far (code map)
- **Data:**
  - `playlm.data.acquire`: cached, provenance-tracked nflverse download.
  - `playlm.data.plays`: SEA events table and label (D6), with explicit leakage column groups.
- **Features:**
  - `playlm.features.build`: Tier A/B.
  - `features.engineered`: 6 groups.
  - `features.tokens`: play tokens for sequence models.
- **Models:** `playlm.models`: prior, lookup, logistic (+splines), boosting, n-gram. Interface: `fit` / `predict_proba`.
- **Evaluation:**
  - `playlm.evaluation.metrics` and `.significance` (game-clustered bootstrap);
  - `playlm.experiments`: TOML configs → JSON results with provenance.
- **League (Sprint 5):** `playlm.data.league` (per-team feature table, cached parquet); `src/playlm/data/playcallers_2018_2026.csv` (sourced play-callers, 317 rows).
- **Pipelines** (`playlm.pipelines.*`): build_data, data_report, run_experiments, benchmark_report, m3_figures, error_analysis, rolling_origin, regime_adaptation, m4_sequence, showcase_figures, seattle_context, playcaller_study (+ playcaller_report).
- **Tests:** 62 passing, including leakage-by-mutation tests whose sensitivity was verified with a planted leak. An independent audit rebuilt features from truncated data for 60 random plays and found 0 mismatches.
- **Reproducibility:** rerunning M2/M3 gave bit-identical metrics (78 metric blocks compared).

## Open questions for the owner
1. **Review the provisional decisions:**
   - D4 (window);
   - D5 (splits / test policy);
   - D6 (label: scrambles count as pass, penalty plays included);
   - D7 (polars + pandas);
   - D8 (reports instead of a notebook);
   - D9–D11.
2. **M4 decisions** (design doc §10): token design, context scope, installing torch, league-wide pretraining (a scope change).
3. **Scope ideas** (ROADMAP backlog): opponent defensive context from league data; curated OC table.
4. **Next sprint (owner):** see "Recommended next" below.
5. **GB 2018 weeks 14–17 caller** is unknown (McCarthy was fired after week 13); those rows stay excluded.

## Recommended next (owner decides)
1. **M4b: league-wide pretraining.** The league table now exists (967k plays). The learning curves say the neural models are data-limited, and Sprint 5 shows teams share most run/pass habits, which supports pooling. This is the one experiment that could change the M4 verdict.
2. **Make weekly re-training the default "live" protocol,** with a `predict-next-game` pipeline for the rest of 2026. It's practical and cheap.
3. **M5: richer targets** (play-action, screens, run direction; FTN 2022+). More football insight. The run/pass model is close to its ceiling with this data.

## Blockers
None.

# STATUS.md — Current State

_Last updated: 2026-12-15 (overnight autonomous session). Reproduce everything: `make all`._

## Mode
The owner authorized an overnight autonomous run through **M3**, then lower-risk extras:
n-gram/Markov sequence baselines, error analysis, figures and an M4 design doc. No torch.
Major decisions are made **provisionally** and flagged in DECISIONS.md for owner review.

## Current phase
Sprints 1–3 (M1 data, M2 baselines, M3 boosting + features + ablations) **complete**. Now: the agreed extras (n-gram/Markov sequence baselines, error analysis, M4 design doc). No torch until the owner reviews.

## Sprint 1 results
- `playlm.data.acquire`: idempotent, atomic, provenance-tracked download of nflverse PBP 1999–2026 (373 MB raw).
- `playlm.data.plays`: SEA events table, 31,247 events / **30,626 run/pass targets**, ordered within games, label per D6.
  - Leakage-relevant columns are grouped explicitly (presnap / alignment / outcome / banned).
- Generated profile `reports/data_profile.md` + 3 figures. Definitions and data issues in `docs/data_dictionary.md`.
- Tests: 13 passing (synthetic fixtures, no network). Rebuilding from cached raw data gives an identical table.

## Rolling-origin robustness (`reports/rolling_origin.md`; for each season 2010–2025, train on all earlier seasons)
- **Wins by season (of 16):**
  - Boosting beats spline logistic regression in **16/16**.
  - Football features beat plain boosting in 10/16. It's a small, inconsistent gain, matching M3.
  - Tier B beats Tier A in 13/16.
- **Formation cues are brittle.** Tier B collapses in **2018**: its gain over the base rate is 0.032, vs 0.129 for Tier A. That year the pass rate from shotgun fell to 0.571 (from 0.825 in 2017), and 61% of runs came from shotgun. 2012 (read-option arrives) is weaker too.
  - Situation-only models are more robust to scheme change. Data: "Formation as a cue" table in `reports/data_profile.md`.

## Error analysis (best model `m3_gbm_B_full_mask1999`, see `reports/error_analysis.md`)
- **Where the model adds value** beyond always picking each down-and-distance's majority call:
  - 1st & 7–10: +13.9 pts (949 plays, 41% of test);
  - 2nd & 3–6: +12.9 pts;
  - leading by 9+: +18.9 pts.
- **Where it adds little:** situations that are already obvious (3rd & 3+, 2nd & 11+, trailing by 9+). The game state already "decides" those.
- **Most confident mistakes:** almost all are **shotgun runs on 3rd down** (draws). These are deliberate "surprise" calls, and they're what you'd expect a tendency model to miss.
- **Regime shift is visible:** in 2025 weeks 1–4 the model over-predicted passing (mean prediction 0.557 vs actual 0.483). By week 5+ it is calibrated, via in-game and season-to-date context.
  - Hardest single game: 2025 week 16 vs LA (accuracy 0.61, below its slice majority).

## X1 pre-registered hypotheses (sequence baselines, written before test evaluation)
Validation result: pure call-sequence n-grams barely beat the base rate (log loss 0.654 → 0.647). Outcome-aware tokens reach 0.606. Situation-conditioned n-grams reach 0.583, and outcome tokens add nothing on top of situation.
- **H4:** on test, the best pure call-token n-gram has pseudo-R² < 0.03.
- **H5:** outcome-aware tokens beat call-only tokens on test, with a CI excluding 0.
- **H6:** situation + sequence n-gram vs the situation-only lookup improves log loss by < 0.01.

Outcomes (test 2024–25, `reports/benchmark_x1.md`):
- **H4 confirmed:** pseudo-R² 0.023 for the drive-scoped order-7 n-gram and 0.018 for the game-scoped one.
- **H5 confirmed:** −0.0225 log loss, CI [−0.034, −0.012].
- **H6 confirmed:** −0.0065, CI [−0.012, −0.001].

**Lesson for M4:** the next call depends on the game *state*, and the state comes from earlier *outcomes*, not earlier calls. A sequence model given only call tokens will be weak. Tokens must carry outcome/state, or the state must be supplied alongside them.

## Sprint 3 results (M3), see `reports/benchmark_m3.md` and figures `m3_model_ladder.png`, `m3_ablation.png`
- New code:
  - `playlm.features.engineered`: 6 feature groups. Cross-game tendencies are computed from earlier games only. Leakage tests cover both within-game and cross-game isolation, and a deliberately planted leak was confirmed to fail them.
  - `HistGradientBoosting` model.
  - `evaluation.significance`: paired bootstrap that resamples whole games.
  - `mask_alignment_before` option, which marks shotgun/no-huddle as unknown before 2009.
- **Best test results (2024–25):**
  - Tier A (boosting + football features): accuracy 0.704, log loss 0.539, AUC 0.785.
  - Tier B (masked, trained 1999+): accuracy **0.733**, log loss **0.513**, AUC 0.814, ECE 0.026.
  - For comparison, always guessing the base rate gives accuracy 0.595 and log loss 0.675.
- **Lessons:**
  1. Boosted trees beat spline logistic regression clearly; the gap is the model capturing interactions.
  2. Football features add a small but real gain on test: −0.008 log loss, 95% CI [−0.016, −0.000].
  3. Groups whose removal hurts, with the CI excluding 0: last 2–3 calls and streaks; clock/score context; previous play and game pass rate. No individual effect is above 0.005 log loss. *(8 comparisons, CIs not adjusted for multiple testing.)*
  4. **More history is better.** Training from 2016 instead of 1999 costs +0.030 log loss. The overall decision patterns are stable over 27 years.
  5. Masking unreliable pre-2009 shotgun data and training on everything beats both dropping those seasons and trusting the bad values.
  6. Cross-game tendency features don't help, and slightly hurt in 2025. A lagging measure of last season misleads right after a style change.

## M3 pre-registered hypotheses (written 2026-12-15, before any M3 test-set evaluation)
Outcomes (added after evaluation):
- H1 **rejected**: the 2025 effect went the other way (−0.0033, CI [−0.009, +0.003]).
- H2 **confirmed** for both tiers.
- H3 **weakly rejected**: there was a small significant test gain.
- Masked Tier B variants were added *after* the first M3 test run, selected on validation only.

- **H1:** cross-game tendency features help more on 2025, the style-shift season, than on 2024. Check: test log loss of `m3abl_A_full_minus_tendency` minus `m3_gbm_A_full`, per season.
- **H2:** gradient boosting beats spline logistic regression on test for both tiers, by more than the game-bootstrap 95% CI.
- **H3:** the engineered features (A_full vs A) give little or no test gain for boosting. Validation shows a 0.000 difference.

## Sprint 2 results (M2), see `reports/benchmark_m2.md`
- Leakage-safe features (`playlm.features.build`):
  - **Tier A:** situation + pre-game context + previous-play history.
  - **Tier B:** Tier A + shotgun/no-huddle.
  - Tests check that changing any play's outcome never changes its own or earlier features.
- Evaluation module, config-driven experiment runner, and a generated benchmark report with a reliability diagram. 29 tests pass.
- Test (2024–25) results:

  | Model | Accuracy | Log loss | AUC |
  |---|---|---|---|
  | Prior (always the base rate) | 0.595 | 0.675 | 0.50 |
  | Down × distance lookup | 0.626 | 0.623 | 0.675 |
  | Logistic regression, Tier A | 0.660 | 0.613 | 0.714 |
  | Spline logistic regression, Tier A | 0.673 | 0.591 | 0.732 |
  | **Spline logistic regression, Tier B (2009+)** | **0.722** | **0.551** | **0.781** |

- Lessons:
  1. Non-linear effects matter: splines beat plain logistic regression by 0.022 in log loss.
  2. Shotgun/no-huddle add about 5 accuracy points. Much of that is the formation "giving away" the call.
  3. Training from 2009 vs 1999 makes no difference for Tier A, so older data doesn't hurt.
  4. 2025 (the new style) is harder: 0.688 vs 0.761 for 2024 (Tier B). But the gain over the base rate is bigger in 2025 (+0.158 vs +0.091).
  5. Calibration is good (ECE ≤ 0.03). Strong run predictions (P < 0.2) are overconfident.

## Sprint 1 key findings (all from `reports/data_profile.md`)
- Overall pass share 0.597. Season pass rate ranges 0.515 (2018) to 0.672 (2017).
- Down/distance curves look very similar across head coaches, so situation explains a lot. Coaches shift the level of the curves.
- Shotgun/no-huddle are effectively not recorded before about 2009 (coded 0, not null).
- 2024 → 2025 sharp style change under the same head coach: pass 0.670 → 0.530, shotgun 0.78 → 0.47.
- Pass location/depth are absent before 2006.
- Participation (formation/personnel; 2016–2025) and FTN (play-action/screen/RPO; 2022–2026) are available for M5.

## Open questions for the owner
- Review the provisional decisions: D4 (window), D5 (splits), D6 (label), D7 (stack), D8 (reports vs notebook).
- Should a curated offensive-coordinator table be added? It's not in nflverse and needs cited sources.
- GitHub remote: create when ready. Needs `gh` or a manual setup with your login.

## Blockers
None.

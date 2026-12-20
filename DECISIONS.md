# DECISIONS.md — Technical Decision Log

Format: ID · date · status · context · options · decision · rationale · consequences.
Statuses: **accepted**, **proposed** (awaiting owner), **superseded**.

---

## D1 · Environment manager · 2026-12-15 · accepted
- **Context:** need a reproducible, isolated Python env for an open-source project. Machine had conda + system Python; no uv.
- **Options:** uv; conda; venv+pip.
- **Decision:** uv, with Python pinned to 3.12 (`.python-version`) and `uv.lock` committed.
- **Rationale:** exact cross-platform lockfile, fast installs, standard `pyproject.toml`; the modern default for OSS Python. Conda is heavier and its lockfiles are weaker; venv+pip has no lockfile.
- **Consequences:** contributors need uv. Python 3.12 was chosen for broad wheel support (torch etc.).

## D1b · Project layout · 2026-12-15 · accepted
- **Decision:** `src/playlm` package (data, features, models, evaluation, viz, pipelines); tests in `tests/`; notebooks are exploration only; gitignored `data/{raw,interim,processed}` rebuilt by pipelines.
- **Rationale:** separates tested library code from exploration; the src layout prevents accidental imports from the working directory.

## D2 · Primary data source & client · 2026-12-15 · accepted (provisional on client)
- **Decision:** nflverse play-by-play via `nflreadpy` (0.1.5), the current official nflverse Python client. `nfl_data_py` is the older client, being superseded.
- **Storage:** full-league seasons as raw parquet + provenance JSON (sha256, version, timestamp). 28 seasons = 373 MB.
- **Supplements:** participation (2016–2025: formation, personnel) and FTN (2022–2026: play-action, screen, RPO) are confirmed available. Adopt in M5 after review.

## D3 · Prediction-time contract · 2026-12-15 · accepted (owner, before Sprint 1)
- **Tier A (headline):** game state + pre-game context + history of *previous* plays only.
- **Tier B (ablation):** Tier A + observable alignment (`shotgun`, `no_huddle`; later formation/personnel).
- **Banned:** see `BANNED_COLUMNS` in `src/playlm/data/plays.py` (final scores, future-of-drive, `xpass`/`pass_oe`, EP/WP-derived values).

## D4 · Historical window · accepted (owner, 2026-12-15)
- **Evidence (Sprint 1):**
  - The down/distance pass-rate curves look very similar across Holmgren, Carroll and Macdonald.
  - Season-level pass rate moves within 0.51–0.67 and does not trend.
  - Shotgun/no-huddle aren't recorded before about 2009.
- **Decision:** treat the training window as an experiment parameter. Default: train on all seasons from 1999 with era/regime features. Tier B uses only 2009+ data, or masks alignment before 2009. Compare window choices in M2/M3 instead of guessing.
- **Update (M3 evidence):** train on **all seasons from 1999**. This was chosen on validation: log loss 0.517 for 1999+, vs 0.520, 0.523 and 0.543 for 2009+, 2012+ and 2016+ (boosting, A_full). The test and rolling-origin results agree but were not used to choose. Tier B masks alignment before 2009 (D11).
- **Owner note:** coaching regimes change the play-calling style, so older data and the seasons we predict can differ. Train on all data, but treat regime shift as a known risk: report per-season/per-regime results and test regime-aware ideas (recency weighting, regime features) as experiments.

## D5 · Split scheme & test-set policy · 2026-12-15 · accepted (owner, 2026-12-15)
- **Split:** train 1999–2021, validation 2022–2023, test 2024–2025, all by whole seasons (`playlm.splits.DEFAULT_SPLIT`). 2026 (partial) is a future "live" holdout.
- **Test policy:** all tuning and selection use validation only. Test is scored only by `--final` runs, which refit on train+validation. Test numbers are reported once per milestone and never used to choose models.
- **Rationale:** 2024–25 spans a coaching change plus a sharp 2025 style shift, so the test is honest about regime change. Rolling-origin evaluation is a later robustness check.

## D6 · Run/pass label definition · 2026-12-15 · accepted (owner, 2026-12-15)
- Scrambles and sacks count as **pass**. Penalty no-plays with an identifiable call are **included**. Kneels, spikes, two-point tries, aborted snaps and fakes are not targets. Full definition: `docs/data_dictionary.md`.
- **Rationale:** we predict the *call*, not the outcome. A scramble is a called pass. Penalty plays still reveal the call and add ~4% more data.
- **Owner:** keep scrambles as pass; a scramble is a pass play that broke down.
- **Alternative to revisit:** exclude scrambles (some designed QB runs are mislabeled as scrambles).

## D7 · Dataframe stack · 2026-12-15 · accepted (owner, 2026-12-15)
- polars for ingestion and the events build (nflreadpy returns polars; lazy scans are fast). pandas for analysis and modeling (scikit-learn friendly, familiar).
- Revisit if the conversion friction grows.

## D8 · Generated reports instead of a notebook for Sprint 1 · 2026-12-15 · accepted (owner, 2026-12-15)
- The data profile is a pipeline (`playlm.pipelines.data_report`) that writes `reports/data_profile.md` + figures, rather than the planned notebook. That keeps numbers reproducible and reviewable as diffs. Notebooks remain welcome for ad-hoc exploration.

## D9 · Model interface & experiment tracking · 2026-12-15 · accepted (owner, 2026-12-15)
- Every model implements `fit(X, y)` / `predict_proba(X) -> P(pass)` (`playlm.models.base.PassModel`). Models are built by name from `playlm.models.registry`.
- Experiments are TOML configs in `experiments/configs/<milestone>/`. Results are JSON in `experiments/results/` (committed), with config, git commit (`-dirty` flag), events hash and metrics. Predictions go to `data/processed/predictions/` (not committed).
- **Rationale:** plain files, zero extra dependencies, diffable. MLflow etc. would be overkill at this scale.
- Multi-class targets (M5) will need the interface generalized.

## D10 · Primary classical model · 2026-12-15 · accepted (owner, 2026-12-15)
- scikit-learn `HistGradientBoostingClassifier`: no new dependency, native NaN handling, well calibrated here (test ECE ≈ 0.02–0.03), so no post-hoc calibration needed yet. Hyperparameters come from a 28-point random search on validation; the landscape was flat.
- **Alternatives:** LightGBM/XGBoost. Not needed at 30k rows; revisit only if speed or features (monotone constraints, SHAP) require it.

## D11 · Alignment masking before 2009 · 2026-12-15 · accepted (owner, 2026-12-15)
- Shotgun/no-huddle are set to NaN for seasons < 2009 (`mask_alignment_before = 2009`), and the model trains on 1999+.
- Beats both 2009+ only and unmasked data on validation. On test it's better than 2009+ only: −0.0066, CI [−0.012, −0.001] (after the D13 fix).

## D12 · Results hygiene · 2026-12-15 · accepted
- Hypotheses are pre-registered in STATUS.md before each milestone's test evaluation. Post-hoc additions are labeled as such. Model comparisons report game-clustered bootstrap CIs.

## D13 · Independent review fixes · 2026-12-15 · accepted
- An independent leakage audit (separate agent, read-only, 2026-12-15) found **no material leakage**. Its strongest check rebuilt features from truncated data for 60 random plays and found 0 mismatches.
- **Fixed:** the timeout counts were post-play on rows where a timeout/challenge was charged on the snap row (92 SEA rows, ~3 per season). The charged timeout is now added back in `plays.py`. All results were regenerated after the fix.
- **Documented, not fixed:** 14 regulation plays are out of order in the source (`play_id` order ≠ clock order), so their "previous play" features come from a later play. None are in test, and `order_sequence` is worse.
- **Process:** D4 now cites validation, not test. The rolling-origin caveat was widened.

## D14 · M4 sequence-model design · 2026-12-15 · accepted (owner)
- **Token:** play-as-vector (A3) as the main model, call×outcome tokens (A2) as an ablation. Accepted: one vector carries many facts about each play.
- **Context:** current game first. Previous-games context stays a pre-registered experiment; the owner doubts it helps across regime changes, so it is tested, not assumed.
- **League-wide pretraining:** deferred. Seahawks-only for now.
- **PyTorch:** approved (owner). CPU by default for deterministic reported runs; MPS optional for speed.

## D15 · Regime table & regime-aware evaluation · 2026-12-15 · accepted (owner direction)
- **Regime table:** `src/playlm/data/regimes.py` maps each season to (head coach, OC). nflverse has no OC field. 2010-2026 were checked against news reporting: Fleury replaced Kubiak on 2026-02-19. The 1999-2009 entries are unverified and only affect old-season weights.
- **Adaptation methods:** (1) sample weights `0.5^(age/half_life) × same_hc × same_regime`; (2) a 1-parameter in-season log-odds offset, fitted on this season's earlier games with a shrinkage prior.
- **Protocol:** walk-forward (re-train before every game). Settings are chosen on selection seasons 2010, 2011, 2018 and 2021 (new-OC first years) plus 2022-23. They are then scored once on 2024-25 and on the live 2026 season.
- **Caveat:** the GBM hyperparameters came from the M3 search, which trained on 1999-2021, so the selection seasons are not perfectly clean. The weights and offset are chosen on them only.

## D16 · Transformer position encoding · 2026-12-15 · accepted (validation evidence)
- **Problem:** the first transformer search (learned position embeddings, N(0,1) init) reached only 0.550 validation log loss. That was *worse* than a no-sequence MLP (0.529), so something was wrong.
- **Diagnosis (validation only):**
  - With a small init (0.02), it reached 0.542. The model was overfitting: train 0.48 vs val 0.54.
  - Without position embeddings, it reached 0.533.
  - With ~400 training games, learned positions let the model memorize position-specific patterns.
- **Decision:** no learned positions by default (`positions="none"`). A causal mask already tells each play which plays came before. The transformer got a fresh 30-config search for an equal budget. The first search is kept as `experiments/results/m4/*_v1_learned_positions.json`.

## D17–D20 · Sprint 5: Seattle in league context · 2026-12-15 · accepted (owner)
- **D17 Scope:** all 32 offenses as a comparison group. Seattle-only models and results stay unchanged. Neural league pretraining (M4b) stays out of scope.
- **D18 Regime = play-caller** (owner: "the OC matches quite a bit, figure out who the playcaller is"). No public dataset exists, so a 2018–2026 team-season table is hand-built from yearly "who calls plays" reporting, with a source URL per row. Unsourced rows are `unknown` and excluded, never guessed. nflverse head-coach changes are a free backup signal.
- **D19 Predictability:** situation-adjusted, i.e. the log-loss gain from team history over a situation-only league model on the same plays. Accuracy is used only as a plain-language companion.
- **D19 implementation note (2026-12-15, before final results):** the first version measured predictability with a model trained on one team's plays only. A dry run on 2019–24 showed it is worse than the pooled reference for nearly every team (about 40x less data), so it measured data size, not tendencies. The primary measure is now D19 as written: a pooled league model with team-tendency features minus the pooled situation-only model, trained once per season. The team-only model is kept as a secondary measure. H15–H17 are reported for both.
- **D20 Compute (owner: optimize, don't over-train):** reuse the M3 boosted-tree settings with no new searches. Train once per season; weekly re-training only for weeks 1–8 in the play-caller study.
- **Order:** first the Seattle 1st-down check vs league (H18/H19, quick), then predictability and the play-caller study.
- **Note:** the Seattle 2026 1st-down gap (−8.3 pts, game CI [−12.6, −3.8]; 2024 and 2025 within ±3) was found by exploratory slicing before H18 was written. H18/H19 test its league context, not its existence.

## D21 · Sprint 6: live forecasting protocol · 2026-12-20 · accepted (owner)
- **Goal (owner):** test the model on each new Seattle game without looking at its plays first, and build a running live benchmark.
- **Freeze then score:** train the lineup on plays strictly before the game, pickle the models, and commit a manifest of SHA-256 hashes plus written-in-advance predictions *before* the play-by-play is public. The scorer refuses changed model files. A single game is reported with play-level CIs that understate uncertainty, and is never treated as evidence about which model is better. Value comes from the accumulating leaderboard (`reports/live/leaderboard.md`).
- **Dated raw snapshots (owner chose):** the in-progress season is refreshed as `data/raw/pbp/snapshots/pbp_<season>_<date>.parquet`. The canonical `pbp_<season>.parquet` is never overwritten, so earlier results stay reproducible.
- **Lineup (owner chose: full, including GRU):** base rate, down×distance, spline logistic A, boosting A/B static and adaptive (D15 weights), GRU raw A (5 seeds). Tier B's in-season offset (tau 0.1) is left out for simplicity; it made a 0.001 difference on 2026.
- **Evaluation tiers:** (1) models on this game (anecdotal), (2) typicality vs earlier 2026 games, (3) live leaderboard. A league-wide week-15 evaluation was offered as an optional add-on.

# ROADMAP.md — Milestones & Dependencies

Only the current/next sprint is planned in detail (see STATUS.md). Later milestones are
directional and will change based on results.

| # | Milestone | Depends on | State |
|---|---|---|---|
| M0 | **Foundations**: uv env, package skeleton, docs | — | ✅ done |
| M1 | **Data discovery**: acquire nflverse PBP; characterize SEA data 1999+; field availability by season; data quality; era/distribution shift | M0 | ✅ done (Sprint 1) |
| M2 | **Minimal end-to-end run/pass**: leakage-safe dataset, chronological split, baselines (majority, situational lookup, logistic regression), full eval suite | M1 | ✅ done (Sprint 2) |
| M3 | **Classical ML + features**: gradient boosting, engineered features (previous-play outcomes, drive state, era/coach), ablations | M2 | ✅ done (Sprint 3) |
| M4 | **Sequence models**: play tokenization; n-gram/Markov → LSTM/GRU → small transformer; same splits as M3 | M2 (M3 for fair comparison) | ✅ done (X1 n-grams; Sprint 4: GRU/transformer + regime adaptation). M4b league pretraining = owner decision |
| S5 | **Seattle in league context** (owner-requested): league feature table, sourced play-caller table, Seattle 1st-down vs league, new-play-caller study | M3 | ✅ done (H15/H16 rejected, H17–H19 confirmed) |
| M5 | **Richer targets & data**: rush direction/gap, pass depth/location; FTN charting (PA/screen/RPO, 2022+); personnel | M2; per-dataset decisions | planned |
| M6 | **Football-intelligence studies**: scripting, PA setup, run establishment, halftime/in-game adaptation, coach eras; interpretability | M3–M5 | planned |
| M7 | **Polish & showcase**: README findings, figures, reproducible `make` targets, write-ups | ongoing | planned |

## Current work (agreed overnight extras, before M4)
1. ✅ **Sequence baselines without neural nets.** n-gram/Markov models over play tokens (call, optionally with down/distance), plus hybrids that combine them with boosting. This gives M4 a floor: how much do raw sequences alone predict?
2. ✅ **Error analysis.** Where does the best model fail (by situation, season, game phase)? What does it get confidently wrong?
3. ✅ **M4 design doc** (`docs/m4_sequence_models_design.md`). Tokenization options, context length, architectures and fair-comparison protocol, as options for the owner to decide.

## Ideas backlog (needs owner decision)
- Opponent defensive context from league-wide PBP (data already downloaded): opponent run/pass defense efficiency to date. Scope expansion, so it needs explicit approval (PROJECT.md).
- ✅ Regime-aware training (Sprint 4, D15). Still open: coach/OC regime *features*, and a live `predict-next-game` pipeline.
- M4b: pretrain sequence models on league-wide plays, fine-tune on SEA (scope change; learning curves suggest the neural models are data-limited).
- Rolling-origin evaluation (train ≤ year t, test t+1, for every t) for more robust conclusions than a single split.

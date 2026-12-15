# ROADMAP.md — Milestones & Dependencies

Only the current/next sprint is planned in detail (see STATUS.md). Later milestones are
directional and will change based on results.

| # | Milestone | Depends on | State |
|---|---|---|---|
| M0 | **Foundations**: uv env, package skeleton, docs | — | ✅ done |
| M1 | **Data discovery**: acquire nflverse PBP; characterize SEA data 1999+; field availability by season; data quality; era/distribution shift | M0 | ✅ done (Sprint 1) |
| M2 | **Minimal end-to-end run/pass**: leakage-safe dataset, chronological split, baselines (majority, situational lookup, logistic regression), full eval suite | M1 | ✅ done (Sprint 2) |
| M3 | **Classical ML + features**: gradient boosting, engineered features (previous-play outcomes, drive state, era/coach), ablations | M2 | ⏭ next (Sprint 3) |
| M4 | **Sequence models**: play tokenization; n-gram/Markov → LSTM/GRU → small transformer; same splits as M3 | M2 (M3 for fair comparison) | planned |
| M5 | **Richer targets & data**: rush direction/gap, pass depth/location; FTN charting (PA/screen/RPO, 2022+); personnel | M2; per-dataset decisions | planned |
| M6 | **Football-intelligence studies**: scripting, PA setup, run establishment, halftime/in-game adaptation, coach eras; interpretability | M3–M5 | planned |
| M7 | **Polish & showcase**: README findings, figures, reproducible `make` targets, write-ups | ongoing | planned |

## Sprint 3 plan (M3, classical ML + engineered features + ablations)
- Gradient boosting (scikit-learn `HistGradientBoostingClassifier`, so no new dependency), tuned on validation.
- Engineered football features (all pre-snap or from earlier plays):
  - drive and game context: drive start position, plays and yards so far, previous 2–3 calls, run/pass streaks;
  - success of previous plays by run/pass;
  - clock and score context: two-minute drill, garbage time;
  - prior-season and season-to-date tendencies (computed only from earlier games);
  - era/regime (coach, QB-change indicator).
- Ablations: remove one feature group at a time. Tier A vs B. Training window.
- Calibration check on the boosted model (it may need isotonic or Platt scaling).
- Acceptance: leakage tests cover the new features; final benchmark `reports/benchmark_m3.md`.

# ROADMAP.md — Milestones & Dependencies

Only the current/next sprint is planned in detail (see STATUS.md). Later milestones are
directional and will change based on results.

| # | Milestone | Depends on | State |
|---|---|---|---|
| M0 | **Foundations**: uv env, package skeleton, docs | — | ✅ done |
| M1 | **Data discovery**: acquire nflverse PBP; characterize SEA data 1999+; field availability by season; data quality; era/distribution shift | M0 | ✅ done (Sprint 1) |
| M2 | **Minimal end-to-end run/pass**: leakage-safe dataset, chronological split, baselines (majority, situational lookup, logistic regression), full eval suite | M1 | ⏭ next (Sprint 2) |
| M3 | **Classical ML + features**: gradient boosting, engineered features (previous-play outcomes, drive state, era/coach), ablations | M2 | planned |
| M4 | **Sequence models**: play tokenization; n-gram/Markov → LSTM/GRU → small transformer; same splits as M3 | M2 (M3 for fair comparison) | planned |
| M5 | **Richer targets & data**: rush direction/gap, pass depth/location; FTN charting (PA/screen/RPO, 2022+); personnel | M2; per-dataset decisions | planned |
| M6 | **Football-intelligence studies**: scripting, PA setup, run establishment, halftime/in-game adaptation, coach eras; interpretability | M3–M5 | planned |
| M7 | **Polish & showcase**: README findings, figures, reproducible `make` targets, write-ups | ongoing | planned |

## Sprint 2 plan (M2, minimal end-to-end run/pass)
- Leakage-safe feature builder: Tier A (situation + previous-play history), Tier B (+ shotgun/no-huddle).
- Chronological splits (D5): train ≤2021, validation 2022–2023, test 2024–2025. The 2026 partial season is held out for later.
- Baselines: prior (always majority / base rate), down×distance lookup, logistic regression.
- Evaluation module: accuracy, log loss, Brier, ECE and reliability diagram, per-class precision/recall/F1.
- One experiment runner: config → metrics JSON in `experiments/`; a generated benchmark table.
- Acceptance: tests that try to sneak future information into features fail; every number in the reports is reproducible from configs.

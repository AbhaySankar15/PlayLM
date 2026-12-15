# ROADMAP.md — Milestones & Dependencies

Only the current/next sprint is planned in detail (see STATUS.md). Later milestones are
directional and will change based on results.

| # | Milestone | Depends on | State |
|---|---|---|---|
| M0 | **Foundations**: uv env, package skeleton, docs | — | ✅ done |
| M1 | **Data discovery**: acquire nflverse PBP; characterize SEA data 1999+; field availability by season; data quality; era/distribution shift | M0 | ⏭ next (Sprint 1, pending approval) |
| M2 | **Minimal end-to-end run/pass**: leakage-safe dataset, chronological split, baselines (majority, situational lookup, logistic regression), full eval suite | M1 | planned |
| M3 | **Classical ML + features**: gradient boosting, engineered features (previous-play outcomes, drive state, era/coach), ablations | M2 | planned |
| M4 | **Sequence models**: play tokenization; n-gram/Markov → LSTM/GRU → small transformer; same splits as M3 | M2 (M3 for fair comparison) | planned |
| M5 | **Richer targets & data**: rush direction/gap, pass depth/location; FTN charting (PA/screen/RPO, 2022+); personnel | M2; per-dataset decisions | planned |
| M6 | **Football-intelligence studies**: scripting, PA setup, run establishment, halftime/in-game adaptation, coach eras; interpretability | M3–M5 | planned |
| M7 | **Polish & showcase**: README findings, figures, reproducible `make` targets, write-ups | ongoing | planned |

## Sprint 1 proposal (M1, "Know the data"), not yet approved
- Choose and verify the nflverse Python client (`nflreadpy` vs `nfl_data_py`).
- `playlm.data.acquire`: download PBP per season, cache as parquet in `data/raw/` with source/version metadata; filter to SEA offense.
- Answer with real numbers: plays/season; run/pass edge cases (scrambles, sacks, kneels,
  spikes, penalties/no-plays, 2-pt); per-season null rates of candidate fields; pass rate
  by era/OC/QB and down/distance; SEA coverage of FTN charting and participation data.
- Deliverables: module + tests, `notebooks/01_data_exploration.ipynb`, `docs/data_dictionary.md`, drafts of D3/D4 backed by evidence.
- Acceptance: one command rebuilds data from scratch; tests pass; every number traces to code; written run/pass label definition.

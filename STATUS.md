# STATUS.md — Current State

_Last updated: 2026-12-15 (overnight autonomous session)_

## Mode
The owner authorized an overnight autonomous run through **M3**, then lower-risk extras:
n-gram/Markov sequence baselines, error analysis, figures and an M4 design doc. No torch.
Major decisions are made **provisionally** and flagged in DECISIONS.md for owner review.

## Current phase
Sprint 1 (M1 data discovery) **complete**. Next: Sprint 2 (M2 minimal end-to-end run/pass).

## Sprint 1 results
- `playlm.data.acquire`: idempotent, atomic, provenance-tracked download of nflverse PBP 1999–2026 (373 MB raw).
- `playlm.data.plays`: SEA events table, 31,247 events / **30,626 run/pass targets**, ordered within games, label per D6.
  - Leakage-relevant columns are grouped explicitly (presnap / alignment / outcome / banned).
- Generated profile `reports/data_profile.md` + 3 figures. Definitions and data issues in `docs/data_dictionary.md`.
- Tests: 13 passing (synthetic fixtures, no network). Rebuilding from cached raw data gives an identical table.

## Key findings (all from `reports/data_profile.md`)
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

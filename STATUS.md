# STATUS.md — Current State

_Last updated: 2026-12-15_

## Current phase
M0 Foundations **complete**. Sprint 1 (M1 data discovery) is proposed in ROADMAP.md and
**awaits the owner's approval**.

## Done
- Environment surveyed: Apple M3, 16 GB RAM, macOS 27; uv 0.13.15 installed; project env on Python 3.12.
- Package skeleton (`src/playlm/{data,features,models,evaluation,viz,pipelines}`), smoke test, ruff, pytest.
- Docs: CLAUDE, PROJECT, ROADMAP, STATUS, DECISIONS, README.
- Installed deps are deliberately minimal: pandas, pyarrow, scikit-learn, matplotlib (+ dev: pytest, ruff, ipykernel). No torch and no NFL data client yet.

## Open questions
- nflverse client: `nflreadpy` vs `nfl_data_py` (verify in Sprint 1).
- D3 prediction-time contract: should shotgun/no-huddle/personnel be features, or an ablation tier?
- D4 historical window (1999+, 2010+, or recent eras): decide from M1 evidence.
- D5 split scheme, e.g. test = 2024–25 (Macdonald era) to probe regime shift.
- License (MIT proposed) and GitHub remote: not created yet; `gh` CLI isn't installed.

## Blockers
None.

## Next step
Discuss and approve Sprint 1 scope.

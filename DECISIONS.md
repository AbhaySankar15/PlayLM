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

## D2 · Primary data source · 2026-12-15 · proposed
- **Proposal:** nflverse play-by-play (nflfastR lineage, 1999–present, public). Supplements to evaluate later, not adopt yet: FTN charting (2022+), participation/personnel (partial years), tracking (very limited; likely low value).
- **Open:** which Python client (`nflreadpy` vs `nfl_data_py`); verify in Sprint 1.

## D3 · Prediction-time contract · proposed (draft in PROJECT.md)
- **Key issue:** pre-snap alignment features (shotgun, no-huddle, personnel) are observable but partly the offense's own choice. Proposal: Tier A = situation only; Tier B = A + alignment, reported separately.
- **Firm:** `xpass` / `pass_oe` are banned (league-trained models that include future seasons).

## D4 · Historical window · open (decide from M1 evidence)
## D5 · Split scheme · open (decide in M2)

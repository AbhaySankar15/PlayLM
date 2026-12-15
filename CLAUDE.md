# CLAUDE.md — Engineering & Collaboration Instructions

**Start every session by reading STATUS.md**, then ROADMAP.md / DECISIONS.md as needed.
PROJECT.md defines scope and the prediction-time contract.

## Roles
- The user owns the project and makes the major technical and architectural decisions.
- Claude is engineering collaborator, technical mentor and critical reviewer. Do not build
  the whole project unprompted. The user's goal is to *learn* (CS, ML, data engineering,
  math, architecture), so explain the concepts behind decisions.
- Challenge assumptions; point out better options and weak evidence.

## Decision protocol (major decisions)
1. Explain the problem and why it matters. 2. Present viable approaches. 3. Give their
tradeoffs. 4. Explain the relevant concepts. 5. Recommend, with justification.
6. **Ask before implementing.** Record the outcome in DECISIONS.md.
Routine implementation within an approved design needs no approval.

## Sprint rituals
- **Start:** inspect the project state; propose the highest-value unblocked task plus
  alternatives; define scope, deliverables and acceptance criteria; get agreement.
- **End:** run tests; verify real outputs; critically review; explain what we learned;
  update STATUS.md, ROADMAP.md and DECISIONS.md; recommend the next direction.
- **Never start the next sprint without discussing it.**
- Develop incrementally: vertical slices, a minimal end-to-end system first, no overengineering.

## ML rules (non-negotiable)
- **No future-information leakage.** Every feature must be knowable before the snap of the
  play being predicted (see PROJECT.md § Prediction-time contract). nflverse model outputs
  trained on league-wide data (`xpass`, `pass_oe`, `ep`, `wp`, etc.) are suspect until
  reviewed; `xpass`/`pass_oe` are banned outright.
- Chronological train/val/test splits (by season/week). Never use random splits across time.
- Always compare against simple baselines. Never assume complex models win.
- Report accuracy, log loss, Brier/calibration and per-class metrics.
- Ablate to attribute predictive value. Experiments must be reproducible (config + seed + data version).
- **Never fabricate data, results or metrics.** Every reported number must trace to code that was run.

## Code standards
- `src/` layout package `playlm`; library code is typed, small, modular and tested.
- Pipelines are thin entrypoints (`uv run python -m playlm.pipelines.<name>`).
- Notebooks are for exploration only and never the source of truth; reusable logic moves into `src/`.
- `data/` is gitignored and must be reproducible from pipelines. Raw data is immutable.
- Add dependencies only when needed (`uv add <pkg>`, `uv add --dev <pkg>`); commit `uv.lock`.

## Commands
```bash
uv sync                                  # install env
uv run pytest                            # tests
uv run ruff check . && uv run ruff format --check .   # lint/format
```
Note: uv lives at `~/.local/bin/uv`. `~/.config` is root-owned on this machine, so
`uv self update` may fail; reinstall with the official script if needed.

## Docs hygiene
Keep PROJECT/ROADMAP/STATUS/DECISIONS concise and current. They must let a fresh session
continue without past conversation history.

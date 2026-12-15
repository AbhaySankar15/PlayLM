# PlayLM

Predicting the Seattle Seahawks' next offensive play before the snap, using historical
tendencies, game context and the sequence of previous plays. The framing is similar to
next-token prediction in language models: each play is a "token" in a game-long sequence.

> **Status:** data pipeline built (M1). No models yet. See
> [STATUS.md](STATUS.md) and [ROADMAP.md](ROADMAP.md).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync            # create .venv from uv.lock (Python 3.12)
uv run pytest      # run tests
uv run ruff check . && uv run ruff format --check .

uv run python -m playlm.pipelines.build_data    # download nflverse PBP (cached) + build SEA events
uv run python -m playlm.pipelines.data_report   # regenerate reports/data_profile.md + figures
```

## Project docs

| File | Purpose |
|---|---|
| [PROJECT.md](PROJECT.md) | Objectives, scope, prediction-time contract, hypotheses |
| [ROADMAP.md](ROADMAP.md) | Milestones and dependencies |
| [STATUS.md](STATUS.md) | Current progress, blockers, next steps |
| [DECISIONS.md](DECISIONS.md) | Technical decision log |
| [CLAUDE.md](CLAUDE.md) | Engineering & collaboration instructions |

## Data

Data is never committed. It is downloaded and rebuilt by pipelines from
[nflverse](https://github.com/nflverse) play-by-play (1999–present) via `nflreadpy`.
See [docs/data_dictionary.md](docs/data_dictionary.md) and the generated
[reports/data_profile.md](reports/data_profile.md).

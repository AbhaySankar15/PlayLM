# PlayLM

Predicting the Seattle Seahawks' next offensive play before the snap, using historical
tendencies, game context and the sequence of previous plays. The framing is similar to
next-token prediction in language models: each play is a "token" in a game-long sequence.

> **Status:** M3 complete (data pipeline, baselines, gradient boosting, ablations). See
> [STATUS.md](STATUS.md) and [ROADMAP.md](ROADMAP.md).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/).

```bash
make all           # everything below, end to end
uv sync            # create .venv from uv.lock (Python 3.12)
uv run pytest      # run tests
uv run ruff check . && uv run ruff format --check .

uv run python -m playlm.pipelines.build_data    # download nflverse PBP (cached) + build SEA events
uv run python -m playlm.pipelines.data_report   # regenerate reports/data_profile.md + figures
uv run python -m playlm.pipelines.run_experiments experiments/configs/m3/*.toml --final
uv run python -m playlm.pipelines.benchmark_report --prefix m3 --reference m3_gbm_A_full
uv run python -m playlm.pipelines.m3_figures
```

## Results so far

Test seasons 2024–2025 (2,297 Seahawks run/pass calls). Models are trained only on earlier seasons.

![model ladder](reports/figures/m3_model_ladder.png)

- **Tier A** sees only information available before the snap: down, distance, field position, clock, score, pre-game line, and the plays already run in the game. It calls **71.0%** of plays correctly, against 59.5% for always guessing "pass".
- **Tier B** also sees whether the offense lined up in shotgun or no-huddle. It reaches **73.4%**.
- Probabilities are well calibrated. When the model says 70% pass, about 70% are passes.
- Rolling-origin check (train on all earlier seasons, predict each season 2010–2025): boosting beats spline logistic regression in all 16 seasons. Formation cues fail badly in 2018, when Seattle ran from shotgun on 61% of its runs. See [reports/rolling_origin.md](reports/rolling_origin.md).
- Full benchmarks: [M2](reports/benchmark_m2.md), [M3](reports/benchmark_m3.md). Data profile: [reports/data_profile.md](reports/data_profile.md).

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

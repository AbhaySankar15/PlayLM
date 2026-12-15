# PlayLM

**Can you predict the Seattle Seahawks' next play before the snap?** PlayLM treats play-calling
like next-word prediction: every play is a "token" in a game-long sequence. It tests a ladder of
models on that sequence, from lookup tables to gradient-boosted trees, a GRU and a causal
transformer, all under strict no-peeking-at-the-future rules.

![2026: expected vs actual pass rate by game](reports/figures/showcase_2026_expected_vs_actual.png)

## Findings

Test seasons are 2024–25: 2,297 Seahawks run/pass calls the models never saw while they were
being built. 2026 (new offensive coordinator Brian Fleury) was held back as a live season.

| Model (2024–25 test) | Accuracy | Log loss |
|---|---|---|
| Always guess "pass" | 59.5% | — |
| Boosted trees, situation only (Tier A) | **71.0%** | 0.539 |
| GRU sequence model, Tier A | 70.6% | 0.548 |
| Causal transformer, Tier A | 69.1% | 0.555 |
| Boosted trees + shotgun / no-huddle (Tier B) | **73.4%** | 0.513 |

1. **Situations, not sequences.** Down, distance, field position, score and clock predict the
   call. The order of earlier calls adds almost nothing once those are known. N-gram models,
   feature ablations and neural models each reach this conclusion independently.
2. **Trees beat transformers on ~30k plays.** Boosted trees beat the GRU (+0.008 log loss for
   the GRU, 95% CI [+0.002, +0.016]) and the transformer (+0.015). The neural models were still
   improving as training data grew, so they look data-limited.
3. **Shotgun means different things under different play-callers.** In 2018 (Schottenheimer's
   first year), 61% of Seattle's runs came from shotgun, and the shotgun-aware model lost most
   of its edge until weekly re-training caught up.
4. **Update every week; don't throw away old seasons.** Re-training before every game beat
   training once per season (−0.004 log loss, CI [−0.008, −0.001]). Down-weighting old seasons
   always hurt: the situational logic of play-calling is shared across eras.
5. **2026 under Fleury.** The week-by-week model calls 76.4% of plays correctly, against 74.7%
   for a model trained once before the season. It still expects more passing than Seattle calls
   (57.3% vs 53.7%). That lean is suggestive but not conclusive: the game-level 95% CI on the gap
   is [−0.4, +7.1] points.

6. **Seattle 2026 vs the league: 1st-down running.** A model trained on each team's own
   history expects Seattle to pass on 49.5% of 1st downs; they pass on 39.2% (gap −10.3 pts,
   CI [−15.8, −4.7]). That is 3rd of 32 teams. The league as a whole drifts only about −2 pts a
   year. Only 3 of 96 team-seasons in 2024–26 shifted further, led by the 2024 Eagles (−16.5).
   This effect was found by exploration and then tested against the league (H18/H19,
   [report](reports/seattle_2026_context.md)).

   ![1st-down gap by team, 2026](reports/figures/league_2026_first_down_gap.png)

Write-ups: [M3 benchmark](reports/benchmark_m3.md) · [sequence models](reports/benchmark_m4.md) ·
[weekly updates & 2026](reports/regime_adaptation.md) · [rolling back-tests](reports/rolling_origin.md) ·
[data profile](reports/data_profile.md).

## How it avoids fooling itself

- **No future information.** Every feature must be knowable before the snap (see
  [PROJECT.md](PROJECT.md)). Automated tests perturb later plays and check that no earlier
  prediction moves; a deliberately planted leak was used to confirm the tests catch one.
- **Chronological splits only.** Train 1999–2021, choose settings on 2022–23, test once on 2024–25.
- **Honest uncertainty.** Confidence intervals resample whole games (plays within a game are correlated).
  Hypotheses were written down before each test run ([STATUS.md](STATUS.md)).
- **Reproducible.** Every number traces to a generated report; experiments record config,
  seed, git commit and data fingerprint.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). The first run downloads ~373 MB of
[nflverse](https://github.com/nflverse) play-by-play.

```bash
uv sync            # create .venv from uv.lock (Python 3.12)
make check         # lint + tests
make all           # rebuild data, every experiment, report and figure from scratch
```

Individual stages are thin pipelines, e.g. `uv run python -m playlm.pipelines.regime_adaptation --stage final`.
See the [Makefile](Makefile) for the full list.

## Data and labels

Public nflverse play-by-play, 1999 to the latest 2026 week, fetched with `nflreadpy`. Data is
never committed; pipelines rebuild it. Scrambles and sacks count as passes (the call was a pass);
kneels, spikes and two-point tries are excluded. Details: [docs/data_dictionary.md](docs/data_dictionary.md).

**Limitations:** one team, public data, no personnel or formation detail beyond shotgun and
no-huddle, and shotgun is not recorded before 2009. Effects smaller than ~0.005 log loss are not claimed.

## Project docs

| File | Purpose |
|---|---|
| [PROJECT.md](PROJECT.md) | Objectives, scope, prediction-time contract |
| [ROADMAP.md](ROADMAP.md) | Milestones |
| [STATUS.md](STATUS.md) | Current results, lessons, hypotheses and outcomes |
| [DECISIONS.md](DECISIONS.md) | Technical decision log |

Not affiliated with the Seattle Seahawks or the NFL. MIT licensed.

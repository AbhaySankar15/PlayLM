# Pre-registration: 2026 week 15, SEA @ PHI (2026-12-19)

_Written 2026-12-20 (UTC), after the models were frozen and **before** the game's play-by-play
was published on nflverse. The manifest (`experiments/live/2026_15_SEA_PHI/manifest.json`)
records `game_on_nflverse_at_freeze: false`. These predictions and the manifest were
committed to git together._

## Frozen lineup
All models were trained on plays before this game: the latest is `2026_14_NYG_SEA`.
- **No-update models** (`*_static`) train on seasons ≤ 2025.
- **Adaptive models** also see 2026 weeks 1–14, using the regime weights chosen in Sprint 4 (D15).
- **GRU:** raw Tier A inputs, 5-seed ensemble, M4 hyperparameters.

Check: the frozen `gbm_A_static` reproduces the Sprint 4 backtest predictions for all 817 2026 plays exactly (max |diff| = 0.0).

## Disclosure
While checking the schedule, Claude saw the final score (SEA 25, PHI 17). No model uses it.
The predictions below are based only on the 2026 track record (13 games, from the
`reports/regime_adaptation.md` backtest predictions). H21 could still be coloured by knowing
the score: winning teams run more late, which favours over-predicting passes. Treat H21 as weaker.

## Predictions (directional; one game cannot test significance)
| # | Prediction | 2026 basis |
|---|---|---|
| H20 | `gbm_A_adaptive` log loss falls inside the 2026 range [0.463, 0.649] | 13 of 13 earlier games, by definition. A value outside it means "unusual game" |
| H21 | `gbm_A_adaptive` over-predicts passing (mean P(pass) > actual pass rate) | 9 of 13 games; mean bias +0.036 |
| H22 | `gbm_B_adaptive` has lower log loss than `gbm_A_adaptive` | 9 of 13 games |
| H23 | `gbm_A_adaptive` has lower log loss than `gbm_A_static` | 10 of 13 games |
| H24 | Every boosting model and the GRU beat `down_distance` on log loss | Holds on the 2024–25 test set |

Since the 2026 base rates are 9–10 out of 13, even a perfectly sound model would miss one of H21–H23 fairly often. Each result is one data point for the live leaderboard, not a verdict.

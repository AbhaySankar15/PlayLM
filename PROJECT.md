# PROJECT.md — Objectives, Scope, Requirements

## Vision
PlayLM learns the Seattle Seahawks' offensive play-calling tendencies and predicts the next
offensive play before the snap.

**Central question:** do historical tendencies, game context and the sequence of previous
plays contain enough information to meaningfully predict an offense's next decision?
The framing mirrors next-token prediction: a game is a sequence of plays, and we predict
the next one.

## Scope
- **Seahawks offense first.** League data is used as a comparison group (D17, Sprint 5):
  the same pipeline run per team to put Seattle's results in context. League-wide prediction
  products remain out of scope; other league uses need an explicit decision.
- Use as much historical Seahawks data as is useful (nflverse play-by-play covers 1999+).
- Model regime changes: head coaches, offensive coordinators, QBs and philosophy.
- Benchmark ladder: statistical baselines → classical ML → neural nets → LSTM/GRU → small transformer.
- New datasets (opponent stats, personnel, charting, tracking) must have their value and
  limitations explained to the owner **before** they are added.

## Target ladder (progressive)
1. Run vs pass (first target).
2. Rush direction / gap; pass depth / location.
3. Play-action, screens, RPO and other families, where reliable data exists (e.g. FTN charting, 2022+).

## Prediction-time contract (draft; to be finalized as D3)
Allowed: game state before the snap (down, distance, yardline, quarter/clock, score,
timeouts, home/away), outcomes of all *previous* plays, prior-season history, roster/coach
known before the game.
Under review (separate ablation tier): observable pre-snap alignment (shotgun, no-huddle,
personnel, formation). These are visible before the snap but are partly the offense's own decision.
Banned: anything describing the play itself or its result; league-trained model outputs
that include future data (`xpass`, `pass_oe`).

## Football hypotheses to investigate (not assumptions)
Establishing the run; setting up play-action; play sequencing; opening scripts; attacking
defensive weaknesses; rush direction vs DL matchups; reacting to prior success or failure;
personnel-dependent tendencies; coaching philosophy; halftime adjustments; in-game adaptation.
A further comparison: hand-engineered football features vs sequence models that learn patterns on their own.

## Evaluation standards
Chronological splits; meaningful baselines; accuracy, log loss, calibration and per-class
metrics; distribution-shift analysis; fair architecture comparisons; ablations; reproducibility.

## Deliverables
Open-source GitHub repo: reproducible data pipelines, well-designed models, benchmarks,
technical visualizations, clean tested code, clear docs, and findings worth sharing (X, personal site).

## Non-goals
Formal paper, deployed website, league-wide models, real-time serving.

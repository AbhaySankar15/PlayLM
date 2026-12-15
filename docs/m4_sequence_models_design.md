# M4 design: sequence models (LSTM / GRU / small transformer)

**Status:** proposal for owner decision. Nothing here is implemented, and torch is not installed.
Written 2026-12-15 after M3 and the X1 n-gram study.

## 1. The question M4 must answer
Can a model that *reads the game as a sequence* learn what our hand-built features encode,
or more, and beat boosted trees on the same split?
- Tier A target to beat: `m3_gbm_A_full`, test log loss 0.539 (accuracy 0.710).
- Tier B target to beat: `m3_gbm_B_full_mask1999`, test log loss 0.513 (accuracy 0.734).

A useful answer has three parts:
1. Does it match boosting?
2. Does it need our features to do so?
3. Does a longer context (whole game, or earlier games) help it adapt to a new regime like 2025?

## 2. What the evidence already tells us
| Evidence | Implication for design |
|---|---|
| Pure call-token n-grams explain ~2% of uncertainty (X1, H4) | A "language model over P/R tokens" will be weak. **Tokens must carry more than the call.** |
| Outcome-aware tokens help a lot without situation (X1, H5), and add nothing once the situation is known | The sequence's value is mostly that it *reconstructs the game state*. Feeding the state explicitly is cheaper than making the model infer it. |
| Only the last 2–3 calls group is significant in the M3 ablation (+0.0035); all group effects are under 0.005 | Short-range sequence effects are real but small, and the hand-built features add only a borderline gain. |
| More history is better (1999+ beats 2016+) | ~30k targets is small for neural nets. Expect overfitting; use regularization and several seeds. |
| 2025 early-season over-prediction | **Long context** (previous games) is the most promising place for a sequence model to beat fixed features. |

## 3. Decision A: what is a token?
| Option | Description | Pros | Cons |
|---|---|---|---|
| A1 call tokens | vocab {P, R, K, S} | purest LM analogy | X1 shows this is weak |
| A2 composite tokens | call × outcome bucket (e.g. yards bin, first down, turnover); vocab ~20–60 | still discrete and LM-like; embeddings are interpretable | binning loses information; state still implicit |
| **A3 play-as-vector (recommended)** | each past play → a vector: call embedding + numeric outcome + its pre-snap state. The current play's pre-snap state is the query | keeps all information; no binning; directly comparable to boosting's inputs | less "LM-pure"; needs feature scaling |
| A4 hybrid | sequence encoder output → extra features for boosting | often the practical winner | harder to attribute gains |

**Recommendation:** A3 as the main model, with A2 as an ablation. A2 is the closest to next-token prediction, so it makes the more interesting comparison for the write-up. A4 comes later if A3 shows signal.

## 4. Decision B: context scope
1. Drive.
2. Game (≤ ~90 events).
3. **Game + previous K games** (several hundred events). This tests "in-context learning" of the offense's current style.

**Recommendation:** start with game scope, which is fair to M3. Then run a pre-registered experiment comparing game scope with previous-games scope, specifically on early 2025.

## 5. Decision C: architectures (in order)
1. **GRU** (1–2 layers, hidden 32–64). It's the simplest recurrent baseline.
2. **Causal transformer** (2–4 layers, d_model 32–64, 2–4 heads, learned positions or ALiBi, dropout 0.1–0.3). That's roughly 20k–200k parameters.
3. LSTM, only if the GRU shows signal (the two usually perform about the same).

**Training:**
- Objective: next-call cross-entropy at **every** target position in a game at once, with a causal mask. This is the same objective as language-model pretraining.
- Optimizer and stopping: AdamW, early stopping on validation log loss, 5 seeds per config.
- Reporting: mean ± sd across seeds, plus the game bootstrap against boosting.

## 6. Decision D: pretraining on league-wide data (scope question)
League-wide play-by-play for all 32 teams is already downloaded: 1.32M rows, of which ~973k are run/pass plays (vs 30.6k for SEA). The plan would be to pretrain a "generic NFL play-caller" on it, then fine-tune on SEA. This is the closest analog to how language models work, and it might help most with the 30k-row data problem.

However, PROJECT.md says no league-wide *prediction*. Using league data for pretraining only is a scope change that **needs your decision**.

**Recommendation:** not in the first M4 sprint. Propose it as M4b if the SEA-only models are data-limited (learning curves will show this).

## 7. Fair-comparison protocol (non-negotiable)
- Same split, same targets, same Tier A/B inputs. The leakage contract is enforced by a causal mask plus a test that perturbs future events.
- Equal tuning budget on validation: ~30 configs, the same as the boosting search.
- Test is used once per pre-registered hypothesis set.
- Report calibration (ECE); neural nets are often over-confident.

## 8. Engineering changes needed
- Dependency: `torch` (MPS works on the M3, but CPU is likely fast enough at this size).
- `SequenceDataset`: events table → per-game padded tensors plus a target mask. Predictions map back to `(game_id, play_id)` so the existing evaluation, report and bootstrap code is reused unchanged.
- The `PassModel` interface still fits (`fit(X, y)`, `predict_proba(X)`), if sequence models receive the feature table with ids and rebuild sequences internally.
- Determinism: seeded torch, CPU-deterministic ops for reported runs.

## 9. Honest expectations
- **Most likely:** with game scope, GRU and transformer *roughly match* boosting on Tier A (within the CI), and need explicit state to do so.
- The plausible *win* is long-context adaptation to regime shifts.
- A negative result is still a showcase finding. "Transformers don't beat boosted trees on 30k football plays, and here's why" is credible and interesting.

## 10. Decisions requested from the owner
1. Token design: A3 main + A2 ablation? (recommended)
2. Context: game first, then previous-games scope? (recommended)
3. Install torch? (recommended, CPU/MPS)
4. League-wide pretraining: defer to M4b? (recommended)

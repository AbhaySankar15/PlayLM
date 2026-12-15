"""Causality and determinism tests for the GRU / transformer sequence models."""

import numpy as np
import pandas as pd
import pytest

from playlm.models.sequence import SEQ_RAW_B, SequenceModel


def _games(n_games: int = 6, n: int = 12, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_games):
        for i in range(n):
            r = {f: float(rng.normal()) for f in SEQ_RAW_B}
            r |= {
                "game_id": f"g{g}",
                "event_index": i,
                "y": int(rng.random() < 0.5),
                "hist_game_outcome": "^^^^^^^" + "PpRr^"[i % 5],
            }
            rows.append(r)
    df = pd.DataFrame(rows)
    df.loc[df.index[::7], "shotgun"] = np.nan  # some missing values
    return df.sample(frac=1, random_state=0).reset_index(drop=True)  # rows out of order


@pytest.mark.parametrize("arch", ["gru", "transformer"])
@pytest.mark.parametrize("use_token", [False, True])
def test_predictions_never_depend_on_later_plays(arch, use_token):
    df = _games()
    m = SequenceModel(
        SEQ_RAW_B, arch=arch, d_model=16, epochs=2, use_token=use_token, layers=2, heads=2
    )
    m.fit(df, df["y"].to_numpy())
    base = m.predict_proba(df)
    k = 6  # perturb every play at event_index >= k
    later = df["event_index"] >= k
    mutated = df.copy()
    mutated.loc[later, SEQ_RAW_B] += 5.0
    mutated.loc[later, "hist_game_outcome"] = "^^^^^^^K"
    after = m.predict_proba(mutated)
    assert np.allclose(base[~later.to_numpy()], after[~later.to_numpy()], atol=1e-6)
    assert not np.allclose(base[later.to_numpy()], after[later.to_numpy()])


@pytest.mark.parametrize("arch", ["gru", "transformer"])
def test_same_seed_same_predictions(arch):
    df = _games()
    p1 = (
        SequenceModel(SEQ_RAW_B, arch=arch, d_model=16, epochs=2, seed=3)
        .fit(df, df["y"])
        .predict_proba(df)
    )
    p2 = (
        SequenceModel(SEQ_RAW_B, arch=arch, d_model=16, epochs=2, seed=3)
        .fit(df, df["y"])
        .predict_proba(df)
    )
    assert np.array_equal(p1, p2)


def test_history_recorded_with_eval_set():
    df = _games()
    m = SequenceModel(SEQ_RAW_B, d_model=8, epochs=3).fit(df, df["y"], eval_X=df, eval_y=df["y"])
    assert len(m.history_) == 3 and all(0 < h < 2 for h in m.history_)

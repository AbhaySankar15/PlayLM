"""Tests for regimes, regime weights, the in-season offset and walk-forward evaluation."""

import numpy as np
import pandas as pd
import pytest

from playlm.data.regimes import REGIMES, head_coach, regime
from playlm.evaluation.walkforward import walk_forward
from playlm.experiments import ExperimentConfig
from playlm.models.adaptation import RegimeWeights, apply_offset, fit_offset, in_season_offsets


def test_regime_table_covers_every_season():
    assert set(REGIMES) == set(range(1999, 2027))
    assert regime(2026) == "Macdonald/Fleury"
    assert regime(2025) != regime(2026) and head_coach(2025) == head_coach(2026)


def test_uniform_weights_are_ones():
    w = RegimeWeights().weights(pd.Series([2020, 2021, 2022]), 2022)
    assert np.allclose(w, 1.0)


def test_weights_decay_and_boost():
    seasons = pd.Series([2023, 2024, 2025, 2026])
    w = RegimeWeights(half_life=1.0, same_hc=2.0, same_regime=3.0).weights(seasons, 2026)
    raw = np.array([0.5**3, 0.5**2 * 2, 0.5 * 2, 1 * 2 * 3])
    assert np.allclose(w, raw * 4 / raw.sum())
    assert w.mean() == pytest.approx(1.0)


def test_weights_reject_future_seasons():
    with pytest.raises(ValueError):
        RegimeWeights(half_life=2).weights(pd.Series([2026]), 2025)


def test_offset_is_zero_without_history_and_shrinks():
    assert fit_offset(np.array([]), np.array([]), tau=0.5) == 0.0
    p = np.full(40, 0.7)
    y = np.r_[np.ones(20), np.zeros(20)]  # actual 50% vs predicted 70% -> negative shift
    b_weak, b_strong = fit_offset(p, y, tau=0.1), fit_offset(p, y, tau=10)
    assert b_strong < b_weak < 0
    assert apply_offset(p, b_strong).mean() == pytest.approx(0.5, abs=0.01)


def test_in_season_offset_uses_only_earlier_weeks():
    pred = pd.DataFrame(
        {"season": [2025] * 4, "week": [1, 1, 2, 3], "y": [0, 0, 1, 1], "p_pass": [0.6] * 4}
    )
    out = in_season_offsets(pred, tau=1.0)
    assert out[0] == pytest.approx(0.6) and out[1] == pytest.approx(0.6)  # week 1: no history
    assert out[2] < 0.6  # week 2 learned from two runs in week 1
    changed = pred.assign(y=[0, 0, 1, 0])  # change only week 3's outcome
    assert np.allclose(in_season_offsets(changed, tau=1.0), out)


def _toy(seasons=(2024, 2025), weeks=(1, 2, 3)) -> pd.DataFrame:
    rows = [
        {"game_id": f"{s}_{w}", "play_id": i, "season": s, "week": w, "y": i % 2}
        for s in seasons
        for w in weeks
        for i in range(4)
    ]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("update", ["game", "season"])
def test_walk_forward_never_trains_on_the_target_or_later(update):
    df = _toy()
    seen = []

    def fake_fit(cfg, train, evals, sw):
        last_train = train[["season", "week"]].apply(tuple, axis=1).max()
        first_eval = evals[["season", "week"]].apply(tuple, axis=1).min()
        assert last_train < first_eval
        seen.append((first_eval, len(train), sw is None))
        return np.full(len(evals), 0.5)

    out = walk_forward(ExperimentConfig("t", "prior"), df, [2025], update=update, fit_fn=fake_fit)
    assert len(out) == (df["season"] == 2025).sum()
    if update == "game":
        assert [n for _, n, _ in seen] == [12, 16, 20]  # grows as weeks are played
    else:
        assert [n for _, n, _ in seen] == [12]


def test_walk_forward_passes_weights():
    df = _toy()

    def fake_fit(cfg, train, evals, sw):
        assert sw is not None and len(sw) == len(train)
        return np.full(len(evals), 0.5)

    walk_forward(
        ExperimentConfig("t", "prior"), df, [2025], RegimeWeights(half_life=2), fit_fn=fake_fit
    )

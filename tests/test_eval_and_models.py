import numpy as np
import pandas as pd
import pytest

from playlm.evaluation.metrics import evaluate, expected_calibration_error
from playlm.models.baselines import PriorModel, SituationLookup
from playlm.models.linear import LogisticModel
from playlm.splits import SeasonSplit


def test_ece_perfectly_calibrated_is_zero():
    p = np.array([0.25] * 4 + [0.75] * 4)
    y = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    assert expected_calibration_error(y, p) == pytest.approx(0.0)


def test_evaluate_constant_prediction_has_zero_pseudo_r2():
    y = np.array([1, 1, 0, 1])
    m = evaluate(y, np.full(4, 0.75))
    assert m["pseudo_r2"] == pytest.approx(0.0, abs=1e-9)
    assert m["accuracy"] == 0.75 and m["per_class"]["pass"]["recall"] == 1.0


def test_split_must_be_ordered():
    with pytest.raises(ValueError):
        SeasonSplit(train=(1999, 2022), val=(2022, 2023), test=(2024, 2025))


def _toy():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "down": rng.integers(1, 4, 2000).astype(float),
            "ydstogo": rng.integers(1, 15, 2000).astype(float),
            "yardline_100": rng.integers(1, 99, 2000).astype(float),
            "qtr": rng.integers(1, 5, 2000).astype(float),
        }
    )
    logit = -1.5 + 0.6 * (X["down"] - 1) + 0.15 * X["ydstogo"]
    y = (rng.random(2000) < 1 / (1 + np.exp(-logit))).astype(int).to_numpy()
    return X, y


def test_models_learn_signal():
    X, y = _toy()
    prior_ll = evaluate(y, PriorModel().fit(X, y).predict_proba(X))["log_loss"]
    for model in [
        SituationLookup(),
        LogisticModel(["down", "ydstogo", "qtr"]),
        LogisticModel(["down", "ydstogo", "qtr"], splines=True),
    ]:
        p = model.fit(X, y).predict_proba(X)
        assert p.shape == (len(X),) and ((p > 0) & (p < 1)).all()
        assert evaluate(y, p)["log_loss"] < prior_ll


def test_lookup_smoothing_shrinks_rare_cells_to_prior():
    X = pd.DataFrame({"down": [1.0] * 100 + [4.0], "ydstogo": [10.0] * 100 + [1.0]})
    y = np.array([0] * 50 + [1] * 50 + [1])
    m = SituationLookup(m=20).fit(X, y)
    p_rare = m.predict_proba(X.iloc[[-1]])[0]
    assert m.prior_ < p_rare < 1.0


def test_paired_bootstrap_detects_better_model_and_ci_contains_estimate():
    from playlm.evaluation.significance import paired_bootstrap

    rng = np.random.default_rng(0)
    n = 4000
    y = (rng.random(n) < 0.6).astype(int)
    good = np.clip(np.where(y == 1, 0.7, 0.4) + rng.normal(0, 0.05, n), 0.01, 0.99)
    bad = np.full(n, 0.6)
    groups = np.repeat(np.arange(100), n // 100)
    r = paired_bootstrap(y, good, bad, groups, n_boot=500)
    lo, hi = r["log_loss_diff_ci"]
    assert hi < 0 and lo <= r["log_loss_diff"] <= hi and r["p_a_not_better"] < 0.01
    same = paired_bootstrap(y, bad, bad, groups, n_boot=200)
    assert same["log_loss_diff"] == 0

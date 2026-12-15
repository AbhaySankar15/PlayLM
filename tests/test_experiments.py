import numpy as np
import pandas as pd

from playlm.experiments import ExperimentConfig, run_experiment
from playlm.features.build import TIER_B
from playlm.splits import SeasonSplit


def _feature_table(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 3000
    df = pd.DataFrame({c: rng.normal(size=n) for c in TIER_B})
    df["down"] = rng.integers(1, 4, n).astype(float)
    df["qtr"] = rng.integers(1, 5, n).astype(float)
    df["ydstogo"] = rng.integers(1, 15, n).astype(float)
    df["season"] = rng.choice([2018, 2019, 2020, 2021, 2022], n)
    df["game_id"] = "g"
    df["play_id"] = np.arange(n, dtype=float)
    logit = -1 + 0.7 * (df["down"] - 1) + 0.1 * df["ydstogo"]
    df["y"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


def test_runner_end_to_end_without_saving():
    split = SeasonSplit(train=(2018, 2020), val=(2021, 2021), test=(2022, 2022))
    cfg = ExperimentConfig(name="t", model="logistic", tier="B", params={"splines": True})
    r = run_experiment(cfg, final=True, split=split, data=_feature_table(), save=False)
    assert r["n_train"] > 0 and {"val", "test", "test_by_season"} <= set(r)
    assert r["test"]["log_loss"] < 0.69  # learns the planted signal
    assert list(r["test_by_season"]) == [2022]


def test_window_and_feature_overrides():
    cfg = ExperimentConfig(
        name="t", model="logistic", drop_features=["down"], train_first_season=2019
    )
    assert "down" not in cfg.feature_list()
    split = SeasonSplit(train=(2018, 2020), val=(2021, 2021), test=(2022, 2022))
    r = run_experiment(cfg, split=split, data=_feature_table(), save=False)
    assert r["n_train"] < 2000  # 2018 excluded by the training window


def test_alignment_masking_only_touches_early_seasons():
    split = SeasonSplit(train=(2018, 2020), val=(2021, 2021), test=(2022, 2022))
    data = _feature_table()
    cfg = ExperimentConfig(name="t", model="boosting", tier="B", mask_alignment_before=2020)
    r = run_experiment(cfg, split=split, data=data, save=False)
    assert r["val"]["n"] == (data["season"] == 2021).sum()
    assert data["shotgun"].notna().all()  # caller's frame is not mutated

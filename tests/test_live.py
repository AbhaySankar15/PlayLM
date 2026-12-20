"""Live forecasting protocol: training cutoff, frozen-model hash check, dated snapshots."""

import json

import numpy as np
import pandas as pd
import polars as pl
import pytest

from playlm.data.acquire import raw_pbp_path, snapshot_path, snapshot_pbp_season
from playlm.live import GameRef, load_verified, percentile_of, save_model, training_rows
from playlm.models.baselines import PriorModel


def _frame() -> pd.DataFrame:
    rows = [(s, w) for s in (2025, 2026) for w in range(1, 17)]
    return pd.DataFrame(
        {
            "season": [s for s, _ in rows],
            "week": [w for _, w in rows],
            "game_id": [f"{s}_{w:02d}_SEA_X" for s, w in rows],
        }
    )


def test_game_ref_parses_id():
    g = GameRef("2026_15_SEA_PHI")
    assert (g.season, g.week) == (2026, 15)


def test_game_cutoff_excludes_target_and_later():
    df = _frame()
    tr = training_rows(df, GameRef("2026_15_SEA_X"), "game")
    late = (tr["season"] == 2026) & (tr["week"] >= 15)
    assert not late.any()
    assert ((tr["season"] == 2026) & (tr["week"] == 14)).any()  # last week before is kept
    assert (tr["season"] == 2025).sum() == 16


def test_season_cutoff_excludes_current_season():
    tr = training_rows(_frame(), GameRef("2026_15_SEA_X"), "season")
    assert set(tr["season"]) == {2025}


def test_cutoff_rejects_unknown_mode():
    with pytest.raises(ValueError):
        training_rows(_frame(), GameRef("2026_15_SEA_X"), "everything")


def test_cutoff_catches_mislabelled_target_week():
    df = _frame()
    df.loc[df["game_id"] == "2026_03_SEA_X", "game_id"] = "2026_15_SEA_X"  # wrong week
    with pytest.raises(AssertionError, match="leaked"):
        training_rows(df, GameRef("2026_15_SEA_X"), "game")


def test_frozen_model_roundtrip_and_tamper_detection(tmp_path):
    m = PriorModel().fit(pd.DataFrame({"a": [0, 1]}), np.array([0, 1]))
    path = tmp_path / "m.pkl"
    sha = save_model(m, path)
    loaded = load_verified(path, sha)
    assert np.allclose(
        loaded.predict_proba(pd.DataFrame({"a": [0]})), m.predict_proba(pd.DataFrame({"a": [0]}))
    )
    path.write_bytes(path.read_bytes() + b"x")  # tamper
    with pytest.raises(ValueError, match="changed since freezing"):
        load_verified(path, sha)


def test_percentile_of():
    assert percentile_of(0.5, np.array([0.4, 0.45, 0.6, 0.7])) == 0.5


def _loader(season):
    return pl.DataFrame({"season": [season], "play_id": [1.0]})


def test_snapshot_never_touches_canonical_file(tmp_path):
    canonical = raw_pbp_path(2026, tmp_path)
    canonical.parent.mkdir(parents=True)
    pl.DataFrame({"season": [2026], "play_id": [9.0]}).write_parquet(canonical)
    before = canonical.read_bytes()
    p = snapshot_pbp_season(2026, "2026-12-20", tmp_path, loader=_loader)
    assert p == snapshot_path(2026, "2026-12-20", tmp_path)
    assert canonical.read_bytes() == before
    assert json.loads(p.with_suffix(".json").read_text())["rows"] == 1


def test_snapshot_is_reused_not_replaced(tmp_path):
    calls = []

    def loader(season):
        calls.append(season)
        return _loader(season)

    snapshot_pbp_season(2026, "2026-12-20", tmp_path, loader=loader)
    snapshot_pbp_season(2026, "2026-12-20", tmp_path, loader=loader)
    assert calls == [2026]


def test_week_cutoff_excludes_whole_week():
    from playlm.live import week_training_rows

    tr = week_training_rows(_frame(), 2026, 15)
    assert not ((tr["season"] == 2026) & (tr["week"] >= 15)).any()
    assert ((tr["season"] == 2026) & (tr["week"] == 14)).any()

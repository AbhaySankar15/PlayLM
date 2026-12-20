"""Live forecasting: freeze models before a game, score them once its plays are published.

Protocol (Sprint 6, D21):

1. **Freeze** (before the target game's play-by-play exists): train every lineup model on
   plays strictly before the game, pickle it, and record each file's SHA-256 in a JSON
   manifest that is committed to git. The commit timestamp proves the models were fixed
   before their test data was public.
2. **Score** (after publication): rebuild features from a *dated raw snapshot*, select the
   target game, refuse to run if any model file's hash changed, and predict each play from
   its pre-snap state.

A frozen model cannot "see" the game: its parameters were fixed earlier, and the features
of each target play use only information knowable before that snap (tested elsewhere).
"""

from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from playlm.config import PROJECT_ROOT
from playlm.experiments import ExperimentConfig, prepare_data
from playlm.models.adaptation import RegimeWeights
from playlm.models.registry import make_model

CONFIGS = PROJECT_ROOT / "experiments" / "configs"


@dataclass(frozen=True)
class GameRef:
    """The target game: a nflverse game id such as ``2026_15_SEA_PHI``."""

    game_id: str

    @property
    def season(self) -> int:
        return int(self.game_id.split("_")[0])

    @property
    def week(self) -> int:
        return int(self.game_id.split("_")[1])


@dataclass(frozen=True)
class Member:
    """One lineup model: a config plus how much history it may train on.

    ``cutoff="game"`` trains on every play before the target game (weekly re-training);
    ``cutoff="season"`` trains on earlier seasons only (the no-update "static" model).
    """

    name: str
    config: str  # path relative to experiments/configs
    cutoff: str = "game"
    weights: RegimeWeights | None = None
    kind: str = "tabular"  # or "sequence"
    seq: dict[str, Any] = field(default_factory=dict)  # SequenceModel kwargs
    seeds: tuple[int, ...] = (0,)


def training_rows(df: pd.DataFrame, game: GameRef, cutoff: str) -> pd.DataFrame:
    """Rows a model frozen for ``game`` may train on. Never includes the game or later."""
    if cutoff == "season":
        keep = df["season"] < game.season
    elif cutoff == "game":
        keep = (df["season"] < game.season) | (
            (df["season"] == game.season) & (df["week"] < game.week)
        )
    else:
        raise ValueError(cutoff)
    out = df[keep]
    if (out["game_id"] == game.game_id).any():  # defensive: week numbering anomalies
        raise AssertionError("target game leaked into training rows")
    return out


def week_training_rows(df: pd.DataFrame, season: int, week: int) -> pd.DataFrame:
    """Rows a model frozen for a whole week may train on: everything before that week."""
    keep = (df["season"] < season) | ((df["season"] == season) & (df["week"] < week))
    return df[keep]


def fit_member(m: Member, feats: pd.DataFrame, game: GameRef) -> Any:
    """Train one lineup member on its allowed history. Returns the fitted model(s)."""
    cfg = ExperimentConfig.from_toml(CONFIGS / m.config)
    train = training_rows(prepare_data(cfg, feats), game, m.cutoff)
    y = train["y"].to_numpy()
    if m.kind == "sequence":
        from playlm.models.sequence import SequenceModel  # torch import is slow; lazy

        feats_list = m.seq["features"]
        kw = {k: v for k, v in m.seq.items() if k != "features"}
        return [SequenceModel(feats_list, seed=s, **kw).fit(train, y) for s in m.seeds]
    model = make_model(cfg.model, cfg.feature_list(), cfg.params, cfg.seed)
    if m.weights is not None and not m.weights.is_uniform:
        model.fit(train, y, sample_weight=m.weights.weights(train["season"], game.season))
    else:
        model.fit(train, y)
    return model


def predict_member(m: Member, model: Any, feats: pd.DataFrame) -> np.ndarray:
    cfg = ExperimentConfig.from_toml(CONFIGS / m.config)
    X = prepare_data(cfg, feats)
    if m.kind == "sequence":
        return np.mean([mm.predict_proba(X) for mm in model], axis=0)
    return model.predict_proba(X)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_model(model: Any, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(model, f)
    return sha256(path)


def load_verified(path: Path, expected_sha: str) -> Any:
    """Load a frozen model, refusing if the file differs from the committed manifest."""
    actual = sha256(path)
    if actual != expected_sha:
        raise ValueError(f"{path} changed since freezing ({actual[:12]} != {expected_sha[:12]})")
    with path.open("rb") as f:  # our own files, verified by hash
        return pickle.load(f)  # noqa: S301


def game_profile(y: np.ndarray, p: np.ndarray) -> dict:
    """Per-game quantities beyond the standard metrics: bias and per-play loss."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "mean_pred_pass": float(p.mean()),
        "actual_pass": float(np.mean(y)),
        "bias": float(p.mean() - np.mean(y)),  # > 0 = over-predicted passing
    }


def percentile_of(value: float, reference: np.ndarray) -> float:
    """Share of reference games with a lower (better) log loss than ``value``."""
    return float(np.mean(np.asarray(reference) < value))

"""Config-driven experiment runner.

A config (TOML) fully specifies an experiment: model, params, feature tier, training
window and seed. Results are written as JSON with provenance (git commit, events-file
hash) so every reported number can be traced and reproduced.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tomllib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from playlm.config import PROCESSED_DIR, PROJECT_ROOT
from playlm.data.plays import events_path, load_events
from playlm.evaluation.metrics import evaluate, reliability_table
from playlm.features.build import ALIGNMENT_FEATURES, TIERS, build_features
from playlm.models.registry import make_model
from playlm.splits import DEFAULT_SPLIT, SeasonSplit

RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
PRED_DIR = PROCESSED_DIR / "predictions"


@dataclass
class ExperimentConfig:
    name: str
    model: str
    tier: str = "A"
    train_first_season: int = 1999
    seed: int = 0
    params: dict[str, Any] = field(default_factory=dict)
    features: list[str] | None = None  # explicit override (ablations)
    drop_features: list[str] = field(default_factory=list)
    # Set alignment features (shotgun/no-huddle) to NaN before this season, where the
    # source data does not record them reliably (see docs/data_dictionary.md).
    mask_alignment_before: int | None = None

    @classmethod
    def from_toml(cls, path: Path) -> ExperimentConfig:
        with path.open("rb") as f:
            return cls(**tomllib.load(f))

    def feature_list(self) -> list[str]:
        feats = list(self.features) if self.features else list(TIERS[self.tier])
        return [f for f in feats if f not in self.drop_features]


def _git_commit() -> str | None:
    """Short HEAD hash, suffixed with ``-dirty`` if tracked source files have changes."""
    try:
        run = lambda *a: subprocess.run(  # noqa: E731
            ["git", *a], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        head = run("rev-parse", "--short", "HEAD")
        dirty = run("status", "--porcelain", "--untracked-files=no", "--", "src")
        return f"{head}-dirty" if dirty else head
    except Exception:
        return None


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


_FEATURE_CACHE: dict[str, pd.DataFrame] = {}


def load_feature_table() -> pd.DataFrame:
    key = _file_hash(events_path())
    if key not in _FEATURE_CACHE:
        _FEATURE_CACHE[key] = build_features(load_events())
    return _FEATURE_CACHE[key]


def fit_predict(
    cfg: ExperimentConfig,
    train: pd.DataFrame,
    evals: pd.DataFrame,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    model = make_model(cfg.model, cfg.feature_list(), cfg.params, cfg.seed)
    if sample_weight is None:
        model.fit(train, train["y"].to_numpy())
    else:  # only models that accept weights (boosting) are used with them
        model.fit(train, train["y"].to_numpy(), sample_weight=sample_weight)
    return model.predict_proba(evals)


def prepare_data(cfg: ExperimentConfig, df: pd.DataFrame) -> pd.DataFrame:
    """Apply the config's training-window start and alignment masking."""
    df = df[df["season"] >= cfg.train_first_season]
    if cfg.mask_alignment_before is not None:
        df = df.copy()
        df.loc[df["season"] < cfg.mask_alignment_before, ALIGNMENT_FEATURES] = np.nan
    return df


def run_experiment(
    cfg: ExperimentConfig,
    *,
    final: bool = False,
    split: SeasonSplit = DEFAULT_SPLIT,
    data: pd.DataFrame | None = None,
    save: bool = True,
) -> dict:
    df = prepare_data(cfg, load_feature_table() if data is None else data)
    tr, va, te = (df[split.mask(df["season"], p)] for p in ("train", "val", "test"))

    result: dict[str, Any] = {
        "config": cfg.__dict__ | {"feature_list": cfg.feature_list()},
        "split": split.__dict__,
        "git_commit": _git_commit(),
        "events_sha": _file_hash(events_path()) if data is None else None,
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_train": len(tr),
    }
    p_val = fit_predict(cfg, tr, va)
    result["val"] = evaluate(va["y"].to_numpy(), p_val)
    preds = {"val": (va, p_val)}
    if final:
        trva = pd.concat([tr, va])
        p_test = fit_predict(cfg, trva, te)
        result["test"] = evaluate(te["y"].to_numpy(), p_test)
        result["test_by_season"] = {
            int(s): evaluate(te.loc[te.season == s, "y"].to_numpy(), p_test[te.season == s])
            for s in sorted(te["season"].unique())
        }
        result["test_reliability"] = reliability_table(te["y"].to_numpy(), p_test)
        preds["test"] = (te, p_test)

    if save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        suffix = "final" if final else "dev"
        out = RESULTS_DIR / f"{cfg.name}.{suffix}.json"
        out.write_text(json.dumps(result, indent=2, default=_json_default) + "\n")
        PRED_DIR.mkdir(parents=True, exist_ok=True)
        for part, (frame, p) in preds.items():
            keep = frame[["game_id", "play_id", "season", "y"]].assign(p_pass=p)
            keep.to_parquet(PRED_DIR / f"{cfg.name}.{part}.parquet", index=False)
    return result


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))

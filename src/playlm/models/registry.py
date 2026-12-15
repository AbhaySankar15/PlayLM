"""Name -> model factory, so experiments are fully described by config files."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from playlm.models.base import PassModel
from playlm.models.baselines import PriorModel, SituationLookup
from playlm.models.boosting import BoostingModel
from playlm.models.linear import LogisticModel
from playlm.models.ngram import NGramModel

Factory = Callable[[list[str], dict[str, Any], int], PassModel]

REGISTRY: dict[str, Factory] = {
    "prior": lambda feats, params, seed: PriorModel(),
    "lookup": lambda feats, params, seed: SituationLookup(**params),
    "logistic": lambda feats, params, seed: LogisticModel(feats, seed=seed, **params),
    "boosting": lambda feats, params, seed: BoostingModel(feats, seed=seed, **params),
    "ngram": lambda feats, params, seed: NGramModel(**params),
}


def make_model(name: str, features: list[str], params: dict[str, Any], seed: int) -> PassModel:
    if name not in REGISTRY:
        raise KeyError(f"unknown model {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name](features, params, seed)

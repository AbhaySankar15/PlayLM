"""Gradient-boosted trees (scikit-learn HistGradientBoosting; handles NaN natively)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


class BoostingModel:
    def __init__(
        self,
        features: list[str],
        learning_rate: float = 0.05,
        max_iter: int = 300,
        max_leaf_nodes: int = 15,
        min_samples_leaf: int = 50,
        l2_regularization: float = 1.0,
        seed: int = 0,
    ) -> None:
        self.features = features
        self.params = dict(
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
        )
        self.seed = seed

    def fit(
        self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> BoostingModel:
        self.clf_ = HistGradientBoostingClassifier(
            early_stopping=False, random_state=self.seed, **self.params
        ).fit(X[self.features].to_numpy(float), y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.clf_.predict_proba(X[self.features].to_numpy(float))[:, 1]

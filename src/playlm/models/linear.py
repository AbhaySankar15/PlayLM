"""Logistic regression with explicit preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

CATEGORICAL = ["down", "qtr"]


class LogisticModel:
    """L2-regularized logistic regression (penalty strength ``alpha`` = 1/C).

    ``splines=True`` expands each numeric feature into a cubic B-spline basis, letting a
    linear model fit smooth non-linear effects (e.g. pass rate vs. yards to go).
    """

    def __init__(
        self,
        features: list[str],
        alpha: float = 1.0,
        splines: bool = False,
        n_knots: int = 6,
        seed: int = 0,
    ) -> None:
        self.features = features
        self.alpha = alpha
        self.splines = splines
        self.n_knots = n_knots
        self.seed = seed

    def _pipeline(self) -> Pipeline:
        cat = [c for c in CATEGORICAL if c in self.features]
        num = [c for c in self.features if c not in cat]
        num_steps = [SimpleImputer(strategy="median", add_indicator=True), StandardScaler()]
        if self.splines:
            num_steps.append(SplineTransformer(n_knots=self.n_knots, degree=3))
        pre = ColumnTransformer(
            [
                (
                    "cat",
                    make_pipeline(
                        SimpleImputer(strategy="most_frequent"),
                        OneHotEncoder(handle_unknown="ignore"),
                    ),
                    cat,
                ),
                ("num", make_pipeline(*num_steps), num),
            ]
        )
        clf = LogisticRegression(alpha=self.alpha, max_iter=2000, random_state=self.seed)
        return Pipeline([("pre", pre), ("clf", clf)])

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> LogisticModel:
        self.pipe_ = self._pipeline().fit(X[self.features], y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipe_.predict_proba(X[self.features])[:, 1]

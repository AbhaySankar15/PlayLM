"""Minimal model interface: every model outputs P(pass) for each row."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd


class PassModel(Protocol):
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> PassModel: ...

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...

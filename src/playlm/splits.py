"""Chronological season-based splits (DECISIONS D5).

Splits are by whole seasons, so no game ever straddles train and evaluation.
Validation is used for all model/feature selection. Test is evaluated only by the
final benchmark run (``final=True``) to avoid overfitting to it.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SeasonSplit:
    train: tuple[int, int]  # inclusive season ranges
    val: tuple[int, int]
    test: tuple[int, int]

    def __post_init__(self) -> None:
        if not (self.train[1] < self.val[0] <= self.val[1] < self.test[0] <= self.test[1]):
            raise ValueError(f"split ranges must be ordered and disjoint: {self}")

    def mask(self, seasons: pd.Series, part: str) -> pd.Series:
        lo, hi = getattr(self, part)
        return seasons.between(lo, hi)


DEFAULT_SPLIT = SeasonSplit(train=(1999, 2021), val=(2022, 2023), test=(2024, 2025))

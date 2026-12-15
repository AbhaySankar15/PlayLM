"""Seahawks coaching regimes by season (head coach + offensive coordinator).

nflverse records the head coach but not the offensive coordinator, so this table is
curated by hand. A *regime* is a (head coach, offensive coordinator) pair. No mid-season
coordinator changes occurred in 1999-2026, so a season belongs to exactly one regime.

Sources (checked 2026-12-15):
* 2010-2026 coordinators: team and news reporting (Bates 2010; Bevell 2011-17;
  Schottenheimer 2018-20; Waldron 2021-23; Grubb 2024; Kubiak 2025; Fleury hired
  2026-02-19 to replace Kubiak). See DECISIONS D15.
* 1999-2009: Holmgren called plays himself (Gil Haskell was OC 2000-08); Greg Knapp was
  OC under Jim Mora in 2009. These earlier entries are from general knowledge and have not
  been verified to the same standard. They only affect weights on old seasons.
"""

from __future__ import annotations

import pandas as pd

# season -> (head coach, offensive coordinator)
_SPANS: list[tuple[int, int, str, str]] = [
    (1999, 1999, "Holmgren", "Holmgren"),
    (2000, 2008, "Holmgren", "Haskell"),
    (2009, 2009, "Mora", "Knapp"),
    (2010, 2010, "Carroll", "Bates"),
    (2011, 2017, "Carroll", "Bevell"),
    (2018, 2020, "Carroll", "Schottenheimer"),
    (2021, 2023, "Carroll", "Waldron"),
    (2024, 2024, "Macdonald", "Grubb"),
    (2025, 2025, "Macdonald", "Kubiak"),
    (2026, 2026, "Macdonald", "Fleury"),
]

REGIMES: dict[int, tuple[str, str]] = {
    s: (hc, oc) for lo, hi, hc, oc in _SPANS for s in range(lo, hi + 1)
}


def head_coach(season: int) -> str:
    return REGIMES[season][0]


def regime(season: int) -> str:
    hc, oc = REGIMES[season]
    return f"{hc}/{oc}"


def regime_table() -> pd.DataFrame:
    return pd.DataFrame(
        [(s, hc, oc, f"{hc}/{oc}") for s, (hc, oc) in sorted(REGIMES.items())],
        columns=["season", "head_coach", "oc", "regime"],
    )

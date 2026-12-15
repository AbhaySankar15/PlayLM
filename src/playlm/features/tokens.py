"""Play tokens for sequence models.

Each SEA offensive event becomes a single-character token:
``P`` pass, ``R`` run, ``K`` kneel, ``S`` spike. The *outcome-aware* vocabulary splits
pass/run by whether the play was successful (classic success rule): ``P``/``p`` = pass
success/failure, ``R``/``r`` = run success/failure. History strings hold the tokens of
strictly earlier events, oldest first, within a scope (game or drive), left-padded
with ``^`` (start of scope) so every history has the same length.
"""

from __future__ import annotations

import pandas as pd

TOKEN = {"pass": "P", "run": "R", "kneel": "K", "spike": "S"}
PAD = "^"
MAX_HISTORY = 8


def outcome_tokens(ev: pd.DataFrame) -> pd.Series:
    from playlm.features.engineered import play_success

    tok = ev["call"].map(TOKEN).fillna("?")
    fail = play_success(ev).fillna(0).eq(0) & ev["call"].isin(["pass", "run"])
    return tok.where(~fail, tok.str.lower())


def history_strings(
    ev: pd.DataFrame, by: list[str], length: int = MAX_HISTORY, tokens: pd.Series | None = None
) -> pd.Series:
    """Fixed-length string of the previous ``length`` tokens within each ``by`` group."""
    tok = ev["call"].map(TOKEN).fillna("?") if tokens is None else tokens
    out = pd.Series(index=ev.index, dtype=object)
    for _, idx in ev.groupby(by, sort=False).indices.items():
        seq = tok.iloc[idx].tolist()
        padded = [PAD] * length + seq
        out.iloc[idx] = ["".join(padded[i : i + length]) for i in range(len(seq))]
    return out


def add_token_histories(ev: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "hist_game": history_strings(ev, ["game_id"]),
            "hist_drive": history_strings(ev, ["game_id", "fixed_drive"]),
            "hist_game_outcome": history_strings(ev, ["game_id"], tokens=outcome_tokens(ev)),
            "hist_drive_outcome": history_strings(
                ev, ["game_id", "fixed_drive"], tokens=outcome_tokens(ev)
            ),
        },
        index=ev.index,
    )

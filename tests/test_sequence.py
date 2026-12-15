import numpy as np
import pandas as pd
import pytest

from playlm.features.tokens import history_strings
from playlm.models.ngram import NGramModel


def test_history_strings_exclude_current_and_reset_per_group():
    ev = pd.DataFrame(
        {"g": ["a"] * 4 + ["b"] * 2, "call": ["pass", "run", "kneel", "pass", "run", "pass"]}
    )
    h = history_strings(ev, ["g"], length=3).tolist()
    assert h == ["^^^", "^^P", "^PR", "PRK", "^^^", "^^R"]


def _seq_data(n=4000, seed=0):
    """Alternating offense: after P comes R with prob .8, after R comes P with prob .8."""
    rng = np.random.default_rng(seed)
    hist, y, last = [], [], "P"
    for _ in range(n):
        nxt = (
            ("R" if rng.random() < 0.8 else "P")
            if last == "P"
            else ("P" if rng.random() < 0.8 else "R")
        )
        hist.append("^^" + last)
        y.append(int(nxt == "P"))
        last = nxt
    return pd.DataFrame({"hist_game": hist}), np.array(y)


def test_ngram_learns_markov_dependence():
    X, y = _seq_data()
    p = NGramModel(order=2, m=1).fit(X, y).predict_proba(X)
    after_p = X["hist_game"].str.endswith("P").to_numpy()
    assert p[after_p].mean() == pytest.approx(0.2, abs=0.03)
    assert p[~after_p].mean() == pytest.approx(0.8, abs=0.03)


def test_order_one_is_the_prior_and_unseen_context_backs_off():
    X, y = _seq_data()
    m1 = NGramModel(order=1).fit(X, y)
    assert np.allclose(m1.predict_proba(X), y.mean())
    m3 = NGramModel(order=3, m=5).fit(X, y)
    unseen = pd.DataFrame({"hist_game": ["^SS"]})
    assert m3.predict_proba(unseen)[0] == pytest.approx(y.mean())

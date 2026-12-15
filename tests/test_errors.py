import pandas as pd
import pytest

from playlm.analysis.errors import confident_mistakes, slice_metrics


def _df():
    return pd.DataFrame(
        {
            "s": ["a"] * 4 + ["b"] * 4,
            "y": [1, 1, 1, 0, 0, 0, 1, 0],
            "p_pass": [0.9, 0.8, 0.6, 0.7, 0.2, 0.3, 0.1, 0.4],
        }
    )


def test_slice_metrics_reference_is_within_slice_majority():
    m = slice_metrics(_df(), "s", min_n=1)
    assert m.loc["a", "slice_majority_acc"] == 0.75 and m.loc["a", "accuracy"] == 0.75
    assert m.loc["b", "accuracy"] == pytest.approx(0.75)


def test_confident_mistakes_ranks_by_probability_on_wrong_class():
    top = confident_mistakes(_df(), k=2)
    assert top["p_pass"].tolist() == [0.1, 0.7]

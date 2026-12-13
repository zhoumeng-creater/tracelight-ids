"""Synthetic checks for the laboratory only."""

import numpy as np
import pytest

from workflows.threshold_transfer import Cuts, canonical, changed_rows, hgb_nodes, plans


def test_partition_equivalence_and_duplicate_gain():
    x = np.arange(100, dtype=np.float32)[:, None]
    # Two different thresholds induce the same split; combined they must survive top seven.
    nodes = [[(10.1, 3), (10.9, 3)] + [(float(k), 4) for k in range(20, 90, 10)]]
    arms, stats = plans(x, x[:, 0] > 40, nodes)
    stat = stats[0]
    assert stat["teacher_ranks"] == [11, 21, 31, 41, 51, 61, 71]
    assert stat["replaced"] == 7
    t = arms["teacher"].encode(x)
    d = arms["matched"].encode(x)
    assert stat["rows_changed"] == int(np.any(t != d, axis=1).sum()) == 7
    assert np.array_equal(t[:, 0], x[:, 0])
    assert np.array_equal(t[:, 1], x[:, 0] > 10)
    assert t.dtype == np.float32
    assert changed_rows([2, 3], [4, 5], 10) == 3


def test_constants_and_exhausted_discrete_columns():
    x = np.array([[1, 0], [1, 0], [1, 1], [1, 1]], dtype=np.float32)
    arms, stats = plans(x, [0, 0, 1, 1], [[], [(0.5, 2)]])
    assert stats[0]["valid"] == 0 and stats[1]["replaced"] == 0
    assert arms["teacher"] == arms["matched"]
    assert arms["quantile"] == arms["label"]
    assert arms["teacher"].encode(x).shape == (4, 16)
    assert arms["teacher"].encode(x)[:, 9].tolist() == [0, 0, 1, 1]


def test_float32_midpoint_and_strict_comparison():
    for a in (np.float32(1), np.float32(-1)):
        b = np.nextafter(a, np.float32(np.inf))
        c = canonical([a, b], 1)
        assert c == a
        assert Cuts(((c,),)).encode(np.array([[a], [b]], dtype=np.float32))[:, 1].tolist() == [0, 1]
    with pytest.raises(ValueError):
        Cuts(((1.0, 1.0),))
    with pytest.raises(ValueError):
        Cuts(((),)).encode(np.array([[np.nan]], dtype=np.float32))


def test_pinned_hgb_node_reader():
    from sklearn.ensemble import HistGradientBoostingClassifier

    x = np.arange(100, dtype=np.float32)[:, None]
    y = (x[:, 0] > 49).astype(int)
    hgb = HistGradientBoostingClassifier(
        max_iter=1, max_leaf_nodes=2, early_stopping=False, random_state=0
    ).fit(x, y)
    nodes = hgb_nodes(hgb)
    assert len(nodes[0]) == 1
    arms, stats = plans(x, y, nodes)
    assert stats[0]["teacher_ranks"] == [50]
    assert np.array_equal(arms["teacher"].encode(x)[:, 1], y)

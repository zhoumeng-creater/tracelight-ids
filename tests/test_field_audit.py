"""Lab-side tests for descriptive counts. No classifier or dataset required."""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from ids.data import FEATURES
from workflows.field_audit import BASE, VIEWS, arrays, counts, encode, require, summary, support


def test_views():
    assert len(VIEWS) == 46
    assert set(BASE).isdisjoint(VIEWS["full_diagnostic"])
    assert set(BASE + VIEWS["full_diagnostic"]) == set(FEATURES)
    assert all(set(v) <= set(FEATURES) - set(BASE) for v in VIEWS.values())
    assert not set(VIEWS["ttl_diagnostic"]) & set(VIEWS["previous16_without_ttl"])


def test_missing_and_precision():
    k = encode([pd.Series([None, None, "x", "x", "x"]), np.array([0.0, -0.0, 0.0, 1.0, 1.0 + 1e-10])])
    assert k[0] == k[1]
    assert len(set(k)) == 4


def test_evaluation_labels_never_enter_support():
    key = np.array([0, 1, 2, 2, 0, 1, 2, 3])
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    fit = np.arange(8) < 4
    expected = dict(rows=4, unseen=1, normal_only=1, attack_only=1, both=1, fewer_than_five=4)
    for flip in [False, True]:
        if flip:
            y[~fit] = 1 - y[~fit]
        assert support(counts(key, y, fit), key, ~fit) == expected


def test_floor_and_refinement():
    y = np.array([0, 0, 1, 1, 0, 1, 1])
    coarse = np.array([0, 0, 0, 0, 1, 1, 1])
    fine = encode([coarse, y])
    mask = np.ones(len(y), dtype=bool)
    assert summary(counts(coarse, y, mask)) == dict(
        groups=2, mixed=2, mixed_normal=3, mixed_attack=4, floor=3
    )
    assert summary(counts(fine, y, mask))["floor"] == 0
    assert summary(counts(fine, y, ~mask))["groups"] == 0


def test_bad_receipt_and_object_array():
    with pytest.raises(ValueError, match="population"):
        require(False, "population")
    buf = io.BytesIO()
    np.savez(buf, alarm=np.array([None], dtype=object))
    with zipfile.ZipFile(io.BytesIO(), "w") as z:
        z.writestr("trace.npz", buf.getvalue())
        with pytest.raises(ValueError, match="Object arrays"):
            arrays(z, "trace", ["alarm"])


def test_rank_mask_preserves_ties_and_uses_only_normals():
    from workflows.field_audit import rank_mask

    n = np.arange(102) < 100
    values = np.r_[np.arange(98), 99, 99, 99, 101]
    assert np.flatnonzero(rank_mask(values, n)).tolist() == [101]
    with pytest.raises(ValueError, match="normal reference"):
        rank_mask(values, n & False)

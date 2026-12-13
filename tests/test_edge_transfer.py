"""Laboratory tests only. No archived labels or data."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from workflows import edge_transfer as e
from workflows import threshold_study as s


def test_fold_groups_and_ties():
    x = np.arange(200, dtype=np.float32).reshape(-1, 5)
    b = e.buckets(np.vstack([x, x]))
    assert np.array_equal(b[:40], b[40:])
    roles = np.stack([e.inner_roles(b, i) for i in range(4)])
    assert ((roles == "H").sum(0) == 1).all()
    y = np.array([0, 0, 0, 1, 1, 1])
    q = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.2])
    pilot = np.array([1, 2, 3, 1, 2, 0])
    w, d = e.discrepancy(y, q, pilot, s.line)
    np.testing.assert_allclose(w, [0, -0.25, -0.75, 0.5, 0.5, 0])
    assert d["pairs"] == 3 and d["positives"] == 2
    p = e.permute_weights(y, w, 3)
    for label in (0, 1):
        np.testing.assert_array_equal(np.sort(w[y == label]), np.sort(p[y == label]))
    with pytest.raises(ValueError, match="No strict"):
        e.discrepancy(y, q, q, s.line)


def test_nested_edge_accounting():
    def branch(j, cut, left, right, n):
        return dict(
            feature_idx=j,
            num_threshold=cut,
            is_categorical=False,
            is_leaf=False,
            left=left,
            right=right,
            count=n,
        )

    def leaf(value, n):
        return dict(value=value, is_leaf=True, count=n)

    tree = [branch(0, 1, 1, 2, 4), leaf(-1.0, 2), branch(1, 0, 3, 4, 2), leaf(1.0, 1), leaf(3.0, 1)]
    model = SimpleNamespace(
        _predictors=[(SimpleNamespace(nodes=tree),)], _baseline_prediction=np.array([[0.5]])
    )
    x = np.array([[1.0, 0.0], [2.0, 0.0], [2.0, 1.0]], dtype=np.float32)
    w = np.array([[-1, 0], [0, -1], [1, 1]], float)
    logits, terms = e.edge_sums(model, x, w, [np.sort(v) for v in x.T])
    np.testing.assert_allclose(logits, [-0.5, 1.5, 3.5])
    np.testing.assert_allclose(terms[0, 1], [3.0, 0.0])
    np.testing.assert_allclose(terms[1, 2], [1.0, 2.0])


def test_fixed_budget_and_strict_gate():
    gain = {i: 10 - i for i in range(1, 11)}
    assert e.allocate(gain, {i: i for i in gain}) == [1, 2, 3, 4, 8, 9, 10]
    metrics = [
        dict(name=f"five-{seed}-{arm}", passes=True, tp=10000 + 90 * (arm == "edge"))
        for seed in s.SEEDS
        for arm in e.ARMS
    ]
    changed = dict(gain=1, permuted=1, marginal=1)
    assert e.screen(metrics, changed)["numerical_screen"]
    assert not e.screen(metrics, dict(changed, permuted=0))["eligible"]
    metrics[0]["passes"] = False
    assert not e.screen(metrics, changed)["eligible"]
    metrics[0]["passes"] = True
    metrics[0]["tp"] += 2
    assert not e.screen(metrics, changed)["numerical_screen"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="lab CUDA required")
def test_edge_matrix(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "EPOCHS", 1)
    monkeypatch.setattr(s, "timed", lambda predict, raw: ([1, 2], 1.0))
    rng = np.random.default_rng(37)
    x = rng.normal(size=(8192, 5))
    data = pd.DataFrame(x, columns=s.FIELDS["five"])
    data["label"] = (x.sum(1) + rng.normal(scale=0.4, size=len(x)) > 0).astype(int)
    data["role"] = np.repeat(["F", "V", "C", "E"], [6144, 512, 512, 1024])
    data["attack_cat"] = np.where(data.label, "example", "Normal")
    data["sample_id"] = data["feature_hash"] = np.arange(len(x)).astype(str)
    e.study(s, data, tmp_path, SimpleNamespace(stage=""))
    metrics = pd.read_csv(tmp_path / "metrics.csv")
    assert len(metrics) == metrics.name.nunique() == 25
    plan = json.loads((tmp_path / "edge_plan.json").read_text())
    assert len(plan["folds"]) == 4
    for arm in e.ARMS:
        model, _ = s.restore(tmp_path / "stages" / ("five-17-" + arm))
        assert model["width"] == (5 if arm == "log" else 40)
        assert tuple(model["hidden"]) == ((64, 32) if arm == "log" else (32, 16))
    with np.load(tmp_path / "selection.npz") as sel:
        assert sel["held"].shape == (6144, 4)
        for i in range(4):
            vals = sel["held"][sel["bucket"] // 2 == i, 2:]
            np.testing.assert_allclose(vals.sum(0), 0.0, atol=1e-9)

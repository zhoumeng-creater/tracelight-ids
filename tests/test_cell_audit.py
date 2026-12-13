"""Hand-calculated examples only, with no fitting."""

from types import SimpleNamespace
import numpy as np
import pytest
from workflows import cell_audit as a


def test_reject_unknown_bytes(tmp_path):
    path = tmp_path / "archive.zip"
    path.write_bytes(b"unknown")
    with pytest.raises(ValueError, match="Unexpected archive"):
        a.checked_bytes(path)


def test_groups_and_disagreement_bound():
    z = np.array([[1, 0], [1, 0], [2, 1], [2, 1], [2, 1]])
    ids = a.group_codes(z)
    result = a.summarize(
        ids, np.array([0, 1, 1, 1, 1]), np.array([0, 0, 1, 0, 1], bool), np.array([-1.0, 1.0, 2.0, 2.0, 2.0])
    )
    assert result == dict(
        groups=2,
        mixed_groups=1,
        mixed_rows=2,
        min_binary_errors=1,
        min_alarm_disagreements=1,
        within_logit_mse=0.4,
    )


def test_leaf_sum_and_training_rank():
    root = dict(
        count=3,
        is_leaf=False,
        depth=0,
        feature_idx=0,
        num_threshold=1.0,
        left=1,
        right=2,
        is_categorical=False,
        gain=3.0,
    )
    left = dict(count=2, is_leaf=True, depth=1, value=-0.2)
    right = dict(count=1, is_leaf=True, depth=1, value=0.3)
    pred = SimpleNamespace(nodes=[root, left, right])
    tree = SimpleNamespace(
        n_trees_per_iteration_=1, _baseline_prediction=np.array([[0.1]]), _predictors=[(pred,), (pred,)]
    )
    x = np.array([[0], [1], [3], [1.5]], dtype=np.float32)
    fit = np.array([True, True, True, False])
    leaves, logits, nodes, base = a.walk(tree, x, fit, [[2]])
    np.testing.assert_allclose(logits, [-0.3, -0.3, 0.7, 0.7])
    assert base == 0.1 and nodes[0]["retained"] and nodes[0]["rank"] == 2
    assert leaves.tolist() == [[1, 1], [1, 1], [2, 2], [2, 2]]
    right["count"] = 2
    with pytest.raises(ValueError, match="F support mismatch"):
        a.walk(tree, x, fit, [[2]])

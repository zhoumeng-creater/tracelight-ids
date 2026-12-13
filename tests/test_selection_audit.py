"""Laboratory synthetic checks. No trained model files."""

from itertools import permutations
import numpy as np
import pytest
from workflows import selection_audit as a


def test_exact_expectation_and_group_mean():
    y = np.array([1, 1, 0, 0, 0])
    groups = np.array([1, 1, 2, 2, 3])
    all_w = [p + q for p in permutations([0.75, 0.25]) for q in permutations([-0.6, -0.4, 0.0])]
    np.testing.assert_allclose(np.mean(all_w, axis=0), a.normalize_classes(y))
    np.testing.assert_allclose(a.normalize_classes(y, groups), [0.5, 0.5, -0.25, -0.25, -0.5])


def test_regroup_keeps_strict_pairs():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    pilot = np.array([1, 1, 2, 3, 3, 2, 1, 4])
    q = np.array([1, 1, 1, 0, 0, 0, 0, 1])
    groups = np.array([7, 7, 8, 2, 2, 3, 4, 5])
    w = np.array([1 / 3, 1 / 3, 1 / 3, 0, 0, 0, 0, 0])
    rows = a.regroup(y, q, pilot, w, groups, 0.0, False)
    np.testing.assert_allclose(rows, [1 / 3, 1 / 3, 1 / 3, -1 / 3, -1 / 3, -1 / 3, 0, 0])
    equal = a.regroup(y, q, pilot, w, groups, 0.0, True)
    np.testing.assert_allclose(equal, [0.25, 0.25, 0.5, -0.375, -0.375, -0.25, 0, 0])


def test_original_and_random_replay():
    fields = [
        dict(
            original={"teacher_ranks": list(range(1, 8))},
            candidates=[[i, 100 - i, 0, 0, 0] for i in range(1, 15)],
        )
        for _ in a.EXTRA
    ]
    keys = [(j, r) for j in range(5) for r in range(1, 15)]
    cube = np.zeros((4, len(keys), len(a.NAMES) + a.REPS))
    cube[:, :, 0] = [r for j, r in keys]
    lo = [list(range(8, 8 + n)) for n in a.EXTRA]
    hi = [list(range(15 - n, 15)) for n in a.EXTRA]
    plan = dict(fields=fields, extension={"union": hi, "permuted": lo})
    report, rows = a.summarize(plan, keys, cube)
    assert sum(report["random_pair_hist"]) == 8128
    assert report["random_pair_hist"][13] == 8128
    assert report["overlap"]["union"]["permuted"] == 0
    assert sum(r["frequency"] for r in rows) == 13 * 128
    plan["extension"]["union"] = lo
    with pytest.raises(ValueError, match="reproduced"):
        a.summarize(plan, keys, cube)


def test_multi_column_matches_individual():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(320, 5)).astype("float32")
    y = (x[:, 0] > x[:, 1]).astype(int)
    model = a.HistGradientBoostingClassifier(max_iter=3, max_leaf_nodes=4, random_state=17).fit(x, y)
    columns = [np.sort(v.astype(float)) for v in x.T]
    w = rng.normal(size=(len(x), 135))
    w -= w.mean(0)
    logits, terms = a.edge.edge_sums(model, x, w, columns)
    np.testing.assert_allclose(a.expit(logits), model.predict_proba(x)[:, 1])
    _, two = a.edge.edge_sums(model, x, w[:, :2].copy(), columns)
    for key in terms:
        np.testing.assert_allclose(terms[key][:2], two[key], atol=1e-10, rtol=0)

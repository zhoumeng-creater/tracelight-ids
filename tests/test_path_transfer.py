"""Synthetic lab checks. No project data required."""

import json
import numpy as np
import pandas as pd
import pytest
import torch

from workflows import path_transfer as p
from workflows import threshold_study as s


def test_permutation_preserves_class_marginals():
    q = np.linspace(0, 1, 100)
    labels = np.arange(100) % 2
    other = p.shuffle(q, labels, 43)
    assert not np.array_equal(q, other)
    for value in (0, 1):
        ix = labels == value
        np.testing.assert_array_equal(np.sort(other[ix]), q[ix])


def test_adjacent_tests_and_controls():
    rng = np.random.default_rng(17)
    z = rng.standard_normal((1024, 8)).astype(np.float32)
    cols = (0, 1, 2, 3, 6)
    pairs = tuple(((i % 5, i / 20, True), ((i + 1) % 5, i / 30, False)) for i in range(p.PAIRS))
    perm, check = p.rewire(z[:, cols], pairs)
    assert sorted(perm) == list(range(p.PAIRS)) and check["changed_rows"] > 0
    cuts = p.Cuts(tuple((0.0,) if i not in cols else () for i in range(8)))

    def encoded(order):
        return p.Encoding(cols, cuts, pairs, order).encode(z).reshape(len(z), 8, 8)

    path = encoded(tuple(range(p.PAIRS)))
    alt = encoded(perm)
    ends = encoded(())
    for result in (path, alt, ends):
        np.testing.assert_array_equal(result[:, :, 0], z)
        np.testing.assert_array_equal(result[:, [4, 5, 7], 1:], path[:, [4, 5, 7], 1:])

    def channels(a):
        return a[:, cols, 1:].reshape(len(a), 35)

    for result in (alt, ends):
        np.testing.assert_array_equal(channels(result)[:, :22], channels(path)[:, :22])
    assert not channels(ends)[:, 22:].any()
    np.testing.assert_array_equal(channels(path)[:, 22], (z[:, 0] > 0) & (z[:, 1] <= 0))
    assert (path != alt).any(axis=(1, 2)).sum() == check["changed_rows"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="laboratory GPU required")
def test_path_matrix_and_recovery(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "SEEDS", (17,))
    monkeypatch.setattr(s, "EPOCHS", 1)
    monkeypatch.setattr(s, "timed", lambda predict, raw: ([1, 2], 1.0))
    rng = np.random.default_rng(29)
    data = pd.DataFrame(rng.normal(size=(2048, 8)), columns=s.FIELDS["eight"])
    data["label"] = ((data.dur * data.sbytes + data.dbytes * data.rate + data.sload) > 0).astype(int)
    data["role"] = np.repeat(["F", "V", "C", "E"], [1280, 256, 256, 256])
    data["sample_id"] = data["feature_hash"] = np.arange(len(data)).astype(str)
    data["attack_cat"] = np.where(data.label == 1, "demo", "Normal")

    class Log:
        stage = ""

    p.study(s, data, tmp_path, Log())
    first = pd.read_csv(tmp_path / "metrics.csv")
    assert first.name.nunique() == len(first) == 21
    for view in ("five", "eight"):
        plan = json.loads((tmp_path / f"{view}-17-plan.json").read_text())
        assert plan["control"]["changed_rows"] > 0
        for arm in p.ARMS:
            folder = tmp_path / "stages" / f"{view}-17-{arm}"
            model, m = s.restore(folder)
            assert model["prep"]["log"]
            raw = data[s.FIELDS[view]].to_numpy()
            with np.load(folder / "trace.npz") as trace:
                assert trace["gpu_scores"].shape == (len(data),)
                assert ((trace["gpu_scores"].astype(float) > m["cut"]) != trace["alarm"]).sum() == m[
                    "gpu_alarm_diff"
                ]
                np.testing.assert_array_equal(s.predictor(model)(raw) > m["cut"], trace["alarm"])
    p.study(s, data, tmp_path, Log())
    pd.testing.assert_frame_equal(first, pd.read_csv(tmp_path / "metrics.csv"))
    s.bundle(tmp_path, "path-transfer")
    assert (tmp_path / "path-transfer-results.zip").exists()


def test_screen_keeps_failed_control_and_requires_both_types_of_gain():
    controls = {}
    rows = []
    for view in ("five", "eight"):
        for seed in s.SEEDS:
            prefix = f"{view}-{seed}-"
            controls[prefix] = dict(
                novel_terms=11, distinct_nonconstant=11, changed_terms=11, changed_rows=50
            )
            for arm in p.ARMS:
                rows.append(
                    dict(name=prefix + arm, passes=True, tp=101 if arm == "path" else 100, attacks=200)
                )
    assert p.screen(rows, controls, s.SEEDS)["five"]["numerical_screen"]
    rows[0]["passes"] = False
    assert not p.screen(rows, controls, s.SEEDS)["five"]["eligible"]
    rows[0]["passes"] = True
    for r in rows:
        if r["name"].endswith("-ends"):
            r["tp"] = 101
    assert not p.screen(rows, controls, s.SEEDS)["eight"]["numerical_screen"]
    controls["five-17-"]["novel_terms"] = 1
    assert not p.screen(rows, controls, s.SEEDS)["five"]["eligible"]

"""Lab-only tests for the single-student expansion."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from workflows import threshold_study as s
from workflows import union48 as u
from workflows.threshold_transfer import Cuts


def test_only_original_fit_and_grouped():
    x = np.repeat(np.arange(1500), 2)
    frame = pd.DataFrame(dict(x=x, feature_hash=x.astype(str), label=np.arange(len(x)) % 2, role="F"))
    frame.loc[:1, "role"] = "E"
    a = u.partition(frame, ["x"])
    b = u.partition(frame.iloc[::-1], ["x"])
    assert len(a) == 2998 and a.x.min() == 1
    assert a.groupby("x").role.nunique().max() == 1
    assert dict(zip(a.x, a.role)) == dict(zip(b.x, b.role))


def test_keep_all_gain_columns():
    x = np.tile(np.arange(100, dtype=np.float32)[:, None], (1, 5))
    y = np.arange(100) % 2
    cuts = Cuts(tuple(tuple(r - 0.5 for r in range(1, 8)) for _ in range(5)))
    fields = [
        dict(
            original={"teacher_ranks": list(range(1, 8))},
            candidates=[[r, 100 - r, r, -r, r % 4] for r in range(1, 30)],
        )
        for _ in range(5)
    ]
    plans, ranks = u.extend(x, y, {"label": cuts, "gain": cuts}, fields)
    assert ranks["union"][0] == [27, 28, 29]
    assert ranks["next"][2] == [8, 9]
    for arm in (*u.EXT, "direct", "pad"):
        out = plans[arm].encode(x)
        assert out.shape == (100, 53)
        np.testing.assert_array_equal(out[:, :40], cuts.encode(x))
        if arm == "pad":
            assert not out[:, 40:].any()
        else:
            assert np.all(out[:, 40:].sum(0) > 0)
            assert tuple(map(len, ranks[arm])) == u.EXTRA
    with pytest.raises(ValueError):
        u.label_positions(np.ones(12), np.arange(12) % 2, set(), 2)


def test_locked_screen():
    metrics = [
        dict(arm=a, seed=i, passes=True, cpu_single_diff=0, attacks=2000, tp=900 + 10 * (a == "union"))
        for i in u.SEEDS
        for a in u.ARMS
    ]
    counts = [dict(seed=i, recon_n=100, other_n=1900, recon_delta=0, other_delta=10) for i in u.SEEDS]
    assert u.screen(metrics, counts, True)["advance"]
    assert not u.screen(metrics, counts, False)["advance"]
    counts[0]["recon_delta"] = -1
    assert not u.screen(metrics, counts, True)["advance"]
    counts[0]["recon_delta"] = 0
    metrics[0]["tp"] += 1
    assert not u.screen(metrics, counts, True)["advance"]
    metrics[0]["tp"] -= 1
    metrics[1]["passes"] = False
    assert not u.screen(metrics, counts, True)["advance"]
    with pytest.raises(ValueError):
        u.screen(metrics[:-1], counts, True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="lab CUDA required")
def test_lab_matrix_and_reload(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "EPOCHS", 1)
    monkeypatch.setattr(s, "timed", lambda predict, raw: ([1, 2], 1.0))
    rng = np.random.default_rng(37)
    x = rng.normal(size=(8192, 5))
    frame = pd.DataFrame(x, columns=s.FIELDS["five"])
    frame["label"] = (x.sum(1) + rng.normal(scale=0.4, size=len(x)) > 0).astype(int)
    frame["role"] = np.repeat(["F", "V", "C", "E"], [6144, 512, 512, 1024])
    frame["attack_cat"] = np.where(frame.label, np.where(x[:, 0] > 0, "Reconnaissance", "example"), "Normal")
    frame["sample_id"] = frame["feature_hash"] = np.arange(len(x)).astype(str)
    u.study(s, frame, tmp_path, SimpleNamespace(stage=""))
    assert len(pd.read_csv(tmp_path / "metrics.csv")) == 31
    assert len(json.loads((tmp_path / "screen.json").read_text())["comparisons"]) == 9
    for arm in u.ARMS:
        path = tmp_path / "stages" / ("five-17-" + arm)
        model, stats = s.restore(path)
        assert model["width"] == {"log": 5, "gain": 40, "width39": 40}.get(arm, 53)
        if arm == "width39":
            assert tuple(model["hidden"]) == (39, 16)
        with np.load(path / "trace.npz") as data:
            np.testing.assert_array_equal(s.predictor(model)(x) > stats["cut"], data["alarm"])

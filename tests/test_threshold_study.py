"""Laboratory synthetic controls. Does not import archived data."""

import json
import zipfile
import numpy as np
import pytest
import torch
from workflows import threshold_study as s


def test_normal_only_strict_boundary():
    y = np.r_[np.zeros(250), 1, 0, 1, 0]
    role = np.array(["C"] * 251 + ["E"] * 3)
    score = np.r_[np.zeros(247), 0.4, 0.4, 0.5, 99.0, 0.4, 0.6, 0.7]
    pred, m = s.decision(score, y, role)
    assert (m["cut"], m["cal_fp"], m["fp"], m["tp"]) == (0.4, 1, 1, 1)
    assert not m["passes"] and not pred[-3]
    score[-2:] = 1000
    assert s.decision(score, y, role)[1]["cut"] == 0.4
    assert s.roles(["a", "a"])[0] == s.roles(["a", "a"])[1]


def test_pair_accounting():
    a = np.array([True, False, True, False])
    b = np.array([False, True, True, False])
    rows = list(s.compare("m", "r", a, b, np.ones(4), np.array(["E"] * 4), np.array(["attack"] * 4)))
    assert len(rows) == 2
    assert all(rows[0][k] == 1 for k in ["both", "neither", "gain", "lost"])


def test_stage_integrity_and_bundle(tmp_path):
    stage = tmp_path / "trial"
    s.save_stage(stage, {"cut": 1.0}, {}, np.ones(3), np.zeros(3, bool), [2], [])
    assert s.restore(stage)[0]["cut"] == 1.0
    s.bundle(tmp_path)
    s.bundle(tmp_path)
    with zipfile.ZipFile(tmp_path / "threshold-transfer-results.zip") as z:
        assert len(json.loads(z.read("manifest.json"))) == 5
        assert z.testzip() is None
    (stage / "history.json").write_text("changed")
    with pytest.raises(ValueError, match="Damaged"):
        s.restore(stage)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="lab GPU required")
def test_fit_deploy_resume_and_matched_initialization(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "EPOCHS", 2)
    rng = np.random.default_rng(5)
    x = rng.normal(size=(768, 8))
    y = (x[:, 0] > 0).astype(int)
    role = np.repeat(["F", "V", "C", "E"], [384, 128, 128, 128])
    prep = s.preprocessor(x, role == "F", False)

    class Log:
        stage = ""

    def run(arm, cuts=None, soft=None):
        return s.run_stage(tmp_path, "eight-17-" + arm, arm, 17, x, prep, cuts, y, role, soft, Log())

    hgb, _, _ = run("hgb")
    z = s.normalize(x[role == "F"], prep)
    candidates, _ = s.plans(z, y[role == "F"], s.hgb_nodes(hgb["tree"]))
    for arm in ("raw", "teacher", "matched", "kd"):
        q = hgb["tree"].predict_proba(z)[:, 1] if arm == "kd" else None
        model, stats, alarm = run(arm, candidates.get(arm), q)
        restored, metrics, again = run(arm, candidates.get(arm), q)
        assert stats == metrics and np.array_equal(alarm, again)
        assert np.array_equal(alarm, s.predictor(restored)(x) > model["cut"])
    assert run("rf")[1]["device"] == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="lab GPU required")
def test_all_views_and_pair_tables(tmp_path, monkeypatch):
    import pandas as pd

    monkeypatch.setattr(s, "EPOCHS", 1)
    monkeypatch.setattr(s, "SEEDS", (17,))
    monkeypatch.setattr(s, "timed", lambda predict, raw: ([1, 2], 1.0))
    rng = np.random.default_rng(43)
    data = pd.DataFrame(rng.normal(size=(512, len(s.FEATURES))), columns=s.FEATURES)
    for name in ("proto", "state", "service"):
        data[name] = np.where(data[name] > 0, "a", "b")
    data["label"] = (data.dur > 0).astype(int)
    data["role"] = np.repeat(["F", "V", "C", "E"], [320, 64, 64, 64])
    data["attack_cat"] = np.where(data.label == 1, "demo", "Normal")
    data["sample_id"] = data["feature_hash"] = np.arange(len(data)).astype(str)

    class Log:
        stage = ""

    s.study(data, tmp_path, Log())
    metrics = pd.read_csv(tmp_path / "metrics.csv")
    assert metrics.name.nunique() == 23 and len(metrics) == 23
    assert set(pd.read_csv(tmp_path / "comparisons.csv").reference) == set((*s.TREES, *s.ARMS)) - {"teacher"}
    assert len(list((tmp_path / "stages").glob("*/done.json"))) == 23

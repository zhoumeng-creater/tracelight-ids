"""Synthetic checks for the laboratory only."""

import io
import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from workflows import mean48 as m, threshold_study as s
from workflows.union48 import partition


def test_assignment():
    x = np.repeat(np.arange(500, dtype=float), 2)
    x[:2] = np.nan
    x[2:4] = [-0.0, 0.0]
    data = pd.DataFrame(
        dict(x=x, feature_hash=np.repeat(np.arange(500), 2), label=np.arange(len(x)) % 2, role="F")
    )
    idx, rr = m.rotations(x[:, None])
    assert np.array_equal(rr[4], partition(data, ["x"]).role)
    assert np.array_equal(rr[:, ::2], rr[:, 1::2])
    assert np.all((rr == "E").sum(0) == 1)
    for k in m.ROUNDS:
        assert np.array_equal(rr[k] == "E", idx // 2 == k)
        assert set(rr[k]) == set("FVCE")


def test_class_equal():
    y = np.array([0, 0, 0, 1, 1])
    v = np.array([1.0, 2.0, 3.0, 4.0, 6.0])
    assert v @ m.class_weights(y) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        m.class_weights(np.ones(8))


def matrix():
    return pd.DataFrame(
        [
            dict(
                round=k,
                seed=i,
                arm=arm,
                tp=4000 + 50 * (arm == "mean48"),
                rank_tp=4100,
                passes=True,
                cpu_single_diff=0,
                attacks=10000,
                normal=1000,
                recon=500,
            )
            for k in m.ROUNDS
            for i in m.SEEDS
            for arm in m.ARMS
        ]
    )


def test_screen():
    frame = matrix()
    assert m.screen(frame)["advance"]
    frame.loc[0, "tp"] += 1
    assert not m.screen(frame)["advance"]
    for mask, key, value in [
        (frame.arm == "gain", "recon", 501),
        (frame.arm == "next", "passes", False),
        (frame.arm == "mean48", "cpu_single_diff", 1),
        ((frame.arm == "mean48") & (frame["round"] < 2), "tp", 4000),
        ((frame.arm == "mean48") & (frame.seed != 17), "tp", 4000),
    ]:
        changed = matrix()
        changed.loc[changed.arm == "mean48", "tp"] = 4300
        changed.loc[mask, key] = value
        assert not m.screen(changed)["advance"]
    with pytest.raises(ValueError):
        m.screen(frame.iloc[:-1])


def fixture():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(8192, 5))
    data = pd.DataFrame(x, columns=s.FIELDS["five"])
    data["label"] = (x.sum(1) + rng.normal(size=len(x)) > 0).astype(int)
    data["sample_id"] = data["feature_hash"] = np.arange(len(x)).astype(str)
    data["attack_cat"] = np.where(data.label, "Reconnaissance", "Normal")
    data["role"] = m.rotations(x)[1][4]
    return data, x


def test_replay(tmp_path, monkeypatch):
    data, raw = fixture()
    fit = data.role.eq("F").to_numpy()
    x = s.normalize(raw, s.preprocessor(raw, fit, True))
    y = data.label.to_numpy()
    codes, plan, _, _ = m.select(x[fit], y[fit], m.teacher().fit(x[fit], y[fit]))
    enc = codes["mean48"].encode(x)
    np.testing.assert_array_equal(enc[:, :40], codes["gain"].encode(x))
    assert enc.shape == (8192, 53)
    assert tuple(map(len, plan["extension"]["mean48"])) == m.EXTRA
    base = enc[:, :40].reshape(len(x), 5, 8)[:, :, 1:].reshape(len(x), 35)
    source = tmp_path / "synthetic.zip"
    for corrupt in [False, True]:
        bits = enc[:, 40:].astype(np.uint8)
        if corrupt:
            bits[0, 0] ^= 1
        buf = io.BytesIO()
        np.savez_compressed(
            buf, gain35=np.packbits(base.astype(np.uint8), axis=1), permuted=np.packbits(bits, axis=1)
        )
        with zipfile.ZipFile(source, "w") as z:
            z.writestr("identity.parquet", data[["sample_id", "role"]].to_parquet(index=False))
            z.writestr(
                "selection.json", json.dumps(dict(extension=dict(permuted=plan["extension"]["mean48"])))
            )
            z.writestr("added.npz", buf.getvalue())
        monkeypatch.setattr(m, "SOURCE", s.sha(source))
        if corrupt:
            with pytest.raises(ValueError, match="encoding drift"):
                m.replay(s, data, raw, source)
        else:
            assert m.replay(s, data, raw, source)["matched_bits"] == 48 * len(data)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="lab GPU only")
def test_matrix_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "EPOCHS", 1)
    monkeypatch.setattr(s, "timed", lambda predict, raw: ([1, 2], 1.0))
    monkeypatch.setattr(m, "replay", lambda *args: dict(synthetic=True))
    monkeypatch.setattr(m, "ROUNDS", range(1))
    data, _ = fixture()
    log = SimpleNamespace(stage="")
    m.study(s, data, tmp_path, log, None)
    table = pd.read_csv(tmp_path / "metrics.csv")
    assert len(table) == 23
    assert table.arm.nunique() == 9
    m.study(s, data, tmp_path, log, None)
    pd.testing.assert_frame_equal(table, pd.read_csv(tmp_path / "metrics.csv"))

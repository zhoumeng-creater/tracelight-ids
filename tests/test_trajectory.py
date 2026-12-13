"""Synthetic laboratory checks for the frozen trajectory study."""

from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import torch
from workflows import trajectory as t


def sample():
    rng = np.random.default_rng(223)
    x = rng.uniform(0, 5, (800, 5))
    frame = pd.DataFrame(x, columns=t.st.FIELDS["five"])
    frame["smean"] = np.round(10 * x[:, 1])
    frame["proto"] = np.where(x[:, 0] > 2, "a", "b")
    frame["role"] = t.rotations(x)[1][4]
    frame["sample_id"] = np.arange(len(x))
    frame["feature_hash"] = frame.sample_id.astype(str)
    frame["label"] = (x[:, 3] + rng.normal(size=len(x)) > 2.5).astype(int)
    frame["attack_cat"] = np.where(frame.label == 1, "Generic", "Normal")
    return frame


def test_unknown_protocol_and_fit_only():
    d = sample()
    raw, fields = t.raw_view(d, "seven")
    f = np.arange(len(d)) < 700
    raw[~f, -1] = "new"
    p = t.prep(raw, f, fields)
    z = t.encode(raw, p)
    assert z.shape == (800, 8) and z.dtype == np.float32
    assert not z[~f, 6:].any() and (z[f, 6:].sum(axis=1) == 1).all()
    raw[~f, 0] = 1e9
    np.testing.assert_array_equal(z[f], t.encode(raw, t.prep(raw, f, fields))[f])


def test_leaf_mass_and_prefix():
    net = t.Student(6, 6)
    x = torch.randn(12, 6)
    prob = net.paths(x)
    assert prob.shape == (12, 32, 16)
    torch.testing.assert_close(prob.sum(2), torch.ones(12, 32))
    with torch.no_grad():
        net.leaves.fill_(1)
    torch.testing.assert_close(net(x), torch.tensor([[8.0, 16.0, 24.0, 32.0]]).repeat(12, 1))


def test_supervision():
    inner = np.arange(800) % 4
    y = np.arange(800) // 4 % 2
    order = t.permutation(y, inner, 17)
    assert np.array_equal(np.sort(order), np.arange(800)) and (order != np.arange(800)).any()
    assert np.array_equal(inner[order], inner) and np.array_equal(y[order], y)
    x = torch.randn(9, 4, requires_grad=True)
    w = torch.linspace(0.5, 1, 9)
    label = torch.arange(9).float() % 2
    q = torch.rand_like(x)
    for arm in t.EXTRA:
        loss = t.objective(x, label, w, arm, q)
        grad = torch.autograd.grad(loss, x)[0]
        assert torch.isfinite(grad).all()
        assert bool(grad[:, :3].abs().sum() > 0) == (arm != "final")
    repeated = q[:, -1:].expand_as(q)
    torch.testing.assert_close(
        t.objective(x, label, w, "repeat", q), t.objective(x, label, w, "trajectory", repeated)
    )


def test_gate():
    rows = []
    for h in range(4):
        for arm in ("hgb", *t.ARMS, "label", "gain", *t.EXTRA):
            for seed in (17,) if arm == "hgb" else t.st.SEEDS:
                value = 101 if arm == "trajectory" else 100
                cost = 10 if arm == "hgb" else 1
                rows.append(
                    dict(
                        fold=h,
                        seed=seed,
                        arm=arm,
                        view="seven",
                        tp=value,
                        attacks=200,
                        rank_tp=value,
                        passes=True,
                        cpu_single_diff=0,
                        p95_ms=cost,
                        deploy_bytes=cost,
                    )
                )
    frame = pd.DataFrame(rows)
    assert t.screen(frame)["advance"]
    frame.loc[frame.arm == "repeat", "rank_tp"] = 101
    assert not t.screen(frame)["advance"]
    frame.loc[frame.arm == "repeat", "rank_tp"] = 100
    frame.loc[frame.arm == "forest", "passes"] = False
    assert not t.screen(frame)["advance"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="laboratory GPU required")
def test_matrix_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(t.st, "EPOCHS", 1)
    monkeypatch.setattr(t.st, "SEEDS", (17,))
    monkeypatch.setattr(t.st, "timed", lambda predict, rows: ([1, 2, 3], 1.0))
    original = t.tree

    def short(arm):
        model = original(arm)
        if arm == "rf":
            model.set_params(n_estimators=2)
        return model

    monkeypatch.setattr(t, "tree", short)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    data = sample()
    t.study(data, tmp_path, SimpleNamespace())
    metrics = pd.read_csv(tmp_path / "metrics.csv")
    assert len(metrics) == 84 and (tmp_path / "screen.json").is_file()
    path = tmp_path / "round0" / "seven-trajectory-17"
    before = t.st.sha(path / "trace.npz")
    t.study(data, tmp_path, SimpleNamespace())
    assert before == t.st.sha(path / "trace.npz")
    pkg, _ = t.st.restore(path)
    raw, _ = t.raw_view(data, "seven")
    with np.load(path / "trace.npz", allow_pickle=False) as arr:
        np.testing.assert_allclose(t.predictor(pkg)(raw), arr["scores"], atol=1e-6)

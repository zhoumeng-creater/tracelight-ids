"""Run only on the laboratory machine before processing the historical days."""

import numpy as np

from workflows.context_transfer.core import compare, compressed, replay


def test_window_excludes_ties_and_separates_pairs():
    pair = np.array([1, 1, 1, 2, 1, 1, 1])
    port = np.array([7, 8, 7, 3, 7, 7, 8])
    end = np.array([0, 0, 1, 1, 60, 61, 62])
    count, _ = replay(pair, port, end, window=60)
    assert count.tolist() == [0, 0, 2, 0, 2, 1, 1]


def test_against_independent_unsorted_history():
    rng = np.random.default_rng(17)
    pair, port, end = (rng.integers(0, upper, 250) for upper in (6, 15, 200))
    for lag in (0, 1, 15, 59):
        expected = [
            len(set(port[(pair == p) & (end >= t - 60) & (end < t - lag)])) for p, t in zip(pair, end)
        ]
        assert replay(pair, port, end, lag=lag, window=60)[0].tolist() == expected


def test_pulses_and_paired_counts():
    assert compressed(
        np.array([0, 1, 356, 357, 835, 836, 11242, 11243, 11446, 11447, 11554, 11555])
    ).tolist() == [False, True, True, False, False, True, True, False, False, True, True, False]
    b = np.array([0, 1, 0, 1, 1], bool)
    row = compare(b, ~b, np.array([1, 1, 0, 0, 0], bool), np.array([0, 0, 1, 1, 0], bool))
    assert row["gain"] == row["lost"] == row["new_fp"] == row["removed_fp"] == row["other_lost"] == 1
    assert not row["pass_limit"]


def test_zeek_packet_groups():
    from workflows.context_transfer.coverage import count_rows

    header = "#fields\tproto\torig_pkts\tresp_pkts\tlabel   detailedlabel\n"
    counter = count_rows(
        [
            header,
            "tcp\t1\t0\tMalicious   Scan\n",
            "udp\t1\t1\tBackground   -\n",
            "tcp\t-\t0\tBenign   -\n",
            "tcp\t2\t0\tMalicious   Scan\n",
        ]
    )
    assert counter["tcp", "Malicious", "Scan", "single"] == 1
    assert counter["tcp", "Malicious", "Scan", "multiple_one_way"] == 1
    assert counter["udp", "Background", "-", "multiple_two_way"] == 1
    assert counter["tcp", "Benign", "-", "unknown"] == 1


def test_residual_budget_honors_ties_and_spent_budget():
    from workflows.context_transfer.core import residual_curve

    normal = np.arange(103) < 100
    scan = ~normal
    area = np.ones_like(scan)
    base = np.zeros_like(scan)
    scores = np.zeros(103)
    scores[[0, 1, 101]] = 0.8
    scores[100] = 0.9
    row = residual_curve(scores, base, scan, normal, area)
    assert (row["gain"], row["added_fp"], row["next_block_scan"], row["next_block_fp"]) == (1, 0, 1, 2)
    base[0] = True
    assert residual_curve(scores, base, scan, normal, area)["gain"] == 1
    base[1] = True
    assert residual_curve(scores, base, scan, normal, area)["gain"] is None
    base[:] = False
    area[0] = False
    assert residual_curve(scores, base, scan, normal, area)["gain"] == 2


def test_teacher_blind_pairs_and_strata():
    from workflows.context_transfer.paired import pairing, targets

    y = np.tile([0, 1, 0, 1, -1], 8)
    p = np.repeat([0.1, 0.2], 20)
    rows, permutation, i, j = pairing(y, p, 29)
    assert (y[rows] >= 0).all() and (i != j).all()
    assert np.array_equal(np.sort(permutation), np.arange(len(rows)))
    assert np.array_equal(y[rows], y[rows[permutation]])
    assert np.array_equal(p[rows], p[rows[permutation]])
    assert np.all(p[rows[i]] == p[rows[j]])
    q = np.linspace(0, 1, len(rows))
    np.testing.assert_allclose(targets(q, i, j) + targets(q, j, i), 1.0)
    np.testing.assert_allclose(targets(np.ones_like(q), i, j), 0.5)


def test_gradient_cancellation_on_identical_inputs():
    from workflows.context_transfer.paired import pooled_difference

    x = np.array([[1], [0], [1], [0]])
    r = pooled_difference(x, np.array([0, 2]), np.array([1, 3]), np.array([0.9, 0.1]), np.array([0.1, 0.9]))
    assert r["pair_l1"] > 0 and r["row_l1"] > 0 and r["input_l1"] == 0


def test_frozen_signal_does_not_update_model(tmp_path):
    import pandas as pd
    import torch
    from workflows.context_transfer.paired import diagnose

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.ReLU(), torch.nn.Linear(4, 1)).eval()
    before = [p.detach().clone() for p in model.parameters()]
    data = pd.DataFrame(
        dict(
            scan=[True, False] * 8,
            normal=[False, True] * 8,
            student17=[0.61] * 16,
            teacher=np.linspace(0, 1, 16),
        )
    )
    x = np.random.default_rng(29).normal(size=(16, 2)).astype("float32")
    summary = diagnose(model, x, data, 17, tmp_path)
    assert summary["status"] == "diagnostic_only" and summary["c_minus_d_norm"] > 0
    for old, new in zip(before, model.parameters()):
        assert torch.equal(old, new) and new.grad is None
    data["teacher"] = 0.3
    assert diagnose(model, x, data, 17, tmp_path)["c_minus_d_norm"] == 0

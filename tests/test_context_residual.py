"""Synthetic checks for the lab supplementary reader, run on the lab machine only."""

import numpy as np
import pandas as pd
import pytest
from workflows.context_transfer.residual import MODELS, summarize, threshold, clock_features, concentration


def sample():
    frame = pd.DataFrame(
        dict(
            normal=[False, True, True, False, False, False],
            scan=[True, False, False, True, True, False],
            label=["scan", "BENIGN", "x - Attempted", "scan", "scan", "other"],
            tcp_0=[False, False, False, True, False, False],
            gate=[False, False, False, False, True, False],
        )
    )
    for name, flag in zip(MODELS, [8, 4, 2, 1]):
        frame[name + "_alarm"] = (np.array([8, 9, 1, 8, 8, 4]) & flag) != 0
        frame[name] = frame[name + "_alarm"].astype(float)
    return frame


def test_shared_budget_boundary():
    v = np.array([0.1, 0.2, 0.2, 0.3])
    assert threshold(v, 2) == 0.2
    assert (v > threshold(v, 2)).sum() == 1
    assert (v > threshold(v, 0)).sum() == 0
    with pytest.raises(ValueError):
        threshold(v, -1)


def test_excludes_gate_and_already_covered_and_preserves_other_attacks():
    for cuts in (None, dict.fromkeys(MODELS, 0.5)):
        groups, rows = summarize(sample(), "x", "test", cuts)
        assert len(groups) == 64 and sum(g[-1] for g in groups) == 4
        assert ("x", "test", "scan", "1000", 1) in groups
        assert rows[0]["scan_tp"] == 1 and rows[1]["scan_tp"] == 2
        assert rows[1]["exclusive_scan"] == 1 and rows[1]["fp"] == 1
        assert rows[1]["exclusive_benign"] == 0
        assert rows[2]["other_hits"] == 1
        assert rows[-1]["attempted_fp"] == 1 and rows[-1]["benign_fp"] == 1


def test_source_index_survives_reordered_clock_rows(tmp_path):
    frame = sample()
    clock = pd.DataFrame(
        {"pair": [2, 2, 3], "Dst Port": [400, 401, 402], "end": [200, 100, 300], "prior_ports": [2, 0, 1]},
        index=[3, 0, 4],
    )
    clock.to_parquet(tmp_path / "tcp_clocks.parquet", index=True)
    summary = concentration(tmp_path, frame, "x", dict.fromkeys(MODELS, 0.5))
    scan = next(i for i in summary if i["family"] == "scan")
    assert scan["code"] == "1000" and scan["rows"] == scan["zero_history"] == 1
    clock.reset_index(drop=True).to_parquet(tmp_path / "tcp_clocks.parquet")
    with pytest.raises(ValueError):
        clock_features(tmp_path, frame)

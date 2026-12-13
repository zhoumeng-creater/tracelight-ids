"""Laboratory checks only. No external data or model access."""

import numpy as np
import pandas as pd
import pytest
from workflows.context_transfer import non_tcp as nt


def sample():
    x = pd.DataFrame(
        dict(
            proto=[17, 17, 17, 1, 1],
            nf=[4, 4, 4, 4, 1],
            nb=[0] * 5,
            bf=[1200] * 5,
            bb=[0] * 5,
            mf=[300] * 5,
            mb=[0] * 5,
            code=[8, 0, 8, 8, 0],
            family=["scan", "scan", "normal", "scan", "normal"],
            src=["a", "a", "b", "b", "c"],
            dst=["b"] * 5,
            pair=[1, 1, 2, 2, 3],
            port=[1] * 5,
            minute=[1, 1, 2, 3, 3],
        )
    )
    x["teacher"] = [0.8, 0.1, 0.9, 0.8, 0.2]
    for m in nt.MODELS[1:]:
        x[m] = [0.1, 0.2, 0.3, 0.2, 0.2]
    return x


def test_support_distinguishes_protocol_and_lengths():
    x = sample()
    rows = nt.supports(x, "d", x[x.proto == 17])
    assert len(rows) == 3
    a = next(r for r in rows if r.get("proto") == 17)
    assert (a["scans"], a["teacher"], a["normal_fp"], a["train_scan"]) == (2, 1, 1, 2)
    b = next(r for r in rows if r.get("proto") == 1)
    assert b["train_scan"] == 0 and b["normal"] == 0
    c = next(r for r in rows if r["view"] == "student_lengths")
    assert (c["scans"], c["normal"], c["teacher"]) == (3, 2, 2)
    assert all(r["train_scan"] is None for r in nt.supports(x, "d", None))
    assert all("src" not in r and "port" not in r for r in nt.summaries(x, "d"))


def test_protocol_cost_is_not_global_room():
    rows = nt.ranks(sample(), "d")
    assert len(rows) == 12
    by = {(r["proto"], r["view"]): r for r in rows}
    assert by[1, "student17"]["threshold_hits"] == 0
    assert by[17, "student17"]["threshold_hits"] == 2
    assert by["all", "teacher"]["actual_hits"] == 2
    assert by["all", "teacher"]["threshold_hits"] == 2


def test_cache_alignment(monkeypatch, tmp_path):
    x = sample()
    a = x[nt.MODELS].copy()
    a["label"] = ["scan", "scan", "BENIGN", "scan", "BENIGN"]
    a["scan"] = x.family == "scan"
    a["normal"] = ~a.scan
    a["gate"] = a["tcp_0"] = False
    day = nt.DAYS[0]
    (tmp_path / day).mkdir()
    a.to_parquet(tmp_path / day / "evidence.parquet", index=False)
    raw = x[nt.SHAPE].rename(columns={v: k for k, v in nt.FIELDS.items()})
    raw["Timestamp"] = "2018-02-28 11:22:33"
    raw["Src IP"], raw["Dst IP"], raw["Dst Port"] = x.src, x.dst, x.port
    raw["Label"] = a.label
    raw["Attempted Category"] = -1
    monkeypatch.setattr(nt, "clock_features", lambda *args: pd.DataFrame(index=np.array([], dtype=int)))
    monkeypatch.setattr(
        nt,
        "member_blocks",
        lambda *args, **kw: [
            raw.iloc[:2].to_csv(index=False).encode(),
            raw.iloc[2:].to_csv(index=False).encode(),
        ],
    )
    monkeypatch.setitem(nt.EXPECTED, day, (3, 2, 1))
    args = (tmp_path, tmp_path, day, {"full_read_rows": 5}, dict.fromkeys(nt.MODELS, 0.5))
    got, _ = nt.read_opened(*args)
    assert got.code.tolist() == x.code.tolist()
    raw.loc[1, "Protocol"] = 6
    with pytest.raises(ValueError, match="Source row"):
        nt.read_opened(*args)


def test_first_day_only_and_tie_block(monkeypatch):
    x = sample()
    monkeypatch.setitem(nt.EXPECTED, nt.DAYS[0], (3, 2, 1))
    first, cuts = nt.frozen_non_tcp(x, nt.DAYS[0])
    assert first[0]["hits"] == 2 and first[0]["fp"] == 1
    assert first[1]["hits"] == 0
    x.loc[4, "teacher"] = 0.95
    later, same = nt.frozen_non_tcp(x, nt.DAYS[1], cuts)
    assert same == cuts and later[0]["fp"] == 2
    with pytest.raises(ValueError):
        nt.frozen_non_tcp(x, nt.DAYS[1])

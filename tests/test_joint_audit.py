"""Synthetic checks for the lab. No model or dataset required."""

import numpy as np
import pandas as pd
import pytest

from workflows.joint_audit import ARMS, SEEDS, joint, line, screen, read_archive


def test_strict_and_equal_values():
    assert line(np.arange(3805)) == 3774
    v = np.arange(7) < 3
    c = np.arange(7) == 3
    a = np.array([1, 1, 3, 1, 1, 2, 0])
    b = np.array([5, 6, 8, 5, 5, 0, 6])
    _, alarm, cut, limits = joint([a, b], v, c)
    assert limits == [1, 5] and cut == 0
    assert alarm[4:].tolist() == [False, True, True]
    _, alarm, _, limits = joint([a], v, np.arange(7) == 5)
    assert limits == [3] and not alarm.any()
    with pytest.raises(ValueError):
        joint([a], v, v)


def test_saturated_rank_and_no_e_leakage():
    v = np.arange(5) < 2
    c = np.arange(5) == 2
    for tail in (0, 12345):
        x = np.array([1, 2, 3, tail, tail])
        _, alarm, cut, limits = joint([x], v, c)
        assert cut == 2 and limits == [None] and not alarm.any()


def test_compilation_with_ties():
    rng = np.random.default_rng(17)
    v = np.arange(1900) < 500
    c = (~v) & (np.arange(1900) < 1500)
    a, b = rng.integers(0, 1000, (2, 1900))
    risk, alarm, k, limits = joint([a, b], v, c)
    expected = np.maximum(*[(s[v, None] < s).sum(0) for s in (a, b)])
    assert np.array_equal(expected, risk)
    assert k == sorted(expected[c], reverse=True)[8] and alarm[c].sum() <= 8
    assert np.array_equal(joint([b, a], v, c)[1], alarm)


def test_screen():
    records = []
    for i, seed in enumerate(SEEDS):
        for arm in ARMS:
            for off in ["original", "single", "1", "2"] if arm == "gain" else ["0", "1", "2"]:
                records.append(
                    dict(
                        arm=arm,
                        offset=off,
                        seed=seed,
                        second=SEEDS[(i + int(off if off.isdigit() else 0)) % 3],
                        fp=84,
                        c_fp=30,
                        tp=1000 + 100 * (arm == "edge"),
                        rank84=1200,
                    )
                )
    rows = pd.DataFrame(records)
    assert screen(rows)["advance"]
    with pytest.raises(ValueError):
        screen(rows.iloc[:-1])
    for mask, col, val in [
        (rows.offset == "original", "tp", 1011),
        ((rows.arm == "gain") & (rows.offset == "1"), "tp", 1011),
        ((rows.arm == "edge") & (rows.offset == "2"), "fp", 85),
        ((rows.arm == "edge") & (rows.offset != "0"), "tp", 900),
        ((rows.arm == "label") & (rows.offset == "0"), "c_fp", 31),
    ]:
        changed = rows.copy()
        changed.loc[mask, col] = val
        assert not screen(changed)["advance"]


def test_reject_other_archive(tmp_path):
    z = tmp_path / "other.zip"
    z.write_bytes(b"other")
    with pytest.raises(ValueError, match="wrong Edge35"):
        read_archive(z)


def test_direct_controls_are_complete_and_balanced():
    from workflows.joint_audit import direct_pairs, compare_direct

    pairs = list(direct_pairs())
    assert len(set(pairs)) == len(pairs) == 66
    assert all(a != b and not {a[0], b[0]} & {"edge", "gain", "permuted", "marginal"} for a, b in pairs)
    direct = pd.DataFrame(
        [
            dict(left=a, seed=i, right=b, second=j, c_fp=30, fp=84, tp=1000, rank84=1100)
            for (a, i), (b, j) in pairs
        ]
    )
    rows = pd.DataFrame(dict(arm=["edge"] * 9, tp=[1090] * 9, rank84=[1200] * 9))
    result = compare_direct(rows, direct)
    assert len(result) == 10 and sum(x["equal_width"] for x in result.values()) == 6
    assert all(x["delta_nine"] == 810 and x["clears_half_point"] for x in result.values())
    rows.loc[0, "tp"] -= 4
    assert compare_direct(rows, direct)["label+label"]["clears_half_point"]
    rows.loc[0, "tp"] -= 1
    assert not compare_direct(rows, direct)["label+label"]["clears_half_point"]
    with pytest.raises(ValueError):
        compare_direct(rows, direct.iloc[:-1])
    rows.loc[0, "tp"] += 5
    direct.loc[0, "fp"] = 85
    assert not compare_direct(rows, direct)["continuous+continuous"]["clears_half_point"]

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

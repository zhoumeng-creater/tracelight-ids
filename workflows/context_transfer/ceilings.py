"""Hindsight bounds on opened days only. Never return scores, rules or thresholds."""

import numpy as np


def min_cost(hits, costs):
    """Minimum normal alarms for at least k scans, taking each equivalence class once."""
    hits = np.asarray(hits, dtype=np.int64)
    costs = np.asarray(costs, dtype=np.int64)
    if hits.ndim != 1 or costs.shape != hits.shape or (hits <= 0).any() or (costs < 0).any():
        raise ValueError("Expected positive scan counts and nonnegative normal costs")
    inf = int(costs.sum()) + 1
    dp = np.full(int(hits.sum()) + 1, inf, dtype=np.int64)
    dp[0] = 0
    for h, c in zip(hits, costs):
        # Evaluate before assignment; never take a group twice.
        dp[h:] = np.minimum(dp[h:], dp[:-h] + c)
    return np.minimum.accumulate(dp[::-1])[::-1]


def bounds(day, view, hits, costs, rooms, prefixes=None):
    dp = min_cost(hits, costs)
    rows = []
    for policy, room in rooms.items():
        if room < 0:
            raise ValueError("Infeasible history budget")
        best = int(np.searchsorted(dp, room, side="right")) - 1
        row = dict(
            day=day,
            view=view,
            policy=policy,
            room=int(room),
            eligible_scans=len(dp) - 1,
            groups=len(hits),
            free_scans=int(np.asarray(hits)[np.asarray(costs) == 0].sum()),
            unrestricted_hits=best,
            min_fp=int(dp[best]),
            all_fp=int(dp[-1]),
            next_min_fp=int(dp[best + 1]) if best + 1 < len(dp) else None,
            threshold_hits=None,
            threshold_fp=None,
        )
        if prefixes is not None:
            # Levels are descending. Prefix cost includes all normal-only levels above each cut.
            n = int(np.searchsorted(prefixes, room, side="right"))
            row.update(threshold_hits=int(hits[:n].sum()), threshold_fp=int(prefixes[n - 1]) if n else 0)
            if row["threshold_hits"] > best:
                raise ValueError("Prefix exceeds arbitrary group selection")
        rows.append(row)
    return rows


def score_bounds(day, name, positive, negative, rooms):
    """Exact published score equality. No rounding or binning."""
    if not np.isfinite(positive).all() or not np.isfinite(negative).all():
        raise ValueError("Nonfinite score")
    levels, hits = np.unique(positive, return_counts=True)
    normal = np.sort(negative)
    lo = np.searchsorted(normal, levels, side="left")
    hi = np.searchsorted(normal, levels, side="right")
    return bounds(day, name, hits[::-1], (hi - lo)[::-1], rooms, len(normal) - lo[::-1])

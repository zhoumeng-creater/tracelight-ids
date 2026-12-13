"""Training-partition-only breakpoint plans. No experiment runner or data access."""

from dataclasses import dataclass

import numpy as np

SLOTS = 7


def matrix(x):
    x = np.asarray(x)
    if x.ndim != 2 or not all(x.shape) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Expected finite nonempty float32 matrix")
    return x


@dataclass(frozen=True)
class Cuts:
    # Each row is one feature's ordered thresholds. Unused channels are zero.
    values: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        if not self.values:
            raise ValueError("Empty schema")
        for row in self.values:
            a = np.asarray(row, dtype=np.float32)
            if len(a) > SLOTS or not np.isfinite(a).all() or (a[1:] <= a[:-1]).any():
                raise ValueError("Invalid breakpoints")

    def encode(self, x):
        x = matrix(x)
        if x.shape[1] != len(self.values):
            raise ValueError("Feature count mismatch")
        encoded = np.zeros((*x.shape, SLOTS + 1), dtype=np.float32)
        encoded[:, :, 0] = x
        for j, row in enumerate(self.values):
            if row:
                encoded[:, j, 1 : 1 + len(row)] = x[:, j, None] > np.asarray(row, dtype=np.float32)
        return encoded.reshape(len(x), -1)


def hgb_nodes(model):
    """sklearn 1.5.1 numerical binary HistGradientBoostingClassifier only."""
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier

    if sklearn.__version__ != "1.5.1" or not isinstance(model, HistGradientBoostingClassifier):
        raise ValueError("Expected pinned sklearn HGB classifier")
    if model.n_trees_per_iteration_ != 1 or not np.array_equal(model.classes_, [0, 1]):
        raise ValueError("Expected binary teacher")
    groups = [[] for _ in range(model.n_features_in_)]
    for iteration in model._predictors:
        for node in iteration[0].nodes:
            if node["is_leaf"]:
                continue
            if node["is_categorical"]:
                raise ValueError("Categorical splits not supported")
            cut, gain = float(node["num_threshold"]), float(node["gain"])
            if not np.isfinite(gain) or gain < 0 or np.isnan(cut):
                raise ValueError("Invalid fitted node")
            if np.isfinite(cut) and gain > 0:
                groups[int(node["feature_idx"])].append((cut, gain))
    return groups


def canonical(sorted_x, rank):
    left, right = map(float, (sorted_x[rank - 1], sorted_x[rank]))
    if not left < right:
        raise ValueError("Cannot split tied inputs")
    mid = (left + right) / 2
    cut = np.float32(mid)
    if float(cut) > mid:
        cut = np.nextafter(cut, np.float32(-np.inf))
    if not left <= float(cut) < right:
        raise ValueError("Threshold changed the training partition")
    return float(cut)


def near_quantiles(ranks, n):
    # One unused legal rank per requested quantile. Never split a tie.
    if len(ranks) <= SLOTS:
        return ranks.tolist()
    available = ranks.copy()
    picked = []
    for k in range(1, SLOTS + 1):
        j = int(np.argmin(abs(available * (SLOTS + 1) - n * k)))
        picked.append(int(available[j]))
        available = np.delete(available, j)
    return sorted(picked)


def substitute(ranks, selected, n):
    # Keep a breakpoint if its entire rank decile is already occupied.
    free = np.setdiff1d(ranks, selected)
    result = []
    for r in selected:
        pool = free[free * 10 // n == r * 10 // n]
        if len(pool):
            choice = int(pool[np.argmin(abs(pool - r))])
            free = free[free != choice]
            result.append(choice)
        else:
            result.append(r)
    return sorted(result)


def changed_rows(original, control, n):
    """Size of union of rows whose ordered indicator vector changed."""
    if len(original) != len(control):
        raise ValueError("Unequal controls")
    intervals = sorted((min(a, b), max(a, b)) for a, b in zip(original, control))
    end = changed = 0
    for left, right in intervals:
        if not 0 < left <= right < n:
            raise ValueError("Invalid rank")
        changed += max(0, right - max(left, end))
        end = max(end, right)
    return changed


def plans(x, y, nodes):
    """Pass only numeric fitting data and splits from a teacher fitted on those rows."""
    from sklearn.tree import DecisionTreeClassifier

    x = matrix(x)
    y = np.asarray(y)
    if y.shape != (len(x),) or not np.array_equal(np.unique(y), [0, 1]) or len(nodes) != x.shape[1]:
        raise ValueError("Binary labels and one node list per feature required")
    arms = {name: [] for name in ("continuous", "quantile", "label", "teacher", "matched")}
    audit = []
    for j, splits in enumerate(nodes):
        v = np.sort(x[:, j]).astype(np.float64)
        ranks = np.flatnonzero(v[:-1] != v[1:]) + 1
        gain = {}
        for cut, weight in splits:
            if not np.isfinite([cut, weight]).all() or weight <= 0:
                raise ValueError("Invalid split")
            pos = int(np.searchsorted(v, cut, side="right"))
            if 0 < pos < len(v):
                gain[pos] = gain.get(pos, 0.0) + float(weight)
        selected = sorted(sorted(gain, key=lambda r: (-gain[r], r))[:SLOTS])
        control = substitute(ranks, selected, len(v))
        tree = DecisionTreeClassifier(max_leaf_nodes=SLOTS + 1, random_state=0).fit(x[:, [j]], y).tree_
        cuts = tree.threshold[tree.children_left != -1]
        label = sorted(set(np.searchsorted(v, cuts, side="right").tolist()) - {0, len(v)})
        indices = dict(
            continuous=[],
            quantile=near_quantiles(ranks, len(v)),
            label=label,
            teacher=selected,
            matched=control,
        )
        for name, ix in indices.items():
            arms[name].append(tuple(canonical(v, r) for r in ix))
        audit.append(
            dict(
                feature=j,
                valid=len(ranks),
                teacher_ranks=selected,
                matched_ranks=control,
                replaced=len(set(selected) - set(control)),
                rows_changed=changed_rows(selected, control, len(v)),
                label_ranks=label,
                quantile_ranks=indices["quantile"],
            )
        )
    return {name: Cuts(tuple(values)) for name, values in arms.items()}, audit

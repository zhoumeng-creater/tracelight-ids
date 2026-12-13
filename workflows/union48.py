"""F-only development screen: keep all gain cuts, add 13, predict once."""

from dataclasses import dataclass
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from .edge_transfer import check, select
from .threshold_transfer import canonical, matrix

EXTRA = (3, 3, 2, 3, 2)
SEEDS = (17, 29, 43)
EXT = ("next", "permuted", "marginal", "local", "union")
ARMS = ("log", "gain", "width39", "pad", "direct", *EXT)


def partition(data, fields):
    part = data.loc[data.role == "F"].copy().reset_index(drop=True)
    x = part[fields].to_numpy(dtype=np.float64)
    check(not np.isinf(x).any(), "Infinite five-tuple")
    # Missing is a distinct grouping value. Only the fit partition estimates medians.
    x = np.where(np.isnan(x), np.inf, x)
    x = np.where(x == 0, 0.0, x)
    unique, inv = np.unique(x, axis=0, return_inverse=True)
    bucket = np.array(
        [
            int.from_bytes(hashlib.sha256(b"union48-v1/" + row.astype("<f8").tobytes()).digest()[:8], "big")
            % 10
            for row in unique
        ]
    )[inv.reshape(-1)]
    part["role"] = np.select([bucket < 6, bucket == 6, bucket == 7], ["F", "V", "C"], default="E")
    check(set(part.role) == set("FVCE") and part.groupby("role").label.nunique().min() == 2, "Missing class")
    check(part.groupby("feature_hash").role.nunique().max() == 1, "Feature leakage")
    return part


@dataclass(frozen=True)
class Expanded:
    base: object
    extra: tuple

    def encode(self, x):
        matrix(x)
        check(x.shape[1] == len(EXTRA), "Wrong field count")
        out = np.zeros((len(x), 53), dtype=np.float32)
        out[:, :40] = self.base.encode(x)
        if self.extra:
            check(tuple(map(len, self.extra)) == EXTRA, "Wrong extension")
            start = 40
            for j, row in enumerate(self.extra):
                out[:, start : start + len(row)] = x[:, j, None] > np.asarray(row, dtype=np.float32)
                start += len(row)
        return out


def label_positions(x, y, banned, k):
    # Restrict labels to the fit partition. Prefer univariate CART, break shortages
    # with the best remaining univariate Gini reductions, never duplicate a slot.
    order = np.argsort(x, kind="stable")
    v = x[order].astype(float)
    tree = DecisionTreeClassifier(max_leaf_nodes=8 + k, random_state=0).fit(x[:, None], y).tree_
    split = tree.threshold[tree.children_left != -1]
    ranked = list(dict.fromkeys(int(t) for t in np.searchsorted(v, split, side="right")))
    legal = np.flatnonzero(v[1:] != v[:-1]) + 1
    count = np.cumsum(y[order], dtype=float)
    left = count[legal - 1]
    score = left**2 / legal + (count[-1] - left) ** 2 / (len(x) - legal)
    ranked.extend(map(int, legal[np.argsort(-score, kind="stable")]))
    selected = []
    for t in ranked:
        if 0 < t < len(x) and t not in banned and t not in selected:
            selected.append(t)
        if len(selected) == k:
            return sorted(selected)
    raise ValueError("Insufficient distinct label ranks")


def extend(x, y, cuts, fields):
    check(len(fields) == len(EXTRA), "Fields")
    result = {"log": None, "gain": cuts["gain"], "width39": cuts["gain"], "pad": Expanded(cuts["gain"], ())}
    ranks = {name: [] for name in (*EXT, "direct")}
    for j, (field, k) in enumerate(zip(fields, EXTRA)):
        original = field["original"]["teacher_ranks"]
        remaining = [row for row in field["candidates"] if row[0] not in original]
        check(len(remaining) >= k, "Too few additional candidates")
        for arm, col in (("next", 1), ("union", 2), ("permuted", 3), ("marginal", 4)):
            ordered = sorted(remaining, key=lambda row: (-row[col], -row[1], row[0]))
            ranks[arm].append(sorted(int(row[0]) for row in ordered[:k]))
        ranks["local"].append(label_positions(x[:, j], y, original, k))
        order = np.sort(x[:, j].astype(float))
        banned = {int(np.searchsorted(order, t, side="right")) for t in cuts["label"].values[j]}
        ranks["direct"].append(label_positions(x[:, j], y, banned, k))
    columns = [np.sort(c.astype(float)) for c in x.T]
    for arm, positions in ranks.items():
        base = cuts["label" if arm == "direct" else "gain"]
        extra = tuple(tuple(canonical(v, r) for r in rr) for v, rr in zip(columns, positions))
        check(all(len(set(b + e)) == 7 + k for b, e, k in zip(base.values, extra, EXTRA)), "Duplicate cuts")
        result[arm] = Expanded(base, extra)
    return result, ranks


def screen(metrics, counts, distinct):
    by = {(m["arm"], m["seed"]): m for m in metrics if m["arm"] != "hgb"}
    check(len(by) == len(ARMS) * 3, "Incomplete matrix")
    n = by["gain", 17]["attacks"]
    check(n > 0 and all(m["attacks"] == n for m in by.values()), "Inconsistent cohorts")
    comparisons = {}
    for arm in ARMS[:-1]:
        delta = [by["union", i]["tp"] - by[arm, i]["tp"] for i in SEEDS]
        comparisons[arm] = dict(
            delta=delta, passed=bool(sum(delta) * 200 >= 3 * n and sum(v > 0 for v in delta) >= 2)
        )
    compliant = all(m["passes"] and not m["cpu_single_diff"] for m in by.values())
    enough = all(r["recon_n"] > 0 and r["other_n"] > 0 for r in counts) and len(counts) == 3
    protected = (
        enough and sum(r["recon_delta"] for r in counts) >= 0 and sum(r["other_delta"] for r in counts) > 0
    )
    return dict(
        development_only=True,
        comparisons=comparisons,
        compliant=compliant,
        protected=protected,
        distinct=distinct,
        advance=bool(compliant and protected and distinct and all(r["passed"] for r in comparisons.values())),
    )


def study(s, data, out, log):
    role = data.role.to_numpy()
    y = data.label.to_numpy(dtype=np.int64)
    family = data.attack_cat.to_numpy()
    raw = data[s.FIELDS["five"]].to_numpy(dtype=np.float64)
    f = role == "F"
    prep = s.preprocessor(raw, f, True)
    x = s.normalize(raw, prep)
    _, group = np.unique(x, axis=0, return_inverse=True)
    np.savez_compressed(out / "input_groups.npz", exact=group.reshape(-1))
    data[["sample_id", "feature_hash", "role", "label", "attack_cat"]].to_parquet(
        out / "identity.parquet", index=False
    )
    stages = out / "stages"
    stages.mkdir(exist_ok=True)
    tree, metric, _ = s.run_stage(stages, "five-17-hgb", "hgb", 17, raw, prep, None, y, role, None, log)
    metrics = [metric]
    with threadpool_limits(limits=6):
        cuts, plan, bucket, held = select(s, x[f], y[f], tree["tree"], log)
        codes, ranks = extend(x[f], y[f], cuts, plan["fields"])
    plan["extension"] = ranks
    saved = out / "selection.json"
    if saved.exists():
        previous = json.loads(saved.read_text())
        check(all(previous[k] == plan[k] for k in ("fields", "extension")), "Plan changed")
    s.write(saved, plan)
    np.savez_compressed(out / "held.npz", bucket=bucket, held=held)
    encoded = {k: codes[k].encode(x)[:, 40:].astype(np.uint8) for k in (*EXT, "direct")}
    original = codes["gain"].encode(x)
    check(all(np.array_equal(codes[k].encode(x)[:, :40], original) for k in (*EXT, "pad")), "Base changed")
    encoded["gain35"] = original.reshape(len(x), 5, 8)[:, :, 1:].reshape(len(x), 35).astype(np.uint8)
    changed = {k: int(np.any(encoded["union"][f] != encoded[k][f], axis=1).sum()) for k in EXT[:-1]}
    np.savez_compressed(out / "added.npz", **{k: np.packbits(a, axis=1) for k, a in encoded.items()})
    comparisons = []
    counts = []
    for seed in SEEDS:
        alarms = {}
        for arm in ARMS:
            name = f"five-{seed}-{arm}"
            print(name, flush=True)
            _, m, alarms[arm] = s.run_stage(
                stages, name, arm, seed, raw, prep, codes[arm], y, role, None, log
            )
            metrics.append(m)
        for arm in ARMS[:-1]:
            comparisons.extend(
                s.compare(f"five-{seed}-union", arm, alarms["union"], alarms[arm], y, role, family)
            )
        row = dict(seed=seed)
        for group, mask in (("recon", family == "Reconnaissance"), ("other", family != "Reconnaissance")):
            ix = mask & (role == "E") & (y == 1)
            row[group + "_n"] = int(ix.sum())
            row[group + "_delta"] = int(alarms["union"][ix].sum()) - int(alarms["gain"][ix].sum())
        counts.append(row)
    result = screen(metrics, counts, all(changed.values()))
    result.update(counts=counts, changed=changed)
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(comparisons).to_csv(out / "comparisons.csv", index=False)
    s.write(out / "screen.json", result)
    print(json.dumps(result), flush=True)

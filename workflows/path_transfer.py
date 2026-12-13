"""Log-input students with two consecutive tests from a five-field HGB."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment
from .threshold_transfer import Cuts, matrix, plans, hgb_nodes

ARMS = ("log", "kd", "shuffle", "continuous", "quantile", "label", "teacher", "ends", "rewired", "path")
PAIRS = 11


def literal(z, test):
    field, cut, right = test
    return (z[:, field].astype(np.float64) > cut) == right


def rules(tree, z):
    # Each pair is a local conjunction. Ancestors above the parent are omitted.
    choices = {}
    for iteration in tree._predictors:
        nodes = iteration[0].nodes
        for p in nodes:
            if p["is_leaf"]:
                continue
            j = int(p["feature_idx"])
            for right, key in enumerate(("left", "right")):
                c = nodes[int(p[key])]
                k = int(c["feature_idx"])
                if c["is_leaf"] or k == j or c["gain"] <= 0:
                    continue
                a = (j, float(p["num_threshold"]), bool(right))
                # Choose the smaller child branch using training node counts only.
                b = (
                    k,
                    float(c["num_threshold"]),
                    bool(nodes[int(c["right"])]["count"] < nodes[int(c["left"])]["count"]),
                )
                if np.isfinite([a[1], b[1], c["gain"]]).all():
                    choices[a, b] = choices.get((a, b), 0.0) + float(c["gain"])
    chosen = []
    seen = set()
    for pair in sorted(choices, key=lambda p: (-choices[p], p)):
        a, b = pair
        mask = literal(z, a) & literal(z, b)
        signature = np.packbits(mask).tobytes()
        if signature in seen or min(mask.sum(), len(mask) - mask.sum()) < 2:
            continue
        chosen.append(pair)
        seen.add(signature)
        if len(chosen) == PAIRS:
            break
    if len(chosen) != PAIRS:
        raise ValueError("Insufficient distinct HGB interactions")
    return tuple(chosen)


def rewire(z, pairs):
    # Keep all individual indicator channels and their order; change only ANDs.
    left = np.stack([literal(z, a) for a, b in pairs])
    right = np.stack([literal(z, b) for a, b in pairs])
    original = left & right
    n = len(pairs)
    cost = np.zeros((n, n))
    for i, (a, b) in enumerate(pairs):
        for j, (_, d) in enumerate(pairs):
            alt = left[i] & right[j]
            overlap = any(np.array_equal(alt, row) for row in original)
            constant = not alt.any() or alt.all()
            cost[i, j] = (
                10 * overlap
                + 100 * constant
                + (a[0] == d[0])
                + abs(int(alt.sum()) - int(original[i].sum())) / (n * len(z))
            )
    np.fill_diagonal(cost, np.inf)
    perm = linear_sum_assignment(cost)[1]
    alt = left & right[perm]
    return tuple(map(int, perm)), dict(
        changed_rows=int((alt != original).any(axis=0).sum()),
        changed_terms=int((alt != original).any(axis=1).sum()),
        original_support=original.sum(axis=1).tolist(),
        rewired_support=alt.sum(axis=1).tolist(),
        novel_terms=sum(not any(np.array_equal(v, w) for w in original) for v in alt),
        distinct_nonconstant=len({np.packbits(v).tobytes() for v in alt if v.any() and not v.all()}),
    )


@dataclass(frozen=True)
class Encoding:
    columns: tuple
    cuts: Cuts
    pairs: tuple = ()
    order: tuple = ()

    def encode(self, z):
        x = matrix(z)
        result = self.cuts.encode(x)
        if self.pairs:
            core = x[:, self.columns]
            channels = np.array([8 * j + k for j in self.columns for k in range(1, 8)])
            left = np.column_stack([literal(core, a) for a, b in self.pairs])
            right = np.column_stack([literal(core, b) for a, b in self.pairs])
            joint = left & right[:, self.order] if self.order else np.zeros_like(left)
            result[:, channels[: 3 * PAIRS]] = np.column_stack((left, right, joint))
        return result


def design(z, fields, core, y, tree):
    cols = tuple(fields.index(key) for key in core)
    x = z[:, cols]
    nodes = hgb_nodes(tree)
    options, audit = plans(x, y, nodes)
    pairs = rules(tree, x)
    perm, diagnostic = rewire(x, pairs)
    # Use unsupervised breakpoints for every extra field in every encoded arm.
    extra = [j for j in range(len(fields)) if j not in cols]
    fixed = {}
    if extra:
        from .threshold_transfer import near_quantiles, canonical

        for j in extra:
            v = np.sort(z[:, j]).astype(float)
            ranks = np.flatnonzero(v[:-1] != v[1:]) + 1
            fixed[j] = tuple(canonical(v, r) for r in near_quantiles(ranks, len(v)))
    enc = {}
    for arm in ARMS[3:]:
        method = arm if arm in options else "continuous"
        rows = [fixed.get(j, ()) for j in range(len(fields))]
        for j, row in zip(cols, options[method].values, strict=True):
            rows[j] = row
        shared = (cols, Cuts(tuple(rows)))
        if arm in ("path", "ends", "rewired"):
            order = {"path": tuple(range(PAIRS)), "ends": (), "rewired": perm}[arm]
            enc[arm] = Encoding(*shared, pairs, order)
        else:
            enc[arm] = Encoding(*shared)
    return enc, dict(
        fields=fields,
        core=core,
        pairs=pairs,
        perm=perm,
        control=diagnostic,
        cut_audit=audit,
        fixed={fields[j]: list(map(float, v)) for j, v in fixed.items()},
    )


def shuffle(q, y, seed):
    out = q.copy()
    rng = np.random.default_rng(seed)
    for label in (0, 1):
        mask = y == label
        out[mask] = rng.permutation(q[mask])
    return out


def study(s, data, out, log):
    import pandas as pd
    from threadpoolctl import threadpool_limits

    role = data.role.to_numpy()
    f = role == "F"
    y = data.label.to_numpy(dtype=np.int64)
    family = data.attack_cat.astype(str).to_numpy()
    data[["sample_id", "feature_hash", "role", "label", "attack_cat"]].to_parquet(
        out / "identity.parquet", index=False
    )
    stages = out / "stages"
    stages.mkdir(exist_ok=True)
    metrics, comparisons = [], []
    controls = {}
    core = s.FIELDS["five"]
    raw = data[core].to_numpy(dtype=np.float64)
    prep = s.preprocessor(raw, f, True)
    x = s.normalize(raw[f], prep)
    for seed in s.SEEDS:
        teacher, stats, _ = s.run_stage(
            stages, f"five-{seed}-hgb", "hgb", seed, raw, prep, None, y, role, None, log
        )
        metrics.append(stats)
        with threadpool_limits(limits=6):
            q = teacher["tree"].predict_proba(x)[:, 1]
        shuffled = shuffle(q, y[f], seed)
        np.savez_compressed(out / f"targets-{seed}.npz", q=q, shuffled=shuffled)
        for view in ("five", "eight"):
            fields = s.FIELDS[view]
            inputs = data[fields].to_numpy(dtype=np.float64)
            pre = s.preprocessor(inputs, f, True)
            # Share fitted statistics exactly, including any reduction-order roundoff.
            for key in ("median", "center", "scale"):
                pre[key][[fields.index(j) for j in core]] = prep[key]
            z = s.normalize(inputs[f], pre)
            if not np.array_equal(x, z[:, [fields.index(j) for j in core]]):
                raise ValueError("Teacher input mismatch")
            prefix = f"{view}-{seed}-"
            enc, plan = design(z, fields, core, y[f], teacher["tree"])
            controls[prefix] = plan["control"]
            s.write(out / (prefix + "plan.json"), plan)
            alarms = {}
            for arm in ARMS:
                print(prefix + arm, flush=True)
                soft = {"kd": q, "shuffle": shuffled}.get(arm)
                _, stats, alarms[arm] = s.run_stage(
                    stages, prefix + arm, arm, seed, inputs, pre, enc.get(arm), y, role, soft, log
                )
                metrics.append(stats)
            for candidate in ("teacher", "path", "kd"):
                for ref in ARMS:
                    if ref != candidate:
                        comparisons.extend(
                            s.compare(
                                prefix + candidate, ref, alarms[candidate], alarms[ref], y, role, family
                            )
                        )
    if len({m["name"] for m in metrics}) != len(s.SEEDS) * (1 + 2 * len(ARMS)):
        raise ValueError("Incomplete matrix")
    s.write(out / "screen.json", screen(metrics, controls, s.SEEDS))
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(comparisons).to_csv(out / "comparisons.csv", index=False)


def screen(metrics, controls, seeds):
    """Numerical development screen only. No reselection by observed outcomes."""
    by_name = {r["name"]: r for r in metrics}
    answer = {}
    for view in ("five", "eight"):
        results = []
        for seed in seeds:
            prefix = f"{view}-{seed}-"
            group = {arm: by_name[prefix + arm] for arm in ARMS}
            baseline = max(("log", "continuous", "quantile", "label"), key=lambda a: group[a]["tp"])
            diag = controls[prefix]
            usable = (
                diag["novel_terms"] >= 9
                and diag["distinct_nonconstant"] >= 9
                and diag["changed_terms"] >= 9
                and diag["changed_rows"] > 0
            )
            rows = [group[a] for a in ARMS if a not in ("kd", "shuffle")]
            ok = all(r["passes"] for r in rows)
            results.append(
                dict(
                    seed=seed,
                    compliant=ok,
                    control_usable=usable,
                    baseline=baseline,
                    attacks=group["path"]["attacks"],
                    deltas={
                        a: group["path"]["tp"] - group[a]["tp"]
                        for a in (baseline, "teacher", "ends", "rewired")
                    },
                )
            )
        diffs = [
            [r["deltas"][r["baseline"] if a == "best" else a] for r in results]
            for a in ("best", "teacher", "ends", "rewired")
        ]
        eligible = all(r["compliant"] and r["control_usable"] for r in results)
        passed = (
            eligible
            and len(results) == 3
            and 200 * sum(diffs[0]) >= sum(r["attacks"] for r in results)
            and all(sum(d) > 0 and sum(v > 0 for v in d) >= 2 for d in diffs)
        )
        answer[view] = dict(rows=results, eligible=eligible, numerical_screen=passed)
    return answer

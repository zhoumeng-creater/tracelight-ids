"""Fixed-width five-feature distillation using cross-fitted low-FPR discrepancies."""

import hashlib
import time

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .threshold_transfer import Cuts, canonical, hgb_nodes, plans

BASE = ("log", "continuous", "quantile", "label", "gain")
CONTROLS = ("permuted", "marginal")
ARMS = (*BASE, *CONTROLS, "edge")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def buckets(x):
    # Canonical preprocessed inputs. Equal five-tuples never cross an inner boundary.
    unique, inv = np.unique(x, axis=0, return_inverse=True)
    keys = [hashlib.sha256(b"edge-v1/" + r.astype("<f4").tobytes()).digest()[0] % 8 for r in unique]
    return np.asarray(keys, dtype=np.int8)[inv.reshape(-1)]


def inner_roles(bucket, fold):
    hold = bucket // 2 == fold
    tune = bucket == (2 * fold + 2) % 8
    return np.where(hold, "H", np.where(tune, "V", "F"))


def discrepancy(y, teacher, student, line):
    """Mean over missed positives, then uniform over outranking correct negatives per positive."""
    bad = y == 0
    tc = line(teacher[bad])
    sc = line(student[bad])
    neg = np.flatnonzero(bad & (teacher <= tc))
    neg = neg[np.argsort(student[neg], kind="stable")]
    pos = np.flatnonzero((y == 1) & (teacher > tc) & (student <= sc))
    start = np.searchsorted(student[neg], student[pos], side="right")
    keep = start < len(neg)
    pos, start = pos[keep], start[keep]
    check(len(pos) > 0, "No strict ranking disagreements on held-out F rows")
    w = np.zeros(len(y))
    w[pos] = 1 / len(pos)
    delta = np.zeros(len(neg))
    np.add.at(delta, start, 1 / (len(pos) * (len(neg) - start)))
    w[neg] = -np.cumsum(delta)
    check(abs(w.sum()) < 1e-9 and np.isclose(w[w < 0].sum(), -1), "Pair weights")
    return w, dict(
        positives=len(pos),
        negatives=int((w < 0).sum()),
        pairs=int((len(neg) - start).sum()),
        teacher_cut=float(tc),
        student_cut=float(sc),
    )


def permute_weights(y, w, seed):
    rng = np.random.default_rng(seed)
    result = w.copy()
    for k in (0, 1):
        result[y == k] = rng.permutation(w[y == k])
    return result


def edge_sums(model, x, w, sorted_columns):
    """Allocate held-out signed gaps by training-subtree means. No ancestor dropped."""
    logits = np.full(len(x), float(model._baseline_prediction.item()))
    totals = {}
    for (predictor,) in model._predictors:
        nodes = predictor.nodes
        mu = {}

        def visit(i, rows):
            node = nodes[i]
            if node["is_leaf"]:
                logits[rows] += float(node["value"])
                mu[i] = float(node["value"])
                return
            j = int(node["feature_idx"])
            cut = float(node["num_threshold"])
            check(not node["is_categorical"] and np.isfinite(cut), "Invalid node")
            left, right = int(node["left"]), int(node["right"])
            take = x[rows, j].astype(float) <= cut
            a, b = rows[take], rows[~take]
            visit(left, a)
            visit(right, b)
            mu[i] = sum(int(nodes[t]["count"]) * mu[t] for t in (left, right)) / int(node["count"])
            rank = int(np.searchsorted(sorted_columns[j], cut, side="right"))
            contribution = (mu[left] - mu[i]) * w[a].sum(0) + (mu[right] - mu[i]) * w[b].sum(0)
            totals[j, rank] = totals.get((j, rank), 0.0) + contribution

        visit(0, np.arange(len(x)))
    check(np.allclose(logits @ w, sum(totals.values()), atol=1e-8, rtol=0), "Edge sum conservation")
    return logits, totals


def allocate(gain, values):
    check(len(gain) >= 7, "Insufficient gain candidates")
    original = sorted(gain, key=lambda k: (-gain[k], k))
    fixed = original[:4]
    free = sorted(original[4:], key=lambda k: (-values[k], -gain[k], k))
    return sorted(fixed + free[:3])


def select(s, x, y, tree, log):
    # Only the outer F matrix is passed to this function.
    nodes = hgb_nodes(tree)
    options, audit = plans(x, y, nodes)
    columns = [np.sort(v.astype(float)) for v in x.T]
    gains = []
    for v, items in zip(columns, nodes, strict=True):
        g = {}
        for cut, value in items:
            r = int(np.searchsorted(v, cut, side="right"))
            if 0 < r < len(v):
                g[r] = g.get(r, 0.0) + value
        gains.append(g)
    candidates = [np.array(sorted(g)) for g in gains]
    scores = [{r: np.zeros(3) for r in g} for g in gains]
    bucket = buckets(x)
    diagnostics = []
    held = np.full((len(x), 4), np.nan)
    for fold in range(4):
        log.stage = f"inner-{fold}"
        roles = inner_roles(bucket, fold)
        f = roles == "F"
        h = roles == "H"
        check(all(len(np.unique(y[roles == r])) == 2 for r in ("F", "V", "H")), "Inner class support")
        model = HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=31, class_weight="balanced", early_stopping=False, random_state=17
        ).fit(x[f], y[f])
        cut = plans(x[f], y[f], hgb_nodes(model))[0]["teacher"]
        _, history, epoch, pilot = s.fit_student(cut.encode(x), y, roles, 17, False)
        q = model.predict_proba(x[h])[:, 1]
        w, info = discrepancy(y[h], q, pilot[h], s.line)
        shuffled = permute_weights(y[h], w, 917 + fold)
        weights = np.column_stack([w, shuffled])
        logits, sums = edge_sums(model, x[h], weights, columns)
        check(np.allclose(expit(logits), q, atol=1e-12, rtol=0), "Held teacher mismatch")
        held[h] = np.column_stack((q, pilot[h], weights))
        # Align fold-specific numerical boundaries to closest full-F HGB rank.
        terms = []
        for (j, r), pair in sorted(sums.items()):
            v = candidates[j]
            key = int(v[np.argmin(abs(v - r))])
            scores[j][key][:2] += pair / 4
            terms.append([j, r, key, *pair.tolist()])
        for j, g in enumerate(gains):
            col = x[h, j]
            order = np.argsort(col, kind="stable")
            ordered = col[order]
            cumulative = np.r_[0.0, np.cumsum(w[order])]
            for r in g:
                ix = np.searchsorted(ordered, canonical(columns[j], r), side="right")
                scores[j][r][2] += abs(cumulative[ix]) / 4
        diagnostics.append(
            dict(
                fold=fold,
                epoch=epoch,
                history=history,
                terms=terms,
                teacher_gap=float(logits @ w),
                shuffle_gap=float(logits @ shuffled),
                **info,
            )
        )
    check(np.isfinite(held).all(), "Incomplete held predictions")

    result = {a: options[a] for a in ("quantile", "label", "continuous")}
    result["gain"] = options["teacher"]
    records = []
    for j, g in enumerate(gains):
        selected = {}
        for idx, arm in enumerate(("edge", "permuted", "marginal")):
            selected[arm] = allocate(g, {r: v[idx] for r, v in scores[j].items()})
        check(allocate(g, g) == audit[j]["teacher_ranks"], "Gain baseline mismatch")
        records.append(
            dict(
                field=j,
                selected=selected,
                original=audit[j],
                candidates=[[r, g[r], *scores[j][r].tolist()] for r in sorted(g)],
            )
        )
    for arm in ("edge", "permuted", "marginal"):
        result[arm] = Cuts(
            tuple(
                tuple(canonical(columns[j], r) for r in row["selected"][arm]) for j, row in enumerate(records)
            )
        )
    for arm in ("gain", "edge", "permuted", "marginal", "label", "quantile"):
        check(all(len(c) == 7 for c in result[arm].values), "Unequal effective budget " + arm)
    changed = {
        a: int((result[a].encode(x) != result["edge"].encode(x)).any(1).sum()) for a in ("gain", *CONTROLS)
    }
    return result, dict(fields=records, folds=diagnostics, changed=changed), bucket, held


def screen(metrics, changed):
    by_name = {m["name"]: m for m in metrics}
    rows = []
    for seed in (17, 29, 43):
        arms = {a: by_name[f"five-{seed}-{a}"] for a in ARMS}
        top = max(BASE, key=lambda a: arms[a]["tp"])
        rows.append(
            dict(
                seed=seed,
                best=top,
                compliant=all(m["passes"] for m in arms.values()),
                deltas={
                    a: arms["edge"]["tp"] - arms[ref]["tp"]
                    for a, ref in [
                        ("best", top),
                        ("gain", "gain"),
                        ("permuted", "permuted"),
                        ("marginal", "marginal"),
                    ]
                },
            )
        )
    usable = all(v > 0 for v in changed.values()) and all(r["compliant"] for r in rows)
    passing = usable and all(
        sum(r["deltas"][k] > 0 for r in rows) >= 2
        and sum(r["deltas"][k] for r in rows) >= (269 if k == "best" else 1)
        for k in rows[0]["deltas"]
    )
    return dict(eligible=usable, rows=rows, numerical_screen=passing)


def study(s, data, out, log):
    role = data.role.to_numpy()
    y = data.label.to_numpy(dtype=np.int64)
    f = role == "F"
    raw = data[s.FIELDS["five"]].to_numpy(dtype=np.float64)
    prep = s.preprocessor(raw, f, True)
    x = s.normalize(raw, prep)
    data[["sample_id", "feature_hash", "role", "label", "attack_cat"]].to_parquet(
        out / "identity.parquet", index=False
    )
    stages = out / "stages"
    stages.mkdir(exist_ok=True)
    tree, m, _ = s.run_stage(stages, "five-17-hgb", "hgb", 17, raw, prep, None, y, role, None, log)
    metrics = [m]
    start = time.perf_counter()
    with threadpool_limits(limits=6):
        cuts, plan, bucket, held = select(s, x[f], y[f], tree["tree"], log)
    # Reject any change to selected ranks on a resumed run before reusing student models.
    plan_file = out / "edge_plan.json"
    if plan_file.exists():
        import json

        check(json.loads(plan_file.read_text())["fields"] == plan["fields"], "Selection drift on resume")
    plan["selection_seconds"] = time.perf_counter() - start
    s.write(plan_file, plan)
    np.savez_compressed(out / "selection.npz", bucket=bucket, held=held)
    indicators = {}
    for arm, code in cuts.items():
        encoded = code.encode(x).reshape(len(x), 5, 8)
        check(np.array_equal(encoded[:, :, 0], x), "Lost continuous channel")
        bits = encoded[:, :, 1:].reshape(len(x), 35)
        indicators[arm] = np.packbits(bits.astype(np.uint8), axis=1, bitorder="little")
    np.savez_compressed(out / "indicators.npz", **indicators)
    _, groups = np.unique(x, axis=0, return_inverse=True)
    np.savez_compressed(out / "input_groups.npz", exact=groups.reshape(-1))
    pairs = []
    for seed in s.SEEDS:
        alarms = {}
        for arm in ARMS:
            name = f"five-{seed}-{arm}"
            print(name, flush=True)
            _, stats, alarms[arm] = s.run_stage(
                stages, name, arm, seed, raw, prep, cuts.get(arm), y, role, None, log
            )
            metrics.append(stats)
        for ref in (*BASE, *CONTROLS):
            pairs.extend(
                s.compare(
                    f"five-{seed}-edge",
                    ref,
                    alarms["edge"],
                    alarms[ref],
                    y,
                    role,
                    data.attack_cat.astype(str).to_numpy(),
                )
            )
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "comparisons.csv", index=False)
    check(len(metrics) == 25, "Incomplete edge study")
    s.write(out / "screen.json", screen(metrics, plan["changed"]))

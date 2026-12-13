"""Laboratory-only audit of Union48 selection. No student fitting or evaluation."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from . import threshold_study as s
from . import edge_transfer as edge
from .union48 import EXTRA, partition

SHA = "aab98abc30ac3592c02eec560c844e90585d97998afebf9b46d05bc4ce98b262"
REPS = 128
NAMES = ["union", "permuted", "class_mean", "unique_opponents", "unique_pairs", "remove_1588", "group_mean"]
check = edge.check


def normalize_classes(y, groups=None):
    out = np.zeros(len(y))
    for label, sign in [(0, -1), (1, 1)]:
        side = y == label
        if groups is None:
            out[side] = sign / side.sum()
        else:
            _, inv, ct = np.unique(groups[side], return_inverse=True, return_counts=True)
            out[side] = sign / (len(ct) * ct[inv.reshape(-1)])
    return out


def regroup(y, q, pilot, w, groups, teacher_cut, unique_positive):
    """Keep original eligible attacks; give each qualifying negative tuple one vote."""
    pos = np.flatnonzero(w > 0)
    neg = np.flatnonzero((y == 0) & (q <= teacher_cut))
    result = np.zeros(len(y))
    result[pos] = 1 / len(pos)
    if unique_positive:
        _, inv, ct = np.unique(groups[pos], return_inverse=True, return_counts=True)
        result[pos] = 1 / (len(ct) * ct[inv.reshape(-1)])
    for i in pos:
        rivals = neg[pilot[neg] > pilot[i]]
        check(len(rivals) > 0, "lost opponent")
        _, inv, ct = np.unique(groups[rivals], return_inverse=True, return_counts=True)
        result[rivals] -= result[i] / (len(ct) * ct[inv.reshape(-1)])
    return result


def weights(y, q, pilot, groups, fold):
    w, info = edge.discrepancy(y, q, pilot, s.line)
    old = edge.permute_weights(y, w, 917 + fold)
    neg = y == 0
    mass = np.bincount(groups[neg], weights=-w[neg])
    top = neg & (groups == mass.argmax())
    reduced = w.copy()
    if fold == 1:
        check(
            top.sum() == 1588 and np.isclose(mass.max(), 0.9496524772646604, atol=1e-10, rtol=0),
            "dominant group changed",
        )
        check(np.all(pilot[top] == info["student_cut"]), "tie changed")
        reduced[top] = 0.0
        reduced[neg] /= -reduced[neg].sum()
    cols = [
        w,
        old,
        normalize_classes(y),
        regroup(y, q, pilot, w, groups, info["teacher_cut"], False),
        regroup(y, q, pilot, w, groups, info["teacher_cut"], True),
        reduced,
        normalize_classes(y, groups),
    ]
    for rep in range(REPS):
        cols.append(edge.permute_weights(y, w, 10000 + 4 * rep + fold))
    matrix = np.column_stack(cols)
    check(
        np.isfinite(matrix).all() and np.all(matrix[neg] <= 0) and np.all(matrix[~neg] >= 0), "invalid signs"
    )
    for ix, sign in ((neg, -1), (~neg, 1)):
        check(np.allclose(matrix[ix].sum(axis=0), sign, rtol=0, atol=1e-9), "invalid mass")
    info.update(
        fold=fold,
        top_rows=int(top.sum()),
        top_alarm=int((pilot[top] > info["student_cut"]).sum()),
        top_mass=dict(zip(NAMES, (-matrix[top, : len(NAMES)].sum(0)).tolist())),
    )
    return matrix, info


def load_fit(path, prepared):
    check(s.sha(prepared / "train.parquet") == s.FILES["train"], "wrong prepared train")
    check(s.sha(path) == SHA, "expected original Union48 results ZIP")
    with zipfile.ZipFile(path) as z:
        plan = json.loads(z.read("selection.json"))
        with np.load(io.BytesIO(z.read("held.npz")), allow_pickle=False) as data:
            bucket, held = data["bucket"], data["held"]
        ids = pd.read_parquet(io.BytesIO(z.read("identity.parquet")), columns=["sample_id", "role"])
    raw_frame = s.load_partition(prepared, "train")
    raw_frame["role"] = s.roles(raw_frame.feature_hash)
    data = partition(raw_frame, s.FIELDS["five"])
    check(np.array_equal(ids.sample_id, data.sample_id) and np.array_equal(ids.role, data.role), "role drift")
    fit = data.role.to_numpy() == "F"
    raw = data[s.FIELDS["five"]].to_numpy(dtype=np.float64)
    x = s.normalize(raw[fit], s.preprocessor(raw, fit, True))
    y = data.label.to_numpy(dtype=np.int64)[fit]
    check(len(x) == 58037 and np.array_equal(edge.buckets(x), bucket), "fold assignment")
    return x, y, bucket, held, plan


def rebuild(x, y, bucket, held, plan):
    cols = [np.sort(v.astype(float)) for v in x.T]
    _, groups = np.unique(x, axis=0, return_inverse=True)
    groups = groups.reshape(-1)
    fields = plan["fields"]
    keys = [(j, r[0]) for j, field in enumerate(fields) for r in field["candidates"]]
    lookup = {pair: i for i, pair in enumerate(keys)}
    check(len(lookup) == len(keys), "duplicate key")
    cube = np.zeros((4, len(keys), len(NAMES) + REPS))
    reports = []
    for fold in range(4):
        print("Rebuilding HGB fold", fold, flush=True)
        roles = edge.inner_roles(bucket, fold)
        f, h = roles == "F", roles == "H"
        model = HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=31, class_weight="balanced", early_stopping=False, random_state=17
        ).fit(x[f], y[f])
        q = model.predict_proba(x[h])[:, 1]
        check(np.allclose(q, held[h, 0], atol=1e-12, rtol=0), "teacher mismatch")
        w, info = weights(y[h], q, held[h, 1], groups[h], fold)
        check(np.allclose(w[:, :2], held[h, 2:], rtol=0, atol=1e-12), "old weights")
        logits, terms = edge.edge_sums(model, x[h], w, cols)
        check(np.allclose(expit(logits), q, atol=1e-12, rtol=0), "tree replay")
        saved = {(j, r): (target, np.array([a, b])) for j, r, target, a, b in plan["folds"][fold]["terms"]}
        check(set(terms) == set(saved), "fold rank drift")
        for (j, r), v in sorted(terms.items()):
            target, old = saved[j, r]
            dest = min((c[0] for c in fields[j]["candidates"]), key=lambda pos: (abs(pos - r), pos))
            check(dest == target and np.allclose(v[:2], old, atol=1e-10, rtol=0), "fold contribution drift")
            cube[fold, lookup[j, dest]] += v
        info["max_sum_error"] = float(np.max(np.abs(cube[fold].sum(0) - logits @ w)))
        reports.append(info)
    saved = np.array([row[2:4] for field in fields for row in field["candidates"]])
    check(np.allclose(cube.mean(0)[:, :2], saved, rtol=0, atol=1e-10), "original aggregate")
    return keys, cube, reports


def choose(fields, keys, values):
    score = dict(zip(keys, values, strict=True))
    selected = []
    for j, (field, n) in enumerate(zip(fields, EXTRA, strict=True)):
        remaining = [r for r in field["candidates"] if r[0] not in field["original"]["teacher_ranks"]]
        chosen = sorted(remaining, key=lambda r: (-score[j, r[0]], -r[1], r[0]))[:n]
        check(len(chosen) == n, "candidate shortage")
        selected.append(sorted(r[0] for r in chosen))
    return selected


def overlap(a, b):
    return sum(len(set(x) & set(y)) for x, y in zip(a, b, strict=True))


def summarize(plan, keys, cube):
    fields = plan["fields"]
    means = cube.mean(0)
    selected = {k: choose(fields, keys, means[:, i]) for i, k in enumerate(NAMES)}
    for k in NAMES[:2]:
        check(selected[k] == plan["extension"][k], "original 13 not reproduced: " + k)
    trials = [choose(fields, keys, v) for v in means[:, len(NAMES) :].T]
    check(len(trials) == REPS, "missing trial")
    for j in range(4):
        reduced = np.delete(cube, j, axis=0).mean(0)
        for col in [0, 2, 4]:
            selected[f"{NAMES[col]}_omit{j}"] = choose(fields, keys, reduced[:, col])
    score_rows = []
    for row, (field, rank) in enumerate(keys):
        entry = dict(
            field=field,
            rank=rank,
            frequency=sum(rank in t[field] for t in trials),
            mean_random=float(means[row, len(NAMES) :].mean()),
            sd_random=float(means[row, len(NAMES) :].std(ddof=1)),
        )
        for col, k in enumerate(NAMES):
            entry[k] = float(means[row, col])
            for j in range(4):
                entry[f"{k}_{j}"] = float(cube[j, row, col])
        score_rows.append(entry)
    distances = {k: [overlap(t, p) for t in trials] for k, p in selected.items() if k in NAMES}
    cross = [overlap(t, u) for i, t in enumerate(trials) for u in trials[:i]]
    return dict(
        selections=selected,
        overlap={k: {j: overlap(t, u) for j, u in selected.items()} for k, t in selected.items()},
        random_trials=trials,
        random_overlap=distances,
        random_pair_hist=np.bincount(cross, minlength=14).tolist(),
    ), score_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("prepared", type=Path)
    args = parser.parse_args()
    check(sklearn.__version__ == "1.5.1", "use original sklearn")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=s.ROOT, text=True).strip()

    check(not git("status", "--porcelain", "--untracked-files=no"), "use clean checkout")
    target = args.source.with_name("selection-audit-results.zip")
    check(not target.exists(), "output already exists")
    with threadpool_limits(limits=6):
        x, y, bucket, held, plan = load_fit(args.source, args.prepared)
        keys, cube, reports = rebuild(x, y, bucket, held, plan)
        result, rows = summarize(plan, keys, cube)
    result.update(
        source=SHA,
        commit=git("rev-parse", "HEAD"),
        folds=reports,
        methods=NAMES,
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        train=s.FILES["train"],
    )
    buffer = io.BytesIO()
    np.savez_compressed(buffer, scores=cube, keys=np.asarray(keys))
    content = {
        "selection.json": json.dumps(result, allow_nan=False).encode(),
        "candidates.csv": pd.DataFrame(rows).to_csv(index=False).encode(),
        "contributions.npz": buffer.getvalue(),
    }
    with zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED) as z:
        for name, raw in content.items():
            z.writestr(name, raw)
    with zipfile.ZipFile(target) as z:
        check(all(z.read(k) == v for k, v in content.items()), "output verification")
    print(target, hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()

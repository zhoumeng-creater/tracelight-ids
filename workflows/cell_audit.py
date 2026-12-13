"""Laboratory read-only replay of a single pinned UNSW archive. No optimization."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
import sklearn
import torch
from threadpoolctl import threadpool_limits

from . import threshold_study as s

EXPECTED = "4dac3ef9cc84233ad7dd6c80d2965e8ec67575faada27ff23df51585f958a47e"
SOURCE = "f3fe8ffe1128df6e101552aa9e5d06cb312c0b6c"
FIELDS = s.FIELDS["five"]
ARMS = ("teacher", "label", "quantile", "path", "ends", "rewired")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def checked_bytes(path):
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == EXPECTED, "Unexpected archive. Refusing deserialization.")
    return data


def group_codes(x):
    return np.unique(x, axis=0, return_inverse=True)[1].reshape(-1).astype(np.int32)


def summarize(codes, labels, alarm, logit):
    _, idx = np.unique(codes, return_inverse=True)
    n = np.bincount(idx)
    pos = np.bincount(idx, weights=labels)
    called = np.bincount(idx, weights=alarm)
    mixed = (pos > 0) & (pos < n)
    mean = np.bincount(idx, weights=logit) / n
    return dict(
        groups=len(n),
        mixed_groups=int(mixed.sum()),
        mixed_rows=int(n[mixed].sum()),
        min_binary_errors=int(np.minimum(pos, n - pos).sum()),
        min_alarm_disagreements=int(np.minimum(called, n - called).sum()),
        within_logit_mse=float(np.mean((logit - mean[idx]) ** 2)),
    )


def walk(tree, x, fit, cutranks):
    """Reconstruct every numerical branch. Compare in float64 like sklearn."""
    check(np.isfinite(x).all() and tree.n_trees_per_iteration_ == 1, "Expected finite binary input")
    base = float(np.asarray(tree._baseline_prediction).item())
    logits = np.full(len(x), base)
    leaves = np.full((len(x), len(tree._predictors)), -1, dtype=np.int16)
    values = [np.sort(x[fit, j].astype(float)) for j in range(x.shape[1])]
    records = []
    for iteration, (predictor,) in enumerate(tree._predictors):
        nodes = predictor.nodes
        stack = [(0, np.arange(len(x)))]
        while stack:
            i, rows = stack.pop()
            node = nodes[i]
            check(int(node["count"]) == int(fit[rows].sum()), "F support mismatch")
            info = dict(
                tree=iteration, node=i, depth=int(node["depth"]), n_fit=int(node["count"]), n_all=len(rows)
            )
            if node["is_leaf"]:
                value = float(node["value"])
                leaves[rows, iteration] = i
                logits[rows] += value
                info.update(value=value)
            else:
                j = int(node["feature_idx"])
                threshold = float(node["num_threshold"])
                check(not node["is_categorical"] and np.isfinite(threshold), "Unhandled split")
                rank = int(np.searchsorted(values[j], threshold, side="right"))
                left, right = int(node["left"]), int(node["right"])
                take_left = x[rows, j].astype(float) <= threshold
                stack.extend([(left, rows[take_left]), (right, rows[~take_left])])
                info.update(
                    field=FIELDS[j],
                    left=left,
                    right=right,
                    rank=rank,
                    retained=rank in cutranks[j],
                    gain=float(node["gain"]),
                )
            records.append(info)
    check((leaves >= 0).all(), "Missing leaf")
    return leaves, logits, records, base


def audit(z, data):
    cfg = json.loads(z.read("config.json"))
    check(cfg["commit"] == SOURCE and cfg["study"] == "path-transfer", "Wrong source")
    check(cfg["files"] == s.FILES and cfg["fields"]["five"] == FIELDS, "Wrong data contract")
    ids = pd.read_parquet(io.BytesIO(z.read("identity.parquet")))
    pd.testing.assert_frame_equal(ids, data[list(ids.columns)], check_exact=True)
    fit = ids.role.to_numpy() == "F"
    check(fit.sum() == 97961 and len(data) == 149039, "Unexpected partition")
    raw = data[FIELDS].to_numpy(dtype=float)

    def load(arm):
        prefix = f"stages/five-17-{arm}/"
        model = joblib.load(io.BytesIO(z.read(prefix + "deploy.joblib")))
        with np.load(io.BytesIO(z.read(prefix + "trace.npz")), allow_pickle=False) as t:
            scores, alarm = t["scores"], t["alarm"]
        check(model["features"] == FIELDS and model["prep"]["log"], "Schema mismatch")
        check(np.array_equal(scores > model["cut"], alarm), "Stored decisions")
        return model, scores, alarm

    teacher, q, called = load("hgb")
    x = s.encode(raw, teacher)
    check(np.isfinite(x).all(), "Nonfinite input")
    check(np.allclose(s.predictor(teacher)(raw), q, rtol=0, atol=1e-12), "Teacher mismatch")
    plan = json.loads(z.read("five-17-plan.json"))
    for seed in (29, 43):
        other = json.loads(z.read(f"five-{seed}-plan.json"))
        for key in ("cut_audit", "pairs", "perm"):
            check(plan[key] == other[key], "Inconsistent encoding")
        with np.load(io.BytesIO(z.read(f"stages/five-{seed}-hgb/trace.npz")), allow_pickle=False) as t:
            check(np.array_equal(q, t["scores"]), "HGB score drift")
    cuts = [row["teacher_ranks"] for row in plan["cut_audit"]]
    leaves, logits, nodes, base = walk(teacher["tree"], x, fit, cuts)
    check(leaves.shape[1] == 100 and np.allclose(expit(logits), q, atol=1e-12, rtol=0), "Leaf sum mismatch")
    arrays = dict(leaves=leaves, logits=logits, exact_group=group_codes(x))
    for arm in ARMS:
        package, scores, alarm = load(arm)
        features = s.encode(raw, package)
        check(features.shape == (len(x), 40) and np.array_equal(features[:, ::8], x), "Continuous channels")
        replay = s.predictor(package)(raw)
        check(
            np.array_equal(replay > package["cut"], alarm)
            and np.allclose(replay, scores, rtol=1e-6, atol=1e-6),
            "CPU student mismatch " + arm,
        )
        bits = features.reshape(len(x), 5, 8)[:, :, 1:].reshape(len(x), 35)
        check(((bits == 0) | (bits == 1)).all(), "Nonbinary indicator")
        if arm in ("teacher", "label", "quantile"):
            expected = np.array([r[arm + "_ranks"] for r in plan["cut_audit"]]).reshape(-1)
            check(np.array_equal((bits[fit] == 0).sum(axis=0), expected), "Rank mismatch " + arm)
        arrays[arm] = np.packbits(bits.astype(np.uint8), axis=1, bitorder="little")
        arrays[arm + "_group"] = group_codes(arrays[arm])
    # Conjunctions are functions of the endpoints, so they cannot refine these cells.
    for arm in ("path", "rewired"):
        check(
            np.array_equal(group_codes(np.column_stack((arrays["ends"], arrays[arm]))), arrays["ends_group"]),
            "Interaction changed partition",
        )
    summaries = []
    for key, col in arrays.items():
        if key.endswith("_group"):
            for role in ("F", "V", "C", "E"):
                ix = ids.role.to_numpy() == role
                summaries.append(
                    dict(
                        role=role,
                        encoding=key,
                        **summarize(col[ix], ids.label.to_numpy()[ix], called[ix], logits[ix]),
                    )
                )
    return (
        arrays,
        nodes,
        dict(
            source_sha256=EXPECTED,
            source_commit=SOURCE,
            base=base,
            features=FIELDS,
            rows=len(ids),
            identity_sha256=hashlib.sha256(z.read("identity.parquet")).hexdigest(),
            max_probability_error=float(abs(expit(logits) - q).max()),
            summary=summaries,
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--prepared", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    parent = root / "实验归档"
    packages = (
        [args.archive]
        if args.archive
        else sorted(parent.glob("path-transfer-*/path-transfer-results.zip"))
        + [parent / "path-transfer-results.zip"]
    )
    archive = next((p for p in packages if p.is_file() and s.sha(p) == EXPECTED), None)
    check(archive is not None, "Supply --archive pointing to the original 63-model ZIP")
    folders = (
        [args.prepared]
        if args.prepared
        else [
            root / "代码/tracelight-ids/data/prepared-v1",
            root.parent / "data/prepared-v1",
            root / "data/prepared-v1",
        ]
    )
    folder = next(
        (
            p
            for p in folders
            if all(
                (p / (key + ".parquet")).is_file() and s.sha(p / (key + ".parquet")) == v
                for key, v in s.FILES.items()
            )
        ),
        None,
    )
    check(folder is not None, "Missing matching prepared-v1; do not regenerate")
    check(sklearn.__version__ == "1.5.1", "Use original sklearn 1.5.1 environment")
    torch.set_num_threads(1)
    print("Reading archived partitions and checking CPU replay", flush=True)
    with zipfile.ZipFile(io.BytesIO(checked_bytes(archive))) as z, threadpool_limits(limits=1):
        arrays, nodes, report = audit(z, s.inputs(folder))
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    output = parent / ("cell-audit-" + time.strftime("%Y%m%d-%H%M%S") + ".zip")
    with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED) as z:
        z.writestr("cells.npz", buf.getvalue())
        for name, obj in (("nodes", nodes), ("report", report)):
            z.writestr(name + ".json", json.dumps(obj, allow_nan=False))
    with zipfile.ZipFile(output) as z:
        check(z.testzip() is None, "ZIP verification failed")
    print(output, s.sha(output), flush=True)


if __name__ == "__main__":
    main()

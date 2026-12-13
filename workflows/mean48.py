"""Laboratory-only grouped replication of deterministic class-mean HGB transfer."""

import hashlib
import io
import json
import zipfile

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .edge_transfer import check, buckets, inner_roles, edge_sums
from .threshold_transfer import canonical, plans, hgb_nodes
from .union48 import EXTRA, Expanded, label_positions

SOURCE = "aab98abc30ac3592c02eec560c844e90585d97998afebf9b46d05bc4ce98b262"
ARMS = ("log", "gain", "width39", "direct", "local", "next", "mean48")
SEEDS = (17, 29, 43)
ROUNDS = range(4)


def rotations(raw):
    values = np.where(np.isnan(raw), np.inf, raw)
    values = np.where(values == 0, 0.0, values)
    unique, inv = np.unique(values, axis=0, return_inverse=True)
    index = np.array(
        [
            int.from_bytes(hashlib.sha256(b"union48-v1/" + v.astype("<f8").tobytes()).digest()[:8], "big")
            % 10
            for v in unique
        ]
    )[inv.reshape(-1)]
    roles = np.array(list("FFFFFFVCEE"))
    return index, np.stack([roles[(index - 2 * (k + 1)) % 10] for k in range(5)])


def class_weights(y):
    pos = y == 1
    check(pos.any() and not pos.all(), "Missing class")
    return np.where(pos, 1 / pos.sum(), -1 / (~pos).sum())


def teacher():
    return HistGradientBoostingClassifier(
        max_iter=100, max_leaf_nodes=31, class_weight="balanced", early_stopping=False, random_state=17
    )


def select(x, y, model):
    # Only fit rows enter this function. There is no pilot, permutation or archived selection.
    nodes = hgb_nodes(model)
    options, audit = plans(x, y, nodes)
    columns = [np.sort(v.astype(float)) for v in x.T]
    gain = []
    for v, items in zip(columns, nodes, strict=True):
        scores = {}
        for cut, value in items:
            r = int(np.searchsorted(v, cut, side="right"))
            if 0 < r < len(v):
                scores[r] = scores.get(r, 0.0) + value
        gain.append(scores)
    bucket = buckets(x)
    held = np.full(len(x), np.nan)
    contributions = [{r: np.zeros(4) for r in g} for g in gain]
    gaps = []
    for h in range(4):
        role = inner_roles(bucket, h)
        f = role == "F"
        o = role == "H"
        tree = teacher().fit(x[f], y[f])
        weight = class_weights(y[o])
        logits, parts = edge_sums(tree, x[o], weight[:, None], columns)
        held[o] = tree.predict_proba(x[o])[:, 1]
        check(np.allclose(expit(logits), held[o], rtol=0, atol=1e-12), "fold teacher mismatch")
        for (j, r), value in sorted(parts.items()):
            dest = min(gain[j], key=lambda t: (abs(t - r), t))
            contributions[j][dest][h] += float(value[0])
        gaps.append(float(logits @ weight))
    check(np.isfinite(held).all(), "Missing fold prediction")
    check(
        np.allclose(sum(v for d in contributions for v in d.values()), gaps, atol=1e-8, rtol=0),
        "mapped contribution mismatch",
    )
    base = options["teacher"]
    direct = options["label"]
    codes = {"log": None, "gain": base, "width39": base}
    extra = {a: [] for a in ("direct", "local", "next", "mean48")}
    records = []
    for j, k in enumerate(EXTRA):
        g = gain[j]
        c = contributions[j]
        order = sorted(g, key=lambda r: (-g[r], r))
        first = sorted(order[:7])
        check(first == audit[j]["teacher_ranks"] and len(order) >= 7 + k, "insufficient candidate ranks")
        check(len(direct.values[j]) == 7, "label capacity")
        extra["next"].append(sorted(order[7 : 7 + k]))
        extra["mean48"].append(sorted(sorted(order[7:], key=lambda r: (-c[r].mean(), -g[r], r))[:k]))
        extra["direct"].append(label_positions(x[:, j], y, audit[j]["label_ranks"], k))
        extra["local"].append(label_positions(x[:, j], y, first, k))
        records.append(dict(original=audit[j], candidates=[[r, g[r], *c[r].tolist()] for r in sorted(g)]))
    for arm, ranks in extra.items():
        old = direct if arm == "direct" else base
        new = tuple(tuple(canonical(v, r) for r in rr) for v, rr in zip(columns, ranks, strict=True))
        check(
            all(len(set(a + b)) == 7 + k for a, b, k in zip(old.values, new, EXTRA, strict=True)),
            "duplicate position",
        )
        codes[arm] = Expanded(old, new)
    return codes, dict(fields=records, extension=extra, gaps=gaps), bucket, held


def replay(s, data, raw, source):
    check(s.sha(source) == SOURCE, "wrong Union48 archive")
    f = data.role.to_numpy() == "F"
    prep = s.preprocessor(raw, f, True)
    x = s.normalize(raw, prep)
    y = data.label.to_numpy(dtype=np.int64)
    codes, plan, _, _ = select(x[f], y[f], teacher().fit(x[f], y[f]))
    with zipfile.ZipFile(source) as z:
        ids = pd.read_parquet(io.BytesIO(z.read("identity.parquet")), columns=["sample_id", "role"])
        check(
            np.array_equal(ids.sample_id, data.sample_id) and np.array_equal(ids.role, data.role),
            "role drift",
        )
        prev = json.loads(z.read("selection.json"))
        check(plan["extension"]["mean48"] == prev["extension"]["permuted"], "13 ranks mismatch")
        with np.load(io.BytesIO(z.read("added.npz")), allow_pickle=False) as arr:
            base = np.unpackbits(arr["gain35"], axis=1)[:, :35]
            add = np.unpackbits(arr["permuted"], axis=1)[:, :13]
    expected = np.column_stack(
        [np.concatenate([x[:, :, None], base.reshape(len(x), 5, 7)], axis=2).reshape(len(x), 40), add]
    )
    check(np.array_equal(codes["mean48"].encode(x), expected), "legacy encoding drift")
    return dict(
        rows=len(x), source=SOURCE, positions=plan["extension"]["mean48"], matched_bits=int(len(x) * 48)
    )


def screen(frame):
    expected = {(k, i, a) for k in ROUNDS for i in SEEDS for a in ARMS}
    check(
        len(frame) == len(expected) and set(zip(frame["round"], frame.seed, frame.arm)) == expected, "matrix"
    )
    indexed = frame.set_index(["round", "seed", "arm"]).sort_index()
    main = indexed.xs("mean48", level="arm")
    comparisons = {}
    for arm in ARMS[:-1]:
        b = indexed.xs(arm, level="arm")
        check(main.attacks.equals(b.attacks) and main.normal.equals(b.normal), "denominators")
        delta = main.tp - b.tp
        by_round = delta.groupby(level="round").sum()
        by_seed = delta.groupby(level="seed").sum()
        comparisons[arm] = dict(
            delta=int(delta.sum()),
            by_round=by_round.tolist(),
            by_seed=by_seed.tolist(),
            rank_delta=int((main.rank_tp - b.rank_tp).sum()),
            passed=bool(
                delta.sum() * 200 >= main.attacks.sum()
                and (by_round > 0).sum() >= 3
                and (by_seed > 0).sum() >= 2
            ),
        )
    ref = indexed.xs("gain", level="arm")
    recon = int((main.recon - ref.recon).sum())
    other = int((main.tp - ref.tp).sum() - recon)
    compliant = bool(frame.passes.all() and (frame.cpu_single_diff == 0).all())
    return dict(
        development_only=True,
        comparisons=comparisons,
        compliant=compliant,
        candidate_compliant=bool(main.passes.all()),
        required=int((main.attacks.sum() + 199) // 200),
        recon_delta=recon,
        other_delta=other,
        advance=bool(
            compliant and recon >= 0 and other > 0 and all(d["passed"] for d in comparisons.values())
        ),
    )


def study(s, data, out, log, source):
    raw = data[s.FIELDS["five"]].to_numpy(dtype=np.float64)
    y = data.label.to_numpy(dtype=np.int64)
    fam = data.attack_cat.to_numpy()
    index, roles = rotations(raw)
    check(np.array_equal(roles[4], data.role) and np.all((roles == "E").sum(0) == 1), "rotation coverage")
    all_ids = data[["sample_id", "feature_hash", "role", "label", "attack_cat"]].copy()
    all_ids["bucket"] = index
    all_ids.to_parquet(out / "identity.parquet", index=False)
    log.stage = "legacy-replay"
    with threadpool_limits(limits=6):
        s.write(out / "replay.json", replay(s, data, raw, source))
    metrics = []
    pairs = []
    for k in ROUNDS:
        r = roles[k]
        check(all(len(np.unique(y[r == tag])) == 2 for tag in "FVCE"), "role missing a class")
        folder = out / f"round{k}"
        stages = folder / "stages"
        stages.mkdir(exist_ok=True, parents=True)
        f = r == "F"
        prep = s.preprocessor(raw, f, True)
        x = s.normalize(raw, prep)
        _, groups = np.unique(x, axis=0, return_inverse=True)
        e = r == "E"
        normal = e & (y == 0)
        attack = e & (y == 1)

        def stage(arm, seed, code):
            name = f"five-{seed}-{arm}"
            print(k, name, flush=True)
            package, stats, alarm = s.run_stage(stages, name, arm, seed, raw, prep, code, y, r, None, log)
            with np.load(stages / name / "trace.npz", allow_pickle=False) as tr:
                score = tr["scores"]
            limit = int(normal.sum()) // 100
            rank = int((score[attack] > np.sort(score[normal])[-1 - limit]).sum())
            metrics.append(
                dict(stats, round=k, rank_tp=rank, recon=int(alarm[attack & (fam == "Reconnaissance")].sum()))
            )
            return package, alarm

        tree, _ = stage("hgb", 17, None)
        stage("rf", 17, None)
        log.stage = f"round-{k}-selection"
        with threadpool_limits(limits=6):
            codes, plan, bucket, held = select(x[f], y[f], tree["tree"])
        path = folder / "selection.json"
        if path.exists():
            check(json.loads(path.read_text()) == plan, "selection drift")
        s.write(path, plan)
        base = codes["gain"].encode(x)
        enc = {"gain35": base.reshape(len(x), 5, 8)[:, :, 1:].reshape(len(x), 35)}
        for arm in ("mean48", "direct", "next", "local"):
            cur = codes[arm].encode(x)
            if arm != "direct":
                check(np.array_equal(cur[:, :40], base), "base drift")
            enc[arm] = cur[:, 40:]
        np.savez_compressed(
            folder / "selection.npz",
            role=r,
            exact=groups.reshape(-1),
            bucket=bucket,
            held=held,
            **{a: np.packbits(v.astype(np.uint8), axis=1) for a, v in enc.items()},
        )
        for seed in SEEDS:
            alarms = {arm: stage(arm, seed, codes[arm])[1] for arm in ARMS}
            for ref in ARMS[:-1]:
                pairs.extend(
                    dict(row, round=k)
                    for row in s.compare(f"five-{seed}-mean48", ref, alarms["mean48"], alarms[ref], y, r, fam)
                )
        pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
        pd.DataFrame(pairs).to_csv(out / "comparisons.csv", index=False)
    frame = pd.DataFrame(metrics)
    check(len(frame) == len(ROUNDS) * (len(SEEDS) * len(ARMS) + 2), "missing stages")
    result = screen(frame[frame.arm.isin(ARMS)])
    s.write(out / "screen.json", result)
    print(json.dumps(result), flush=True)

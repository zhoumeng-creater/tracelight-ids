"""Laboratory only: grouped input ablation and cross-fitted boosting trajectory transfer."""

import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from threadpoolctl import threadpool_limits
from . import threshold_study as st
from .mean48 import rotations
from .edge_transfer import buckets, check

VIEWS = ("five", "proto", "smean", "seven")
ARMS = ("mlp", "forest")
EXTRA = ("prefix", "final", "repeat", "shuffle", "trajectory")
MARKS = (25, 50, 75, 100)
TREES = ("hgb", "small", "rf")


def raw_view(data, view):
    names = st.FIELDS["five"] + (["smean"] if view in ("smean", "seven") else [])
    x = data[names].to_numpy(dtype=np.float64)
    protocol = view in ("proto", "seven")
    if protocol:
        x = np.column_stack([x.astype(object), data.proto.astype("string").fillna("").astype(str).to_numpy()])
        names = names + ["proto"]
    return x, names


def prep(raw, fit, fields):
    n = len(fields) - int(fields[-1] == "proto")
    values = raw[:, :n].astype(float)
    # Only fitting rows define the vocabulary. Zero is a reserved unknown indicator.
    vocab = sorted(set(raw[fit, n])) if n < len(fields) else []
    return dict(
        fields=fields,
        n=n,
        vocab={v: i + 1 for i, v in enumerate(vocab)},
        scale=st.preprocessor(values, fit, True),
    )


def encode(raw, p):
    n = p["n"]
    z = st.normalize(raw[:, :n].astype(float), p["scale"])
    if "cuts" in p:
        z = p["cuts"].encode(z)
    if not p["vocab"]:
        return z
    idx = np.fromiter((p["vocab"].get(v, 0) for v in raw[:, n]), dtype=int, count=len(raw))
    # Unknown protocol has zero contribution, without untrained random weights.
    dummy = np.zeros((len(idx), len(p["vocab"]) + 1), dtype=np.float32)
    dummy[np.arange(len(idx)), idx] = 1
    return np.column_stack([z, dummy[:, 1:]])


class Student(nn.Module):
    """32 soft oblivious trees in four additive blocks, or a plain MLP."""

    def __init__(self, n, width, mlp=False):
        super().__init__()
        self.n = n
        self.protocol = nn.Linear(width - n, 4, bias=False) if width > n else None
        size = n + 4 if self.protocol is not None else n
        self.mlp = st.network(size, (39, 16) if size > 40 else (64, 32)) if mlp else None
        if not mlp:
            self.split = nn.Linear(size, 32 * 4)
            self.leaves = nn.Parameter(torch.empty(32, 16).normal_(0, 0.1))

    def paths(self, x):
        g = torch.sigmoid(self.split(x).reshape(-1, 32, 4))
        w = torch.ones_like(g[:, :, :1])
        for j in range(4):
            p = g[:, :, j : j + 1]
            w = torch.cat([w * (1 - p), w * p], dim=2)
        return w

    def forward(self, x):
        if self.protocol is not None:
            x = torch.cat([x[:, : self.n], self.protocol(x[:, self.n :])], dim=1)
        if self.mlp is not None:
            return self.mlp(x)
        values = (self.paths(x) * self.leaves).sum(2).reshape(-1, 4, 8).sum(2)
        # Avoid CUDA cumsum nondeterminism.
        a, b, c, d = values.unbind(1)
        return torch.stack([a, a + b, a + b + c, a + b + c + d], dim=1)


def tree(arm):
    if arm == "rf":
        return RandomForestClassifier(
            n_estimators=200, max_depth=16, n_jobs=6, class_weight="balanced", random_state=17
        )
    return HistGradientBoostingClassifier(
        max_iter=24 if arm == "small" else 100,
        max_leaf_nodes=8 if arm == "small" else 31,
        early_stopping=False,
        class_weight="balanced",
        random_state=17,
    )


def fold_targets(raw, y, fields, inner):
    q = np.full((len(y), 4), np.nan)
    for h in range(4):
        held = inner == h
        fit = ~held
        check(held.any() and len(np.unique(y[fit])) == 2, "empty inner role")
        z = encode(raw, prep(raw, fit, fields))
        model = tree("hgb").fit(z[fit], y[fit])
        for j, prob in enumerate(model.staged_predict_proba(z[held]), 1):
            if j in MARKS:
                q[held, MARKS.index(j)] = prob[:, 1]
        check(np.allclose(q[held, -1], model.predict_proba(z[held])[:, 1], atol=1e-10, rtol=0), "stage drift")
    check(np.isfinite(q).all() and ((q >= 0) & (q <= 1)).all(), "OOF coverage")
    return q


def permutation(y, inner, seed):
    rng = np.random.default_rng(seed)
    index = np.arange(len(y))
    for k in range(4):
        for t in (0, 1):
            ix = np.flatnonzero((inner == k) & (y == t))
            index[ix] = rng.permutation(ix)
    return index


def objective(logits, y, w, arm, q):
    def loss(x, t):
        return F.binary_cross_entropy_with_logits(x, t, weight=w if x.ndim == 1 else w[:, None])

    hard = loss(logits[:, -1], y)
    if arm in (*ARMS, "gain", "label"):
        return hard
    if arm == "final":
        aux = loss(logits[:, -1], q[:, -1])
    elif arm == "repeat":
        aux = loss(logits, q[:, -1:].expand_as(logits))
    elif arm == "prefix":
        aux = loss(logits, y[:, None].expand_as(logits))
    else:
        check(arm in ("shuffle", "trajectory"), "supervision")
        aux = loss(logits, q)
    return 0.7 * hard + 0.3 * aux


def fit_net(z, n, y, r, arm, seed, q):
    torch.manual_seed(seed)
    model = Student(n, z.shape[1], arm in ("mlp", "gain", "label")).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001, foreach=False)
    f, v = r == "F", r == "V"

    def gpu(x):
        return torch.as_tensor(x, dtype=torch.float32, device="cuda")

    x, xv, t, tv = map(gpu, (z[f], z[v], y[f], y[v]))
    soft = None if q is None else gpu(q)
    pos = float((y[f] == 0).sum() / (y[f] == 1).sum())
    w = torch.where(t == 1, pos, 1.0)
    vw = torch.where(tv == 1, pos, 1.0)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    history = []
    best = float("inf")
    for epoch in range(1, st.EPOCHS + 1):
        running = torch.zeros((), device="cuda")
        for ix in torch.randperm(len(x), generator=rng, device="cuda").split(st.BATCH):
            optimizer.zero_grad(set_to_none=True)
            value = objective(model(x[ix]), t[ix], w[ix], arm, None if soft is None else soft[ix])
            value.backward()
            optimizer.step()
            running += value.detach() * len(ix)
        with torch.no_grad():
            val = float(F.binary_cross_entropy_with_logits(model(xv)[:, -1], tv, weight=vw))
        history.append([epoch, float(running / len(x)), val])
        check(np.isfinite(history[-1]).all(), "nonfinite training")
        if val < best:
            best = val
            chosen = epoch
            state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(state)
    with torch.inference_mode():
        trace = torch.cat([model(gpu(block))[:, -1] for block in np.array_split(z, 32)]).cpu().numpy()
    return (
        dict(state=state, width=z.shape[1], params=sum(p.numel() for p in model.parameters())),
        history,
        chosen,
        trace,
    )


def predictor(pkg):
    p = pkg["prep"]
    if "tree" in pkg:
        return lambda raw: pkg["tree"].predict_proba(encode(raw, p))[:, 1]
    model = Student(p.get("expanded", p["n"]), pkg["width"], pkg["arm"] in ("mlp", "gain", "label"))
    model.load_state_dict(pkg["state"])
    model.eval()

    @torch.inference_mode()
    def predict(raw):
        return np.concatenate(
            [
                model(torch.from_numpy(encode(block, p)))[:, -1].numpy()
                for block in np.array_split(raw, max(1, (len(raw) + 4095) // 4096))
            ]
        ).astype(float)

    return predict


def run(folder, view, arm, seed, raw, p, y, r, soft, log):
    name = f"{view}-{arm}-{seed}"
    path = folder / name
    log.stage = name
    print(folder.name, name, flush=True)
    if (path / "done.json").exists():
        pkg, stats = st.restore(path)
        check(stats["name"] == name, "stage identity")
        with np.load(path / "trace.npz", allow_pickle=False) as t:
            return pkg, stats, t["alarm"]
    if path.exists():
        path.rename(folder / (name + "-partial-" + str(time.time_ns())))
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    z = encode(raw, p)
    pkg = dict(prep=p, arm=arm)
    f, e = r == "F", r == "E"
    history = []
    chosen = gpu = None
    if arm in TREES:
        with threadpool_limits(limits=6):
            model = tree(arm).fit(z[f], y[f])
        if arm == "rf":
            model.n_jobs = 1
        pkg["tree"] = model
    else:
        params, history, chosen, gpu = fit_net(z, p.get("expanded", p["n"]), y, r, arm, seed, soft)
        pkg.update(params)
    seconds = time.perf_counter() - start
    with threadpool_limits(limits=1):
        predict = predictor(pkg)
        scores = predict(raw)
        alarm, stats = st.decision(scores, y, r)
        pkg["cut"] = stats["cut"]
        times, rate = st.timed(predict, raw[e])
        single = np.array([predict(row[None, :])[0] for row in raw[e][:512]])
    neg = scores[e & (y == 0)]
    stats.update(
        name=name,
        view=view,
        arm=arm,
        seed=seed,
        epoch=chosen,
        fit_seconds=seconds,
        params=pkg.get("params"),
        rank_tp=int((scores[e & (y == 1)] > np.sort(neg)[-1 - stats["limit"]]).sum()),
        p95_ms=float(np.percentile(times, 95) / 1e6),
        batch_rps=float(rate),
        cpu_single_diff=int(((single > stats["cut"]) != alarm[e][:512]).sum()),
        gpu_alarm_diff=None if gpu is None else int(((gpu.astype(float) > stats["cut"]) != alarm).sum()),
        gpu_peak_bytes=torch.cuda.max_memory_allocated(),
    )
    st.save_stage(path, pkg, stats, scores, alarm, times, history, gpu)
    return pkg, stats, alarm


def screen(frame):
    full = frame[frame["view"] == "seven"]

    def block(arm):
        b = full[full.arm == arm].set_index(["fold", "seed"]).sort_index()
        check(list(b.index) == [(h, k) for h in range(4) for k in st.SEEDS], "incomplete arm")
        return b

    cand = block("trajectory")

    def compliant(b):
        return bool(b.passes.all() and (b.cpu_single_diff == 0).all())

    required = (int(cand.attacks.sum()) + 199) // 200
    result = {}
    for arm in (*ARMS, "gain", "label", "prefix", "final", "repeat", "shuffle"):
        b = block(arm)
        diff = cand.tp - b.tp
        rounds = diff.groupby(level=0).sum()
        seeds = diff.groupby(level=1).sum()
        rank = int((cand.rank_tp - b.rank_tp).sum())
        result[arm] = dict(
            delta=int(diff.sum()),
            rank_delta=rank,
            by_round=rounds.tolist(),
            by_seed=seeds.tolist(),
            compliant=compliant(b),
            passed=bool(
                compliant(b)
                and diff.sum() >= required
                and (rounds > 0).sum() >= 3
                and (seeds > 0).sum() >= 2
                and rank > 0
            ),
        )
    hgb = full[full.arm == "hgb"]
    smaller = bool(
        cand.deploy_bytes.max() < hgb.deploy_bytes.min() and cand.p95_ms.median() < hgb.p95_ms.median()
    )
    return dict(
        development_only=True,
        candidate_compliant=compliant(cand),
        required=required,
        comparisons=result,
        smaller_and_faster=smaller,
        teacher_compliant=compliant(hgb),
        advance=bool(compliant(cand) and smaller and all(v["passed"] for v in result.values())),
    )


def study(data, out, log):
    base, _ = raw_view(data, "five")
    bucket, roles = rotations(base)
    check(np.array_equal(roles[4], data.role), "legacy identity")
    data[["sample_id", "feature_hash", "label", "attack_cat", "role"]].assign(bucket=bucket).to_parquet(
        out / "identity.parquet", index=False
    )
    y = data.label.to_numpy(dtype=int)
    rows = []
    pairs = []
    for h, r in enumerate(roles[:4]):
        folder = out / f"round{h}"
        folder.mkdir(exist_ok=True)
        f = r == "F"
        calls = {}
        for view in VIEWS:
            raw, fields = raw_view(data, view)
            p = prep(raw, f, fields)

            def stage(arm, seed=17, soft=None, settings=None):
                pkg, m, alarm = run(
                    folder, view, arm, seed, raw, settings if settings is not None else p, y, r, soft, log
                )
                rows.append(
                    dict(
                        m,
                        fold=h,
                        recon=int(alarm[(r == "E") & (data.attack_cat.to_numpy() == "Reconnaissance")].sum()),
                    )
                )
                calls[view, arm, seed] = alarm
                return pkg

            teacher = stage("hgb")["tree"]
            if view == "seven":
                stage("small")
                stage("rf")
                log.stage = "OOF-" + str(h)
                inner = buckets(st.normalize(base[f], st.preprocessor(base, f, True))) // 2
                with threadpool_limits(limits=6):
                    q = fold_targets(raw[f], y[f], fields, inner)
                perms = np.stack([permutation(y[f], inner, k) for k in st.SEEDS])
                path = folder / "supervision.npz"
                if path.exists():
                    with np.load(path, allow_pickle=False) as old:
                        check(
                            all(
                                np.array_equal(old[k], v)
                                for k, v in dict(q=q, inner=inner, perms=perms, role=r).items()
                            ),
                            "resume drift",
                        )
                else:
                    temp = folder / "supervision.tmp.npz"
                    np.savez_compressed(temp, q=q, inner=inner, perms=perms, role=r)
                    temp.replace(path)
                n = p["n"]
                cuts, _ = st.plans(encode(raw[f], p)[:, :n], y[f], st.hgb_nodes(teacher)[:n])
            for j, seed in enumerate(st.SEEDS):
                for arm in ARMS:
                    stage(arm, seed)
                if view == "seven":
                    for arm, kind in [("label", "label"), ("gain", "teacher")]:
                        stage(arm, seed, settings=dict(p, cuts=cuts[kind], expanded=n * 8))
                    for arm in EXTRA:
                        stage(arm, seed, None if arm == "prefix" else q[perms[j]] if arm == "shuffle" else q)
        for seed in st.SEEDS:
            for (view, arm, k), alarm in calls.items():
                if (k == seed or arm in TREES) and arm != "trajectory":
                    pairs.extend(
                        st.compare(
                            f"round{h}-trajectory-{seed}",
                            view + "-" + arm,
                            calls["seven", "trajectory", seed],
                            alarm,
                            y,
                            r,
                            data.attack_cat.to_numpy(),
                        )
                    )
        pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
        pd.DataFrame(pairs).to_csv(out / "pairs.csv", index=False)
    frame = pd.DataFrame(rows)
    check(
        len(rows) == 4 * (6 + 15 * len(st.SEEDS)) and not frame.duplicated(["fold", "name"]).any(), "matrix"
    )
    st.write(out / "screen.json", screen(frame))

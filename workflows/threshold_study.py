"""Laboratory-only UNSW development screen. Never open calibration or test."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time
import sys
import traceback
import zipfile

import joblib
import numpy as np
import pandas as pd
import psutil
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from ids.data import load_partition, FEATURES
from ids.models import FeaturePreprocessor
from .threshold_transfer import plans, hgb_nodes
from .scan_teacher_audit.resources import ResourceLog

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "train": "0812b8867aac98ad143f8651cd96d6edddaa22c5e2f36cf6c6077a2b9083fd6a",
    "validation": "95e4004ce335cf847e596a1b367e619426d008ee6f81d5964cc050b1b835a2ca",
}
FIELDS = {
    "eight": "dur sbytes dbytes rate sttl dttl sload ct_state_ttl".split(),
    "five": "dur sbytes dbytes rate sload".split(),
    "sixteen": "dur dpkts sbytes dbytes rate sttl dttl sload dload sinpkt dinpkt tcprtt synack smean dmean ct_state_ttl".split(),
}
FIELDS["all"] = list(FEATURES)
SEEDS = (17, 29, 43)
EPOCHS = 160
BATCH = 2048
ARMS = ("raw", "log", "continuous", "quantile", "label", "matched", "teacher", "kd")
TREES = ("hgb", "rf")


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def roles(hashes):
    # Fitting, checkpoint selection, normal-only calibration, by whole feature group.
    code = np.array([int(hashlib.sha256(("tt-v1/" + h).encode()).hexdigest()[:12], 16) % 10 for h in hashes])
    return np.where(code < 8, "F", np.where(code == 8, "V", "C"))


def inputs(folder):
    frames = []
    for split, digest in FILES.items():
        if sha(folder / (split + ".parquet")) != digest:
            raise ValueError("Expected archived prepared-v1 " + split)
        frame = load_partition(folder, split)
        frame["role"] = roles(frame.feature_hash) if split == "train" else "E"
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    if not data.sample_id.is_unique or data.groupby("feature_hash").role.nunique().max() != 1:
        raise ValueError("Partition contamination")
    if set(data.role) != {"F", "V", "C", "E"} or data.groupby("role").label.nunique().min() != 2:
        raise ValueError("Missing label support")
    return data


def line(negative):
    v = np.asarray(negative, dtype=np.float64)
    if v.ndim != 1 or not len(v) or not np.isfinite(v).all():
        raise ValueError("Invalid normal scores")
    k = len(v) - 1 - len(v) * 8 // 1000
    return float(np.partition(v, k)[k])


def decision(scores, y, role):
    s = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(s).all():
        raise ValueError("Nonfinite scores")
    c = (role == "C") & (y == 0)
    e = role == "E"
    cut = line(s[c])
    pred = s > cut
    a = e & (y == 1)
    b = e & (y == 0)
    fp = int(pred[b].sum())
    stats = dict(
        cut=cut,
        cal_normal=int(c.sum()),
        cal_fp=int(pred[c].sum()),
        normal=int(b.sum()),
        fp=fp,
        limit=int(b.sum()) // 100,
        passes=fp <= int(b.sum()) // 100,
        attacks=int(a.sum()),
        tp=int(pred[a].sum()),
        recall=float(pred[a].mean()),
    )
    return pred, stats


def normalize(raw, prep):
    values = np.where(np.isnan(raw), prep["median"], raw)
    if prep["log"]:
        values = np.sign(values) * np.log1p(np.abs(values))
    return ((values - prep["center"]) / prep["scale"]).astype(np.float32)


def preprocessor(raw, fit, log):
    sub = raw[fit]
    med = np.nanmedian(sub, axis=0)
    if not np.isfinite(med).all():
        raise ValueError("Missing training column")
    filled = np.where(np.isnan(sub), med, sub)
    if log:
        filled = np.sign(filled) * np.log1p(np.abs(filled))
    sc = StandardScaler().fit(filled)
    return dict(median=med, center=sc.mean_, scale=sc.scale_, log=log)


def network(width, hidden):
    a, b = hidden
    return nn.Sequential(nn.Linear(width, a), nn.ReLU(), nn.Linear(a, b), nn.ReLU(), nn.Linear(b, 1))


def encode(raw, package):
    if isinstance(package["prep"], FeaturePreprocessor):
        return package["prep"].transform(pd.DataFrame(raw, columns=package["features"]))
    z = normalize(raw, package["prep"])
    return package["cuts"].encode(z) if package["cuts"] is not None else z


def predictor(package):
    if "tree" in package:
        tree = package["tree"]
        return lambda raw: tree.predict_proba(encode(raw, package))[:, 1]
    net = network(package["width"], package["hidden"])
    net.load_state_dict(package["state"])
    net.eval()

    def predict(raw):
        with torch.inference_mode():
            return net(torch.from_numpy(encode(raw, package))).flatten().numpy().astype(np.float64)

    return predict


def fit_student(features, labels, role, seed, wide, q=None):
    torch.manual_seed(seed)
    hidden = (39, 16) if wide == "width39" else ((64, 32) if wide else (32, 16))
    net = network(features.shape[1], hidden).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001, foreach=False)
    fit = role == "F"
    tune = role == "V"

    def gpu(x):
        return torch.as_tensor(x, dtype=torch.float32, device="cuda")

    x = gpu(features[fit])
    v = gpu(features[tune])
    y = gpu(labels[fit])
    vy = gpu(labels[tune])
    target = y if q is None else 0.7 * y + 0.3 * gpu(q)
    pos = float((labels[fit] == 0).sum() / (labels[fit] == 1).sum())
    w = torch.where(y == 1, pos, 1.0)
    vw = torch.where(vy == 1, pos, 1.0)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    best = float("inf")
    history = []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        running = torch.zeros((), device="cuda")
        for ix in torch.randperm(len(x), generator=rng, device="cuda").split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(net(x[ix]).flatten(), target[ix], weight=w[ix])
            loss.backward()
            opt.step()
            running += loss.detach() * len(ix)
        net.eval()
        with torch.no_grad():
            val = float(F.binary_cross_entropy_with_logits(net(v).flatten(), vy, weight=vw))
        history.append([epoch, float(running / len(x)), val])
        if not np.isfinite(history[-1]).all():
            raise ValueError("Nonfinite objective")
        if val < best:
            best = val
            chosen = epoch
            state = {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state)
    with torch.inference_mode():
        trace = torch.cat([net(gpu(b)).flatten() for b in np.array_split(features, 16)]).cpu().numpy()
    return dict(width=x.shape[1], hidden=hidden, state=state), history, chosen, trace


def timed(predict, raw):
    # Single-thread resident-model scores, from numeric fields through model.
    for row in raw[:32]:
        predict(row[None, :])
    times = []
    for row in raw[:512]:
        t = time.perf_counter_ns()
        predict(row[None, :])
        times.append(time.perf_counter_ns() - t)
    begin = time.perf_counter()
    for _ in range(3):
        predict(raw[:4096])
    return times, 3 * len(raw[:4096]) / (time.perf_counter() - begin)


def save_stage(folder, model, summary, scores, alarm, times, history, gpu_trace=None):
    folder.mkdir(exist_ok=False)
    joblib.dump(model, folder / "deploy.joblib", compress=0)
    np.savez_compressed(
        folder / "trace.npz",
        scores=scores,
        alarm=alarm,
        time_ns=times,
        gpu_scores=np.array([]) if gpu_trace is None else gpu_trace,
    )
    write(folder / "history.json", history)
    summary["deploy_bytes"] = (folder / "deploy.joblib").stat().st_size
    write(folder / "metrics.json", summary)
    write(folder / "done.json", {p.name: sha(p) for p in folder.iterdir()})


def restore(folder):
    files = json.loads((folder / "done.json").read_text())
    if set(files) != {"metrics.json", "history.json", "trace.npz", "deploy.joblib"} or any(
        sha(folder / k) != v for k, v in files.items()
    ):
        raise ValueError("Damaged stage " + folder.name)
    return joblib.load(folder / "deploy.joblib"), json.loads((folder / "metrics.json").read_text())


def run_stage(base, name, arm, seed, raw, prep, cutplan, y, role, soft, log):
    saved = base / name
    if (saved / "done.json").exists():
        model, summary = restore(saved)
        with np.load(saved / "trace.npz") as f:
            return model, summary, f["alarm"]
    if saved.exists():
        saved.rename(base / (name + "-partial-" + str(time.time_ns())))
    log.stage = name + "-fit"
    start = now()
    begin = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    fit = role == "F"
    package = dict(prep=prep, cuts=cutplan, features=FIELDS[name.split("-")[0]], arm=arm)
    z = encode(raw, package)
    history = []
    epoch = None
    gpu_trace = None
    if arm in TREES:
        if arm == "rf":
            tree = RandomForestClassifier(
                n_estimators=200, max_depth=16, class_weight="balanced", n_jobs=6, random_state=seed
            )
        else:
            tree = HistGradientBoostingClassifier(
                max_iter=100,
                max_leaf_nodes=31,
                class_weight="balanced",
                early_stopping=False,
                random_state=seed,
            )
        with threadpool_limits(limits=6):
            tree.fit(z[fit], y[fit])
        if arm == "rf":
            tree.n_jobs = 1
        package["tree"] = tree
    else:
        params, history, epoch, gpu_trace = fit_student(
            z, y, role, seed, "width39" if arm == "width39" else arm in ("raw", "log", "kd", "shuffle"), soft
        )
        package.update(params)
    fit_seconds = time.perf_counter() - begin
    log.stage = name + "-cpu"
    with threadpool_limits(limits=1):
        predict = predictor(package)
        scores = predict(raw)
        alarm, stats = decision(scores, y, role)
        package["cut"] = stats["cut"]
        times, rate = timed(predict, raw[role == "E"])
        one = np.array([predict(row[None, :])[0] for row in raw[role == "E"][:512]])
    stats.update(
        name=name,
        arm=arm,
        seed=seed,
        start=start,
        end=now(),
        fit_seconds=fit_seconds,
        fit_rps=float(fit.sum() / fit_seconds),
        device="cpu" if arm in TREES else "cuda:0",
        epoch=epoch,
        gpu_peak_bytes=torch.cuda.max_memory_allocated(),
        process_rss_snapshot=psutil.Process().memory_info().rss,
        p50_ms=float(np.median(times) / 1e6),
        p95_ms=float(np.percentile(times, 95) / 1e6),
        batch_rps=rate,
        cpu_single_diff=int(((one > stats["cut"]) != alarm[role == "E"][:512]).sum()),
        gpu_alarm_diff=None
        if gpu_trace is None
        else int(((gpu_trace.astype(float) > stats["cut"]) != alarm).sum()),
    )
    save_stage(saved, package, stats, scores, alarm, times, history, gpu_trace)
    return package, stats, alarm


def compare(name, reference, student, baseline, y, role, families):
    for group in ["ALL", *sorted(set(families[role == "E"]))]:
        subset = role == "E"
        if group != "ALL":
            subset = subset & (families == group)
        for truth in (0, 1):
            ix = subset & (y == truth)
            if ix.any():
                yield dict(
                    name=name,
                    reference=reference,
                    family=group,
                    label=truth,
                    n=int(ix.sum()),
                    gain=int((student & ~baseline & ix).sum()),
                    lost=int((~student & baseline & ix).sum()),
                    both=int((student & baseline & ix).sum()),
                    neither=int((~student & ~baseline & ix).sum()),
                )


def study(data, out, log):
    role = data.role.to_numpy()
    y = data.label.to_numpy(dtype=np.int64)
    families = data.attack_cat.astype(str).to_numpy()
    f = role == "F"
    data[["sample_id", "feature_hash", "role", "label", "attack_cat"]].to_parquet(
        out / "identity.parquet", index=False
    )
    metrics = []
    comparisons = []
    stages = out / "stages"
    stages.mkdir(exist_ok=True)
    for view, fields in FIELDS.items():
        if view == "all":
            raw = data[fields].to_numpy(dtype=object)
            pre = FeaturePreprocessor.fit(data.loc[f, fields], fields)
            for seed in SEEDS:
                name = f"all-{seed}-raw"
                print(name, flush=True)
                _, stats, _ = run_stage(stages, name, "raw", seed, raw, pre, None, y, role, None, log)
                metrics.append(stats)
            continue
        raw = data[fields].to_numpy(dtype=np.float64)
        prep = preprocessor(raw, f, False)
        logprep = preprocessor(raw, f, True)
        normalized = normalize(raw[f], prep)
        for seed in SEEDS:
            prefix = f"{view}-{seed}-"
            alarms = {}

            def run(arm, cut=None, soft=None):
                print(prefix + arm, flush=True)
                package, stats, pred = run_stage(
                    stages,
                    prefix + arm,
                    arm,
                    seed,
                    raw,
                    logprep if arm == "log" else prep,
                    cut,
                    y,
                    role,
                    soft,
                    log,
                )
                metrics.append(stats)
                alarms[arm] = pred
                return package

            if view == "sixteen":
                run("raw")
                run("log")
                continue
            teacher = run("hgb")
            run("rf")
            log.stage = prefix + "plan"
            start = time.perf_counter()
            with threadpool_limits(limits=6):
                candidates, audit = plans(normalized, y[f], hgb_nodes(teacher["tree"]))
                q = teacher["tree"].predict_proba(normalized)[:, 1]
            tc = candidates["teacher"].encode(normalized)
            mc = candidates["matched"].encode(normalized)
            changed = int(np.any(tc != mc, axis=1).sum())
            if not all(
                int(np.any(tc[:, 8 * j : 8 * j + 8] != mc[:, 8 * j : 8 * j + 8], axis=1).sum())
                == row["rows_changed"]
                for j, row in enumerate(audit)
            ):
                raise ValueError("Replacement counts disagree")
            write(
                out / (prefix + "plan.json"),
                dict(
                    fields=fields,
                    changes=changed,
                    rows=len(q),
                    audit=audit,
                    construction_and_query_seconds=time.perf_counter() - start,
                    teacher_query_rows=len(q),
                ),
            )
            for arm in ARMS:
                run(arm, candidates.get(arm), q if arm == "kd" else None)
            for ref in (*TREES, *ARMS):
                if ref != "teacher":
                    comparisons.extend(
                        compare(prefix + "teacher", ref, alarms["teacher"], alarms[ref], y, role, families)
                    )
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(comparisons).to_csv(out / "comparisons.csv", index=False)
    expected = len(SEEDS) * (2 * (len(ARMS) + len(TREES)) + 3)
    if len(metrics) != expected or len({m["name"] for m in metrics}) != expected:
        raise ValueError("Incomplete fixed matrix")


def bundle(out, stem="threshold-transfer"):
    exclude = {
        f"{stem}-results.zip",
        f"{stem}-results.partial",
        f"{stem}-results.zip.sha256.json",
        "manifest.json",
    }
    paths = [p for p in sorted(out.rglob("*")) if p.is_file() and not (p.parent == out and p.name in exclude)]
    manifest = {p.relative_to(out).as_posix(): sha(p) for p in paths}
    write(out / "manifest.json", manifest)
    path = out / f"{stem}-results.zip"
    tmp = path.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for p in [*paths, out / "manifest.json"]:
            z.write(p, p.relative_to(out).as_posix())
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None or len(z.namelist()) != len(paths) + 1:
            raise ValueError("ZIP verification failed")
    tmp.replace(path)
    write(
        path.with_suffix(".zip.sha256.json"),
        dict(file=path.name, bytes=path.stat().st_size, sha256=sha(path)),
    )
    print("Archive", path, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--preflight", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--paths", action="store_true")
    modes.add_argument("--edge", action="store_true")
    modes.add_argument("--union", action="store_true")
    modes.add_argument("--mean48", type=Path)
    modes.add_argument("--trajectory", action="store_true")
    args = parser.parse_args()
    stem = "path-transfer" if args.paths else "threshold-transfer"
    if args.edge:
        stem = "edge-transfer"
    if args.union:
        stem = "union48"
    if args.mean48:
        stem = "mean48"
    if args.trajectory:
        stem = "trajectory"
    project = args.project_root.resolve(strict=True)
    required = {"train": FILES["train"]} if args.union or args.mean48 or args.trajectory else FILES
    candidates = (
        [args.prepared]
        if args.prepared
        else [
            project / "代码/tracelight-ids/data/prepared-v1",
            project.parent / "data/prepared-v1",
            project / "data/prepared-v1",
        ]
    )
    folder = next(
        (
            p
            for p in candidates
            if all(
                (p / (k + ".parquet")).is_file() and sha(p / (k + ".parquet")) == v
                for k, v in required.items()
            )
        ),
        None,
    )
    if folder is None:
        raise ValueError("Supply -Prepared with matching Stage 2 prepared-v1. Do not regenerate.")
    if sklearn.__version__ != "1.5.1":
        raise ValueError("Requires scikit-learn 1.5.1")
    if not torch.cuda.is_available() or "4090D" not in torch.cuda.get_device_name(0).replace(" ", ""):
        raise ValueError("Expected laboratory RTX 4090 D as cuda:0")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(17)
    gpu = torch.cuda.get_device_name(0)
    if args.mean48:
        from . import mean48

        if sha(args.mean48) != mean48.SOURCE:
            raise ValueError("Expected Union48 archive")
    if args.union or args.mean48 or args.trajectory:
        from . import union48

        train = load_partition(folder, "train")
        train["role"] = roles(train.feature_hash)
        data = union48.partition(train, FIELDS["five"])
        if len(data) != 97961 or not data.sample_id.is_unique:
            raise ValueError("Original F identity mismatch")
    else:
        data = inputs(folder)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True
    ).strip():
        raise ValueError("Use a clean lab checkout")
    config = dict(
        commit=commit,
        study=stem,
        files=required,
        fields=FIELDS,
        seeds=list(SEEDS),
        epochs=EPOCHS,
        batch=BATCH,
        gpu=gpu,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        sklearn=sklearn.__version__,
        python=platform.python_version(),
        pandas=pd.__version__,
        numpy=np.__version__,
        cpu_threads_fit=6,
        cpu_threads_predict=1,
        student_device="cuda:0",
        tree_device="cpu",
        roles={
            k: {"normal": int((g.label == 0).sum()), "attack": int((g.label == 1).sum())}
            for k, g in data.groupby("role")
        },
    )
    if args.trajectory:
        from . import trajectory

        config["fields"] = {view: trajectory.raw_view(data.iloc[:1], view)[1] for view in trajectory.VIEWS}
        config["marks"] = list(trajectory.MARKS)
        config["trajectory_sha"] = sha(Path(trajectory.__file__))
    config = json.loads(json.dumps(config, allow_nan=False))
    print(json.dumps(config, indent=2), flush=True)
    if args.preflight:
        return
    parent = (project / "实验归档").resolve(strict=True)
    if args.resume:
        out = args.resume.resolve(strict=True)
        if out.parent != parent or not out.name.startswith((stem + "-")):
            raise ValueError("Resume only a lab result directory")
        if json.loads((out / "config.json").read_text()) != config:
            raise ValueError("Resume configuration differs")
    else:
        out = parent / ((stem + "-") + time.strftime("%Y%m%d-%H%M%S"))
        out.mkdir()
        write(out / "config.json", config)
    print("Output", out, flush=True)
    attempt = str(time.time_ns())
    status = dict(start=now(), complete=False, role="development_only")
    try:
        with ResourceLog(out / ("resources-" + attempt + ".csv")) as log:
            log.stage = "device-check"
            sample = network(64, (32, 16)).cuda()
            batch = torch.ones(BATCH, 64, device="cuda")
            sample(batch).sum().backward()
            torch.cuda.synchronize()
            if not all(p.grad is not None and p.grad.is_cuda for p in sample.parameters()):
                raise RuntimeError("Failed CUDA check")
            status["probe_device"] = str(batch.device)
            status["probe_peak_bytes"] = torch.cuda.max_memory_allocated()
            del sample, batch
            if args.trajectory:
                from . import trajectory

                trajectory.study(data, out, log)
            elif args.mean48:
                mean48.study(sys.modules[__name__], data, out, log, args.mean48)
            elif args.union:
                union48.study(sys.modules[__name__], data, out, log)
            elif args.edge:
                from . import edge_transfer

                edge_transfer.study(sys.modules[__name__], data, out, log)
            elif args.paths:
                from . import path_transfer

                path_transfer.study(sys.modules[__name__], data, out, log)
            else:
                study(data, out, log)
        if log.error:
            raise RuntimeError(str(log.error))
        status["complete"] = True
    except BaseException:
        (out / ("error-" + attempt + ".txt")).write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        status["end"] = now()
        write(out / "receipt.json", status)
        write(out / ("attempt-" + attempt + ".json"), status)
        bundle(out, stem)


if __name__ == "__main__":
    main()

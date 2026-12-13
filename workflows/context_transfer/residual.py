"""Post-hoc accounting on the laboratory v1.2 files. No inference or optimizer."""

from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import time
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as csv

from .source import member_blocks
from .ceilings import bounds, score_bounds
from .coverage import audit
from workflows.scan_teacher_audit.resources import ResourceLog

PARENT = "fe7c2b1d2fc64bc5352d8cac94f96dbe426bbc3c"
ROOT = Path(__file__).resolve().parents[2]
MODELS = ("teacher", "student17", "student29", "student43")
DAYS = ("2018-02-28", "2018-03-01", "2018-03-02", "2018-02-14", "2018-02-16")
KINDS = ("scan", "BENIGN", "attempted", "other")


def locate(project, explicit):
    candidates = [explicit] if explicit else list((project / "实验归档").glob("context-transfer-v1-*"))
    ok = []
    for path in candidates:
        if not (path / "report.json").is_file():
            continue
        report = json.loads((path / "report.json").read_text(encoding="utf-8-sig"))
        if report["commit"] == PARENT and all((path / d / "evidence.parquet").is_file() for d in DAYS):
            ok.append(path)
    if len(ok) != 1:
        raise ValueError(f"Use --run for one complete lab run, found {ok}")
    return ok[0]


def labels(frame):
    scan = frame.scan.to_numpy()
    normal = frame.normal.to_numpy()
    benign = frame.label.eq("BENIGN").to_numpy()
    if np.any(scan & normal) or np.any(benign & ~normal):
        raise ValueError("Overlapping populations")
    return np.select([scan, benign, normal], [0, 1, 2], default=3).astype(np.int8)


def threshold(values, room):
    """Exclude the entire boundary tie block. Do not spend the history budget twice."""
    if room < 0:
        raise ValueError("History alone exceeds the calibration allowance")
    if not np.isfinite(values).all():
        raise ValueError("Invalid score")
    if room >= len(values):
        return -1.0
    k = len(values) - 1 - room
    return float(np.partition(values, k)[k])


def masks(frame, cuts=None):
    rule = frame.tcp_0.to_numpy()
    eligible = ~rule & ~frame.gate.to_numpy()
    bits = np.zeros(len(frame), np.uint8)
    for name in MODELS:
        flag = (
            frame[name + "_alarm"].to_numpy()
            if cuts is None
            else frame[name].to_numpy(dtype=float) > cuts[name]
        )
        bits = bits * 2 + flag.astype(np.uint8)
    return rule, eligible, bits


def summarize(frame, day, protocol, cuts):
    rule, eligible, code = masks(frame, cuts)
    kind = labels(frame)
    table = np.bincount(16 * kind[eligible] + code[eligible], minlength=64).reshape(4, 16)
    groups = [
        (day, protocol, KINDS[k], format(v, "04b"), int(table[k, v])) for k in range(4) for v in range(16)
    ]
    n = int(frame.normal.sum())
    summary = []
    for name, bit in zip(("history",) + MODELS, (0, 8, 4, 2, 1)):
        add = eligible & ((code & bit) != 0)
        pred = rule | add
        hits = np.bincount(kind[pred], minlength=4)
        fp = int(hits[1] + hits[2])
        forest = eligible & ((code & 8) != 0)
        teacher_only = forest & ~add
        model_only = add & ~forest
        summary.append(
            dict(
                day=day,
                protocol=protocol,
                model=name,
                n_normal=n,
                fp=fp,
                limit=n // 100,
                passes=fp <= n // 100,
                benign_fp=int(hits[1]),
                attempted_fp=int(hits[2]),
                scans=int(frame.scan.sum()),
                scan_tp=int(hits[0]),
                other_hits=int(hits[3]),
                extra_scan=int((add & (kind == 0)).sum()),
                teacher_only_scan=int((teacher_only & (kind == 0)).sum()),
                student_only_scan=int((model_only & (kind == 0)).sum()),
                teacher_only_normal=int((teacher_only & frame.normal.to_numpy()).sum()),
                student_only_normal=int((model_only & frame.normal.to_numpy()).sum()),
                teacher_only_other=int((teacher_only & (kind == 3)).sum()),
                student_only_other=int((model_only & (kind == 3)).sum()),
                exclusive_scan=int(table[0, bit]) if bit else None,
                exclusive_benign=int(table[1, bit]) if bit else None,
                exclusive_attempted=int(table[2, bit]) if bit else None,
            )
        )
    return groups, summary


def clock_features(folder, frame):
    e = pd.read_parquet(folder / "tcp_clocks.parquet")
    idx = e.index.to_numpy()
    if (
        not e.index.is_unique
        or not np.issubdtype(idx.dtype, np.integer)
        or idx.min() < 0
        or idx.max() >= len(frame)
    ):
        raise ValueError("Expected distinct original source rows")
    expected = np.zeros(len(frame), bool)
    expected[idx] = e.prior_ports.to_numpy() >= 2
    if not np.array_equal(expected, frame.tcp_0.to_numpy()):
        raise ValueError("Clock row identity mismatch")
    return e


def concentration(folder, frame, day, cuts):
    e = clock_features(folder, frame)
    kinds = labels(frame)
    out = []
    for protocol, lines in (("original", None), ("shared", cuts)):
        _, eligible, bits = masks(frame, lines)
        keep = eligible & ((bits != 0) | (kinds == 0))
        rows = np.flatnonzero(keep)
        sample = e.reindex(rows).copy()
        sample["family"] = kinds[rows]
        sample["code"] = bits[rows]
        sample["minute"] = sample.end // 60_000_000
        sample["pair_port"] = pd.factorize(pd.MultiIndex.from_frame(sample[["pair", "Dst Port"]]))[0].astype(
            float
        )
        sample.loc[sample.pair.isna(), "pair_port"] = np.nan
        for (k, v), g in sample.groupby(["family", "code"]):
            rec = dict(
                day=day,
                protocol=protocol,
                family=KINDS[k],
                code=format(v, "04b"),
                rows=len(g),
                no_tcp_clock=int(g.pair.isna().sum()),
                zero_history=int(g.prior_ports.eq(0).sum()),
                one_history=int(g.prior_ports.eq(1).sum()),
            )
            for col in ("pair", "Dst Port", "minute", "pair_port"):
                freq = g[col].value_counts()
                rec[col + "_unique"] = len(freq)
                rec[col + "_max"] = int(freq.max()) if len(freq) else 0
            out.append(rec)
    return out


def raw_overlap(raw, day, frame, cuts, fields, rooms):
    """Exact parsed 24-tuples, before imputation/scaling. Read cached compressed bytes only."""
    from ids.cicids import _numeric
    import pyarrow.compute as pc

    desc = json.loads((ROOT / "configs/context_transfer_days.json").read_text(encoding="utf-8-sig"))[day]
    _, eligible, original = masks(frame)
    shared = masks(frame, cuts)[2]
    truth = labels(frame)
    # Store only raw rows needed by this comparison. No model or preprocessor is loaded.
    keep = eligible & ((truth == 0) | (truth == 1) | (truth == 2))
    matrix = np.empty((int(keep.sum()), len(fields)), np.float64)
    pos = offset = 0
    for block in member_blocks(raw, day, desc, cached_only=True):
        tab = csv.read_csv(
            pa.py_buffer(block),
            convert_options=csv.ConvertOptions(
                include_columns=fields + ["Label"], column_types={k: pa.string() for k in fields + ["Label"]}
            ),
        )
        stop = offset + len(tab)
        if not np.array_equal(tab["Label"].to_numpy(), frame.label.iloc[offset:stop].to_numpy()):
            raise ValueError("Cached label order mismatch")
        take = np.flatnonzero(keep[offset:stop])
        batch = tab.take(take)
        for col, k in enumerate(fields):
            enc = pc.dictionary_encode(batch[k].combine_chunks())
            if enc.null_count:
                raise ValueError("Null raw field")
            lookup = _numeric(pd.Series(enc.dictionary.to_pylist(), dtype=object), k).to_numpy()
            vals = lookup[enc.indices.to_numpy()]
            vals[~np.isfinite(vals)] = np.nan
            vals[vals == 0] = 0.0
            matrix[pos : pos + len(take), col] = vals
        pos += len(take)
        offset = stop
    if offset != len(frame) or pos != len(matrix):
        raise ValueError("Source row coverage mismatch")
    # A 64-bit hash is used only as a prefilter; verify complete tuples, including missingness.
    keys = pd.util.hash_pandas_object(pd.DataFrame(matrix), index=False).to_numpy()
    is_scan = truth[keep] == 0
    relevant = np.isin(keys, np.unique(keys[is_scan]))
    detail = pd.DataFrame(matrix[relevant], columns=fields)
    groups = detail.groupby(fields, dropna=False, sort=False).ngroup().to_numpy()
    pop = truth[keep][relevant]
    costs = np.bincount(groups[pop != 0], minlength=len(detail))
    stats = []
    profiles = []
    for protocol, code in (("original", original), ("shared", shared)):
        pattern = code[keep][relevant]
        for bit in range(16):
            ids = np.flatnonzero((pattern == bit) & (pop == 0))
            if not len(ids):
                continue
            uid, counts = np.unique(groups[ids], return_counts=True)
            stats.append(
                dict(
                    day=day,
                    protocol=protocol,
                    code=format(bit, "04b"),
                    rows=len(ids),
                    distinct=len(uid),
                    largest=int(counts.max()),
                    colliding_scans=int((costs[groups[ids]] > 0).sum()),
                    matching_normal=int(costs[uid].sum()),
                )
            )
            for feature in fields:
                col = detail[feature].iloc[ids]
                profiles.append(
                    (
                        day,
                        protocol,
                        format(bit, "04b"),
                        feature,
                        len(col),
                        col.nunique(),
                        col.isna().sum(),
                        col.quantile(0.1),
                        col.median(),
                        col.quantile(0.9),
                    )
                )
    uid, counts = np.unique(groups[pop == 0], return_counts=True)
    return stats, profiles, bounds(day, "raw24", counts, costs[uid], rooms)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    project = args.project_root.resolve(strict=True)
    parent = locate(project, args.run)
    meta = json.loads((parent / "report.json").read_text(encoding="utf-8-sig"))
    out = project / "实验归档" / ("context-residual-" + time.strftime("%Y%m%d-%H%M%S"))
    out.mkdir()
    print("Source", parent, "Output", out, flush=True)
    pa.set_cpu_count(6)
    raw = project / "代码/tracelight-ids/data/raw"
    rec = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        source_commit=meta["commit"],
        source_folder=parent.name,
        role="opened_days_only",
        models={k: v["sha256"] for k, v in meta["models"]["models"].items()},
        issues={},
    )
    groups = []
    results = []
    concentrations = []
    overlap = []
    ceilings = []
    profiles = []
    with ResourceLog(out / "resources.csv") as log:
        for day in DAYS:
            log.stage = day + "-tables"
            folder = parent / day
            print(log.stage, flush=True)
            frame = pd.read_parquet(folder / "evidence.parquet")
            if not frame.index.equals(pd.RangeIndex(len(frame))) or len(frame) != meta["days"][day]["rows"]:
                raise ValueError("Unexpected evidence layout")
            if day == DAYS[0]:
                rule, eligible, _ = masks(frame)
                normal = frame.normal.to_numpy()
                budget = int(normal.sum()) * 8 // 1000
                spent = int((normal & rule).sum())
                cuts = {
                    name: threshold(frame[name].to_numpy()[normal & eligible], budget - spent)
                    for name in MODELS
                }
                rec["calibration"] = dict(
                    day=day, budget=budget, history_fp=spent, remaining=budget - spent, strict_above=cuts
                )
            for protocol, lines in (("original", None), ("shared", cuts)):
                g, m = summarize(frame, day, protocol, lines)
                groups.extend(g)
                results.extend(m)
                if protocol == "original":
                    original = pd.read_csv(folder / "metrics.csv")
                    for row in m[1:]:
                        ref = original[
                            (original.model == row["model"]) & (original.method == "tcp_extend")
                        ].iloc[0]
                        if (ref.fp, ref.hits, ref.other_hits) != (
                            row["fp"],
                            row["scan_tp"],
                            row["other_hits"],
                        ):
                            raise ValueError("Parent count mismatch")
                elif day == DAYS[0] and any(r["fp"] > budget for r in m):
                    raise ValueError("Calibration overspent")
            if day in DAYS[:2]:
                concentrations.extend(concentration(folder, frame, day, cuts))
                log.stage = day + "-ceilings"
                rule = frame.tcp_0.to_numpy()
                eligible = ~rule & ~frame.gate.to_numpy()
                normal = frame.normal.to_numpy()
                spent = int((rule & normal).sum())
                rooms = {"daily_1pct": int(normal.sum()) // 100 - spent}
                if day == DAYS[0]:
                    rooms["calibration_0.8pct"] = rec["calibration"]["remaining"]
                for name in MODELS:
                    values = frame[name].to_numpy()
                    limits = score_bounds(
                        day, name, values[eligible & frame.scan.to_numpy()], values[eligible & normal], rooms
                    )
                    for limit in limits:
                        observed = next(r for r in m if r["model"] == name)
                        if observed["fp"] <= spent + limit["room"] and (
                            observed["extra_scan"] > limit["threshold_hits"]
                            or (
                                limit["policy"] == "calibration_0.8pct"
                                and observed["extra_scan"] != limit["threshold_hits"]
                            )
                        ):
                            raise ValueError("Shared alarms inconsistent with tie-aware bound")
                    ceilings.extend(limits)
                log.stage = day + "-raw"
                try:
                    stats, feat, raw_bounds = raw_overlap(
                        raw / "cse-cic-ids2018-corrected",
                        day,
                        frame,
                        cuts,
                        meta["models"]["feature_columns"],
                        rooms,
                    )
                    ceilings.extend(raw_bounds)
                    overlap.extend(stats)
                    profiles.extend(feat)
                except Exception as exc:
                    rec["issues"][day] = repr(exc)
            del frame
        log.stage = "ctu"
        try:
            if not (raw / "ctu-idseval-6/zeek.zip").is_file():
                raise FileNotFoundError("Original CTU cache missing")
            audit(project, out, keep_discrepancy=True)
        except Exception as exc:
            rec["issues"]["ctu"] = repr(exc)
    if log.error:
        rec["issues"]["resource"] = str(log.error)
    pd.DataFrame(groups, columns="day protocol family code rows".split()).to_csv(
        out / "intersection.csv", index=False
    )
    pd.DataFrame(results).to_csv(out / "budget.csv", index=False)
    pd.DataFrame(concentrations).to_csv(out / "concentration.csv", index=False)
    pd.DataFrame(ceilings).to_csv(out / "ceilings.csv", index=False)
    if overlap:
        pd.DataFrame(overlap).to_csv(out / "raw_duplicates.csv", index=False)
        pd.DataFrame(
            profiles, columns="day protocol code feature rows unique missing p10 median p90".split()
        ).to_csv(out / "profiles.csv", index=False)
    (out / "receipt.json").write_text(json.dumps(rec, indent=2, allow_nan=False))
    path = out / "context-residual-results.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in (".csv", ".json"):
                z.write(f, f.name)
    path.with_suffix(".zip.sha256.json").write_text(
        json.dumps(
            dict(
                file=path.name,
                bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    )
    print("Partial" if rec["issues"] else "Complete", path, rec["issues"], flush=True)


if __name__ == "__main__":
    main()

"""Opened-day non-TCP support audit. No fitting, scoring, or data download."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq

from .residual import DAYS, ROOT, MODELS, locate, masks, threshold, clock_features
from .source import member_blocks
from .ceilings import score_bounds

TRAIN = "87e7bc40e055e32d71f9f05badd13d5a26d2282c1d23d2fed196ce06c6431fa1"
FIELDS = {
    "Protocol": "proto",
    "Total Fwd Packet": "nf",
    "Total Bwd packets": "nb",
    "Total Length of Fwd Packet": "bf",
    "Total Length of Bwd Packet": "bb",
    "Fwd Packet Length Max": "mf",
    "Bwd Packet Length Max": "mb",
}
SHAPE = list(FIELDS.values())
VIEWS = {"packet_shape": SHAPE, "student_lengths": ["bf", "bb", "mf", "mb"]}
EXPECTED = {DAYS[0]: (670, 385, 1943), DAYS[1]: (454, 241, 1695)}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def shape(frame):
    x = frame[list(FIELDS)].rename(columns=FIELDS).copy()
    for col in SHAPE:
        v = pd.to_numeric(x[col], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(v).all() or (v % 1 != 0).any() or (v < 0).any():
            raise ValueError("Invalid count or length: " + col)
        x[col] = v.astype("int64")
    return x


def training(path):
    if sha(path) != TRAIN:
        raise ValueError("Wrong stage4 train partition")
    x = pq.read_table(path, columns=[*FIELDS, "raw_label", "label", "source_file", "group_id"]).to_pandas()
    if len(x) != 1282933:
        raise ValueError("Wrong training size")
    y = shape(x)
    y["family"] = np.select(
        [x.label.eq(0), x.raw_label.str.contains("portscan", case=False, na=False)],
        ["normal", "scan"],
        default="other",
    )
    y["source"] = x.source_file
    y["group"] = x.group_id
    return y


def read_opened(parent, raw, day, desc, cuts):
    folder = parent / day
    a = pd.read_parquet(folder / "evidence.parquet")
    if not a.index.equals(pd.RangeIndex(len(a))) or len(a) != desc["full_read_rows"]:
        raise ValueError("Evidence layout")
    tcp = np.zeros(len(a), bool)
    tcp[clock_features(folder, a).index.to_numpy()] = True
    if cuts is None:
        rule, eligible, _ = masks(a)
        normal = a.normal.to_numpy()
        room = int(normal.sum()) * 8 // 1000 - int((normal & rule).sum())
        if room != 17763:
            raise ValueError("Parent calibration mismatch")
        cuts = {m: threshold(a[m].to_numpy()[normal & eligible], room) for m in MODELS}
    _, eligible, bits = masks(a, cuts)
    if not eligible[~tcp].all():
        raise ValueError("Non-TCP unexpectedly gated")
    cols = [*FIELDS, "Timestamp", "Src IP", "Dst IP", "Dst Port", "Label", "Attempted Category"]
    strings = ["Timestamp", "Src IP", "Dst IP", "Label"]
    options = csv.ConvertOptions(
        include_columns=cols, column_types={k: pa.string() if k in strings else pa.int64() for k in cols}
    )
    parts = []
    pos = 0
    for block in member_blocks(raw, day, desc, cached_only=True):
        tab = csv.read_csv(pa.py_buffer(block), convert_options=options)
        stop = pos + len(tab)
        t = tab["Protocol"].to_numpy() == 6
        labels = tab["Label"].to_numpy()
        normal = (labels == "BENIGN") | (tab["Attempted Category"].to_numpy() != -1)
        if not (
            np.array_equal(t, tcp[pos:stop])
            and np.array_equal(labels, a.label.iloc[pos:stop].to_numpy())
            and np.array_equal(normal, a.normal.iloc[pos:stop].to_numpy())
        ):
            raise ValueError("Source row mismatch")
        ix = np.flatnonzero(~t)
        if len(ix):
            b = tab.take(ix).to_pandas()
            u = shape(b)
            u["minute"] = pd.to_datetime(b.Timestamp, format="mixed", utc=True).dt.floor("min")
            u["src"] = b["Src IP"]
            u["dst"] = b["Dst IP"]
            u["port"] = b["Dst Port"]
            u.index = ix + pos
            parts.append(u)
        pos = stop
    if pos != len(a):
        raise ValueError("Incomplete source")
    x = pd.concat(parts)
    if not np.array_equal(x.index.to_numpy(), np.flatnonzero(~tcp)):
        raise ValueError("Non-TCP coverage")
    x["pair"] = pd.factorize(pd.MultiIndex.from_frame(x[["src", "dst"]]))[0]
    x["code"] = bits[x.index]
    x["family"] = np.select(
        [a.scan.to_numpy()[x.index], a.normal.to_numpy()[x.index]], ["scan", "normal"], default="other"
    )
    for m in MODELS:
        x[m] = a[m].to_numpy()[x.index]
    hit = x.code.ge(8)
    scan = x.family.eq("scan")
    if (int(scan.sum()), int((scan & hit).sum()), int((x.family.eq("normal") & hit).sum())) != EXPECTED[
        day
    ] or (scan & (x.code % 8 != 0)).any():
        raise ValueError("Non-TCP counts differ from d1be6b2")
    return x, cuts


def summaries(x, day):
    rows = []
    for (proto, family, code), g in x.groupby(["proto", "family", "code"], sort=True):
        r = dict(day=day, proto=int(proto), family=family, code=format(code, "04b"), rows=len(g))
        for k in ("src", "dst", "pair", "port", "minute"):
            counts = g[k].value_counts()
            r[k + "_distinct"] = len(counts)
            r[k + "_max"] = int(counts.max())
        rows.append(r)
    return rows


def supports(x, day, train):
    """Report only shapes present among scans. Views overlap and must not be summed."""
    rows = []
    for view, keys in VIEWS.items():

        def count(data):
            return data.groupby(keys + ["family"], observed=True).size().unstack(fill_value=0)

        scans = x[x.family == "scan"]
        totals = count(x)
        hits = count(x[x.code >= 8])
        src = count(train) if train is not None else None
        for key, g in scans.groupby(keys):
            r = dict(
                day=day,
                view=view,
                **dict(zip(keys, key)),
                scans=len(g),
                teacher=int(g.code.ge(8).sum()),
                normal=int(totals.loc[key].get("normal", 0)),
                normal_fp=int(hits.loc[key].get("normal", 0)) if key in hits.index else 0,
            )
            for label in ("normal", "scan", "other"):
                r["train_" + label] = (
                    None if src is None else int(src.loc[key].get(label, 0)) if key in src.index else 0
                )
            rows.append(r)
    return rows


def ranks(x, day):
    # Compare all rankers at the teacher's realized cost, separately and pooled.
    rows = []
    for proto, g in [("all", x), *x.groupby("proto")]:
        scan = g.family.eq("scan")
        if not scan.any():
            continue
        normal = g.family.eq("normal")
        hit = g.code.ge(8)
        room = int((normal & hit).sum())
        for i, m in enumerate(MODELS):
            row = score_bounds(
                day, m, g.loc[scan, m].to_numpy(), g.loc[normal, m].to_numpy(), {"teacher_fp": room}
            )[0]
            actual = (g.code & (8 >> i)) != 0
            row.update(
                proto=proto,
                normal=int(normal.sum()),
                actual_hits=int((scan & actual).sum()),
                actual_fp=int((normal & actual).sum()),
            )
            if row["actual_fp"] <= room and row["actual_hits"] > row["threshold_hits"]:
                raise ValueError("Impossible threshold bound")
            rows.append(row)
    return rows


def frozen_non_tcp(x, day, cuts=None):
    normal = x.family.eq("normal").to_numpy()
    scan = x.family.eq("scan").to_numpy()
    if cuts is None:
        if day != DAYS[0]:
            raise ValueError("Do not calibrate on second day")
        cuts = {m: threshold(x[m].to_numpy()[normal], EXPECTED[DAYS[0]][2]) for m in MODELS}
    rows = []
    teacher = x.code.ge(8).to_numpy()
    for m in MODELS:
        pred = x[m].to_numpy(dtype=float) > cuts[m]
        rows.append(
            dict(
                day=day,
                model=m,
                fp=int((pred & normal).sum()),
                hits=int((pred & scan).sum()),
                teacher_only=int((teacher & ~pred & scan).sum()),
                model_only=int((pred & ~teacher & scan).sum()),
                other=int((pred & ~(normal | scan)).sum()),
            )
        )
    return rows, cuts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--train", type=Path)
    args = parser.parse_args()
    project = args.project_root.resolve(strict=True)
    parent = locate(project, args.run)
    data = project / "代码/tracelight-ids/data"
    raw = data / "raw/cse-cic-ids2018-corrected"
    out = project / "实验归档" / ("non-tcp-support-" + time.strftime("%Y%m%d-%H%M%S"))
    out.mkdir()
    pa.set_cpu_count(6)
    receipt = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        parent=json.loads((parent / "report.json").read_text(encoding="utf-8-sig"))["commit"],
        issues={},
        role="opened_days_only",
    )
    path = args.train or data / "prepared-cicids2017-stage4-dev/train.parquet"
    train = None
    try:
        train = training(path)
        train.groupby(["source", "proto", "family"], observed=True).agg(
            rows=("group", "size"), groups=("group", "nunique")
        ).reset_index().to_csv(out / "train.csv", index=False)
        receipt["train_sha256"] = TRAIN
    except Exception as exc:
        train = None
        receipt["issues"]["train"] = type(exc).__name__ + ": expected stage4 train.parquet"
    desc = json.loads((ROOT / "configs/context_transfer_days.json").read_text(encoding="utf-8-sig"))
    counts, profiles, rank = [], [], []
    frozen, local_cuts = [], None
    cuts = None
    for day in DAYS[:2]:
        print("Reading cached tables", day, flush=True)
        x, cuts = read_opened(parent, raw, day, desc[day], cuts)
        counts.extend(summaries(x, day))
        profiles.extend(supports(x, day, train))
        rank.extend(ranks(x, day))
        records, local_cuts = frozen_non_tcp(x, day, local_cuts)
        frozen.extend(records)
        del x
    receipt["cuts"] = cuts
    receipt["non_tcp_cuts"] = local_cuts
    pd.DataFrame(frozen).to_csv(out / "frozen.csv", index=False)
    for k, rows in (("counts", counts), ("support", profiles), ("ranks", rank)):
        pd.DataFrame(rows).to_csv(out / (k + ".csv"), index=False)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
    path = out / "non-tcp-support-results.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for f in sorted(out.iterdir()):
            if f.suffix in (".csv", ".json"):
                archive.write(f, f.name)
    path.with_suffix(".zip.sha256.json").write_text(
        json.dumps(dict(file=path.name, bytes=path.stat().st_size, sha256=sha(path))), encoding="utf-8"
    )
    print("Partial" if receipt["issues"] else "Complete", path, receipt["issues"], flush=True)


if __name__ == "__main__":
    main()

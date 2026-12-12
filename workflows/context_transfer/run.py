"""Five-day laboratory diagnostic. No fitting or threshold search."""

import argparse
from collections import Counter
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
import pyarrow.compute as pc
from ids.cicids import _numeric
import torch

from workflows.scan_teacher_audit.models import FEATURE_COLUMNS, HISTORICAL_CPU_THRESHOLDS, load_frozen_models
from workflows.scan_teacher_audit.resources import ResourceLog
from .core import compare, compressed, replay, shape, residual_curve
from .source import member_blocks
from .paired import diagnose

ROOT = Path(__file__).resolve().parents[2]
DAYS = json.loads((ROOT / "configs/context_transfer_days.json").read_text(encoding="utf-8-sig"))
FIELDS = list(FEATURE_COLUMNS)
META = ["Timestamp", "Src IP", "Dst IP", "Dst Port", "Protocol", "Label", "Attempted Category"]
TYPES = {k: pa.string() for k in FIELDS}
TYPES.update({k: pa.string() for k in META[:3] + ["Label"]})
TYPES.update({k: pa.int64() for k in ["Dst Port", "Protocol", "Attempted Category"]})


def read_day(raw, day, scorer, folder):
    seen = Counter()
    encoded = (
        np.empty((DAYS[day]["full_read_rows"], len(FIELDS)), np.float32)
        if day in ("2018-02-28", "2018-03-01")
        else None
    )
    chunks, events = [], []
    offset = 0
    for block in member_blocks(raw, day, DAYS[day]):
        table = csv.read_csv(
            pa.py_buffer(block),
            convert_options=csv.ConvertOptions(include_columns=FIELDS + META, column_types=TYPES),
        )
        frame = table.select(META).to_pandas()
        for k in FIELDS:
            enc = pc.dictionary_encode(table[k].combine_chunks())
            if enc.null_count:
                raise ValueError(f"Unexpected missing string in {k}")
            vals = _numeric(pd.Series(enc.dictionary.to_pylist(), dtype=object), k).to_numpy()
            frame[k] = vals[enc.indices.to_numpy()]
        frame[FIELDS] = frame[FIELDS].replace([np.inf, -np.inf], np.nan)
        seen.update(frame.groupby(["Label", "Attempted Category"]).size().to_dict())
        x = frame[FIELDS]
        if not offset:
            report = scorer.check_numerics(x.iloc[:8192])
            (folder / "numerics.json").write_text(json.dumps(report, indent=2))
        scores = scorer.score(x)
        if encoded is not None:
            encoded[offset : offset + len(x)] = scorer.student_inputs(x)
        gate = shape(x)
        normal = frame.Label.eq("BENIGN") | frame["Attempted Category"].ne(-1)
        scan = frame.Label.eq("Infiltration - NMAP Portscan")
        # Keep all TCP records for directed pairs, never select history using truth.
        tcp = frame.Protocol.eq(6)
        if (gate & ~tcp).any():
            raise ValueError("Non-TCP match of historical shape")
        a = frame.loc[tcp, META[:4] + ["Flow Duration"]].copy()
        a.index += offset
        events.append(a)
        chunks.append(
            pd.DataFrame(
                dict(
                    normal=normal,
                    scan=scan,
                    gate=gate,
                    label=frame.Label.astype("category"),
                    augmented=gate & compressed(x["Flow Duration"]),
                    **scores,
                )
            )
        )
        offset += len(frame)
        if len(chunks) % 20 == 0:
            print(day, offset, flush=True)
    expected = {
        (r["label"], int(r["attempted_category"])): r["rows"]
        for r in DAYS[day]["counts_by_original_CNS_label"]
    }
    if seen != expected or offset != DAYS[day]["full_read_rows"]:
        raise ValueError(f"Label coverage differs on {day}")
    data = pd.concat(chunks, ignore_index=True)
    if encoded is not None:
        audit = [
            diagnose(scorer.networks[f"student{seed}"], encoded, data, seed, folder) for seed in (17, 29, 43)
        ]
        (folder / "paired_signal.json").write_text(json.dumps(audit, indent=2, allow_nan=False))
        del encoded
    e = pd.concat(events)
    if e.isna().any().any() or (e["Flow Duration"] < 0).any():
        raise ValueError("Missing or negative clock input")
    e["end"] = pd.to_datetime(e.pop("Timestamp"), format="mixed").astype("datetime64[us]").astype(
        "int64"
    ) + e.pop("Flow Duration").astype("int64")
    e["pair"] = pd.factorize(pd.MultiIndex.from_frame(e[["Src IP", "Dst IP"]]))[0]
    return data, e[["pair", "Dst Port", "end"]]


def analyze(day, data, e, folder):
    scan, normal, gate, aug = (data[k].to_numpy() for k in ["scan", "normal", "gate", "augmented"])
    rows, families, pairs, complements, bounds = [], [], [], [], []
    # Frozen models do not consume the history. Only the explicit rules below use it.
    for name, line in HISTORICAL_CPU_THRESHOLDS.items():
        data[name + "_alarm"] = data[name].to_numpy(dtype=float) >= line
    if day == "2018-03-01":
        for name, target in zip(
            ("teacher", "student17", "student29", "student43"),
            [(35988, 17160), (33573, 51245), (31446, 53770), (35540, 49788)],
        ):
            b = data[name + "_alarm"].to_numpy()
            if ((b & scan).sum(), (b & normal).sum()) != target:
                raise ValueError(f"Historical alarm mismatch: {name}. Check parser and device.")

    def add(name, tag, pred):
        base = data[name + "_alarm"].to_numpy()
        rows.append(dict(day=day, model=name, method=tag, **compare(base, pred, scan, normal)))
        for label, ix in groups.items():
            families.append(
                [
                    day,
                    name,
                    tag,
                    label,
                    len(ix),
                    int(pred[ix].sum()),
                    int((pred[ix] & ~base[ix]).sum()),
                    int((base[ix] & ~pred[ix]).sum()),
                ]
            )

    groups = data.groupby("label", observed=True).indices
    for name in HISTORICAL_CPU_THRESHOLDS:
        b = data[name + "_alarm"].to_numpy()
        add(name, "base", b)
        add(name, "add_compressed", b | aug)
        add(name, "replace_compressed", (b & ~gate) | aug)
        add(name, "all_shape", b | gate)
    for scope, events in [("shape", e.loc[gate[e.index]]), ("tcp", e)]:
        idx = events.index.to_numpy()
        for lag in [0, 100000, 1000000, 5000000, 30000000] if scope == "shape" else [0]:
            count, peak = replay(*(events[k].to_numpy() for k in ["pair", "Dst Port", "end"]), lag=lag)
            alarm = np.zeros(len(data), bool)
            alarm[idx] = count >= 2
            tag = f"{scope}_{lag}"
            data[tag] = alarm
            if lag == 0:
                events.assign(prior_ports=count).to_parquet(folder / f"{scope}_clocks.parquet", index=True)
            pairs.append(
                [
                    day,
                    tag,
                    len(idx),
                    peak,
                    int((alarm & gate & normal).sum()),
                    int((alarm & gate & scan).sum()),
                    int((alarm & ~gate & scan).sum()),
                    int((alarm & ~gate & normal).sum()),
                ]
            )
            for name in HISTORICAL_CPU_THRESHOLDS:
                b = data[name + "_alarm"].to_numpy()
                context = (b & ~gate) | (gate & alarm)
                add(name, tag, context)
                if not lag:
                    if name != "teacher":
                        teacher = data.teacher_alarm.to_numpy()
                        if scan.any():
                            for area, eligible in [
                                ("all", np.ones(len(data), bool)),
                                ("within", gate),
                                ("outside", ~gate),
                            ]:
                                for source in ("teacher", name):
                                    bounds.append(
                                        dict(
                                            day=day,
                                            scope=scope,
                                            student=name,
                                            region=area,
                                            ranker=source,
                                            **residual_curve(
                                                data[source].to_numpy(), context, scan, normal, eligible
                                            ),
                                        )
                                    )
                        for region, mask in [("within", gate), ("outside", ~gate)]:
                            for family, truth in [
                                ("scan", scan),
                                ("normal", normal),
                                ("other", ~(scan | normal)),
                            ]:
                                select = mask & truth
                                complements.append(
                                    [
                                        day,
                                        scope,
                                        name,
                                        region,
                                        family,
                                        int(select.sum()),
                                        int((select & teacher & ~context).sum()),
                                        int((select & ~teacher & context).sum()),
                                        int((select & teacher & context).sum()),
                                        int((select & ~teacher & ~context).sum()),
                                    ]
                                )
                    add(name, tag + "_teacher_veto", (b & ~gate) | (aug & alarm))
                    add(name, tag + "_teacher_add", context | (gate & data.teacher_alarm.to_numpy()))
                    if scope == "tcp":
                        add(name, "tcp_extend", context | alarm)
    pd.DataFrame(
        complements,
        columns="day scope student region family n teacher_only context_only both neither".split(),
    ).to_csv(folder / "complement.csv", index=False)
    if bounds:
        pd.DataFrame(bounds).to_csv(folder / "residual_budget.csv", index=False)
    data.to_parquet(folder / "evidence.parquet", index=False)
    pd.DataFrame(rows).to_csv(folder / "metrics.csv", index=False)
    pd.DataFrame(families, columns="day model method label n hits gained lost".split()).to_csv(
        folder / "families.csv", index=False
    )
    pd.DataFrame(
        pairs, columns="day method n peak_pairs shape_fp shape_tp outside_tp outside_fp".split()
    ).to_csv(folder / "history.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--archive-path", type=Path)
    parser.add_argument("--forest-path", type=Path)
    args = parser.parse_args()
    project = args.project_root.resolve(strict=True)
    raw = project / "代码/tracelight-ids/data/raw/cse-cic-ids2018-corrected"
    out = project / "实验归档" / ("context-transfer-v1-" + time.strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True)
    print(out, flush=True)
    pa.set_cpu_count(6)
    torch.set_num_threads(2)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    with ResourceLog(out / "resources.csv") as log:
        scorer = load_frozen_models(
            project,
            archive_path=args.archive_path,
            forest_path=args.forest_path,
            device="cpu",
            rf_jobs=8,
            batch_size=1024,
        )
        report = dict(commit=commit, role="historical_development", models=scorer.manifest(), days={})
        for day in ["2018-03-01", "2018-02-28", "2018-02-14", "2018-02-16", "2018-03-02"]:
            folder = out / day
            folder.mkdir()
            start = time.monotonic()
            log.stage = day + "-source-score"
            data, events = read_day(raw, day, scorer, folder)
            mid = time.monotonic()
            log.stage = day + "-event-replay"
            analyze(day, data, events, folder)
            report["days"][day] = dict(
                rows=len(data),
                tcp=len(events),
                source_and_scoring_seconds=mid - start,
                replay_seconds=time.monotonic() - mid,
                source=DAYS[day],
            )
            (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
            del data, events
        log.stage = "ctu-coverage"
        from .coverage import audit

        try:
            audit(project, out)
        except Exception as exc:
            # Preserve the complete CIC run even if this separate publisher is unavailable.
            print("CTU incomplete:", exc, flush=True)
            (out / "ctu_incomplete.json").write_text(json.dumps({"error": str(exc)}))
    if log.error:
        raise RuntimeError(log.error)
    package = out / "context-transfer-v1-results.zip"
    with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob("*")):
            if f.suffix in {".json", ".csv"}:
                z.write(f, f.relative_to(out))
    with package.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    package.with_suffix(".zip.sha256.json").write_text(json.dumps({"name": package.name, "sha256": digest}))
    print(package, digest, flush=True)


if __name__ == "__main__":
    main()

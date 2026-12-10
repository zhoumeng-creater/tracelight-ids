"""Laboratory entry point for the frozen CIC replay and Chengdu development audit."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from .history import HISTORY, SCORE_FILES, digest, replay
from .resources import ResourceLog


BATCH = "scan-teacher-audit-v1.0"
RAW = Path("代码/tracelight-ids/data/raw/chengdu-geothermal/data.zip")
FOREST_ARCHIVE = "TraceLight-ALL-2026-11-18b.zip"
SCORES = ("teacher", "student17", "student29", "student43")
REGISTRATION = Path(__file__).resolve().parents[2] / "configs/scan_teacher_audit_v1.json"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def revision():
    repo = REGISTRATION.parents[1]
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def inspect_inputs(args):
    import torch
    from .chengdu import AUDIT, JAVA, MEMBER_JAVA, PINS
    from .models import COPIED_STUDENTS, FOREST_MEMBER, OLD_TREE, STUDENTS as LOCKED_STUDENTS

    files = [args.project_root / HISTORY / filename for filename in SCORE_FILES]
    prep = args.output / "prepared"
    from .chengdu import _existing

    prepared_ok = _existing(prep) is not None
    if not prepared_ok:
        files += [args.project_root / AUDIT / name for name in PINS]
        files += [args.raw_archive or args.project_root / RAW]
        if not args.java_exports or not all(
            (args.java_exports / cap / "receipt.json").is_file()
            for cap in ("chengdu_2025_early", "chengdu_2025_fit", "chengdu_2026_recording")
        ):
            java = args.java_dir or args.project_root / JAVA
            files += [
                java / "lib/jnetpcap.jar",
                args.project_root / MEMBER_JAVA / "classes/ViennaStream.class",
            ]
    for seed, (epoch, _) in LOCKED_STUDENTS.items():
        copied = args.project_root / COPIED_STUDENTS / f"{seed}_frozen.joblib"
        previous = (
            args.project_root
            / OLD_TREE
            / f"local/rf24-epoch-20261130/checkpoints/{seed}/hard/ep{epoch:02d}.joblib"
        )
        files.append(previous if previous.is_file() and not copied.is_file() else copied)
    extracted = args.project_root / "实验归档/20261103_第四轮实验室4090D" / FOREST_MEMBER
    files += [
        args.forest_path
        or args.archive_path
        or (extracted if extracted.is_file() else args.project_root / "实验归档" / FOREST_ARCHIVE)
    ]
    return {
        "batch": BATCH,
        "phase": "preflight",
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "java_extractor": str(args.java_dir or args.project_root / JAVA),
        "frame_extractor": str(args.project_root / MEMBER_JAVA),
        "reusable_chengdu_preparation": prepared_ok,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "missing_inputs": [str(p) for p in files if not p.is_file()],
        "project_root": str(args.project_root),
        "device_requested": args.device,
    }


def prepare(args, output):
    from .chengdu import prepare_chengdu

    return prepare_chengdu(
        args.project_root,
        output,
        raw_archive=args.raw_archive,
        java_dir=args.java_dir,
        java_exports=args.java_exports,
    )


def archive_run(output):
    target = output / "results"
    members = sorted(p for p in target.rglob("*") if p.is_file())
    archive = output / f"{BATCH}-results.zip"
    with tempfile.TemporaryDirectory(dir=output, prefix=".pack-") as tmp:
        zipped = Path(tmp) / archive.name
        with ZipFile(zipped, "w", allowZip64=True) as z:
            for src in members:
                compress = ZIP_STORED if src.suffix == ".parquet" else ZIP_DEFLATED
                z.write(src, src.relative_to(target).as_posix(), compress_type=compress)
        result = {"file": archive.name, "bytes": zipped.stat().st_size, "sha256": digest(zipped)}
        receipt = Path(tmp) / (archive.name + ".sha256.json")
        write_json(receipt, result)
        zipped.replace(archive)
        receipt.replace(output / receipt.name)
    return result


def report_tables(report, destination):
    events, risks, limits = [], [], []
    event_records = [(e["capture"], "fit_descriptive", e) for e in report["fit_events_descriptive_only"]]
    for capture, block in report["captures"].items():
        event_records.extend((capture, "development", e) for e in block["events"])
        for prefix in ("", "end_to_end_"):
            groups = [
                ("__all__", block[prefix + "normal_risk"]),
                *block[prefix + "normal_risk_by_service"].items(),
            ]
            for service, by_model in groups:
                for name, risk in by_model.items():
                    risks.append(
                        {
                            "capture": capture,
                            "service": service,
                            "model": name,
                            "population": "all_flows" if prefix else "valid_input",
                            **risk,
                        }
                    )
        limits.append({"kind": "input_bound", "scope": capture, **block["feature_oracle"]})
    for name, support in report["support_by_frozen_student"].items():
        limits.append({"kind": "teacher_signal", "scope": name, **support})
    for capture, role, event in event_records:
        for name, populations in event["teacher_vs_students"].items():
            for population, counts in populations.items():
                events.append(
                    {
                        "capture": capture,
                        "role": role,
                        "event_id": event["event_id"],
                        "student": name,
                        "population": population,
                        "known_scan": event["known_scan"],
                        "no_input_known_scan": event["no_input_known_scan"],
                        **counts,
                    }
                )
    for key, rows in (("event_pairs", events), ("normal_risk", risks), ("input_bound_and_signal", limits)):
        fields = list(dict.fromkeys(col for row in rows for col in row)) or ["scope"]
        with (destination / f"{key}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                        for k, v in row.items()
                    }
                )


def run_audit(args, monitor):
    import numpy as np
    import pandas as pd
    from .metrics import summarize
    from .models import FEATURE_COLUMNS, load_frozen_models

    output = args.output
    if (output / "results").exists():
        raise FileExistsError(
            "Results already exist. Use the pack command, or select a new project output folder."
        )
    prep = output / "prepared"
    prep.mkdir(exist_ok=True)
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    monitor.stage = "chengdu_prepare_and_cic_replay"
    with ThreadPoolExecutor(max_workers=2) as pool:
        previous = pool.submit(replay, args.project_root)
        source = prepare(args, prep)
        history = previous.result()
    prepared_file = prep / "chengdu_flows.parquet"
    if not isinstance(source, dict):
        raise TypeError("Expected a Chengdu preparation receipt")
    elapsed_data = time.perf_counter() - started
    monitor.stage = "load_models"
    scorer = load_frozen_models(
        args.project_root,
        archive_path=args.archive_path,
        forest_path=args.forest_path,
        device=args.device,
        rf_jobs=args.rf_jobs,
        batch_size=args.batch_size,
    )
    frame = pd.read_parquet(prepared_file)
    if frame.row_id.isna().any() or not frame.row_id.is_unique:
        raise ValueError("Chengdu row identities are missing or repeated")
    if set(frame.role.unique()) - {"calibration", "development", "fit"}:
        raise ValueError("Unexpected development input role")
    usable = frame.publication_valid
    if not pd.api.types.is_bool_dtype(usable) or usable.isna().any():
        raise ValueError("Invalid publication_valid mask")
    positions = np.flatnonzero(usable.to_numpy(dtype=bool))
    arrays = {name: np.full(len(frame), np.nan, dtype=np.float32) for name in SCORES}
    if not len(positions):
        raise ValueError("No publication-valid development inputs")
    sample = positions[np.linspace(0, len(positions) - 1, min(4096, len(positions)), dtype=int)]
    numeric_check = scorer.check_numerics(frame.iloc[sample].loc[:, list(FEATURE_COLUMNS)])
    monitor.stage = "frozen_model_scoring"
    t0 = time.perf_counter()
    encoded = np.full((len(frame), len(FEATURE_COLUMNS)), np.nan, dtype=np.float32)
    for start in range(0, len(positions), 65536):
        chosen = positions[start : start + 65536]
        selected = frame.iloc[chosen].loc[:, list(FEATURE_COLUMNS)]
        values = scorer.score(selected)
        encoded[chosen] = scorer.student_inputs(selected)
        for name in SCORES:
            score = np.asarray(values[name])
            if score.shape != (len(chosen),) or not np.isfinite(score).all():
                raise ValueError(f"Invalid {name} scores")
            arrays[name][chosen] = score
    elapsed_scoring = time.perf_counter() - t0
    for name, value in arrays.items():
        frame[name] = value
    monitor.stage = "operating_points_and_pairs"
    encoded_names = [f"encoded_{i}" for i in range(len(FEATURE_COLUMNS))]
    meta = frame.loc[
        :, ["row_id", "capture", "event_id", "role", "label", "service", "publication_valid", *SCORES]
    ]
    metric_inputs = pd.concat(
        [meta.reset_index(drop=True), pd.DataFrame(encoded, columns=encoded_names)], axis=1
    )
    from .chengdu import DEV, TARGET_PORTS

    services = {DEV: [f"tcp/{port}" for port in sorted(TARGET_PORTS)]}
    summary = summarize(
        metric_inputs,
        encoded_names,
        complete_captures=source["complete_captures"],
        expected_events=source["expected_events"],
        expected_services=services,
    )
    del metric_inputs, encoded
    monitor.stage = "write_results"
    with tempfile.TemporaryDirectory(dir=output, prefix=".report-") as tmp:
        report_dir = Path(tmp) / "results"
        report_dir.mkdir()
        write_json(report_dir / "cic_historical_recount.json", history)
        write_json(report_dir / "chengdu_input_manifest.json", source)
        write_json(report_dir / "development_audit.json", summary)
        write_json(
            report_dir / "decision.json",
            {
                "status": "development_evidence_only",
                "next_training_authorized_by_this_report": False,
                "same_service_author_normal": source.get("same_service_normal_observed"),
                "missing_evidence": [
                    "Independently labelled legitimate short, refused and successful traffic on the target services",
                    "Strong hard-label student under the same development-training and selection budget",
                ],
                "external_site": "held_out_unscored",
            },
        )
        write_json(report_dir / "numerical_check.json", numeric_check)
        shutil.copyfile(REGISTRATION, report_dir / "registration.json")
        report_tables(summary, report_dir)
        frame.to_parquet(report_dir / "chengdu_scored_flows.parquet", index=False, compression="zstd")
        write_json(
            report_dir / "run.json",
            {
                "batch": BATCH,
                "trained_models": 0,
                "git_commit": revision(),
                "started_at_utc": started_at,
                "finished_analysis_at_utc": datetime.now(timezone.utc).isoformat(),
                "external_site_scored": False,
                "input_sha256": digest(prepared_file),
                "models": scorer.manifest(),
                "rows": len(frame),
                "scored_rows": len(positions),
                "rf_jobs_requested": args.rf_jobs,
                "student_batch_size_requested": args.batch_size,
                "prepare_and_history_seconds": elapsed_data,
                "scoring_seconds": elapsed_scoring,
                "scored_rows_per_second": len(positions) / elapsed_scoring,
                "elapsed_seconds_before_pack": time.perf_counter() - started,
            },
        )
        report_dir.rename(output / "results")


@contextmanager
def output_lock(folder):
    """Coordinate CLI invocations without leaving a stale lock on a process crash."""
    with (folder / ".batch.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            if lock.tell() == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "history", "prepare", "run", "pack"))
    parser.add_argument("--project-root", type=Path, required=True, help="Restored thesis project root")
    parser.add_argument(
        "--output", type=Path, help="Within the restored project (default: 实验归档/scan-teacher-audit-v1.0)"
    )
    parser.add_argument("--archive-path", type=Path, help="Historical lab ZIP with the frozen forest")
    parser.add_argument("--forest-path", type=Path, help="Exact extracted forest, verified by SHA-256")
    parser.add_argument("--raw-archive", type=Path, help="Chengdu author data.zip")
    parser.add_argument("--java-dir", type=Path)
    parser.add_argument("--java-exports", type=Path)
    parser.add_argument("--rf-jobs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args(argv)
    args.project_root = args.project_root.resolve(strict=True)
    args.output = (args.output or args.project_root / "实验归档" / BATCH).resolve()
    if not args.output.is_relative_to(args.project_root) or args.output == args.project_root:
        parser.error("Output must be a subdirectory of the experiment project")
    if args.rf_jobs < 1 or args.batch_size < 1:
        parser.error("Thread count and batch size must be positive")
    if args.java_exports and not args.java_exports.resolve().is_relative_to(args.project_root):
        parser.error("The writable Java export cache must be in the experiment project")
    if args.mode == "preflight":
        result = inspect_inputs(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return int(bool(result["missing_inputs"]) or (args.device == "cuda" and not result["cuda_available"]))
    if args.mode == "history":
        print(json.dumps(replay(args.project_root), ensure_ascii=False, indent=2))
        return 0
    args.output.mkdir(parents=True, exist_ok=True)
    with output_lock(args.output):
        result = dispatch(args, parser)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def dispatch(args, parser):
    if args.mode == "pack":
        if not (args.output / "results/run.json").is_file():
            parser.error("No completed results to pack")
        result = archive_run(args.output)
    elif args.mode == "prepare":
        dest = args.output / "prepared"
        dest.mkdir(exist_ok=True)
        result = prepare(args, dest)
    else:
        preflight = inspect_inputs(args)
        if preflight["missing_inputs"]:
            raise FileNotFoundError("\n".join(preflight["missing_inputs"]))
        if args.device == "cuda" and not preflight["cuda_available"]:
            raise RuntimeError("Requested lab CUDA device is unavailable")
        if (args.output / "results").exists():
            raise FileExistsError("A results folder exists; use pack or select a new project output.")
        trace = args.output / "resources.csv"
        with ResourceLog(trace) as monitor:
            run_audit(args, monitor)
        if trace.is_file():
            shutil.copyfile(trace, args.output / "results/resources.csv")
        if monitor.error:
            write_json(args.output / "results/resource_sampling_error.json", {"error": monitor.error})
        result = archive_run(args.output)
    return result


if __name__ == "__main__":
    raise SystemExit(main())

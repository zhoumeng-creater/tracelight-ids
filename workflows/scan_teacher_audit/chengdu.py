"""Prepare the Chengdu development and calibration recordings without using model scores.

The small frozen case table is not an FPR denominator. Full preparation needs the
publisher's archive and the project's frame-aware CIC Java extractor.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


AUDIT = Path("工作/蒸馏数据准入实核_20261209/成都")
ARCHIVE = Path("代码/tracelight-ids/data/raw/chengdu-geothermal/data.zip")
JAVA = Path("工作/蒸馏数据准入实核_20261209/CIC/Java复算")
MEMBER_JAVA = Path("工作/维也纳全量24项_20261209/提取")
ARCHIVE_SHA = "2c11b1c6ba9bb59d7a2f3b2f898541c76baefdf07d0b6a83876a0424cb6dc5c5"
CASES = "成都_1822尝试至Java24逐组配对.parquet"
INDEX = "TCP连接索引.csv.gz"
CENSUS = "成都_17件同服务正常核查.csv"
WINDOWS = "四窗核对计数.json"
FRAME_AUDIT = "核算扫描事件.py"
PINS = {
    CASES: "95242f604da0a80f4c816a85b7f8b8509359925f678f4ee84f2c5a47703f4c5f",
    INDEX: "cf675a34507a30b08635d34977941a00e33138624df63ca038328e0baea2f31e",
    CENSUS: "df3bf0dc1e45d4267f8b7f0ed7c21826271df7faa909e8042b4169f83f24eed5",
    WINDOWS: "a572a545d0bbe4bb837527ba35216388da2254e2f91d5851d83ae12cbac71806",
    FRAME_AUDIT: "ee2e1d088fb9f8471b4107bef3c2f5f6c1c3ca6e49a5bc94de8a88ed7a1ed374",
}
FEATURES = [
    "Flow Duration",
    "Total Length of Fwd Packet",
    "Total Length of Bwd Packet",
    "Fwd Packet Length Max",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Max",
    "Bwd Packet Length Mean",
    "Flow IAT Max",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Packet Length Max",
    "Packet Length Mean",
    "Packet Length Std",
    "Packet Length Variance",
    "RST Flag Count",
    "ACK Flag Count",
    "Average Packet Size",
    "Fwd Segment Size Avg",
    "Bwd Segment Size Avg",
    "Subflow Bwd Bytes",
    "Fwd Seg Size Min",
    "Total TCP Flow Time",
]
CAL = "chengdu_2025_early"
FIT = "chengdu_2025_fit"
DEV = "chengdu_2026_recording"
ROLES = {CAL: "calibration", FIT: "fit", DEV: "development"}
EVENTS = {FIT: ["OS_train_scan", "ES_train_scan"], DEV: ["OS_scan", "ES_scan"]}
TARGET_PORTS = frozenset([502, 2404, 4840, 20000, 44818])
OUTPUT_COLUMNS = ["row_id", "capture", "event_id", "role", "label", "service", "publication_valid", *FEATURES]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(4 << 20), b""):
            h.update(data)
    return h.hexdigest()


def checked(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"Missing or changed source: {path.name}")
    return path


def _implementation():
    return [digest(Path(__file__)), digest(Path(__file__).with_name("chengdu_stream.py"))]


def _case_data(root):
    d = Path(root) / AUDIT
    cases = pd.read_parquet(checked(d / CASES, PINS[CASES])).rename(
        columns={
            "窗口": "event_id",
            "首帧": "first_frame",
            "末帧": "last_frame",
            "首包北京时间": "started",
            "Java正向包": "n_fwd",
            "Java反向包": "n_bwd",
            "CIC作者发布规则保留": "publication_valid",
        }
    )
    ix = pd.read_csv(
        checked(d / INDEX, PINS[INDEX]), usecols=["作者事件", "复核分类", "首帧", "首包目的端口"]
    )
    ix = ix.loc[ix["复核分类"].eq("TCP端口枚举_高置信子集")].rename(
        columns={
            "作者事件": "event_id",
            "首帧": "first_frame",
            "首包目的端口": "port",
        }
    )
    cases = cases.merge(
        ix[["event_id", "first_frame", "port"]], on=["event_id", "first_frame"], validate="one_to_one"
    )
    if len(cases) != 1822 or int(cases.publication_valid.sum()) != 1210 or set(cases.port) != TARGET_PORTS:
        raise ValueError("Chengdu frozen case census disagrees")
    windows = json.loads(checked(d / WINDOWS, PINS[WINDOWS]).read_text(encoding="utf-8-sig"))
    mapping = {w["name"]: w["pcap"] for w in windows}
    cases["member"] = cases.event_id.map(mapping)
    cases["capture"] = np.where(cases.event_id.isin(EVENTS[FIT]), FIT, DEV)
    cases["role"] = cases.capture.map(ROLES)
    cases["label"] = "tcp_scan"
    cases["service"] = "tcp/" + cases.port.astype(str)
    cases["row_id"] = "case/" + cases.event_id + "/" + cases.first_frame.astype(str)
    return cases


def load_chengdu_cases(thesis_root: Path) -> pd.DataFrame:
    """Return all 1,822 verified attempts (1,210 valid), without normal controls."""
    return _case_data(thesis_root)[OUTPUT_COLUMNS].copy()


def _existing(out):
    mfile = out / "chengdu_manifest.json"
    flows = out / "chengdu_flows.parquet"
    if mfile.is_file() and flows.is_file():
        m = json.loads(mfile.read_text(encoding="utf8"))
        if (
            m.get("inputs") == dict(PINS, archive=ARCHIVE_SHA)
            and m.get("implementation") == _implementation()
            and m.get("flows_sha256") == digest(flows)
        ):
            return m
    return None


def prepare_chengdu(
    thesis_root: Path,
    output_dir: Path,
    *,
    raw_archive: Path | None = None,
    java_dir: Path | None = None,
    java_exports: Path | None = None,
) -> dict:
    """Return the manifest for a verified whole-recording parquet, reusing a valid prior run.

    Optional java_exports/<capture>/ contains flows.csv.gz, frames.bin and receipt.json,
    emitted by this module; they are reusable only against the same reconstructed PCAP.
    """
    from .chengdu_stream import prepare_recordings

    root = Path(thesis_root).resolve()
    out = Path(output_dir).resolve()
    out.mkdir(exist_ok=True, parents=True)
    cached = _existing(out)
    if cached is not None:
        return cached
    archive = Path(raw_archive) if raw_archive is not None else root / ARCHIVE
    checked(archive, ARCHIVE_SHA)
    cases = _case_data(root)
    for name in (CENSUS, FRAME_AUDIT):
        checked(root / AUDIT / name, PINS[name])
    with tempfile.TemporaryDirectory(dir=out, prefix=".chengdu-") as t:
        scratch = Path(t)
        result = prepare_recordings(
            root, archive, Path(java_dir or root / JAVA), java_exports, cases, scratch
        )
        flows = scratch / "chengdu_flows.parquet"
        result.update(
            inputs=dict(PINS, archive=ARCHIVE_SHA),
            implementation=_implementation(),
            flows_sha256=digest(flows),
            flows_file=flows.name,
            expected_events=[[DEV, e] for e in EVENTS[DEV]],
            same_service_normal_observed=0,
            independent_site_count=1,
            earlier_batches=1,
            later_batches=1,
            calendar_day_complete=False,
        )
        temp = scratch / "chengdu_manifest.json"
        temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        os.replace(flows, out / flows.name)
        os.replace(temp, out / temp.name)
        return result

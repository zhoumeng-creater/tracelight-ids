"""Replay the historical CIC decisions from the archived, row-aligned scores."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


HISTORY = Path("工作/CIC2018跨采集冻结验证_20261130")
SCORE_FILES = {
    "次日逐条分数.parquet": "1993f9b2c1df64b23341c4341ca410b280fff17289c2f069387babbf801cd29b",
    "报警线冻结.json": "bd631dfbb49fb9de482f2d0cd67a39afc8506462877c9bbbc5c840cc0434a7d9",
    "事后教师诊断/次日教师逐条分数.npz": "e29f6537f9351f954b3fc09019cffbc393c2be6640c57fe5491e8f646493eec6",
    "事后教师诊断/教师报警线.json": "e63db9af18a583cb08877637748efe278c1d3bff73418bc9e0244465e0031811",
}
EXPECTED = {
    "teacher": (35988, 17160),
    "17_hard": (33573, 51245),
    "29_hard": (31446, 53770),
    "43_hard": (35540, 49788),
}


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as reader:
        for part in iter(lambda: reader.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def replay(project: Path) -> dict:
    base = project / HISTORY
    for filename, expected in SCORE_FILES.items():
        if digest(base / filename) != expected:
            raise ValueError(f"Historical file SHA-256 mismatch: {filename}")
    with (base / "报警线冻结.json").open(encoding="utf-8-sig") as f:
        old = json.load(f)["models"]
    with (base / "事后教师诊断/教师报警线.json").open(encoding="utf-8-sig") as f:
        lines = {"teacher": json.load(f)["threshold"]}
    students = [name for name in EXPECTED if name != "teacher"]
    lines.update({name: old[name]["threshold"] for name in students})
    with np.load(base / "事后教师诊断/次日教师逐条分数.npz", allow_pickle=False) as archive:
        forest = archive["attack_score"]
    if forest.shape != (6551401,):
        raise ValueError("Unexpected historical forest score count")
    rows = normal_n = scan_n = 0
    counts = {name: [0, 0] for name in lines}
    for batch in pq.ParquetFile(base / "次日逐条分数.parquet").iter_batches(
        batch_size=131072, columns=["source_row", "raw_label", "attempted_category", *students]
    ):
        df = batch.to_pandas()
        end = rows + len(df)
        if not np.array_equal(df.source_row, np.arange(rows, end)):
            raise ValueError("Historical score row alignment failed")
        normal = (df.raw_label == "BENIGN") | (df.attempted_category != -1)
        scan = df.raw_label == "Infiltration - NMAP Portscan"
        normal_n += int(normal.sum())
        scan_n += int(scan.sum())
        for name, cutoff in lines.items():
            scores = forest[rows:end] if name == "teacher" else df[name].to_numpy()
            # Historical cutoffs are nextafter(excluded score, +inf) in float64.
            alarms = np.asarray(scores, dtype=np.float64) >= cutoff
            counts[name][0] += int((alarms & scan).sum())
            counts[name][1] += int((alarms & normal).sum())
        rows = end
    if (rows, normal_n, scan_n) != (6551401, 6511567, 39634):
        raise ValueError("Historical populations differ")
    if {k: tuple(v) for k, v in counts.items()} != EXPECTED:
        raise ValueError(f"Historical operating point differs: {counts}")
    return {
        "mode": "archived_score_replay",
        "day": "2018-03-01",
        "rows": rows,
        "normal": normal_n,
        "confirmed_scan": scan_n,
        "thresholds": lines,
        "scan_tp_and_normal_fp": counts,
        "inputs_sha256": SCORE_FILES,
    }

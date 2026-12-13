"""Lab-only coverage audit. Reads published flow logs without loading detectors."""

from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import requests

URL = "https://zenodo.org/records/21027042/files/zeek.zip"
MD5 = "33b57c813053eed12ec3738b65f27ef0"
EXPECTED = {
    "benign-user-traffic-1": 35064,
    "malicious-malware-1": 90060,
    "malicious-malware-2": 28227,
    "malicious-portscan-1": 2001,
    "malicious-portscan-2": 202,
    "malicious-portscan-3": 131150,
}


def get_logs(raw):
    raw.mkdir(parents=True, exist_ok=True)
    path = raw / "zeek.zip"
    if not path.exists():
        response = requests.get(URL, timeout=(20, 120))
        response.raise_for_status()
        if hashlib.md5(response.content).hexdigest() != MD5:
            raise ValueError("CTU published MD5 mismatch")
        with path.open("xb") as stream:
            stream.write(response.content)
    if hashlib.md5(path.read_bytes()).hexdigest() != MD5:
        raise ValueError(f"Verify existing {path} against Zenodo record 21027042")
    return path


def count_rows(lines):
    fields = None
    grouped = Counter()
    for num, line in enumerate(lines, 1):
        line = line.rstrip("\r\n")
        if line.startswith("#fields"):
            fields = re.split(r"\s+", line)[1:]
            required = {"proto", "orig_pkts", "resp_pkts", "label", "detailedlabel"}
            if not required.issubset(fields):
                raise ValueError(f"Unexpected CTU field names: {fields}")
            continue
        if not line or line.startswith("#"):
            continue
        if not fields:
            raise ValueError("Missing Zeek header")
        values = re.split(r"\t| {2,}", line)
        if len(values) != len(fields):
            values = line.split()
        if len(values) != len(fields):
            raise ValueError(f"Unresolved Zeek column count at line {num}: {len(values)} vs {len(fields)}")
        row = dict(zip(fields, values))
        counts = (row["orig_pkts"], row["resp_pkts"])
        if not all(v.isdigit() for v in counts):
            kind = "unknown"
        else:
            a, b = map(int, counts)
            if a + b == 0:
                kind = "zero"
            elif a + b == 1:
                kind = "single"
            elif min(a, b) == 0:
                kind = "multiple_one_way"
            else:
                kind = "multiple_two_way"
        grouped[row["proto"], row["label"], row["detailedlabel"], kind] += 1
    return grouped


def audit(project, output, *, keep_discrepancy=False):
    path = get_logs(project / "代码/tracelight-ids/data/raw/ctu-idseval-6")
    results = []
    coverage = {}
    with zipfile.ZipFile(path) as z:
        for capture, expected in EXPECTED.items():
            members = [
                name
                for name in z.namelist()
                if Path(name).name.startswith("ctu-idseval-6-" + capture + ".")
                and name.endswith(".log")
                and "__MACOSX" not in name
            ]
            if len(members) != 1:
                raise ValueError(
                    f"Cannot uniquely identify {capture} in CTU log archive: {z.namelist()[:18]}"
                )
            with z.open(members[0]) as f:
                counts = count_rows(io.TextIOWrapper(f, encoding="utf-8-sig"))
            n = sum(counts.values())
            if n != expected and not (keep_discrepancy and capture == "malicious-malware-2" and n == 28225):
                raise ValueError(f"{capture}: {n} rows, expected {expected}")
            coverage[capture] = n
            results.extend((capture, *key, value) for key, value in sorted(counts.items()))
    with (output / "ctu_coverage.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["capture", "proto", "author_label", "detail", "packet_group", "flows"])
        writer.writerows(results)
    (output / "ctu_receipt.json").write_text(
        json.dumps(
            dict(
                source=URL,
                published_md5=MD5,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                rows=coverage,
                stated=EXPECTED,
                differences={k: coverage[k] - v for k, v in EXPECTED.items()},
                role="input_coverage_only_no_model_no_calibration",
            ),
            indent=2,
        )
    )

"""Local passive Chengdu fixtures. The second test also exercises the pinned Java callback."""

import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from workflows.scan_teacher_audit import chengdu as c
from workflows.scan_teacher_audit import chengdu_stream as s


def _block(kind, body):
    length = 12 + len(body)
    return struct.pack("<II", kind, length) + body + struct.pack("<I", length)


def _pcapng(packets):
    section = _block(0x0A0D0D0A, struct.pack("<IHHq", 0x1A2B3C4D, 1, 0, -1))
    interface = _block(1, struct.pack("<HHIHHB3x", 1, 0, 65535, 9, 1, 9))
    out = bytearray(section + interface)
    for ns, data in packets:
        header = struct.pack("<IIIII", 0, ns >> 32, ns & 0xFFFFFFFF, len(data), len(data))
        out.extend(_block(6, header + data + bytes((-len(data)) % 4)))
    return bytes(out)


def test_submicrosecond_clocks_and_overlap():
    base = 1_780_000_000_000_000_000
    payload = b"p" * 16
    ns = base + 710
    entry = next(s._frames(io.BytesIO(_pcapng([(ns, payload)]))))
    assert entry == (1, ns, round((ns * 1e-9) * 1_000_000), payload)
    assert entry[2] != ns // 1000
    us = entry[2]
    left = [(ns, 1, payload, s.NORMAL, us, "A"), (ns, 2, payload, s.NORMAL, us, "A")]
    right = [(ns, 1, payload, s.SCAN, us, "B"), (ns, 2, b"other", s.NORMAL, us, "B")]
    result = list(s._join_boundary(left, right))
    assert [x[2] for x in result] == [s.UNLABELLED, s.NORMAL, s.NORMAL]
    assert [len(x[3]) for x in result] == [2, 1, 1]
    with pytest.raises(ValueError, match="Contradictory order"):
        shared = (ns + 1, 3, b"other", s.NORMAL, us, "A")
        list(s._join_boundary([left[0], shared], [shared, left[0]]))


def test_parallel_recordings_and_actual_java_contract(tmp_path):
    root = next(
        (p for p in Path(__file__).resolve().parents if (p / c.AUDIT / c.FRAME_AUDIT).is_file()), None
    )
    java = shutil.which("java")
    if root is None or java is None:
        pytest.skip("local frozen author parser, Java classes and JRE are required")
    s._engine_hash(root / c.JAVA, root / c.MEMBER_JAVA)
    data_dir = tmp_path / c.AUDIT
    data_dir.mkdir(parents=True)
    shutil.copyfile(
        c.checked(root / c.AUDIT / c.FRAME_AUDIT, c.PINS[c.FRAME_AUDIT]), data_dir / c.FRAME_AUDIT
    )
    census = pd.read_csv(c.checked(root / c.AUDIT / c.CENSUS, c.PINS[c.CENSUS]), encoding="utf-8-sig")
    census["原包"] = 2
    # One ARP row and one UDP statistic per file. These bytes never leave the test process.
    arp = bytes(12) + bytes.fromhex("0806") + bytes(6) + bytes.fromhex("0001") + bytes(20)
    udp = (
        bytes(12)
        + bytes.fromhex("08004500001c")
        + bytes(5)
        + bytes([17])
        + bytes(10)
        + struct.pack(">HHHH", 42000, 42000, 8, 0)
    )
    row = [b"0"] * 185
    row[0] = row[75] = b"1"
    by_capture = {cap: [] for cap in (c.CAL, c.FIT, c.DEV)}
    archive = tmp_path / "fixture.zip"
    with zipfile.ZipFile(archive, "w") as out:
        for split, rows in census.groupby(census["原包成员"].str.split("/").str[1]):
            for i, (index, item) in enumerate(rows.sort_values("原包成员").iterrows()):
                ns = 1_780_000_000_000_000_000 + i * 180_000_000_000
                census.at[index, "首包北京时间"] = pd.Timestamp(ns, unit="ns", tz="UTC").isoformat()
                member = item["原包成员"]
                cap = c.DEV if split == "test" else (c.CAL if i < 5 else c.FIT)
                packets = [(ns, arp), (ns + 710, udp)]
                by_capture[cap].extend(packets)
                out.writestr(member, _pcapng(packets))
                prefix = "final/" + split + "/" + Path(member).stem
                multi = split == "train" and i in (5, 7)
                for n in range(1, 9 if multi else 2):
                    out.writestr(
                        prefix + (f"_part{n}" if multi else "") + ".csv",
                        b",".join(row) + b"\n" if n == 1 else b"",
                    )
    census.to_csv(data_dir / c.CENSUS, index=False, encoding="utf-8-sig")
    cache = tmp_path / "cached"
    classpath = os.pathsep.join(
        str(x) for x in (root / c.MEMBER_JAVA / "classes", root / c.JAVA / "classes", root / c.JAVA / "lib/*")
    )
    for cap, packets in by_capture.items():
        export = cache / cap
        export.mkdir(parents=True)
        pcap = bytearray(s.GLOBAL_HEADER)
        shard = bytearray()
        for i, (ns, payload) in enumerate(packets, 1):
            us = round((ns * 1e-9) * 1_000_000)
            pcap.extend(s.PCAP_ROW.pack(*divmod(us, 1000000), len(payload), len(payload)) + payload)
            if payload == udp:
                shard.extend(struct.pack(">IqIIHHBiiBHhh", i, us, 0, 0, 42000, 42000, 17, 0, 8, 0, 0, 0, 0))
        (export / "size.txt").write_text(f"{len(packets)}\n{len(packets) // 2}\n1\n")
        (export / "features.txt").write_text("\n".join(c.FEATURES) + "\n")
        (export / "packets-000.z").write_bytes(zlib.compress(shard + bytes(4)))
        subprocess.run(
            [
                java,
                "-Duser.timezone=UTC",
                "-cp",
                classpath,
                "ViennaStream",
                "process",
                str(export),
                str(export / "features.txt"),
            ],
            check=True,
        )
        (export / "receipt.json").write_text(
            json.dumps(
                {
                    "tape_sha256": hashlib.sha256(pcap).hexdigest(),
                    "java_sha256": s.JAVA_DIGEST,
                    "files": {n: c.digest(export / n) for n in ("frames.bin", "flows.csv.gz")},
                }
            )
        )
        assert (np.fromfile(export / "frames.bin", dtype="<u4")[::2] == 0).all()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    empty = c._case_data(root).iloc[:0]
    # Both production workers decode, verify labels and process their cached Java attribution.
    # The deliberately small recording must fail the full original frame census at the final gate.
    with pytest.raises(ValueError, match="Not all original publisher frames"):
        s.prepare_recordings(tmp_path, archive, root / c.JAVA, cache, empty, scratch)
    parts = [scratch / (split + ".parquet") for split in ("train", "test")]
    output = scratch / "merged.parquet"
    s._merge_split_tables(parts, output)
    flows = pd.read_parquet(output)
    assert flows.capture.drop_duplicates().tolist() == [c.CAL, c.FIT, c.DEV]
    assert flows.row_id.is_unique and set(flows.label) == {"unknown"}
    assert "src_ip" not in flows and "dst_ip" not in flows
    assert len(flows) == 17 and len(c.FEATURES) == 24 and all(not p.exists() for p in parts)

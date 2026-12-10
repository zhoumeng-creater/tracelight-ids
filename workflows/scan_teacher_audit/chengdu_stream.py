"""Offline attachment of publisher packet labels to the frozen Chengdu flow definition."""

from __future__ import annotations

import collections
import contextlib
import hashlib
import heapq
import importlib.util
import itertools
import json
import mmap
import multiprocessing
import os
import re
import shutil
import struct
import subprocess
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .chengdu import (
    AUDIT,
    CAL,
    CENSUS,
    DEV,
    FEATURES,
    FIT,
    FRAME_AUDIT,
    MEMBER_JAVA,
    OUTPUT_COLUMNS,
    ROLES,
    TARGET_PORTS,
    checked,
    digest,
)

NORMAL, OTHER, SCAN, UNLABELLED = 1, 2, 4, 8
JAVA_DIGEST = "a19c798ab6df56f15bd76d607bb983a0992ff3cc654511285a91802b624de0a6"
GLOBAL_HEADER = struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 262144, 1)
PCAP_ROW = struct.Struct("<IIII")


def _audit_module(path):
    import sys

    name = "_chengdu_frozen_packet_audit"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


def _frames(fp):
    """Ethernet pcapng EPBs with integer timestamps (full nanoseconds)."""
    endian = "<"
    interfaces = []
    frame = 0
    while hdr := fp.read(8):
        if len(hdr) != 8:
            raise ValueError("Truncated pcapng header")
        if hdr[:4] == b"\x0a\x0d\x0d\x0a":
            bom = fp.read(4)
            endian = {b"\x4d\x3c\x2b\x1a": "<", b"\x1a\x2b\x3c\x4d": ">"}[bom]
            size = struct.unpack(endian + "I", hdr[4:])[0]
            interfaces = []
            if size < 28 or size > 128 * 2**20:
                raise ValueError("Invalid section length")
            body = bom + fp.read(size - 12)
        else:
            size = struct.unpack(endian + "I", hdr[4:])[0]
            if size < 12 or size > 128 * 2**20:
                raise ValueError("Invalid block length")
            body = fp.read(size - 8)
        if len(body) != size - 8 or struct.unpack_from(endian + "I", body, len(body) - 4)[0] != size:
            raise ValueError("Invalid pcapng block boundary")
        typ = struct.unpack_from(endian + "I", hdr)[0]
        if typ == 1:
            link = struct.unpack_from(endian + "H", body)[0]
            i = 8
            units = 10**6
            precision = 1e-6
            offset = 0
            if link != 1:
                raise ValueError("Expected Ethernet")
            while i + 4 <= len(body) - 4:
                tag, n = struct.unpack_from(endian + "HH", body, i)
                i += 4
                if not tag:
                    break
                if tag == 9:
                    power = body[i]
                    units = 2 ** (power & 127) if power & 128 else 10**power
                    precision = 2 ** -(power & 127) if power & 128 else 10**-power
                if tag == 14:
                    offset = struct.unpack_from(endian + "q", body, i)[0]
                i += (n + 3) & ~3
            interfaces.append((units, precision, offset))
        elif typ == 6:
            interface, hi, lo, n, wire = struct.unpack_from(endian + "5I", body)
            if n != wire or 20 + n > len(body) - 4:
                raise ValueError("Truncated original frame")
            units, precision, offset = interfaces[interface]
            ticks = (hi << 32) + lo
            ns, res = divmod(ticks * 10**9, units)
            if res:
                raise ValueError("Capture uses finer than nanosecond timestamps")
            frame += 1
            # The frozen Java input used the publisher parser's float and Python's round.
            # The unrounded integer is exclusively for original-record identity and chronology.
            java_us = round((ticks * precision + offset) * 1_000_000)
            yield frame, ns + offset * 10**9, java_us, body[20 : 20 + n]
        elif typ in (2, 3):
            raise ValueError("Unsupported pcapng packet block without verified timestamp")


def _member_packets(archive, member, audit, expected, ledger):
    split = member.split("/")[1]
    stem = Path(member).stem
    rx = re.compile(re.escape(stem) + r"(?:_part(\d+))?\.csv$")
    csvs = [
        name
        for name in archive.namelist()
        if name.startswith("final/" + split + "/") and rx.fullmatch(Path(name).name)
    ]
    csvs.sort(key=lambda n: int(rx.fullmatch(Path(n).name)[1] or 0))
    expected_parts = 8 if stem in {"20251009_1323~20251010_1221", "20251011_1412~20251012_1410"} else 1
    if len(csvs) != expected_parts:
        raise ValueError("Unexpected publisher CSV parts for " + member)
    raw_seen = rows_seen = no_label_tail = 0
    min_ns = None
    max_ns = None
    prior = None
    state = {}
    with archive.open(member) as fp, contextlib.closing(audit.source_rows(archive, csvs)) as rows:
        for frame, ns, us, data in _frames(fp):
            raw_seen += 1
            min_ns = ns if min_ns is None else min(ns, min_ns)
            max_ns = ns if max_ns is None else max(ns, max_ns)
            pkt = audit.parse(data)
            flag = UNLABELLED
            if pkt is not None:
                item = next(rows, None)
                if item is None:
                    no_label_tail += 1
                else:
                    part, _, values = item
                    if part != prior:
                        state = {}
                        prior = part
                    try:
                        audit.validate(pkt, values, state)
                    except (AssertionError, ValueError, IndexError) as exc:
                        raise ValueError(f"Packet/author row mismatch in {member} at frame {frame}") from exc
                    if values[179] not in (b"0", b"1") or any(v not in (b"0", b"1") for v in values[180:185]):
                        raise ValueError("Nonbinary author indicators")
                    attack = values[179] == b"1"
                    scan = values[180] == b"1"
                    if sum(v == b"1" for v in values[180:185]) > 1 or (
                        not attack and b"1" in values[180:185]
                    ):
                        raise ValueError("Inconsistent author indicators")
                    flag = (SCAN if scan else OTHER) if attack else NORMAL
                    rows_seen += 1
            yield ns, frame, data, flag, us
        if next(rows, None) is not None:
            raise ValueError("Unmatched author rows for " + member)
    if raw_seen != expected:
        raise ValueError("Original frame count changed for " + member)
    ledger[member] = {
        "frames": raw_seen,
        "mapped_author_rows": rows_seen,
        "unlabelled_csv_tail": no_label_tail,
        "first_ns": min_ns,
        "last_ns": max_ns,
        "label_csv_parts": len(csvs),
    }


def _join_boundary(left, right):
    """Unify exact copies while retaining the record order of both source files."""
    ids = {}
    nodes = []
    followers = []
    degree = []
    for part in (left, right):
        occurrences = collections.Counter()
        prev = None
        for ns, frame, data, flags, us, member in part:
            pair = ns, data
            key = (pair, occurrences[pair])
            occurrences[pair] += 1
            node = ids.get(key)
            if node is None:
                node = len(nodes)
                ids[key] = node
                nodes.append([ns, data, 0, [], us])
                followers.append(set())
                degree.append(0)
            if nodes[node][4] != us:
                raise ValueError("Shared packet has inconsistent Java timestamp")
            nodes[node][2] |= flags
            nodes[node][3].append((member, frame))
            if prev is not None and node not in followers[prev]:
                followers[prev].add(node)
                degree[node] += 1
            prev = node
    queue = [(nodes[i][0], i) for i, d in enumerate(degree) if not d]
    heapq.heapify(queue)
    emitted = 0
    while queue:
        _, i = heapq.heappop(queue)
        ns, data, flags, refs, us = nodes[i]
        if flags & 7:
            flags &= 7
        if flags & NORMAL and flags & (SCAN | OTHER):
            flags = UNLABELLED
        emitted += 1
        yield ns, data, flags, refs, us
        for j in followers[i]:
            degree[j] -= 1
            if not degree[j]:
                heapq.heappush(queue, (nodes[j][0], j))
    if emitted != len(nodes):
        raise ValueError("Contradictory order of shared rotation records")


def _tagged(it, name):
    for ns, frame, data, bits, us in it:
        yield ns, frame, data, bits, us, name


def _merged(streams, starts):
    """Process native order, buffering only the overlapping rotation boundaries."""
    tail = []
    margin = 2_000_000_000
    for idx, (name, source) in enumerate(streams):
        it = _tagged(source, name)
        first = next(it, None)
        if first is None:
            raise ValueError("Empty published capture")
        if abs(starts[name] - first[0]) > 1000:
            raise ValueError("Census time differs from first raw frame")
        it = itertools.chain((first,), it)
        boundary_end = None
        if tail:
            boundary_end = max(r[0] for r in tail)
            head = []
            for record in it:
                if record[0] > boundary_end + margin:
                    it = itertools.chain((record,), it)
                    break
                head.append(record)
            yield from _join_boundary(tail, head)
            tail = []
        next_start = starts[streams[idx + 1][0]] if idx + 1 < len(streams) else None
        for record in it:
            ns, frame, data, bits, us, member = record
            if boundary_end is not None and ns <= boundary_end:
                raise ValueError("Late frame would invalidate the verified overlap")
            if next_start is not None and (tail or ns >= next_start - margin):
                tail.append(record)
            else:
                yield ns, data, bits, [(member, frame)], us
    if tail:
        raise ValueError("Unflushed capture rotation")


def _tapes(a, split, ref, cases, stages, ledger, audit):
    members = sorted(ref[ref["原包成员"].str.startswith("raw/" + split + "/")]["原包成员"])
    if len(members) != {"train": 13, "test": 4}[split]:
        raise ValueError("Unexpected list of source members")
    expected = ref.set_index("原包成员")
    case_rows = cases[cases.member.isin(members)]
    anchors = collections.defaultdict(list)
    for i, r in case_rows.iterrows():
        anchors[r.member, int(r.first_frame)].append((int(i), "begin"))
        anchors[r.member, int(r.last_frame)].append((int(i), "end"))
    starts = {}
    for name in members:
        with a.open(name) as fp:
            _, actual_ns, _, _ = next(_frames(fp))
        # The archived ISO time is a microsecond display, not a membership key.
        if abs(actual_ns - pd.Timestamp(expected.loc[name, "首包北京时间"]).value) > 1000:
            raise ValueError("Published first-frame date does not match the raw file")
        starts[name] = actual_ns
    cutoff = starts[members[5]] if split == "train" else None
    streams = [(n, _member_packets(a, n, audit, int(expected.loc[n, "原包"]), ledger)) for n in members]
    captures = [CAL, FIT] if split == "train" else [DEV]
    with contextlib.ExitStack() as stack:
        files = {}
        for cap in captures:
            path = stages[cap]["dir"]
            pc = stack.enter_context((path / "tape.pcap").open("wb"))
            pc.write(GLOBAL_HEADER)
            flags = stack.enter_context((path / "labels.u8").open("wb"))
            files[cap] = pc, flags
        for ns, data, bits, originals, us in _merged(streams, starts):
            cap = (CAL if ns < cutoff else FIT) if split == "train" else DEV
            stage = stages[cap]
            pc, labels = files[cap]
            stage["n"] += 1
            fid = stage["n"]
            stage["overlap_copies"] += len(originals) - 1
            if cap == CAL and bits & (OTHER | SCAN):
                raise ValueError("Attack tag inside registered earlier normal period")
            sec, sub = divmod(us, 1_000_000)
            pc.write(PCAP_ROW.pack(sec, sub, len(data), len(data)))
            pc.write(data)
            labels.write(bytes((bits,)))
            for original in originals:
                for i, position in anchors.get(original, ()):
                    if (i, position) in stage["anchors"]:
                        raise ValueError("Repeated case anchor")
                    stage["anchors"][i, position] = (fid, us)


def _engine_hash(java, tool):
    s = hashlib.sha256()
    for group, base, suffix in [
        ("cic-classes", java / "classes", ".class"),
        ("cic-lib", java / "lib", None),
        ("members", tool / "classes", ".class"),
    ]:
        for f in sorted(base.rglob("*")):
            if f.is_file() and (suffix is None or f.suffix == suffix):
                s.update((group + "/" + f.relative_to(base).as_posix() + " " + digest(f) + "\n").encode())
    if s.hexdigest() != JAVA_DIGEST:
        raise ValueError("Restore the pinned CIC library and frame-membership classes")


def _linux(p):
    p = Path(p).resolve()
    return "/mnt/" + p.drive[0].lower() + p.as_posix()[2:] if os.name == "nt" else str(p)


def _exports(root, java, cache, cap, stage):
    work = stage["dir"]
    tool = root / MEMBER_JAVA
    pcap = work / "tape.pcap"
    tape_sha = digest(pcap)
    source = Path(cache) / cap if cache else work
    receipt = source / "receipt.json"
    names = ("flows.csv.gz", "frames.bin")
    if receipt.is_file():
        saved = json.loads(receipt.read_text(encoding="utf8"))
        if saved.get("tape_sha256") != tape_sha or saved.get("java_sha256") != JAVA_DIGEST:
            raise ValueError("Java export belongs to a different capture or engine")
        for n in names:
            checked(source / n, saved["files"][n])
        return source
    _engine_hash(java, tool)
    (work / "features.txt").write_text("\n".join(FEATURES) + "\n", encoding="utf8")
    # The same offline Java classes are used for all sites. No network access or model is involved.
    script = r"""set -eu
core=$1; tool=$2; work=$3; project_runtime=$4
rt=${TRACELIGHT_CIC_RUNTIME:-"$project_runtime"}
if [ ! -d "$rt" ] && [ -z "${TRACELIGHT_CIC_RUNTIME:-}" ]; then rt="$HOME/.cache/tracelight-cic-flow-audit-20261209"; fi
j=${TRACELIGHT_CIC_JAVA:-"$rt/zulu8.90.0.19-ca-jre8.0.472-linux_x64/bin/java"}
export LD_LIBRARY_PATH="$rt/native/usr/lib/x86_64-linux-gnu:$core/lib:${LD_LIBRARY_PATH:-}"
[ -x "$j" ] || { echo "Restore the CIC Java runtime or set TRACELIGHT_CIC_JAVA" >&2; exit 2; }
args=(-Xmx1400m -Duser.timezone=UTC "-Djava.library.path=$core/lib" -cp "$tool/classes:$core/classes:$core/lib/*")
"$j" "${args[@]}" ViennaStream split "$work/tape.pcap" "$work" 64
"$j" "${args[@]}" ViennaStream process "$work" "$work/features.txt"
"""
    cmd = ["wsl", "-d", "Ubuntu", "--", "bash"] if os.name == "nt" else ["bash"]
    runtime = root / "代码/tracelight-ids/local/cic-audit-runtime"
    subprocess.run(
        cmd + ["-s", "--", _linux(java), _linux(tool), _linux(work), _linux(runtime)],
        input=script.encode(),
        check=True,
    )
    if cache:
        source.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=source) as tmpdir:
            tmp = Path(tmpdir)
            for n in names:
                shutil.copyfile(work / n, tmp / n)
            (tmp / "receipt.json").write_text(
                json.dumps(
                    {
                        "tape_sha256": tape_sha,
                        "java_sha256": JAVA_DIGEST,
                        "files": {n: digest(tmp / n) for n in names},
                    }
                ),
                encoding="utf8",
            )
            for n in (*names, "receipt.json"):
                os.replace(tmp / n, source / n)
    return source


def _aggregate(owners, labels):
    n = len(owners)
    mask = np.zeros(n + 1, dtype="uint8")
    num = np.zeros(n + 1, dtype="uint32")
    for off in range(0, n, 1_000_000):
        ix = owners[off : off + 1_000_000]
        tag = labels[off : off + len(ix)]
        if (ix > np.arange(off + 1, off + len(ix) + 1, dtype="uint32")).any():
            raise ValueError("Noncausal frame attribution")
        np.bitwise_or.at(mask, ix, tag)
        np.add.at(num, ix, 1)
    return mask, num


def _services(frame):
    protocol = frame.protocol.to_numpy()
    src = frame.src_port.to_numpy()
    dst = frame.dst_port.to_numpy()
    found = {}

    def name(proto, s, d):
        if proto != 6:
            return "udp" if proto == 17 else "non_tcp"
        if d in TARGET_PORTS or d == 102:
            return "tcp/" + str(d)
        if s in TARGET_PORTS or s == 102:
            return "tcp/" + str(s)
        if min(s, d) < 1024:
            return "tcp/" + str(min(s, d))
        return "tcp/other"

    pairs = zip(protocol, src, dst)
    result = []
    for key in pairs:
        if key not in found:
            found[key] = name(*key)
        result.append(found[key])
    return result


def _flow_table(cap, stage, export, cases, writer):
    n = stage["n"]
    records, tags = export / "frames.bin", stage["dir"] / "labels.u8"
    if records.stat().st_size != n * 4 or tags.stat().st_size != n:
        raise ValueError("Frame attribution and author labels have different lengths")
    with records.open("rb") as rf, tags.open("rb") as tf:
        with (
            mmap.mmap(rf.fileno(), 0, access=mmap.ACCESS_READ) as r,
            mmap.mmap(tf.fileno(), 0, access=mmap.ACCESS_READ) as t,
        ):
            owners = np.ndarray((n,), dtype="<u4", buffer=r)
            labels = np.ndarray((n,), dtype="u1", buffer=t)
            mask, num = _aggregate(owners, labels)
            return _labelled_table(cap, stage, export, cases, writer, owners, mask, num)


def _labelled_table(cap, stage, export, cases, writer, owners, mask, num):
    selected = cases[cases.capture.eq(cap)]
    by_flow = {}
    for i, r in selected.iterrows():
        begin = stage["anchors"].get((i, "begin"))
        end = stage["anchors"].get((i, "end"))
        if not begin or not end:
            raise ValueError("A frozen scan frame was lost at rotation")
        first, first_us = begin
        last, last_us = end
        fid = int(owners[first - 1])
        if fid != first or int(owners[last - 1]) != fid or fid in by_flow or not int(mask[fid]) & SCAN:
            raise ValueError("Frozen scan does not uniquely own its project flow")
        if abs(first_us - pd.Timestamp(r.started).value // 1000) > 1:
            raise ValueError("Original first frame differs from archived datetime display")
        by_flow[fid] = (r, first_us, last_us)
    totals = collections.Counter()
    per_label = collections.Counter()
    matched = set()
    seen = np.zeros(len(mask), dtype=bool)
    wanted = [
        "flow_id",
        "src_port",
        "dst_port",
        "protocol",
        "start_us",
        "end_us",
        "n_fwd",
        "n_bwd",
        "publication_valid",
        *FEATURES,
    ]
    for chunk in pd.read_csv(
        export / "flows.csv.gz",
        usecols=wanted,
        chunksize=32000,
        float_precision="round_trip",
        dtype={n: "float64" for n in FEATURES},
    ):
        ids = chunk.flow_id.to_numpy(dtype=np.int64)
        if (ids < 1).any() or (ids >= len(mask)).any() or len(np.unique(ids)) != len(ids) or seen[ids].any():
            raise ValueError("Invalid or repeated first-frame ID")
        seen[ids] = True
        cnt = chunk.n_fwd.to_numpy() + chunk.n_bwd.to_numpy()
        if not np.array_equal(cnt, num[ids]) or not np.array_equal(owners[ids - 1], ids):
            raise ValueError("Per-flow frame count or start differs from Java")
        flags = mask[ids]
        truth = np.select(
            [flags == NORMAL, (flags & (SCAN | OTHER)) != 0], ["normal", "other_attack"], default="unknown"
        ).astype(object)
        events = np.full(len(ids), "", dtype=object)
        service = _services(chunk)
        valid = chunk.publication_valid.to_numpy()
        if not np.isin(valid, [0, 1]).all():
            raise ValueError("Invalid Java eligibility")
        valid = valid.astype(bool)
        for pos, fid in enumerate(ids):
            case_entry = by_flow.get(fid)
            if case_entry is None:
                continue
            case, first_us, last_us = case_entry
            row = chunk.iloc[pos]
            if (
                row.n_fwd != case.n_fwd
                or row.n_bwd != case.n_bwd
                or bool(valid[pos]) != bool(case.publication_valid)
                or int(row.start_us) != first_us
                or int(row.end_us) != last_us
                or service[pos] != case.service
            ):
                raise ValueError("Frozen scan origin, direction, service or publication status differs")
            if not np.allclose(
                row[FEATURES].to_numpy(dtype=float),
                case[FEATURES].to_numpy(dtype=float),
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            ):
                raise ValueError("Frozen scan's 24 published values differ")
            truth[pos] = "tcp_scan"
            events[pos] = case.event_id
            matched.add(fid)
        if not np.isfinite(chunk.loc[valid, FEATURES].to_numpy(dtype=float)).all():
            raise ValueError("Published rows include a nonfinite model feature")
        result = chunk[FEATURES].copy()
        result["row_id"] = [cap + "/" + str(v) for v in ids]
        result["capture"] = cap
        result["event_id"] = events
        result["role"] = ROLES[cap]
        result["label"] = truth
        result["service"] = service
        result["publication_valid"] = valid
        result["author_scan_without_subtype"] = ((flags & SCAN) != 0) & (truth != "tcp_scan")
        result["start_us"] = chunk.start_us
        tab = pa.Table.from_pandas(
            result[OUTPUT_COLUMNS + ["author_scan_without_subtype", "start_us"]], preserve_index=False
        )
        if writer[0] is None:
            writer[0] = pq.ParquetWriter(writer[1], tab.schema, compression="zstd")
        writer[0].write_table(tab)
        totals.update(
            {
                "project_flows": len(ids),
                "valid_flows": int(valid.sum()),
                "assigned_frames": int(cnt.sum()),
                "same_service_normal_flows": int(
                    sum(lbl == "normal" and svc in TARGET_SERVICES for lbl, svc in zip(truth, service))
                ),
            }
        )
        for k, v in zip(truth, valid):
            per_label[(k, bool(v))] += 1
    if (
        matched != set(by_flow)
        or int(seen.sum()) != int(np.count_nonzero(num[1:]))
        or totals["assigned_frames"] + num[0] != stage["n"]
    ):
        raise ValueError("The flow table did not account for every accepted source frame")
    if totals["same_service_normal_flows"] != 0:
        raise ValueError("Frozen source evidence conflicts with same-service background")
    totals["raw_frames_after_dedup"] = stage["n"]
    totals["cross_file_duplicate_frames"] = stage["overlap_copies"]
    totals["frames_rejected_by_extractor"] = int(num[0])
    totals["frozen_scan_attempts"] = len(matched)
    return {**totals, "by_label_and_valid": {f"{k}/{int(v)}": n for (k, v), n in sorted(per_label.items())}}


TARGET_SERVICES = {"tcp/" + str(p) for p in TARGET_PORTS}


def _prepare_split(root, archive, java, cache, cases, scratch, split):
    if not __debug__:
        raise RuntimeError("Author packet correspondence checks require Python assertions")
    ref = pd.read_csv(root / AUDIT / CENSUS, encoding="utf-8-sig")
    if ref["原包成员"].duplicated().any() or len(ref) != 17:
        raise ValueError("Incomplete source census")
    audit = _audit_module(root / AUDIT / FRAME_AUDIT)
    ledger = {}
    summary = {}
    output = scratch / (split + ".parquet")
    writer = [None, output]
    captures = (CAL, FIT) if split == "train" else (DEV,)
    try:
        with zipfile.ZipFile(archive) as a:
            original = {s for s in a.namelist() if s.startswith("raw/") and s.endswith(".pcapng")}
            if original != set(ref["原包成员"]):
                raise ValueError("Published PCAP inventory changed")
            stages = {}
            for cap in captures:
                path = scratch / cap
                path.mkdir()
                stages[cap] = {"dir": path, "n": 0, "anchors": {}, "overlap_copies": 0}
            _tapes(a, split, ref, cases, stages, ledger, audit)
            for cap in captures:
                exp = _exports(root, java, cache, cap, stages[cap])
                summary[cap] = _flow_table(cap, stages[cap], exp, cases, writer)
                shutil.rmtree(stages[cap]["dir"])
    finally:
        if writer[0] is not None:
            writer[0].close()
    return output, summary, ledger


def _merge_split_tables(inputs, destination):
    with contextlib.ExitStack() as stack:
        writer = None
        for path in inputs:
            with pq.ParquetFile(path) as reader:
                if writer is None:
                    writer = stack.enter_context(
                        pq.ParquetWriter(destination, reader.schema_arrow, compression="zstd")
                    )
                for batch in reader.iter_batches(batch_size=32_000):
                    writer.write_batch(batch)
            path.unlink()


def prepare_recordings(root, archive, java, cache, cases, scratch):
    if not cache or not all((Path(cache) / cap / "receipt.json").is_file() for cap in (CAL, FIT, DEV)):
        # Fail on a missing native/WSL runtime before decoding both complete recordings.
        with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=scratch) as probe:
            first = min(n for n in z.namelist() if n.startswith("raw/train/") and n.endswith(".pcapng"))
            with z.open(first) as source:
                _, _, us, packet = next(_frames(source))
            p = Path(probe)
            sec, sub = divmod(us, 1_000_000)
            (p / "tape.pcap").write_bytes(
                GLOBAL_HEADER + PCAP_ROW.pack(sec, sub, len(packet), len(packet)) + packet
            )
            _exports(root, java, None, "runtime_probe", {"dir": p})
            if (p / "frames.bin").stat().st_size != 4:
                raise ValueError("Native one-frame probe failed")
    # The periods are disjoint. Keep original frame order inside each while separating all scratch files.
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [
            pool.submit(_prepare_split, root, archive, java, cache, cases, scratch, split)
            for split in ("train", "test")
        ]
        parts = [job.result() for job in jobs]
    summary = {k: v for _, counts, _ in parts for k, v in counts.items()}
    ledger = {k: v for _, _, members in parts for k, v in members.items()}
    if len(ledger) != 17 or sum(s["frames"] for s in ledger.values()) != 29821804:
        raise ValueError("Not all original publisher frames were accounted for")
    if sum(s["frozen_scan_attempts"] for s in summary.values()) != 1822:
        raise ValueError("The four event groups did not reproduce their full frozen census")
    _merge_split_tables([path for path, _, _ in parts], scratch / "chengdu_flows.parquet")
    return {
        "captures": summary,
        "complete_captures": [DEV],
        "members": ledger,
        "capture_unit": "complete published recording, not complete calendar days or independent sites",
        "threshold_source": "chengdu_2025_early only; five targeted services have zero author-normal controls",
        "known_attack_semantics": "Any certain author attack packet; unverified broad Scan is not a confirmed TCP scan.",
        "unknown_policy": "Unmapped frames without positive attack evidence leave a project flow unknown.",
        "coverage_mode": "all packet records consumed; unparsed frames, unknown flows and invalid inputs reported explicitly",
    }

"""Fetch frozen corrected CIC2018 ZIP members with ranged HTTP and restartable parts."""

from __future__ import annotations


from concurrent.futures import ThreadPoolExecutor
import threading
import time

import requests


URL = "https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CSECICIDS2018_improved.zip"
ZIP_BYTES = 10426851729
ETAG = '"26d7d2191-5f86fb8b66b7b"'

BLOCK = 8 << 20
_local = threading.local()


def part_dir(raw, day):
    return raw / ".student24-ranges" / day


def block_path(raw, day, position):
    return part_dir(raw, day) / f"{position:012d}.deflate"


def fetch_one(raw, day, descriptor, position):
    size = min(BLOCK, descriptor["compressed_bytes"] - position)
    dest = block_path(raw, day, position)
    if dest.is_file() and dest.stat().st_size == size:
        return
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    first = descriptor["offset"] + position
    last = first + size - 1
    partial = dest.with_suffix(".partial")
    for attempt in range(8):
        try:
            with _local.session.get(
                URL,
                headers={"Range": f"bytes={first}-{last}", "If-Match": ETAG, "Accept-Encoding": "identity"},
                stream=True,
                timeout=(12, 45),
            ) as response:
                if (
                    response.status_code != 206
                    or response.headers.get("ETag") != ETAG
                    or response.headers.get("Content-Range") != f"bytes {first}-{last}/{ZIP_BYTES}"
                ):
                    raise OSError(
                        f"Invalid conditional range: {response.status_code}, {response.headers.get('Content-Range')}"
                    )
                with partial.open("wb") as output:
                    for data in response.iter_content(256 << 10):
                        output.write(data)
            if partial.stat().st_size != size:
                raise OSError("Incomplete ranged response.")
            partial.replace(dest)
            return
        except (requests.RequestException, OSError) as exc:
            if attempt == 7:
                raise
            print(f"retry {day}/{position}: {exc}", flush=True)
            time.sleep(min(2**attempt, 12))


def member_blocks(raw, day, desc, *, cached_only=False):
    import hashlib
    import zlib

    positions = range(0, desc["compressed_bytes"], BLOCK)
    if not cached_only:
        part_dir(raw, day).mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for i, _ in enumerate(pool.map(lambda p: fetch_one(raw, day, desc, p), positions)):
                if i % 15 == 0:
                    print(day, "download", i + 1, "/", len(positions), flush=True)
    compressed, plain = hashlib.sha256(), hashlib.sha256()
    decoder = zlib.decompressobj(-15)
    tail = header = b""
    for pos in positions:
        chunk = block_path(raw, day, pos).read_bytes()
        compressed.update(chunk)
        block = decoder.decompress(chunk)
        plain.update(block)
        body, tail = (tail + block).rsplit(b"\n", 1)
        if not header:
            header, body = body.split(b"\n", 1)
        yield header + b"\n" + body + b"\n"
    if tail:
        yield header + b"\n" + tail + b"\n"
    if (
        not decoder.eof
        or decoder.unused_data
        or compressed.hexdigest() != desc["compressed_sha256"]
        or plain.hexdigest() != desc["uncompressed_sha256"]
    ):
        raise ValueError(f"{day}: source mismatch. Verify the cached ranges before reuse.")

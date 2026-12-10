"""Record host-wide GPU load and process-tree CPU and memory throughout a lab run."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import shutil
import subprocess
import threading
import time

import psutil


class ResourceLog:
    def __init__(self, path):
        self.path = path
        self.stage = "start"
        self.stop = threading.Event()
        self.nvidia = shutil.which("nvidia-smi")
        self.worker = threading.Thread(target=self.sample, daemon=True)
        self.error = None

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.worker.join()

    def sample(self):
        process = psutil.Process()
        prior_times = {}
        last = None
        try:
            with self.path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "utc",
                        "stage",
                        "processes",
                        "cpu_cores_sampled",
                        "process_tree_rss_bytes",
                        "gpu0_util_percent_host",
                        "gpu0_used_mib_host",
                    ]
                )
                while True:
                    procs = [process, *process.children(recursive=True)]
                    now = time.monotonic()
                    times, rss = {}, 0
                    for proc in procs:
                        try:
                            cpu = proc.cpu_times()
                            times[(proc.pid, proc.create_time())] = cpu.user + cpu.system
                            rss += proc.memory_info().rss
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            continue
                    delta = sum(max(0, val - prior_times.get(key, val)) for key, val in times.items())
                    cores = round(delta / (now - last), 3) if last is not None else ""
                    last, prior_times = now, times
                    gpu = ["", ""]
                    if self.nvidia:
                        try:
                            row = (
                                subprocess.run(
                                    [
                                        self.nvidia,
                                        "--id=0",
                                        "--query-gpu=utilization.gpu,memory.used",
                                        "--format=csv,noheader,nounits",
                                    ],
                                    capture_output=True,
                                    text=True,
                                    timeout=3,
                                    check=True,
                                )
                                .stdout.strip()
                                .split(",")
                            )
                            if len(row) == 2:
                                gpu = [value.strip() for value in row]
                        except (OSError, subprocess.SubprocessError):
                            pass
                    writer.writerow(
                        [datetime.now(timezone.utc).isoformat(), self.stage, len(times), cores, rss, *gpu]
                    )
                    f.flush()
                    if self.stop.wait(5):
                        break
        except (OSError, psutil.Error) as exc:
            self.error = str(exc)

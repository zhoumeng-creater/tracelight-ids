"""Inference for the sealed 24-feature CIC development forest and plain students."""

from __future__ import annotations

from copy import copy
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch

from ids.models import _network, load_bundle


FEATURE_COLUMNS = (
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
)
STUDENTS = {
    17: (3, "71262afde6ba498268a7be0fd22d2c2884428f1c5cc690513ccb87be946edfd9"),
    29: (4, "c1a3b76ecce78e48ea1339be80509dc07fccbb6968f3e6e9854de2c7090ffa9d"),
    43: (4, "431815097dfdfcfa77a5bb17523ca030cd16e12b0fba261a9c9078d8ff1e23ce"),
}
FOREST_SHA256 = "19fe249229279bebb090755df50e612e7da1e4c79623a9ea24db02c75f51ae7e"
HISTORICAL_CPU_THRESHOLDS = {
    "teacher": 0.2726122736930848,
    "student17": 0.5824774503707887,
    "student29": 0.7246515750885011,
    "student43": 0.14186646044254306,
}
STUDENT_PREPROCESSOR_HASH = "8e53b4bb9024dc032858ca3d91203bec"
FOREST_MEMBER = "experiment/cicids/runs/stage4-stability-replication-v1-cicids/01-rf-s17/model.joblib"
STAGE4_MEMBER = "TraceLight-ALL-2026-11-18b/round4-stable-selection/TraceLight-Stage4.zip"
OUTER_ZIP = "TraceLight-ALL-2026-11-18b.zip"
OLD_TREE = Path("代码/tracelight-ids/.worktrees/cic-joint-kd-20261129")
COPIED_STUDENTS = Path("工作/纠错保留蒸馏_20261130/本地实测/models")


def _bundle(data, expected_sha):
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha:
        raise ValueError(f"Frozen model SHA-256 mismatch: expected {expected_sha}, got {actual}")
    model = load_bundle(io.BytesIO(data), device="cpu")
    if list(model.selected_features) != list(FEATURE_COLUMNS) or model.encoded_dim != 24:
        raise ValueError("The model does not implement the registered 24-feature input.")
    return model


def _source(path, root):
    path = path.resolve()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)


def _forest(root, forest_path, archive_path):
    extracted = root / "实验归档/20261103_第四轮实验室4090D" / FOREST_MEMBER
    if forest_path is not None or (archive_path is None and extracted.is_file()):
        path = Path(forest_path) if forest_path is not None else extracted
        return _bundle(path.read_bytes(), FOREST_SHA256), {"path": _source(path, root)}
    path = Path(archive_path) if archive_path is not None else root / "实验归档" / OUTER_ZIP
    if not path.is_file():
        raise FileNotFoundError(
            f"Frozen RF not found. Supply forest_path or archive_path (lab archive {OUTER_ZIP}): {path}"
        )
    source = {"path": _source(path, root), "member": FOREST_MEMBER}
    with ZipFile(path) as archive:
        if FOREST_MEMBER in archive.namelist():
            data = archive.read(FOREST_MEMBER)
        else:
            source["inner_archive"] = STAGE4_MEMBER
            with archive.open(STAGE4_MEMBER) as stream, ZipFile(stream) as inner:
                data = inner.read(FOREST_MEMBER)
    return _bundle(data, FOREST_SHA256), source


def _students(root):
    bundles, receipts = {}, {}
    for seed, (epoch, expected) in STUDENTS.items():
        file = root / COPIED_STUDENTS / f"{seed}_frozen.joblib"
        if not file.is_file():
            file = root / OLD_TREE / f"local/rf24-epoch-20261130/checkpoints/{seed}/hard/ep{epoch:02d}.joblib"
        bundle = _bundle(file.read_bytes(), expected)
        prep_hash = joblib.hash(bundle.preprocessor)
        if (
            bundle.model_name != "mlp"
            or bundle.seed != seed
            or bundle.best_epoch != epoch
            or tuple(bundle.hidden_dims) != (32, 16)
            or bundle.batch_size != 1024
            or prep_hash != STUDENT_PREPROCESSOR_HASH
        ):
            raise ValueError(f"Frozen student contract failed for seed {seed}.")
        key = f"student{seed}"
        bundles[key] = bundle
        receipts[key] = {
            "path": _source(file, root),
            "sha256": expected,
            "seed": seed,
            "epoch": epoch,
            "parameters": 1345,
            "preprocessor_joblib_hash": prep_hash,
        }
    return bundles, receipts


def _device(device):
    dev = torch.device(device)
    if dev.type not in ("cpu", "cuda"):
        raise ValueError("Use CPU or CUDA for registered inference.")
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA; this PyTorch runtime has no CUDA device.")
        dev = torch.device("cuda", torch.cuda.current_device() if dev.index is None else dev.index)
        # These are float32 checkpoints. TF32 may change decisions at a locked tie.
        torch.set_float32_matmul_precision("highest")
    return dev


def _networks(bundles, device):
    networks = {}
    for name, bundle in bundles.items():
        with torch.random.fork_rng(devices=[]):
            net = _network(bundle.encoded_dim, bundle.hidden_dims)
        net.load_state_dict(bundle.network_state)
        networks[name] = net.to(device=device, dtype=torch.float32).eval()
    return networks


@torch.inference_mode()
def _student_scores(networks, device, values, batch_size):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    scores = {name: np.empty(len(values), dtype=np.float32) for name in networks}
    for start in range(0, len(values), batch_size):
        batch = torch.from_numpy(values[start : start + batch_size]).to(device)
        valid = len(batch)
        # A full-width CUDA GEMM also for the tail prevents I/O chunk sizes from
        # implicitly choosing different kernels. This pointwise MLP has no batch normalization.
        if device.type == "cuda" and valid < batch_size:
            batch = torch.nn.functional.pad(batch, (0, 0, 0, batch_size - valid))
        for name, net in networks.items():
            scores[name][start : start + valid] = net(batch).flatten().sigmoid()[:valid].cpu().numpy()
    return scores


def _selected(frame):
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError("Expected a DataFrame with unique columns and the 24 frozen feature names.")
    return frame.loc[:, list(FEATURE_COLUMNS)]


def _deltas(reference, actual, threshold):
    a = reference.astype(np.float64)
    b = actual.astype(np.float64)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite score in numerical comparison.")
    return {
        "max_abs": float(np.max(np.abs(a - b), initial=0)),
        "different_float32": int(np.count_nonzero(a != b)),
        "different_at_historical_cpu_cut": int(np.count_nonzero((a >= threshold) != (b >= threshold))),
    }


def _check_students(bundles, networks, device, values, batch_size):
    if not len(values):
        raise ValueError("A nonempty representative batch is required for the numerical check.")
    cpu = _networks(bundles, torch.device("cpu"))
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        reference = _student_scores(cpu, torch.device("cpu"), values, 1024)
    finally:
        torch.set_num_threads(previous_threads)
    primary = _student_scores(networks, device, values, batch_size)
    other_size = max(1, batch_size // 2 + 1) if batch_size > 2 else 3
    alternate = _student_scores(networks, device, values, other_size)
    split = min(len(values), max(1, batch_size // 3))
    first = _student_scores(networks, device, values[:split], batch_size)
    rest = _student_scores(networks, device, values[split:], batch_size)
    return {
        "rows": len(values),
        "device": str(device),
        "batch_size": batch_size,
        "reference_cpu_batch_size": 1024,
        "alternate_batch_size": other_size,
        "models": {
            k: {
                "vs_cpu": _deltas(reference[k], primary[k], HISTORICAL_CPU_THRESHOLDS[k]),
                "vs_alternate_batch": _deltas(primary[k], alternate[k], HISTORICAL_CPU_THRESHOLDS[k]),
                "vs_input_rechunking": _deltas(
                    primary[k], np.concatenate((first[k], rest[k])), HISTORICAL_CPU_THRESHOLDS[k]
                ),
            }
            for k in networks
        },
    }


class FrozenScorer:
    def __init__(self, forest, forest_source, students, receipts, device, rf_jobs, batch_size):
        if rf_jobs == 0 or rf_jobs < -1 or batch_size <= 0:
            raise ValueError("rf_jobs must be -1 or positive, and batch_size must be positive.")
        estimator = forest.estimator
        if (
            forest.model_name != "rf"
            or len(estimator.estimators_) != 200
            or estimator.max_depth != 16
            or list(estimator.classes_) != [0, 1]
        ):
            raise ValueError("Frozen forest contract failed.")
        self.device = _device(device)
        self.batch_size = batch_size
        self.forest = forest
        self.students = students
        self.networks = _networks(students, self.device)
        self.student_prep = next(iter(students.values())).preprocessor
        estimator.n_jobs = rf_jobs
        self.records = {
            "teacher": dict(
                forest_source,
                sha256=FOREST_SHA256,
                trees=200,
                max_depth=16,
                preprocessor_joblib_hash=joblib.hash(forest.preprocessor),
            ),
            **receipts,
        }

    def manifest(self):
        return {
            "model_set": "CIC-frozen-rf200-plain-students",
            "feature_columns": list(FEATURE_COLUMNS),
            "models": self.records,
            "device": str(self.device),
            "rf_jobs": self.forest.estimator.n_jobs,
            "student_batch_size": self.batch_size,
            "published_dtype": "float32",
            "student_cuda_tail_padding": self.device.type == "cuda",
            "torch": str(torch.__version__),
            "sklearn": sklearn.__version__,
            "joblib": joblib.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
            "matmul_precision": torch.get_float32_matmul_precision(),
            "historical_cpu_thresholds_only": dict(HISTORICAL_CPU_THRESHOLDS),
        }

    def student_inputs(self, frame):
        """Exactly the continuous float32 matrix consumed by all three frozen students."""
        return self.student_prep.transform(_selected(frame))

    def score(self, frame):
        selected = _selected(frame)
        encoded = self.student_prep.transform(selected)
        scores = _student_scores(self.networks, self.device, encoded, self.batch_size)
        forest_values = self.forest.preprocessor.transform(selected)
        probabilities = (
            self.forest.estimator.predict_proba(forest_values)[:, 1].astype(np.float32)
            if len(selected)
            else np.empty(0, dtype=np.float32)
        )
        scores = {"teacher": probabilities, **scores}
        if any(not np.all(np.isfinite(s) & (s >= 0) & (s <= 1)) for s in scores.values()):
            raise ValueError("A frozen model returned an invalid probability.")
        return scores

    def check_numerics(self, frame):
        selected = _selected(frame)
        report = _check_students(
            self.students, self.networks, self.device, self.student_prep.transform(selected), self.batch_size
        )
        matrix = self.forest.preprocessor.transform(selected)
        one = copy(self.forest.estimator)
        one.n_jobs = 1
        ref = one.predict_proba(matrix)[:, 1].astype(np.float32)
        actual = self.forest.estimator.predict_proba(matrix)[:, 1].astype(np.float32)
        report["teacher_vs_single_worker"] = _deltas(ref, actual, HISTORICAL_CPU_THRESHOLDS["teacher"])
        return report


def load_frozen_models(
    project_root, *, archive_path=None, forest_path=None, device="cuda", rf_jobs=4, batch_size=1024
):
    root = Path(project_root).resolve()
    forest, source = _forest(root, forest_path, archive_path)
    students, records = _students(root)
    return FrozenScorer(forest, source, students, records, device, rf_jobs, batch_size)


def check_synthetic_students(project_root, *, device="cuda", batch_size=1024):
    """Exercise the actual frozen student weights without an RF archive or captured traffic."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    students, _ = _students(Path(project_root).resolve())
    dev = _device(device)
    prep = next(iter(students.values())).preprocessor
    rng = np.random.default_rng(17)
    size = 2 * batch_size + 7
    raw = prep.scaler.mean_ + rng.standard_normal((size, 24)) * prep.scaler.scale_
    raw[::23] = prep.scaler.mean_
    frame = pd.DataFrame(raw, columns=FEATURE_COLUMNS)
    return _check_students(students, _networks(students, dev), dev, prep.transform(frame), batch_size)


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=check_synthetic_students.__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", default=1024, type=int)
    args = parser.parse_args()
    print(
        json.dumps(
            check_synthetic_students(args.project_root, device=args.device, batch_size=args.batch_size),
            indent=2,
        )
    )

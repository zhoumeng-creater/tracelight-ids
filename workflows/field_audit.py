"""Laboratory-only descriptive counts on frozen Mean48 records. No model deserialization."""

import argparse
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from ids.data import FEATURES, load_partition
from . import threshold_study as study
from .mean48 import ARMS, SEEDS, rotations
from .union48 import partition

SOURCE = "26027ec0905b4ab6545bc598cc48cb5ce2a4ed1a8d3627bf69ca661ee374dc0e"
BASE = study.FIELDS["five"]
PACKETS = ["spkts", "dpkts"]
SESSION = ["proto", "state"]
TTL = ["sttl", "dttl", "ct_state_ttl"]
VIEWS = {
    "baseline": [],
    "packets": PACKETS,
    "session": SESSION,
    "session_packets": SESSION + PACKETS,
    "session_packets_service": SESSION + PACKETS + ["service"],
    "previous16_without_ttl": [k for k in study.FIELDS["sixteen"] if k not in BASE + TTL],
    "ttl_diagnostic": TTL,
    "history_diagnostic": [k for k in FEATURES if k.startswith("ct_") and k not in TTL],
    "full_diagnostic": [k for k in FEATURES if k not in BASE],
    **{"single_" + k: [k] for k in FEATURES if k not in BASE},
}


def require(ok, what):
    if not ok:
        raise ValueError(what)


def encode(columns):
    """Exact tuple IDs, preserving missingness without rounding."""
    labels = [pd.factorize(c, use_na_sentinel=False)[0] for c in columns]
    return np.unique(np.column_stack(labels), axis=0, return_inverse=True)[1].reshape(-1)


def counts(key, y, mask):
    item = key[mask]
    return np.stack([np.bincount(item[y[mask] == i], minlength=int(key.max()) + 1) for i in (0, 1)], axis=1)


def summary(table):
    normal, attack = table.T
    mixed = (normal > 0) & (attack > 0)
    return dict(
        groups=int(((normal + attack) > 0).sum()),
        mixed=int(mixed.sum()),
        mixed_normal=int(normal[mixed].sum()),
        mixed_attack=int(attack[mixed].sum()),
        floor=int(np.minimum(normal, attack).sum()),
    )


def support(table, key, mask):
    """Row counts by whether their cell occurs in F with either or both labels."""
    n, a = table[key[mask]].T
    return dict(
        rows=len(n),
        unseen=int(((n == 0) & (a == 0)).sum()),
        normal_only=int(((n > 0) & (a == 0)).sum()),
        attack_only=int(((a > 0) & (n == 0)).sum()),
        both=int(((n > 0) & (a > 0)).sum()),
        fewer_than_five=int(((n + a) < 5).sum()),
    )


def arrays(z, name, keys):
    with np.load(io.BytesIO(z.read(name + ".npz")), allow_pickle=False) as arr:
        return [arr[k] for k in keys]


def rank_mask(score, normal):
    require(normal.any() and np.isfinite(score).all(), "normal reference")
    return score > np.sort(score[normal])[-1 - int(normal.sum()) // 100]


def audit(data, z):
    identity = pd.read_parquet(io.BytesIO(z.read("identity.parquet")))
    raw = data[BASE].to_numpy(dtype=np.float64)
    bucket, roles = rotations(raw)
    require(len(data) == 97961 and data.sample_id.is_unique, "population")
    for k in ["sample_id", "feature_hash", "attack_cat", "label", "role"]:
        require(np.array_equal(data[k], identity[k]), k)
    require(np.array_equal(bucket, identity.bucket), "buckets")
    y = data.label.to_numpy(dtype=int)
    additions = {
        name: encode([data[k] for k in keys]) if keys else np.zeros(len(y), dtype=int)
        for name, keys in VIEWS.items()
    }
    raw5 = encode([data[k] for k in BASE])
    full_hash = encode([data.feature_hash])
    rows = []
    for h in range(4):
        prefix = f"round{h}/"
        role, exact, packed = arrays(z, prefix + "selection", ["role", "exact", "gain35"])
        require(np.array_equal(role, roles[h]), "rotation")
        f, e = role == "F", role == "E"
        gain = np.unique(packed, axis=0, return_inverse=True)[1].reshape(-1)

        a, n = e & (y == 1), e & (y == 0)

        def decisions(name, seed=17):
            alarm, score = arrays(z, prefix + f"stages/five-{seed}-{name}/trace", ["alarm", "scores"])
            return alarm, rank_mask(score, n)

        teacher, teacher_rank = decisions("hgb")
        student_calls = [decisions(name, seed) for name in ARMS for seed in SEEDS]
        any_student, any_rank = np.logical_or.reduce(np.stack(student_calls), axis=0)
        both = a & teacher & ~any_student & teacher_rank & ~any_rank
        require(both.sum() == [98, 52, 0, 316][h], "paired gap")
        groups = dict(
            attack=a,
            normal=n,
            teacher_gap=a & teacher & ~any_student,
            teacher_fp=n & teacher,
            paired_gap=both,
            student_caught=a & any_student,
        )
        require(groups["teacher_gap"].sum() == [118, 83, 183, 496][h], "gap")
        for key, normal, attack in {
            2: [(0, 1588, 0)],
            3: [(145, 48, 27), (854, 0, 3319), (1007, 0, 6362)],
        }.get(h, []):
            for lab, number in enumerate([normal, attack]):
                mask = e & (exact == key) & (y == lab)
                require(mask.sum() == number, "focus")
                if number:
                    groups[f"focus_{key}_{lab}"] = mask
        hash_floor = summary(counts(full_hash, y, e))["floor"]
        require(hash_floor == [30, 12, 50, 40][h], "full hash")
        for name, extra in additions.items():
            raw_fine = encode([raw5, extra])
            raw_floor = summary(counts(raw_fine, y, e))["floor"]
            added_fit = counts(extra, y, f)
            fine = encode([exact, extra])
            coarse = encode([gain, extra])
            fitted = counts(coarse, y, f)
            coarse_normal = counts(coarse, y, e)[:, 0]
            evaluation = counts(fine, y, e)
            metrics = summary(evaluation)
            require(raw_floor <= metrics["floor"], "inconsistent raw grouping")
            if name == "baseline":
                require(metrics["floor"] == [203, 180, 246, 234][h], "baseline")
            for group, mask in groups.items():
                cells = evaluation[np.unique(fine[mask])]
                rows.append(
                    dict(
                        fold=h,
                        view=name,
                        group=group,
                        raw_floor=raw_floor,
                        hash_floor=hash_floor,
                        **metrics,
                        **{
                            "extra_" + k: v for k, v in support(added_fit, extra, mask).items() if k != "rows"
                        },
                        **support(fitted, coarse, mask),
                        same_code_normal=int((coarse_normal[coarse[mask]] > 0).sum()),
                        subgroups=len(cells),
                        mixed_rows=int((evaluation[fine[mask]] > 0).all(axis=1).sum()),
                    )
                )
        print("verified rotation", h, flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    base = root / "实验归档"
    candidates = (
        [args.prepared]
        if args.prepared
        else [
            root / "代码/tracelight-ids/data/prepared-v1",
            root.parent / "data/prepared-v1",
            root / "data/prepared-v1",
        ]
    )
    folder = next(
        (
            d
            for d in candidates
            if (d / "train.parquet").is_file() and study.sha(d / "train.parquet") == study.FILES["train"]
        ),
        None,
    )
    require(folder is not None, "Specify --prepared with original prepared-v1 directory")
    inputs = (
        [args.archive] if args.archive else [base / "mean48-results.zip", *base.glob("*/mean48-results.zip")]
    )
    matches = [p for p in inputs if p.is_file() and study.sha(p) == SOURCE]
    require(len(matches) == 1, "Specify --archive with original Mean48 ZIP")
    train = load_partition(folder, "train")
    train["role"] = study.roles(train.feature_hash)
    data = partition(train, BASE)
    with zipfile.ZipFile(matches[0]) as z:
        frame = audit(data, z)
    out = base / ("field-audit-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"))
    out.mkdir()
    target = out / "field-audit-results.zip"
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("counts.csv", frame.to_csv(index=False))
        z.writestr(
            "receipt.json",
            json.dumps(
                dict(
                    archive=SOURCE,
                    train=study.FILES["train"],
                    views=VIEWS,
                    script=study.sha(Path(__file__)),
                    base=BASE,
                    rows=len(frame),
                ),
                indent=2,
            ),
        )
    target.with_suffix(".zip.sha256.json").write_text(
        json.dumps(dict(sha256=study.sha(target), bytes=target.stat().st_size)), encoding="utf8"
    )
    print(target)


if __name__ == "__main__":
    main()

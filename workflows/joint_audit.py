"""Laboratory audit of a pinned Edge35 ZIP. Never deserialize model files."""

import argparse
import hashlib
import io
from itertools import combinations, product
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

SHA = "01d0bcc664ebcecaaffdece0a646f22140fc8c5c8e6ad85eb079fe4b853438d6"
SEEDS = (17, 29, 43)
ARMS = ("gain", "edge", "permuted", "marginal", "label", "log", "continuous", "quantile")


def require(ok, name):
    if not ok:
        raise ValueError(name)


def line(values):
    require(len(values) > 0 and np.isfinite(values).all(), "invalid calibration")
    return np.sort(values)[-1 - len(values) // 125].item()


def joint(branches, reference, calibration):
    """Count strictly lower V normals. Use one C order statistic for the maximum."""
    require(reference.any() and not (reference & calibration).any(), "reference overlap")
    tables = [np.sort(s[reference]) for s in branches]
    risk = np.maximum.reduce([np.searchsorted(t, s, side="left") for t, s in zip(tables, branches)])
    cut = line(risk[calibration])
    alarm = risk > cut
    # Lower-count > k iff score > sorted_reference[k]. No lookup at runtime.
    limits = [float(t[cut]) if cut < len(t) else None for t in tables]
    compact = np.zeros_like(alarm)
    for s, threshold in zip(branches, limits):
        if threshold is not None:
            compact |= s > threshold
    require(np.array_equal(alarm, compact), "compiled threshold mismatch")
    return risk, alarm, cut, limits


def read_archive(path):
    with path.open("rb") as source:
        require(hashlib.sha256(source.read()).hexdigest() == SHA, "wrong Edge35 archive")
        source.seek(0)
        with zipfile.ZipFile(source) as z:
            ids = pd.read_parquet(io.BytesIO(z.read("identity.parquet")))
            scores = {}
            for arm in ARMS:
                for seed in SEEDS:
                    raw = z.read(f"stages/five-{seed}-{arm}/trace.npz")
                    with np.load(io.BytesIO(raw), allow_pickle=False) as trace:
                        scores[arm, seed] = (trace["scores"].astype(float), trace["alarm"].astype(bool))
            with np.load(io.BytesIO(z.read("input_groups.npz")), allow_pickle=False) as groups:
                exact = groups["exact"]
    return ids, scores, exact


DIRECT = ("continuous", "quantile", "label", "log")


def direct_pairs():
    return combinations(product(DIRECT, SEEDS), 2)


def direct_audit(data, v, c, a, n, recon, unseen):
    rows = []
    for left, right in direct_pairs():
        risk, alarm, cut, limits = joint([data[left][0], data[right][0]], v, c)
        counts = np.searchsorted(np.sort(risk[n]), risk[a], side="left")
        rows.append(
            dict(
                left=left[0],
                seed=left[1],
                right=right[0],
                second=right[1],
                cut=cut,
                limits=json.dumps(limits),
                c_fp=int(alarm[c].sum()),
                fp=int(alarm[n].sum()),
                tp=int(alarm[a].sum()),
                rank84=int((counts >= n.sum() - 84).sum()),
                recon=int(alarm[a & recon].sum()),
                other=int(alarm[a & ~recon].sum()),
                new_recon=int(alarm[a & recon & unseen].sum()),
            )
        )
    return pd.DataFrame(rows)


def compare_direct(rows, direct):
    observed = set(zip(zip(direct.left, direct.seed), zip(direct.right, direct.second)))
    require(observed == set(direct_pairs()) and len(direct) == 66, "missing direct pair")
    edge = rows[rows.arm == "edge"]
    require(len(edge) == 9, "missing edge pair")
    results = {}
    for (left, right), block in direct.groupby(["left", "right"]):
        factor = 9 // len(block)
        delta = int(edge.tp.sum() - factor * block.tp.sum())
        rank_delta = int(edge.rank84.sum() - factor * block.rank84.sum())
        compliant = bool((block.fp <= 84).all() and (block.c_fp <= 30).all())
        results[left + "+" + right] = dict(
            pairs=len(block),
            equal_width="log" not in (left, right),
            compliant=compliant,
            delta_nine=delta,
            rank84_delta_nine=rank_delta,
            mean_delta_pp=100 * delta / (9 * 17902),
            clears_half_point=compliant and delta >= 806,
        )
    return results


def audit(path):
    ids, data, exact = read_archive(path)
    role, y, family = (ids[k].to_numpy() for k in ("role", "label", "attack_cat"))
    v, c, n = [(role == part) & (y == 0) for part in ("V", "C", "E")]
    a = (role == "E") & (y == 1)
    require((len(ids), c.sum(), n.sum(), a.sum()) == (149039, 3805, 8400, 17902), "cohort")
    require(ids.sample_id.is_unique and ids.groupby("feature_hash").role.nunique().max() == 1, "identity")
    unseen = ~np.isin(exact, exact[role == "F"])
    recon = family == "Reconnaissance"
    groups = {
        "all": a,
        "normal": n,
        "unseen": a & unseen,
        "new_recon": a & unseen & recon,
        "other": a & ~recon,
        **{str(k): a & (family == k) for k in np.unique(family[a])},
    }
    for s, saved in data.values():
        require(s.shape == y.shape and np.isfinite(s).all(), "trace")
        require(np.array_equal(s > line(s[c]), saved), "original decision")
    rows, details = [], []
    for i, seed in enumerate(SEEDS):
        base, frozen = data["gain", seed]
        trials = [("single", "gain", seed, [base]), ("original", "gain", seed, [base])]
        for arm in ARMS:
            for offset in range(3):
                if arm == "gain" and offset == 0:
                    continue
                second = SEEDS[(i + offset) % 3]
                trials.append((str(offset), arm, second, [base, data[arm, second][0]]))
        for offset, arm, second, branches in trials:
            if offset == "original":
                risk, alarm, cut = base, frozen, line(base[c])
                limits = [cut]
            else:
                risk, alarm, cut, limits = joint(branches, v, c)
            counts = np.searchsorted(np.sort(risk[n]), risk[a], side="left")
            key = dict(seed=seed, second=second, arm=arm, offset=offset)
            rows.append(
                dict(
                    **key,
                    cut=cut,
                    limits=json.dumps(limits),
                    v_n=int(v.sum()),
                    c_fp=int(alarm[c].sum()),
                    fp=int(alarm[n].sum()),
                    tp=int(alarm[a].sum()),
                    raw_gain_tp=int(frozen[a].sum()),
                    rank84=int((counts >= n.sum() - 84).sum()),
                )
            )
            for name, mask in groups.items():
                details.append(
                    dict(
                        **key,
                        group=name,
                        n=int(mask.sum()),
                        added=int((alarm & ~frozen & mask).sum()),
                        lost=int((~alarm & frozen & mask).sum()),
                        calls=int(alarm[mask].sum()),
                    )
                )
    table = pd.DataFrame(rows)
    # Reversing a pair must preserve the joint decisions and swap branch limits.
    gain = table[table.arm == "gain"].set_index(["seed", "second", "offset"])
    for i, seed in enumerate(SEEDS):
        second = SEEDS[(i + 1) % 3]
        x = gain.loc[(seed, second, "1")]
        y_rev = gain.loc[(second, seed, "2")]
        require(
            all(x[k] == y_rev[k] for k in ("cut", "fp", "tp", "rank84", "c_fp"))
            and json.loads(x.limits) == json.loads(y_rev.limits)[::-1],
            "pair symmetry",
        )
    return table, pd.DataFrame(details), direct_audit(data, v, c, a, n, recon, unseen)


def screen(rows):
    """The cyclic gain pairs enumerate all three distinct unordered pairs."""
    expected = {
        (arm, str(j), seed, SEEDS[(i + j) % 3])
        for i, seed in enumerate(SEEDS)
        for arm in ARMS
        for j in range(3)
        if (arm, j) != ("gain", 0)
    }
    expected.update(("gain", off, seed, seed) for off in ("original", "single") for seed in SEEDS)
    observed = set(rows[["arm", "offset", "seed", "second"]].itertuples(index=False, name=None))
    require(observed == expected and len(rows) == len(expected), "incomplete comparisons")
    indexed = rows.set_index(["arm", "offset", "seed"]).sort_index()

    def get(arm, offset):
        return indexed.loc[(arm, offset), :].loc[list(SEEDS)]

    controls = {
        "original": get("gain", "original"),
        "single": get("gain", "single"),
        "double": get("gain", "1"),
    }
    controls.update({arm: get(arm, "0") for arm in ARMS if arm not in ("gain", "edge")})
    edge = get("edge", "0")
    comparisons = {}
    for name, other in controls.items():
        delta = edge.tp - other.tp
        comparisons[name] = dict(
            delta=delta.tolist(),
            total=int(delta.sum()),
            rank84_delta=int((edge.rank84 - other.rank84).sum()),
            passed=bool((delta > 0).sum() >= 2 and delta.sum() >= 269),
        )
    primary = pd.concat([edge, *controls.values()])
    compliant = bool((primary.fp <= 84).all() and (primary.c_fp <= 30).all())
    # All nine pairs vs all three distinct gain pairs. Each seed has equal weight.
    all_edges = rows[rows.arm == "edge"]
    balanced = int(all_edges.tp.sum() - 3 * controls["double"].tp.sum())
    return dict(
        source=SHA,
        comparisons=comparisons,
        primary_compliant=compliant,
        balanced_delta_nine=balanced,
        development_only=True,
        advance=bool(
            compliant
            and balanced > 0
            and (all_edges.fp <= 84).all()
            and all(v["passed"] for v in comparisons.values())
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    rows, details, direct = audit(args.archive)
    result = screen(rows)
    result["direct_controls"] = compare_direct(rows, direct)
    result["teacher_screen"] = result["advance"] and all(
        group["clears_half_point"] for group in result["direct_controls"].values()
    )
    original = rows[rows.offset == "original"]
    require(
        original.tp.tolist() == [13422, 13280, 13469] and original.fp.tolist() == [54, 38, 44],
        "baseline reproduction",
    )
    target = args.archive.with_name("joint-audit-results.zip")
    files = {
        "rows.csv": rows.to_csv(index=False),
        "groups.csv": details.to_csv(index=False),
        "direct.csv": direct.to_csv(index=False),
        "screen.json": json.dumps(result, indent=2),
        "script.sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    with zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED) as z:
        for name, body in files.items():
            z.writestr(name, body)
    with zipfile.ZipFile(target) as z:
        require(all(z.read(k) == v.encode() for k, v in files.items()), "output mismatch")
    print(
        target,
        hashlib.sha256(target.read_bytes()).hexdigest(),
        "advance",
        result["advance"],
        "teacher_screen",
        result["teacher_screen"],
    )


if __name__ == "__main__":
    main()

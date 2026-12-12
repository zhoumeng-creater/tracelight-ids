"""Paired KD objectives and a frozen-point diagnostic. No optimizer is run in the diagnostic."""

import numpy as np
import torch
from scipy.special import expit, logit
from torch.nn import functional as F


def pairing(y, student, seed, limit=4096):
    """One capture at a time. Selection, pair order and permutation do not read the teacher."""
    rng = np.random.default_rng(seed)
    strata = np.minimum((student.astype(float) * 20).astype(int), 19)
    selected, perm, left, right = [], [], [], []
    for band in range(20):
        cells = []
        for label in (0, 1):
            ix = np.flatnonzero((strata == band) & (y == label))
            ids = rng.permutation(ix)[:limit]
            cell = np.arange(len(selected), len(selected) + len(ids), dtype=np.int64)
            selected.extend(ids)
            perm.extend(rng.permutation(cell))
            cells.append(cell)
            if len(cell) > 1:
                left.extend(cell[::2][: len(cell) // 2])
                right.extend(cell[1::2])
        n = min(map(len, cells))
        left.extend(cells[0][:n])
        right.extend(cells[1][:n])
    i, j = np.asarray(left, dtype=np.int64), np.asarray(right, dtype=np.int64)
    flip = rng.random(len(i)) < 0.5
    return (
        np.asarray(selected, dtype=np.int64),
        np.asarray(perm, dtype=np.int64),
        np.where(flip, j, i),
        np.where(flip, i, j),
    )


def targets(teacher, i, j):
    t = logit(np.clip(teacher.astype(np.float64), 1e-5, 1 - 1e-5))
    return expit(t[i] - t[j])


def pooled_difference(x, i, j, c, d):
    # For BCEWithLogits(u,q), L(u,c)-L(u,d)=(d-c)*u.
    # Sum signed endpoint contributions before mapping them to the network.
    delta = (d - c) / len(i)
    row = np.bincount(i, weights=delta, minlength=len(x)) - np.bincount(j, weights=delta, minlength=len(x))
    _, groups = np.unique(x, axis=0, return_inverse=True)
    pooled = np.bincount(groups.reshape(-1), weights=row)
    return dict(
        pair_l1=float(2 * np.abs(delta).sum()),
        row_l1=float(np.abs(row).sum()),
        input_l1=float(np.abs(pooled).sum()),
        distinct_inputs=len(pooled),
    )


def objective(arm, z, y, anchor, weight, i, j, pair_weight, prob=None, rank_target=None):
    """Use identical positive row and edge weights across arms. All logits are final outputs."""

    def mean(loss, w):
        return (loss * w).sum() / w.sum()

    bce = F.binary_cross_entropy_with_logits
    cross = y[i] != y[j]
    if not cross.any():
        raise ValueError("No cross-label pair available for the common supervised term")
    dif = z[i] - z[j]
    supervised = mean(bce(z, y, reduction="none"), weight)
    hard = mean(bce(dif[cross], y[i[cross]], reduction="none"), pair_weight[cross])
    keep = mean((z - anchor.detach()).square(), weight)
    common = supervised + hard + keep
    if arm == "A":
        return common
    if arm == "B":
        return common + mean(bce(z, prob.detach(), reduction="none"), weight)
    if arm in ("C", "D"):
        return common + mean(bce(dif, rank_target.detach(), reduction="none"), pair_weight)
    raise ValueError(arm)


def diagnose(net, encoded, data, seed, folder):
    name = f"student{seed}"
    truth = np.where(data.scan.to_numpy(), 1, np.where(data.normal.to_numpy(), 0, -1))
    idx, perm, i, j = pairing(truth, data[name].to_numpy(), seed)
    y = truth[idx]
    cross = y[i] != y[j]
    record = dict(seed=seed, rows=len(idx), pairs=len(i), cross=int(cross.sum()))
    if not cross.any():
        return dict(record, status="no_cross_label_support")
    x = encoded[idx]
    q = data.teacher.to_numpy()[idx]
    c, d = targets(q, i, j), targets(q[perm], i, j)
    np.savez_compressed(
        folder / f"pairs-{seed}.npz",
        source_row=idx,
        permutation=perm,
        left=i,
        right=j,
        real=c,
        shuffled=d,
        x=x,
    )
    record.update(pooled_difference(x, i, j, c, d))
    for suffix, mask in (("same", ~cross), ("cross", cross)):
        record[suffix] = dict(
            n=int(mask.sum()),
            changed=int(((c != d) & mask).sum()),
            tied=int(((c == 0.5) & mask).sum()),
            shuffled_tied=int(((d == 0.5) & mask).sum()),
        )
    for key, target in (("true", c), ("shuffle", d)):
        record[key + "_correct"] = int((((target - 0.5) * (y[i] - y[j]) > 0) & cross).sum())
    params = tuple(net.parameters())
    z = net(torch.from_numpy(x)).flatten()
    labels = torch.as_tensor(y, dtype=z.dtype)
    u, v = torch.from_numpy(i), torch.from_numpy(j)
    w = torch.as_tensor([0.5 / max(1, (y == k).sum()) for k in [0, 1]], dtype=z.dtype)[labels.long()]
    edge = torch.ones_like(z[u])
    grads = {}
    for arm in "ABCD":
        loss = objective(
            arm,
            z,
            labels,
            z.detach(),
            w,
            u,
            v,
            edge,
            torch.as_tensor(q, dtype=z.dtype),
            torch.as_tensor(c if arm == "C" else d, dtype=z.dtype),
        )
        grads[arm] = torch.cat(
            [g.flatten() for g in torch.autograd.grad(loss, params, retain_graph=True)]
        ).double()
    # Directly differentiate the difference, avoiding cancellation of two large common gradients.
    diff = ((z[u] - z[v]).double() * torch.from_numpy(d - c)).mean()
    pieces = torch.autograd.grad(diff, params)
    direct = torch.cat([a.flatten() for a in pieces]).double()
    # Separate a mere step-size change from a new direction in parameter space.
    for baseline in ("A", "D"):
        ref = grads[baseline]
        if ref.norm() > 0 and direct.norm() > 0:
            unit = ref / ref.norm()
            projection = torch.dot(unit, direct)
            record["cosine_with_" + baseline] = float(projection / direct.norm())
            record["orthogonal_to_" + baseline] = float((direct - projection * unit).norm())
        else:
            record["cosine_with_" + baseline] = None
            record["orthogonal_to_" + baseline] = None
    torch.testing.assert_close(grads["C"] - grads["D"], direct, atol=2e-5, rtol=1e-3)
    record.update(
        status="diagnostic_only",
        common_norm=float(grads["A"].norm()),
        probability_extra_norm=float((grads["B"] - grads["A"]).norm()),
        ranking_extra_norm=float((grads["C"] - grads["A"]).norm()),
        c_minus_d_norm=float(direct.norm()),
        c_minus_d_last_layer=float(torch.cat([a.flatten() for a in pieces[-2:]]).double().norm()),
    )
    return record

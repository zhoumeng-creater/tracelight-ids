"""Prior completed flows only. Clocks in integer microseconds."""

from collections import Counter

import numpy as np


def replay(pair, port, end, lag=0, window=60_000_000):
    """Compare the two-port student with an exact rolling set, never using labels."""
    order = np.argsort(end, kind="stable")
    count = np.zeros(len(end), dtype=np.int32)
    latest = {}
    active = {}
    start = stop = 0
    peak = 0
    for i in order:
        cutoff = end[i] - lag
        while stop < len(order) and end[order[stop]] < cutoff:
            j = order[stop]
            stop += 1
            key = pair[j]
            a, b = latest.get(key, (None, None))
            if a is not None and a[0] != port[j]:
                b = a
            latest[key] = ((port[j], end[j]), b)
            if key not in active:
                active[key] = Counter()
            active[key][port[j]] += 1
        low = end[i] - window
        while start < stop and end[order[start]] < low:
            j = order[start]
            start += 1
            key = pair[j]
            active[key][port[j]] -= 1
            if not active[key][port[j]]:
                del active[key][port[j]]
            if not active[key]:
                del active[key]
                latest.pop(key, None)
        peak = max(peak, len(latest))
        count[i] = len(active.get(pair[i], ()))
        _, b = latest.get(pair[i], (None, None))
        if (b is not None and b[1] >= low) != (count[i] >= 2):
            raise AssertionError("Compact history diverged from reference")
    return count, peak


def shape(x):
    d = x["Flow Duration"].to_numpy()
    valid = (d >= 1) & (d <= 1_000_000) & (d == np.floor(d))
    constants = {
        "Fwd Header Length": 24,
        "Bwd Header Length": 20,
        "Fwd Seg Size Min": 24,
        "RST Flag Count": 1,
        "ACK Flag Count": 1,
    }
    for name in x:
        if name in ("Flow Duration", "Flow IAT Max", "Total TCP Flow Time"):
            value = d
        elif name in ("Fwd Packets/s", "Bwd Packets/s"):
            value = 1e6 / np.maximum(1, d)
        else:
            value = constants.get(name, 0)
        valid &= np.isclose(x[name].to_numpy(), value, rtol=1e-10, atol=0)
    return valid


def compressed(d):
    return ((d >= 1) & (d <= 356)) | ((d >= 836) & (d <= 11242)) | ((d >= 11447) & (d <= 11554))


def compare(base, pred, scan, normal):
    other = ~(scan | normal)
    fp = int((pred & normal).sum())
    n = int(normal.sum())
    return dict(
        normal=n,
        fp=fp,
        budget=n // 100,
        pass_limit=bool(n and fp <= n // 100),
        scans=int(scan.sum()),
        hits=int((pred & scan).sum()),
        gain=int((pred & ~base & scan).sum()),
        lost=int((~pred & base & scan).sum()),
        new_fp=int((pred & ~base & normal).sum()),
        removed_fp=int((~pred & base & normal).sum()),
        other_hits=int((pred & other).sum()),
        other_lost=int((~pred & base & other).sum()),
        other_gain=int((pred & ~base & other).sum()),
    )

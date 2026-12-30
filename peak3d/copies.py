"""Copies: side peaks of a very intense ion, taken out of the finished aligned table.

A small row at the same second as an ion at least 50 times taller and less than 120 ppm away. On Fourier transform
instruments an intense ion is surrounded by such side peaks; they follow it in every file, so each of them looks like a
clean peak: nothing in its own trace gives it away, only the row next to it. How many rows would look like that by chance
is counted with the times moved, and nothing is called a copy in a study where chance explains more than a tenth of them."""
from __future__ import annotations

import numpy as np

COPY_PPM = (8.0, 120.0)  # distance from the tall ion
COPY_REL = 0.02          # height relative to it, at most
COPY_SLACK = 1.5         # ... times this in a single file
COPY_FILES = 0.8         # share of the row's tallest files (a tenth of them, at least 3) in which this has to hold
COPY_DT = 0.5 / 60       # min; or half a scan
COPY_MOVE = 0.2          # min; the times are moved this far either way for the chance level
COPY_CHANCE = 0.1
COPY_MIN = 20            # fewer copies than this in the whole table say nothing


def _beside(mz, rt, H, top, moved: float, dt: float) -> np.ndarray:
    """index of the tallest ion each row is a copy of, -1 for none"""
    n = len(mz)
    out = np.full(n, -1)
    o = np.argsort(mz, kind="stable")
    s = mz[o]
    lo, hi = np.searchsorted(s, mz * (1 - COPY_PPM[1] * 1e-6)), np.searchsorted(s, mz * (1 + COPY_PPM[1] * 1e-6))
    cnt = hi - lo
    a = np.repeat(np.arange(n), cnt)
    b = o[np.repeat(lo - np.r_[0, np.cumsum(cnt)[:-1]], cnt) + np.arange(cnt.sum())]
    k = (np.abs(rt[b] - rt[a] - moved) < dt) & (top[b] * COPY_REL > top[a]) & (np.abs(mz[b] / mz[a] - 1) > COPY_PPM[0] * 1e-6)
    a, b = a[k], b[k]
    for i, j in zip(a, b):
        f = np.flatnonzero(H[i] > 0)
        m = max(3, len(f) // 10)
        if len(f) > m:
            f = f[np.argpartition(-H[i][f], m - 1)[:m]]
        if len(f) and np.mean(H[j][f] * COPY_REL * COPY_SLACK > H[i][f]) >= COPY_FILES and (out[i] < 0 or top[j] > top[out[i]]):
            out[i] = j
    return out


def copies(mz, rt, H, rows, scan_time: float = 0.0):
    """(index of the ion each group is a copy of, -1 for none; number found; number expected by chance). H: heights,
    groups x files; rows: the groups to look at (bool); scan_time in min"""
    out = np.full(len(rows), -1)
    r = np.flatnonzero(rows)
    if len(r) < 2:
        return out, 0, 0.0
    mz, rt, H = np.asarray(mz, float)[r], np.asarray(rt, float)[r], H[r]
    top = H.max(axis=1)
    dt = max(COPY_DT, 0.5 * scan_time)
    move = max(COPY_MOVE, 4 * dt)
    found = _beside(mz, rt, H, top, 0.0, dt)
    n = int((found >= 0).sum())
    chance = 0.5 * sum(int((_beside(mz, rt, H, top, x, dt) >= 0).sum()) for x in (-move, move))
    if n >= COPY_MIN and chance <= COPY_CHANCE * n:
        k = found >= 0
        out[r[k]] = r[found[k]]
    return out, n, chance

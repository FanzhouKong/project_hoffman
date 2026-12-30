"""One compound in two rows because its peak was split in a few files.

When an ion's intensity drops for a scan or two inside its peak (spray, suppression), the picker sees two peaks in that
file. A row holds one peak per file, so the second piece founds a row of its own; gap filling then reads the compound's
whole peak into that row in every other file. Two real isomers look alike in one file, but not over the study:

  side row b, main row a: same m/z, a picked in more files, RT ranges that reach each other, and b's RT inside a's picked
  peak in most of the files where a alone was picked. In the files where both were picked:
    shape     two peaks of a's own width (its median over the files where it is whole), as far apart and as high as the
              two pieces, overlap: the valley between them cannot be lower than their sum. A lower one is a drop of the
              intensity, not a separation. Needed in most of these files.
    odds      two compounds against one, as a log likelihood ratio: how often both are picked (its own rate, against the
              rate at which peaks are split in this study), and where the pieces lie. Of one compound the two pieces
              together lie where a usually lies; next to an isomer a's piece alone does (deviations in units of a's own
              RT scatter).
  Shape and odds < 0: one compound, b is joined to a. The study's split rate is estimated together with the decisions
  (the share of split files among the picks of rows with a side row, over the pairs called one compound, repeated until
  it stays the same).

A second way to the same answer needs no odds, and also finds pieces that come often, such as the tail of a wide peak or
its jagged top (flank). The traces of all files are laid over each other, each scaled to its own top:
  the mean of all files falls from a's apex past b without rising again           BUMP
  so does the mean of the files where both were picked: a second compound of a few samples has its valley at the same
  place in each of them, a drop of the intensity does not                         BUMP_PICKED
  (b picked in a single file: nothing to compare, so b must lie on a's own peak)  SINGLE, in widths of a
  the valleys are lower than two peaks can leave                                  as above
Some files where the second piece lies elsewhere, or is only ripple, can blur the peak of a second compound in that mean.
So the half of the files in which b lies closest to its usual RT is also looked at alone: b stays a row when it comes
back at a steady time and that half shows a peak there                            STEADY_FILES, STEADY, BUMP_STEADY
In a file with two pieces the row keeps the higher one, over the RT range of both and with the sum of their areas."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from numba import njit

from .io import _lower_bound

BUMP = 1.05              # height reached past the valley over the valley, 1 on a falling flank; all files
BUMP_PICKED = 1.1        # the files where both are picked
SINGLE = 0.6
STEADY_FILES = 10        # files with both picked; in fewer, picks that lie together by chance show a peak of their own
STEADY = 0.3             # median distance of b's picks from their median RT, in widths of a
BUMP_STEADY = 1.35
POINTS = 41              # of a trace, from one peak width before the first of the two rows to one after the second
MIN_FILES = 10
MAX_Z = 6.0              # a deviation counts as at most this many sd: beyond it only says "elsewhere"
_FWHM_K = 4.0 * np.log(2.0)


def valley_floor(d, w, r, n: int = 41):
    """lowest point between two Gaussian peaks of FWHM w, d apart, heights 1 and r <= 1, relative to the lower peak as it
    stands in their sum; 1 where they leave no valley"""
    d, w, r = (np.asarray(v, float) for v in (d, w, r))
    x = np.linspace(0.0, 1.0, n)[:, None] * d
    k = _FWHM_K / w ** 2
    y = np.exp(-k * x ** 2) + r * np.exp(-k * (x - d) ** 2)
    return np.minimum(y.min(axis=0) / y[-1], 1.0)


def _candidates(g_mz, g_rt, g_w, g_n, ppm_tol):
    """(a, b): same m/z, a picked in more files (the lower id on a tie), RT gap <= half the summed widths"""
    o = np.argsort(g_mz, kind="stable")
    smz = g_mz[o]
    lo = np.searchsorted(smz, g_mz * (1 - ppm_tol * 1e-6))
    cnt = np.searchsorted(smz, g_mz * (1 + ppm_tol * 1e-6), side="right") - lo
    b = np.repeat(np.arange(len(g_mz)), cnt)
    a = o[lo[b] + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))]
    k = (a != b) & ((g_n[a] > g_n[b]) | ((g_n[a] == g_n[b]) & (a < b))) & (np.abs(g_rt[a] - g_rt[b]) <= 0.5 * (g_w[a] + g_w[b]))
    return a[k], b[k]


def evidence(gid, A, cons, ppm_tol: float, dt: float) -> pd.DataFrame:
    """One row per pair (a, b) with b inside a's peak: n_a, both (files with both picked), dip (share of these files whose
    valley is lower than two peaks can leave), shift (sum over them of half the squared deviation of a's piece from a's
    usual RT minus that of the two pieces together: > 0 favours one compound). A: one row per pick with file, rt, rt_min,
    rt_max, height, area, fwhm, valley (lowest point towards the next higher peak / its own height)."""
    cols = ["a", "b", "n_a", "both", "dip", "shift"]
    gid = np.asarray(gid, np.int64)
    G = len(cons["mz"])
    g_n = np.bincount(gid, minlength=G)
    a, b = _candidates(np.asarray(cons["mz"], float), np.asarray(cons["rt"], float),
                       np.maximum(np.asarray(cons["rt_max"]) - np.asarray(cons["rt_min"]), 0.0), g_n, ppm_tol)
    if not len(a):
        return pd.DataFrame(columns=cols)
    file, rt, lo, hi, height, area, fwhm, valley = (A[c].to_numpy() for c in
                                                    ("file", "rt", "rt_min", "rt_max", "height", "area", "fwhm", "valley"))
    o = np.lexsort((file, gid))
    off = np.r_[0, np.cumsum(g_n)]
    g_rt = np.asarray(cons["rt"], float)
    pairs, splits = [], []
    for x, y in zip(a, b):
        px, py = o[off[x]:off[x + 1]], o[off[y]:off[y + 1]]
        fx, fy = file[px], file[py]
        at = np.minimum(np.searchsorted(fy, fx), len(fy) - 1)
        both = fy[at] == fx
        whole = px[~both]
        n_both = len(px) - len(whole)
        # a's usual place and its scatter need files where it is whole
        if n_both == 0 or len(whole) < 2 or 2 * np.count_nonzero((lo[whole] <= g_rt[y]) & (hi[whole] >= g_rt[y])) < len(whole):
            continue
        pos = np.median(rt[whole])
        sd = np.hypot(1.4826 * np.median(np.abs(rt[whole] - pos)), 0.5 * dt)
        pairs.append((x, y, len(px)))
        splits.append((np.full(n_both, len(pairs) - 1), px[both], py[at[both]], np.full(n_both, pos), np.full(n_both, sd),
                       np.full(n_both, np.median(fwhm[whole]))))
    if not pairs:
        return pd.DataFrame(columns=cols)
    k, i, j, pos, sd, w = (np.concatenate(v) for v in zip(*splits))
    low = np.where(height[j] < height[i], j, i)
    r = np.minimum(height[i], height[j]) / np.maximum(height[i], height[j])
    dip = valley[low] < valley_floor(np.abs(rt[i] - rt[j]), np.maximum(w, 1e-6), r)
    centre = (rt[i] * area[i] + rt[j] * area[j]) / np.maximum(area[i] + area[j], 1e-30)
    z_own = np.minimum(np.abs(rt[i] - pos) / sd, MAX_Z)
    z_all = np.minimum(np.abs(centre - pos) / sd, MAX_Z)
    n = len(pairs)
    out = pd.DataFrame(pairs, columns=["a", "b", "n_a"])
    out["both"] = np.bincount(k, minlength=n)
    out["dip"] = np.bincount(k, dip, n) / out["both"]
    out["shift"] = np.bincount(k, 0.5 * (z_own ** 2 - z_all ** 2), n)
    return out[cols]


def log_odds(X: pd.DataFrame, rate: float) -> np.ndarray:
    """two compounds against one, at this split rate; the two compounds' own rate is fitted, which costs half a log of
    the number of files (BIC)"""
    n, m = X["n_a"].to_numpy(float), X["both"].to_numpy(float)
    q = np.clip(m / n, 1e-9, 1 - 1e-9)
    r = min(max(rate, 1e-9), 1 - 1e-9)
    often = np.where(q < r, 0.0, m * np.log(q / r) + (n - m) * np.log((1 - q) / (1 - r)))
    return often - 0.5 * np.log(n) - X["shift"].to_numpy(float)


def one_compound(X: pd.DataFrame):
    """(joined, log odds, split rate): which pairs are one compound, with the study's split rate that belongs to them"""
    if not len(X):
        return np.zeros(0, bool), np.zeros(0), 0.0
    shape = X["dip"].to_numpy(float) > 0.5
    both = X["both"].to_numpy(float)
    picks = float(X.drop_duplicates("a")["n_a"].sum())
    rate = max(both[shape].sum(), 1.0) / picks
    for _ in range(100):
        odds = log_odds(X, rate)
        new = max(both[shape & (odds < 0)].sum(), 1.0) / picks
        if new == rate:
            break
        rate = new
    odds = log_odds(X, rate)
    return shape & (odds < 0), odds, rate


@njit(cache=True, nogil=True)
def _traces(off, mz, inten, rt, p_mz, lo, hi, ppm_tol):
    """the ion's smoothed trace in one file at POINTS places from lo to hi, per pair, over its own top"""
    out = np.zeros((len(p_mz), POINTS), np.float32)
    for i in range(len(p_mz)):
        a, b = np.searchsorted(rt, lo[i]), np.searchsorted(rt, hi[i])
        a, b = max(a - 1, 0), min(b + 1, len(rt))
        if b - a < 4:
            continue
        y = np.zeros(b - a)
        low, high = p_mz[i] * (1 - ppm_tol * 1e-6), p_mz[i] * (1 + ppm_tol * 1e-6)
        for s in range(a, b):
            j = _lower_bound(mz, off[s], off[s + 1], low)
            while j < off[s + 1] and mz[j] <= high:
                y[s - a] = max(y[s - a], inten[j])
                j += 1
        z = y.copy()
        for s in range(len(y)):
            z[s] = 0.25 * y[max(s - 1, 0)] + 0.5 * y[s] + 0.25 * y[min(s + 1, len(y) - 1)]
        v = np.interp(np.linspace(lo[i], hi[i], POINTS), rt[a:b], z)
        if v.max() > 0:
            out[i] = v / v.max()
    return out


def bump(y, p: int, q: int, h: int) -> float:
    """walking the trace y from the main row's place p to the side row's q and h points on: the height reached past the
    lowest point between the two, over that point"""
    z = y[p:q + h + 1] if q >= p else y[max(q - h, 0):p + 1][::-1]
    k = int(np.argmin(z[:abs(q - p) + 1]))
    return float(z[k:].max() / max(z[k], 1e-6))


def flank(X: pd.DataFrame, gid, A, cons, n_files: int, ppm_tol: float, load, cores: int = 1) -> np.ndarray:
    """which pairs of evidence() are one compound because the side row is a piece of the main row's flank. load(k) gives
    file k as (cloud, RT of its scans on the corrected axis, function m/z, RT -> m/z on the file's own scale)"""
    out = np.zeros(len(X), bool)
    n_b = np.bincount(np.asarray(gid, np.int64), minlength=len(cons["mz"]))
    look = np.flatnonzero(X["dip"].to_numpy(float) > 0.5)
    if n_files < MIN_FILES or not len(look):
        return out
    a, b = X["a"].to_numpy(np.int64)[look], X["b"].to_numpy(np.int64)[look]
    width = pd.Series(A["fwhm"].to_numpy(float)).groupby(np.asarray(gid)).median()
    w = np.nan_to_num(width.reindex(a).to_numpy(float))
    w = np.clip(w, 0.015, None)
    g_rt, g_mz = np.asarray(cons["rt"], float), np.asarray(cons["mz"], float)
    lo, hi = np.minimum(g_rt[a], g_rt[b]) - w, np.maximum(g_rt[a], g_rt[b]) + w
    file = A["file"].to_numpy(np.int64)
    has = np.unique(np.asarray(gid, np.int64) * n_files + file)
    both = np.isin(a[:, None] * n_files + np.arange(n_files), has) & np.isin(b[:, None] * n_files + np.arange(n_files), has)

    # the files where b's pick lies closest to its usual place, for the rows that come back at a steady time
    at = np.full(both.shape, np.nan)
    o, off, rt = np.argsort(gid, kind="stable"), np.r_[0, np.cumsum(n_b)], A["rt"].to_numpy(float)
    for i, g in enumerate(b):
        picks = o[off[g]:off[g + 1]]
        at[i, file[picks]] = rt[picks]
    at[~both] = np.nan
    steady, place_b = np.zeros(both.shape, bool), g_rt[b].copy()
    for i in np.flatnonzero(both.sum(axis=1) >= STEADY_FILES):
        away = np.abs(at[i] - np.nanmedian(at[i]))
        if np.nanmedian(away) < STEADY * w[i]:
            steady[i, np.argsort(away, kind="stable")[:(both[i].sum() + 1) // 2]] = True      # nan sorts last
            place_b[i] = np.nanmedian(at[i])

    def one(k):
        cloud, rt, own_mz = load(k)
        return _traces(cloud.off, cloud.mz, cloud.inten, np.asarray(rt, np.float64), own_mz(g_mz[b], g_rt[b]), lo, hi,
                       float(ppm_tol))

    every, picked, half = (np.zeros((len(a), POINTS)) for _ in range(3))
    with ThreadPoolExecutor(max(1, min(cores, n_files, 16))) as pool:
        for k, y in enumerate(pool.map(one, range(n_files))):
            every += y
            picked += y * both[:, k, None]
            half += y * steady[:, k, None]
    place = lambda r: np.clip(np.round((r - lo) / (hi - lo) * (POINTS - 1)).astype(int), 0, POINTS - 1)
    p, q, q_half = place(g_rt[a]), place(g_rt[b]), place(place_b)
    h = np.maximum(np.round(0.35 * w / (hi - lo) * (POINTS - 1)).astype(int), 1)
    for i in range(len(a)):
        out[look[i]] = (every[i].max() > 0 and bump(every[i], p[i], q[i], h[i]) < BUMP
                        and (abs(g_rt[a[i]] - g_rt[b[i]]) < SINGLE * w[i] if n_b[b[i]] == 1 else
                             bump(picked[i], p[i], q[i], h[i]) < BUMP_PICKED)
                        and not (steady[i].any() and bump(half[i], p[i], q_half[i], h[i]) >= BUMP_STEADY))
    return out


def join_split_rows(gid, A: pd.DataFrame, cons, ppm_tol: float, dt: float, n_files: int = 0, load=None, cores: int = 1):
    """(new dense gid of every pick, keep mask, A with the kept picks' range and area widened, table of the joined rows,
    split rate). keep is False for the lower piece of a peak split in a file: it belongs to the row but the row's value
    in that file is the higher piece's."""
    gid = np.asarray(gid, np.int64)
    keep = np.ones(len(gid), bool)
    X = evidence(gid, A, cons, ppm_tol, dt)
    joined, odds, rate = one_compound(X)
    if load is not None and len(X):
        joined = joined | flank(X, gid, A, cons, n_files, ppm_tol, load, cores)
    X = X.assign(log_odds=odds)[joined].sort_values(["b", "log_odds", "a"], kind="stable").drop_duplicates("b")
    if not len(X):
        return gid.astype(np.int32), keep, A, X.reindex(columns=[*X.columns, "group_id", "mz", "rt", "rt_side", "n_b"]), rate
    target = np.arange(len(cons["mz"]))
    target[X["b"].to_numpy(np.int64)] = X["a"].to_numpy(np.int64)
    while (target[target] != target).any():          # a side row of a side row; a always has more picks, so no cycles
        target = target[target]
    _, dense = np.unique(target, return_inverse=True)      # new id of every old row
    new = dense[gid]
    X = X.assign(group_id=dense[X["a"].to_numpy(np.int64)], mz=np.asarray(cons["mz"])[X["b"]], rt=np.asarray(cons["rt"])[X["a"]],
                 rt_side=np.asarray(cons["rt"])[X["b"]], n_b=np.bincount(gid, minlength=len(target))[X["b"]])
    # files with several pieces: the highest stays, with the range and the area of all
    file, height = A["file"].to_numpy(np.int64), A["height"].to_numpy(float)
    o = np.lexsort((-height, file, new))
    first = np.r_[True, (new[o][1:] != new[o][:-1]) | (file[o][1:] != file[o][:-1])]
    if not first.all():
        head = o[first][np.cumsum(first) - 1]        # per pick (in order o) the piece that stays
        lost = o[~first]
        head = head[~first]
        keep[lost] = False
        A = A.copy()
        for c, fn in (("area", np.add), ("rt_min", np.minimum), ("scan_lo", np.minimum), ("rt_max", np.maximum),
                      ("scan_hi", np.maximum), ("sat", np.logical_or), ("persistent", np.logical_and)):
            if c in A:
                v = A[c].to_numpy().copy()
                fn.at(v, head, v[lost])
                A[c] = v
    return new.astype(np.int32), keep, A, X, rate

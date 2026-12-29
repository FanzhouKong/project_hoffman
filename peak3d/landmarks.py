"""Retention-time landmarks and the shift curve they give each file.

The correction of a file rests on its landmarks: the tallest peaks of a high quality score along its run that cannot be
mistaken for another one (landmark_candidates). A peak is ambiguous only when another peak of its m/z nearby is tall enough to be taken for it; a
small one next to it does not matter.

The shift along a run is a process that mostly changes little and rarely jumps. A landmark says "the shift here is d, give or
take sigma, unless I am one of the misses". ShiftFit weighs every possible curve at once against what all landmarks say
(forward-backward on a time x shift grid) and takes the middle of the curves that remain, so a landmark with two possible
partners, a drift of half a minute and a shift that lasts one minute need no rules of their own. How fast the shift may change
is taken per file from the evidence of its landmarks. Three things keep any single peak from steering the curve:

- what one landmark can say is capped (CAP): a move needs several that agree;
- the ions that elute together count as less than one each (CO_ELUTING);
- the curve holds only where most landmarks around it lie on it (ShiftFit.agreement): a group of compounds that moved on
  their own does not carry the others along.

How far a landmark scatters and how often it misses is learned from the study itself, by the S/N of the peak
(landmark_errors)."""
from __future__ import annotations

import numba as nb
import numpy as np

from .anchors import _clusters
from .warp import MIN_SLOPE, TableWarp, _pairs, mad

LM_SCORES = (0.9, 0.8, 0.7, 0.0)   # quality score a landmark needs: the first of these that gives the file LM_ENOUGH of them
LM_ENOUGH = 300            # with fewer, files whose good peaks were thinned out aligned clearly worse than with a lower score
LM_SNR, LM_SCANS = 3.0, 4  # a landmark: monoisotopic, not on a persistent ion, S/N and scans at least these ...
LM_DOMINANT = 3.0          # ... and this many times the height of any other peak of its m/z within the window
LM_BINS, LM_PER_BIN = 40, 100  # the tallest of each stretch of the run
MIN_LANDMARKS = 15         # a file with fewer is flagged anchor_poor and cannot be the reference
MIN_PAIRS = 8              # a curve needs this many landmarks with a partner; below, one shift or none
CO_ELUTING = 0.5           # n landmarks that elute together count as n ** CO_ELUTING
CAP = 2.0                  # most one landmark can say for a shift (log likelihood ratio)
CERTAINTY = 1.5            # weight of the landmarks against the assumption that the shift changes little
RATES = np.array([0.01, 0.03, 0.1, 0.3, 1.0, 3.0]) / 60   # typical change of the shift (min) in one minute: chosen per file
RATE_COARSE = 1.0 / 60     # ... while the curve is sought
JUMP = 1e-4                # chance per minute of a jump to any other shift
NODE = 0.05                # min between the nodes of the curve
BAND = 5                   # scans either side of the sought curve in which it is refined
MAJORITY, RAMP, NEAR = 0.5, 0.2, 12   # share of the NEAR compounds either side that must lie on the curve, and how gradually it counts
N_CLASS = 6                # classes of S/N, equal numbers of peaks, each with its own scatter and miss share
MISS_0 = 0.3               # miss share before it is learned
SCATTER_MAX = 0.1          # min


def window(span):
    """how far a file's shift is searched, either side (min)"""
    return float(np.clip(0.1 * span, 0.3, 4.0))


def _persistent(f):
    return f["flags"].fillna("").astype(str).str.contains("persistent").values if "flags" in f else np.zeros(len(f), bool)


def _tallest(b, h, k):
    """rows of the k tallest of each bin b, by bin and height"""
    o = np.lexsort((-h, b))
    return o[np.arange(len(o)) - np.searchsorted(b[o], b[o]) < k]


def landmark_candidates(f, t0, t_end, ppm, W):
    """rows of f (a file's feature table) that are its landmarks, ascending, and the quality score they were required to have.
    Peaks of a high score lie much closer to the same peaks of the other files, also at equal S/N, and are there whatever
    score the run keeps features from; a lower one is accepted only in a file that has too few of them"""
    for score in LM_SCORES:
        a = _landmarks_from(f, score, t0, t_end, ppm, W)
        if len(a) >= LM_ENOUGH:
            break
    return a, score


def _landmarks_from(f, score, t0, t_end, ppm, W):
    """among the peaks of at least this score: of each of LM_BINS stretches of the run the LM_PER_BIN tallest that dominate
    their m/z (2 x ppm) within W. The ends of the run (two peak widths) are left out: the solvent front and what the wash
    releases do not travel with the column's drift"""
    row = np.flatnonzero(f["score"].values >= score)
    if not len(row):
        return row
    f = f.iloc[row]
    mz, rt, h = f["mz"].values, f["rt"].values, f["height"].values
    top = h >= np.quantile(h, 0.9)
    E = max(2 * float(np.median((f["rt_max"] - f["rt_min"]).values[top])), 0.02 * (t_end - t0))
    ok = np.flatnonzero((f["iso_offset"].values == 0) & (f["snr"].values >= LM_SNR) & (f["n_scans"].values >= LM_SCANS)
                        & ~_persistent(f) & (rt >= t0 + E) & (rt <= t_end - E))
    if not len(ok):
        return row[ok]
    b = np.clip(((rt[ok] - t0) / max(t_end - t0, 1e-9) * LM_BINS).astype(int), 0, LM_BINS - 1)
    k = _tallest(b, h[ok], 3 * LM_PER_BIN)          # ambiguity is judged on the tallest only (speed)
    c, b = ok[k], b[k]
    i, j, d = _pairs(mz[c], rt[c], mz, rt, 2 * ppm)
    m = (np.abs(d) <= W) & (c[i] != j)
    rival = np.zeros(len(c))
    np.maximum.at(rival, i[m], h[j[m]])
    keep = h[c] >= LM_DOMINANT * rival
    c, b = c[keep], b[keep]
    return np.sort(row[c[_tallest(b, h[c], LM_PER_BIN)]])


def landmark_weights(rt, width):
    """n landmarks that elute together (within a quarter of the typical base width: one compound's ions, or compounds that
    share their fate anyway) weigh n ** CO_ELUTING together"""
    w = np.ones(len(rt))
    if len(rt):
        o = np.argsort(rt, kind="stable")
        cid = _clusters(rt[o], 0.25 * float(np.median(width)))
        w[o] = np.bincount(cid)[cid] ** (CO_ELUTING - 1.0)
    return w


@nb.njit(cache=True)
def _observe(node, w, eps, off, d, sig, pi, q0, S, ds, W, cap):
    """log likelihood ratio (landmark on a curve with this shift / anywhere) summed per node and shift. Shifts are integer
    multiples of ds; node t covers q0[t] ... q0[t] + S - 1"""
    T = len(q0)
    L = np.zeros((T, S))
    buf = np.zeros(S)
    for l in range(len(node)):
        lo, hi = S, -1
        z = q0[node[l]]
        for k in range(off[l], off[l + 1]):
            a = max(0, int(np.floor((d[k] - 4.5 * sig[k]) / ds)) - z)
            b = min(S - 1, int(np.floor((d[k] + 4.5 * sig[k]) / ds)) + 1 - z)
            for q in range(a, b + 1):
                u = ((z + q) * ds - d[k]) / sig[k]
                buf[q] += pi[k] * np.exp(-0.5 * u * u) / (2.5066282746 * sig[k])
            if b >= a:
                lo, hi = min(lo, a), max(hi, b)
        c = (1 - eps[l]) / eps[l] * 2 * W
        top = 0.0                          # one landmark never brings more than cap: a move needs several that agree
        for k in range(off[l], off[l + 1]):
            top = max(top, pi[k] / (2.5066282746 * sig[k]))
        if c * top > np.exp(cap):
            c = np.exp(cap) / top
        for q in range(lo, hi + 1):
            L[node[l], q] += w[l] * np.log(1 + c * buf[q])
            buf[q] = 0.0
    return L


@nb.njit(cache=True)
def _spread(x, move, a, jump, out):
    """x (states q0 ...) convolved with the two-sided exponential (decay a per state) plus a rare jump anywhere, read on
    the states q0 + move ..."""
    S = len(x)
    z = (1 - a) / (1 + a)
    tot = 0.0
    for q in range(S):
        out[q] = 0.0
        tot += x[q]
    lo, hi = min(0, move), max(S, S + move)
    acc = 0.0
    for q in range(lo, hi):
        acc = a * acc + (x[q] if 0 <= q < S else 0.0)
        if 0 <= q - move < S:
            out[q - move] = acc
    acc = 0.0
    for q in range(hi - 1, lo - 1, -1):
        if 0 <= q - move < S:
            out[q - move] = z * (out[q - move] + a * acc)
        acc = a * acc + (x[q] if 0 <= q < S else 0.0)
    for q in range(S):
        out[q] = (1 - jump) * out[q] + jump * tot / S


@nb.njit(cache=True)
def _forward(L, q0, a, jump):
    T, S = L.shape
    A = np.empty((T, S))
    p = np.full(S, 1.0 / S)
    ev = 0.0
    for t in range(T):
        if t:
            _spread(A[t - 1], q0[t] - q0[t - 1], a, jump, p)
        m = L[t].max()
        s = 0.0
        for q in range(S):
            A[t, q] = p[q] * np.exp(L[t, q] - m)
            s += A[t, q]
        ev += m + np.log(s)
        for q in range(S):
            A[t, q] /= s
    return A, ev


@nb.njit(cache=True)
def _evidence(L, q0, a, jump):
    out = np.empty(len(a))
    for k in range(len(a)):
        out[k] = _forward(L, q0, a[k], jump)[1]
    return out


@nb.njit(cache=True)
def _posterior(L, q0, a, jump, ds):
    """median and 68 % half-width of the shift per node"""
    T, S = L.shape
    A, _ = _forward(L, q0, a, jump)
    med, half = np.empty(T), np.empty(T)
    B, x, y = np.full(S, 1.0), np.empty(S), np.empty(S)
    for t in range(T - 1, -1, -1):
        if t < T - 1:
            m = L[t + 1].max()
            s = 0.0
            for q in range(S):
                x[q] = B[q] * np.exp(L[t + 1, q] - m)
                s += x[q]
            for q in range(S):
                x[q] /= s
            _spread(x, q0[t] - q0[t + 1], a, jump, y)
            B[:] = y / y.max()
        tot = 0.0
        for q in range(S):
            tot += A[t, q] * B[q]
        cum, q16, q50, q84 = 0.0, np.nan, np.nan, np.nan
        for q in range(S):
            g = A[t, q] * B[q] / tot
            new = cum + g
            v = (q0[t] + q - 0.5) * ds
            if cum < 0.16 <= new:
                q16 = v + ds * (0.16 - cum) / g
            if cum < 0.5 <= new:
                q50 = v + ds * (0.5 - cum) / g
            if cum < 0.84 <= new:
                q84 = v + ds * (0.84 - cum) / g
            cum = new
        med[t], half[t] = q50, 0.5 * (q84 - q16)
    return med, half


def _strict(grid, corr):
    g = MIN_SLOPE * grid
    return np.maximum.accumulate(corr - g) + g


class ShiftFit:
    """the landmarks of one file (m/z, native RT x, weight w, S/N class q) and the curve fitted to them. The target is a dict of
    arrays mz, rt and n (files each of its landmarks is seen in); err holds, per S/N class, the scatter (min) and the miss
    share, and the study's typical scatter"""

    def __init__(self, grid, mz, x, w, q, dt):
        self.grid, self.mz, self.x, self.w, self.q, self.dt = np.asarray(grid, float), mz, x, w, q, dt
        self.W = window(float(self.grid[-1] - self.grid[0]))
        self.warp, self.half, self.rate, self.evidence, self.flag = TableWarp.identity(self.grid), None, None, None, "ok"

    def nearest(self, tgt, ppm, reach):
        """landmark rows with a target landmark within reach (min) on the corrected axis, the nearest one's row, and target
        minus corrected RT"""
        i, j, d = _pairs(self.mz, self.warp.forward(self.x), tgt["mz"], tgt["rt"], ppm)
        k = np.flatnonzero(np.abs(d) <= reach)
        k = k[np.lexsort((np.abs(d[k]), i[k]))]
        if len(k):
            k = k[np.r_[True, np.diff(i[k]) != 0]]
        return i[k], j[k], d[k]

    def agreement(self, tgt, err, ppm):
        """per landmark, the share of the landmarks around it in time (NEAR compounds either side) that lie on the curve"""
        i, _, d = self.nearest(tgt, ppm, self.W)
        out = np.zeros(len(self.x))
        o = np.argsort(self.x[i], kind="stable")
        i, on = i[o], np.abs(d[o]) <= 4 * err["typical"]
        cw, co = np.r_[0, np.cumsum(self.w[i])], np.r_[0, np.cumsum(self.w[i] * on)]
        c = 0.5 * (cw[1:] + cw[:-1])
        lo = np.clip(np.searchsorted(cw, c - NEAR), 0, len(i))
        hi = np.clip(np.searchsorted(cw, c + NEAR), 0, len(i))
        out[i] = (co[hi] - co[lo]) / np.maximum(cw[hi] - cw[lo], 1e-9)
        return out

    def fit(self, tgt, err, ppm, prior):
        """the curve against the target; where fewer than half of the landmarks around lie on it, they lose their say and it
        is fitted again. prior: how common each of RATES is in the study"""
        if self._fit(tgt, err, ppm, prior, np.ones(len(self.x))):
            trust = np.clip((self.agreement(tgt, err, ppm) - MAJORITY) / RAMP + 0.5, 0.0, 1.0)
            if (trust < 1).any():
                self._fit(tgt, err, ppm, prior, trust)
        return self

    def _fit(self, tgt, err, ppm, prior, trust):
        i, j, d = _pairs(self.mz, self.x, tgt["mz"], tgt["rt"], ppm)
        k = np.flatnonzero(np.abs(d) <= self.W)
        k = k[np.argsort(i[k], kind="stable")]
        i, j, d = i[k], j[k], d[k]
        u, start = np.unique(i, return_index=True)
        self.half, self.rate, self.evidence = None, None, None
        if len(u) < MIN_PAIRS:
            return self._one_shift(i, d)
        self.flag = "ok"
        off = np.r_[start, len(i)].astype(np.int64)
        share = tgt["n"][j] / np.repeat(np.add.reduceat(tgt["n"][j], start), np.diff(off))     # among possible partners
        sig, miss = err["scatter"][self.q[i]], err["miss"][self.q[u]]
        T = max(2, int(np.ceil((self.grid[-1] - self.grid[0]) / NODE)) + 1)
        nodes = np.linspace(self.grid[0], self.grid[-1], T)
        h = nodes[1] - nodes[0]
        node = np.clip(np.rint((self.x[u] - self.grid[0]) / h).astype(np.int64), 0, T - 1)
        w = self.w[u] * CERTAINTY * trust[u]
        # the whole window coarsely, then a band around that curve at full resolution
        dc = max(self.W / 300, self.dt / 2)
        q0 = np.full(T, -int(np.ceil(1.1 * self.W / dc)), np.int64)
        L = _observe(node, w, miss, off, d, np.maximum(sig, dc), share, q0, 1 - 2 * int(q0[0]), dc, self.W, CAP)
        path, _ = _posterior(L, q0, np.exp(-dc / (RATE_COARSE * np.sqrt(h))), JUMP * h, dc)
        ds = min(self.dt / 3, 0.5 * float(sig.min()))
        S = 2 * int(np.ceil(max(BAND * self.dt, 6 * float(np.median(sig)), 4 * dc) / ds)) + 1
        q0 = np.rint(path / ds).astype(np.int64) - S // 2
        L = _observe(node, w, miss, off, d, sig, share, q0, S, ds, self.W, CAP)
        decay = np.exp(-ds / (RATES * np.sqrt(h)))
        self.evidence = _evidence(L, q0, decay, JUMP * h)
        self.rate = int(np.argmax(self.evidence + np.log(prior)))
        med, half = _posterior(L, q0, decay[self.rate], JUMP * h, ds)
        self.warp = TableWarp(self.grid, _strict(self.grid, self.grid + np.interp(self.grid, nodes, med)))
        self.half = np.interp(self.grid, nodes, half)
        return True

    def _one_shift(self, i, d):
        """too few landmarks for a curve: the one shift that at least 4 and most of them share within two scans, else none"""
        self.warp, self.flag = TableWarp.identity(self.grid), "identity:too_few_matches"
        n = len(np.unique(i))
        if n >= 4:
            on = [len(np.unique(i[np.abs(d - c) <= 2 * self.dt])) for c in d]
            k = int(np.argmax(on))
            if on[k] >= max(4, 0.5 * n):
                self.warp = TableWarp.global_shift(self.grid, float(np.median(d[np.abs(d - d[k]) <= 2 * self.dt])))
                self.flag = "global_shift:too_few_matches"
        return False


def first_errors(dt):
    s = max(1.5 * dt, 0.01)
    return dict(typical=s, scatter=np.full(N_CLASS, s), miss=np.full(N_CLASS, MISS_0))


def landmark_errors(fits, tgt, ppm, scatter_min):
    """scatter and miss share of the landmarks around the target by class of S/N, over all files on the corrected axis: each
    target landmark takes a file's nearest peak of its m/z"""
    r, q = [], []
    for f in fits:
        i, j, d = f.nearest(tgt, ppm, 1.0)
        o = np.lexsort((np.abs(d), j))
        if len(o):
            o = o[np.r_[True, np.diff(j[o]) != 0]]
        r.append(-d[o])
        q.append(f.q[i[o]])
    r, q = np.concatenate(r), np.concatenate(q)

    def error(v):
        v_near = v[np.abs(v) <= 0.1]
        s = float(np.clip(1.4826 * mad(v_near), scatter_min, SCATTER_MAX)) if len(v_near) else first_errors(scatter_min)["typical"]
        return s, (float((np.abs(v) > max(6 * s, 4 * scatter_min)).mean()) if len(v) else MISS_0)
    s, m = error(r)
    out = dict(typical=s, scatter=np.full(N_CLASS, s), miss=np.full(N_CLASS, float(np.clip(m, 0.01, 0.5))))
    for k in range(N_CLASS):
        if (q == k).sum() >= 50:
            s, m = error(r[q == k])
            out["scatter"][k], out["miss"][k] = s, float(np.clip(m, 0.01, 0.9))
    return out


def rate_prior(fits, prior):
    """how common each of RATES is among the study's files, from their evidence (expectation maximisation, half a file each to
    start with)"""
    E = np.array([f.evidence for f in fits if f.evidence is not None])
    if not len(E):
        return prior
    for _ in range(20):
        q = E - E.max(1, keepdims=True) + np.log(prior)
        q = np.exp(q - q.max(1, keepdims=True))
        q /= q.sum(1, keepdims=True)
        prior = (q.sum(0) + 0.5) / (len(E) + 0.5 * len(RATES))
    return prior

"""Is there a chromatographic peak at an aligned row's time? A small neural network that looks at the raw traces.

It judges rows of the aligned table, not picks. For a row the ion's trace is read in every file, HALF median peak widths
either side of the row's time. The network looks at them in three ways:

- file by file: up to PICKED files in which the row was picked and up to OTHERS files in which it was not (those where
  the ion rises most), each relative to its own height and next to the mean of the others shown: is there a peak, and
  does the same shape come back?
- those files merged at every point in time;
- a snapshot of ALL files without a pick laid over each other as they are, on the scale of the tallest pick: a peak in
  one file that is no taller than what the ion does everywhere else is a piece of the background, however good it looks
  by itself.

It never sees an intensity, an m/z or a retention time.

Learned from traces of the benchmark studies: rows that answer a known compound, against bumps of the same ions at times
where no row is. The last step weighs the network's answer with the prominence of the row's peaks, the number of files
it was picked in and what the ion does over the rest of the run; its weights come from rows labelled by eye. The numbers
are in rownet.npz; how they were made: bench/rownet/."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from numba import njit, prange

from .io import Cloud, _lower_bound

STEP = 0.2               # of a median peak width
HALF = 16.0
GRID = np.arange(-80, 81) * STEP
L = len(GRID)
MID = L // 2
C0, C1 = MID - 3, MID + 4                        # the peak's top: +-0.6 widths
REACH = 5                # a file's trace is centred on its tallest point within one width of the row's time
PICKED, OTHERS = 6, 10
CLIP = 3.0               # a neighbour is drawn no taller than this many times the peak
HIGH = 0.2               # see course(): of the row's tallest pick
NEAR, SIDE = 12, 10      # slots of two peak widths
MIN_FILES = 10           # with fewer files than this the rows are not judged: there is little to compare
FEW = 0.1                # a row less likely than this to be a peak is dropped: rows picked in at most the share FEW of
KEEP_FEW, KEEP_MANY = 0.3, 0.6                   # the files, others. A real peak found in many files leaves less doubt
WEIGHTS = Path(__file__).with_name("rownet.npz")


@njit(cache=True, parallel=True)
def _trace_kernel(off, mz, inten, rt, q_mz, q_tol, q_rt, grid):
    n, m, S = len(q_mz), len(grid), len(rt)
    out = np.zeros((n, m), np.float32)
    for i in prange(n):
        s0 = max(np.searchsorted(rt, q_rt[i] + grid[0]) - 1, 0)
        s1 = min(np.searchsorted(rt, q_rt[i] + grid[-1], side="right") + 1, S)
        if s1 - s0 < 3:
            continue
        e = np.zeros(s1 - s0, np.float32)
        for s in range(s0, s1):
            p = _lower_bound(mz, off[s], off[s + 1], q_mz[i] - q_tol[i])
            while p < off[s + 1] and mz[p] <= q_mz[i] + q_tol[i]:
                if inten[p] > e[s - s0]:
                    e[s - s0] = inten[p]
                p += 1
        k = s0
        for j in range(m):
            t = q_rt[i] + grid[j]
            if t < rt[s0] or t > rt[s1 - 1]:
                continue
            while k < s1 - 2 and rt[k + 1] < t:
                k += 1
            f = (t - rt[k]) / (rt[k + 1] - rt[k])
            out[i, j] = (1.0 - f) * e[k - s0] + f * e[k + 1 - s0]
    return out


def file_traces(cloud: Cloud, corr, g_mz, g_rt, ppm_tol: float, width: float) -> np.ndarray:
    """the ions' traces around the rows' times in one file, float32[n, L]. corr: the file's scan times on the corrected
    axis; g_mz on the file's own scale; width: the study's median peak width in min"""
    g_mz = np.asarray(g_mz, np.float64)
    return _trace_kernel(cloud.off, cloud.mz, cloud.inten, np.asarray(corr, np.float64), g_mz, g_mz * ppm_tol * 1e-6,
                         np.asarray(g_rt, np.float64), GRID * float(width))


def look(cloud: Cloud, corr, g_mz, g_rt, ppm_tol: float, width: float, height) -> np.ndarray:
    """what one file has to show: every row's trace, float16[n, L], on the row's own scale: 1 = height, that of its
    tallest pick in the study"""
    Y = file_traces(cloud, corr, g_mz, g_rt, ppm_tol, width) / np.asarray(height, np.float32)[:, None]
    return np.minimum(Y, np.float32(1000.0)).astype(np.float16)


def course(cloud: Cloud, corr, g_mz, g_rt, height, ppm_tol: float, width: float) -> np.ndarray:
    """what the ions do over the whole run of one file, next to the rows' times. The run is cut into slots of two peak
    widths, one of them centred on the row. float32[n, 4], each a share of the slots:
      0     a scan holds the ion
      1     the ion stands higher than HIGH of the row's tallest pick, within NEAR slots of the row, those next to it left out
      2, 3  a scan holds the ion, SIDE slots before and after the row; the same number twice where the run ends"""
    g_mz, corr = np.asarray(g_mz, np.float64), np.asarray(corr, np.float64)
    if len(g_mz) == 0 or len(corr) == 0:
        return np.zeros((len(g_mz), 4), np.float32)
    o = np.argsort(g_mz, kind="stable")
    out = np.empty((len(o), 4), np.float32)
    out[o] = _course_kernel(cloud.off, cloud.mz, cloud.inten, corr, g_mz[o], np.asarray(g_rt, np.float64)[o],
                            np.asarray(height, np.float64)[o] * HIGH, ppm_tol * 1e-6, 2.0 * width)
    return out


@njit(cache=True)
def _between(a, b, lo, hi):
    """how many of the slots a..b lie in lo..hi"""
    return max(min(b, hi) - max(a, lo) + 1, 0)


@njit(cache=True)
def _count(c, d, v, high):
    """one slot, d away from the row, in which the ion reaches v"""
    c[0] += 1
    c[1] += 2 <= abs(d) <= NEAR and v > high
    c[2] += -SIDE <= d <= -2
    c[3] += 2 <= d <= SIDE


@njit(cache=True)
def _course_kernel(off, mz, inten, rt, q, q_rt, high, tol, w):
    n, S = len(q), len(rt)
    c = np.zeros((n, 4), np.int64)
    top = np.zeros(n, np.float32)
    at = np.full(n, -(1 << 40), np.int64)               # the slot each row is in
    # where the rows at or above an m/z start, on a grid of 0.01: a centroid finds its rows without a search
    m0, G = np.floor(q[0]) - 1.0, 100.0
    size = int((q[-1] - m0 + 2.0) * G)
    first = np.empty(size, np.int64)
    k = 0
    for g in range(size):
        while k < n and q[k] < m0 + g / G:
            k += 1
        first[g] = k
    for s in range(S):
        for p in range(off[s], off[s + 1]):
            m = float(mz[p])
            lo, hi = m * (1.0 - tol), m * (1.0 + tol)
            g = int((lo - m0) * G)
            if hi < q[0] or g >= size:
                continue
            k = first[max(g, 0)]
            while k < n and q[k] < lo:
                k += 1
            while k < n and q[k] <= hi:
                d = int(np.floor((rt[s] - q_rt[k]) / w + 0.5))
                if d != at[k]:
                    if top[k] > 0:
                        _count(c[k], at[k], top[k], high[k])
                    at[k], top[k] = d, 0
                top[k] = max(top[k], inten[p])
                k += 1
    out = np.zeros((n, 4), np.float32)
    for i in range(n):
        if top[i] > 0:
            _count(c[i], at[i], top[i], high[i])
        a, b = int(np.floor((rt[0] - q_rt[i]) / w + 0.5)), int(np.floor((rt[-1] - q_rt[i]) / w + 0.5))
        near = _between(a, b, -NEAR, -2) + _between(a, b, 2, NEAR)
        left, right = _between(a, b, -SIDE, -2), _between(a, b, 2, SIDE)
        out[i, 0] = c[i, 0] / (b - a + 1)
        out[i, 1] = c[i, 1] / max(near, 1)
        x, y = c[i, 2] / max(left, 1), c[i, 3] / max(right, 1)
        if left < 3 and right < 3:
            continue
        out[i, 2] = y if left < 3 else x
        out[i, 3] = x if right < 3 else y
    return out


def _tables():
    """per possible float16: its value, the value clipped for the snapshot, and the same on a log scale"""
    v = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32)
    v = np.where(np.isfinite(v) & (v > 0), v, np.float32(0.0))
    return v, np.minimum(v, np.float32(CLIP)), np.log10(1.0 + 1000.0 * np.minimum(v, 30.0)).astype(np.float32) / np.float32(3.0)


VALUE, LIN, LOG = _tables()


@njit(cache=True, parallel=True)
def _add(raw, rise, top, laid, count, Y, picked, value, lin, log):
    """add one file. The snapshot of the files without a pick: mean, mean on a log scale, and the shares of the files in
    which the ion stands higher than 0.2 and 0.6 of the pick. The places: the trace, moved so that its top is in the
    middle, takes the place of the weakest file shown so far if it rises more. Y, raw: the bits of float16"""
    for i in prange(len(Y)):
        if not picked[i]:
            count[i] += 1
            for j in range(L):
                y = Y[i, j]
                laid[i, 0, j] += lin[y]
                laid[i, 1, j] += log[y]
                laid[i, 2, j] += value[y] > 0.2
                laid[i, 3, j] += value[y] > 0.6
        c = MID - REACH
        for j in range(MID - REACH, MID + REACH + 1):
            if value[Y[i, j]] > value[Y[i, c]]:
                c = j
        t = value[Y[i, c]]
        if t <= 0:
            continue
        a, b = value[Y[i, c - 12]], value[Y[i, c + 12]]
        for j in range(8, 12):                                  # lowest point 1.6 to 2.4 widths to either side
            a, b = min(a, value[Y[i, c - j]]), min(b, value[Y[i, c + j]])
        up = t - max(a, b)
        if up <= 0 and not picked[i]:
            continue
        up = max(up, np.float32(1e-6))
        k0, k1 = (0, PICKED) if picked[i] else (PICKED, PICKED + OTHERS)
        k = k0
        for q in range(k0 + 1, k1):
            if rise[i, q] < rise[i, k]:
                k = q
        if up > rise[i, k]:
            rise[i, k], top[i, k] = up, t
            for j in range(L):
                q = j + c - MID
                raw[i, k, j] = Y[i, q] if 0 <= q < L else 0


class Rows:
    """what the network is shown of each row, added up file by file. shown: the files where the ion rises most, those
    with a pick in the first PICKED places, the others behind them, each centred on its own top and relative to it.
    laid: all files without a pick laid over each other as they are, neither moved nor scaled one by one, so that a pick
    no taller than what the other files hold there is seen as such. course: what the ion does over the whole run, mean
    over the files"""

    def __init__(self, n: int):
        self.raw = np.zeros((n, PICKED + OTHERS, L), np.uint16)       # float16 on the scale of the row's tallest pick
        self.top = np.ones((n, PICKED + OTHERS), np.float32)
        self.rise = np.zeros((n, PICKED + OTHERS), np.float32)        # 0 = empty place
        self.laid = np.zeros((n, 4, L), np.float32)
        self.count = np.zeros(n, np.float32)
        self.over = np.zeros((n, 4))
        self.files = 0

    def add(self, traces, picked, over=None) -> None:
        """traces: look() of one file; picked: per row, whether it was picked in this file; over: course() of the file"""
        _add(self.raw, self.rise, self.top, self.laid, self.count, np.ascontiguousarray(traces).view(np.uint16),
             np.asarray(picked, bool), VALUE, LIN, LOG)
        self.files += 1
        if over is not None:
            self.over += over

    def shown(self, i=slice(None)) -> np.ndarray:
        return np.minimum(self.raw[i].view(np.float16).astype(np.float32) / self.top[i][..., None], np.float32(1000.0))

    def snapshot(self, i=slice(None)) -> np.ndarray:
        return self.laid[i] / np.maximum(self.count[i], np.float32(1.0))[:, None, None]

    def course(self) -> np.ndarray:
        return self.over / max(self.files, 1)


@njit(cache=True)
def _channels(shown, there):
    """the traces of one row as the network reads them, float32[places, 4, L]: relative to the apex, the same on a log
    scale, the mean of the other traces shown, and whether the row was picked there"""
    K = len(there)
    x = np.zeros((K, 4, L), np.float32)
    mean = np.zeros(L, np.float32)
    n = 0
    for k in range(K):
        if not there[k]:
            continue
        n += 1
        top = np.float32(1e-9)
        for j in range(C0, C1):
            top = max(top, shown[k, j])
        for j in range(L):
            r = shown[k, j] / top
            x[k, 0, j] = min(r, np.float32(CLIP))
            x[k, 1, j] = np.log10(np.float32(1.0) + np.float32(1000.0) * min(r, np.float32(30.0))) / np.float32(3.0)
            mean[j] += x[k, 0, j]
    for k in range(K):
        if there[k]:
            if n > 1:
                x[k, 2] = (mean - x[k, 0]) / np.float32(n - 1)
            if k < PICKED:
                x[k, 3] = 1.0
    return x


@njit(cache=True, fastmath=True)
def _conv(x, w, b):
    """convolution with as many points out as in, then the positive part"""
    O, C, K = w.shape
    m, h = x.shape[1], K // 2
    p = np.zeros((C, m + 2 * h), np.float32)
    p[:, h:h + m] = x
    y = np.empty((O, m), np.float32)
    for o in range(O):
        yo = y[o]
        yo[:] = b[o]
        wo = w[o]
        for c in range(C):
            for k in range(0, K - 1, 2):             # two weights a pass: fewer trips through memory
                f, g = wo[c, k], wo[c, k + 1]
                q, r = p[c, k:k + m], p[c, k + 1:k + 1 + m]
                for j in range(m):
                    yo[j] += f * q[j] + g * r[j]
            f, q = wo[c, K - 1], p[c, K - 1:K - 1 + m]
            for j in range(m):
                yo[j] += f * q[j]
        for j in range(m):
            yo[j] = max(yo[j], np.float32(0.0))
    return y


@njit(cache=True)
def _halve(x):
    m = x.shape[1] // 2
    y = np.empty((len(x), m), np.float32)
    for o in range(len(x)):
        for j in range(m):
            y[o, j] = max(x[o, 2 * j], x[o, 2 * j + 1])
    return y


@njit(cache=True)
def _pool(y):
    """mean, maximum and value at the row's time of the last layer"""
    O = len(y)
    z = np.zeros(3 * O, np.float32)
    for o in range(O):
        z[o] = y[o].mean()
        z[O + o] = y[o].max()
        z[2 * O + o] = y[o, 17:23].mean()
    return z


@njit(cache=True, parallel=True)
def _net(shown, rise, snap, w1, b1, w2, b2, w3, b3, m2, n2, m3, n3, s1, t1, s2, t2, s3, t3, h, hb, o, ob):
    n, K = rise.shape
    out = np.zeros(n, np.float32)
    F, H = 3 * len(b3), len(b1)
    for i in prange(n):
        there = rise[i] > 0
        x = _channels(shown[i], there)
        # each file by itself, and at every time the mean, maximum and spread over the files shown
        one = np.zeros(2 * F, np.float32)
        half = L // 2
        over = np.zeros((3 * H, half), np.float32)
        m = max(there.sum(), 1)
        for k in range(K):
            if not there[k]:
                continue
            y = _halve(_conv(x[k], w1, b1))
            r = _pool(_conv(_halve(_conv(y, w2, b2)), w3, b3))
            for j in range(F):
                one[j] += r[j] / np.float32(m)
                one[F + j] = max(one[F + j], r[j])
            for c in range(H):
                for j in range(half):
                    over[c, j] += y[c, j]
                    over[H + c, j] = max(over[H + c, j], y[c, j])
                    over[2 * H + c, j] += y[c, j] * y[c, j]
        for c in range(H):
            for j in range(half):
                a = over[c, j] / np.float32(m)
                over[c, j] = a
                over[2 * H + c, j] = np.sqrt(max(over[2 * H + c, j] / np.float32(m) - a * a, np.float32(0.0))
                                             + np.float32(1e-6))
        z = np.concatenate((one, _pool(_conv(_halve(_conv(over, m2, n2)), m3, n3)),
                            _pool(_conv(_halve(_conv(_halve(_conv(snap[i], s1, t1)), s2, t2)), s3, t3))))
        s = ob
        for a in range(len(hb)):
            v = hb[a]
            for j in range(len(z)):
                v += h[a, j] * z[j]
            if v > 0:
                s += o[a] * v
        out[i] = s
    return out


NAMES = ("w1", "b1", "w2", "b2", "w3", "b3", "m2", "n2", "m3", "n3", "s1", "t1", "s2", "t2", "s3", "t3", "h", "hb", "o",
         "ob")


def load(path=None) -> dict:
    with np.load(path or WEIGHTS, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def network(rows: Rows, w: dict) -> np.ndarray:
    """the networks' mean answer (log odds) per row"""
    out = np.zeros(len(rows.rise))
    n = int(w["n_nets"])
    for a in range(0, len(out), 4096):
        shown = rows.shown(slice(a, a + 4096))
        snap = rows.snapshot(slice(a, a + 4096))
        for i in range(n):
            out[a:a + 4096] += _net(shown, rows.rise[a:a + 4096], snap, *(w[f"{k}_{i}"] for k in NAMES[:-1]),
                                    np.float32(w[f"ob_{i}"])) / n
    return out


def cues(net, ripple, far_level, score, n_picked, course) -> np.ndarray:
    """what the last step weighs: the network, the prominence over the ion's ripple and its level further out (both of
    the tallest pick), the quality score, the number of files with a pick, and what the ion does over the whole run: how
    much of it the ion is there (on a log scale), how often it is high nearby, and whether it comes or goes at the row's
    time, as a background does that is switched on or off"""
    ripple = np.nan_to_num(np.asarray(ripple, float), nan=300.0, posinf=300.0)
    course = np.asarray(course, float).reshape(-1, 4)
    return np.column_stack([net, np.log(np.clip(ripple, 0.5, 300.0)), np.nan_to_num(np.asarray(far_level, float)),
                            np.asarray(score, float), np.log2(np.clip(np.asarray(n_picked, float), 1, 4)),
                            np.log(course[:, 0] + 0.01), course[:, 1], np.abs(course[:, 2] - course[:, 3])])


def real(net, ripple, far_level, score, n_picked, course, w: dict) -> np.ndarray:
    """probability that the row is a peak"""
    x = cues(net, ripple, far_level, score, n_picked, course) @ w["last"] + float(w["last0"])
    return 1.0 / (1.0 + np.exp(-x))


def dropped(p, n_picked, n_files: int) -> np.ndarray:
    return np.asarray(p) < np.where(np.asarray(n_picked) <= FEW * n_files, KEEP_FEW, KEEP_MANY)

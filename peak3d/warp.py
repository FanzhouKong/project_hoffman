"""Per-file retention-time warps.

A warp is a strictly increasing table rt_native(scan) -> rt_corr(scan) on the file's own MS1
grid; forward and inverse are piecewise-linear interpolation on that table (exact inverses),
with a constant shift beyond the ends. The curve itself comes from the file's landmarks (landmarks.py); here also:
pairing peaks of two files by m/z, and the typical RT shift and m/z offset between two sets of peaks."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_SLOPE = 0.2            # a corrected axis never runs slower than this share of the native one


class TableWarp:
    def __init__(self, native: np.ndarray, corr: np.ndarray):
        native = np.asarray(native, dtype=np.float64)
        corr = np.asarray(corr, dtype=np.float64)
        if len(native) != len(corr) or len(native) < 1:
            raise ValueError("warp table needs equal, non-empty native/corr arrays")
        if len(native) > 1 and (np.any(np.diff(native) <= 0) or np.any(np.diff(corr) <= 0)):
            raise ValueError("warp table must be strictly increasing")
        self.native, self.corr = native, corr
        self.shift_lo = float(corr[0] - native[0])
        self.shift_hi = float(corr[-1] - native[-1])

    @classmethod
    def identity(cls, grid):
        g = np.asarray(grid, dtype=np.float64)
        return cls(g, g.copy())

    @classmethod
    def global_shift(cls, grid, d: float):
        g = np.asarray(grid, dtype=np.float64)
        return cls(g, g + d)

    def forward(self, t):
        t = np.asarray(t, dtype=np.float64)
        out = np.interp(t, self.native, self.corr)
        out = np.where(t < self.native[0], t + self.shift_lo, out)
        out = np.where(t > self.native[-1], t + self.shift_hi, out)
        return out

    def inverse(self, u):
        u = np.asarray(u, dtype=np.float64)
        out = np.interp(u, self.corr, self.native)
        out = np.where(u < self.corr[0], u - self.shift_lo, out)
        out = np.where(u > self.corr[-1], u - self.shift_hi, out)
        return out

    def shift(self, t):
        return self.forward(t) - np.asarray(t, dtype=np.float64)

    @property
    def is_identity(self):
        return bool(np.array_equal(self.native, self.corr))


@dataclass
class FitDiag:
    flag: str = "ok"
    n: int = 0                             # landmarks with a partner in the target
    n_inlier: int = 0                      # ... on the curve
    mad_before_s: float = float("nan")     # scatter of the shifts of these, before and after correction
    mad_after_s: float = float("nan")


def mad(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")


def _pairs(mz_f, rt_f, mz_t, rt_t, ppm):
    """all (i, j, rt_t[j] - rt_f[i]) with |dmz| <= ppm, vectorized through a sorted target"""
    o = np.argsort(mz_t, kind="stable")
    smz, srt = mz_t[o], rt_t[o]
    lo = np.searchsorted(smz, mz_f * (1 - ppm * 1e-6))
    hi = np.searchsorted(smz, mz_f * (1 + ppm * 1e-6), side="right")
    cnt = hi - lo
    tot = int(cnt.sum())
    if tot == 0:
        z = np.zeros(0, np.int64)
        return z, z, np.zeros(0)
    i_idx = np.repeat(np.arange(len(mz_f)), cnt)
    starts = np.repeat(np.cumsum(cnt) - cnt, cnt)
    j_s = np.arange(tot) - starts + np.repeat(lo, cnt)
    j_idx = o[j_s]
    return i_idx, j_idx, srt[j_s] - rt_f[i_idx]


def coarse_shift(mz_f, rt_f, mz_t, rt_t, ppm: float, W: float, bin_width: float):
    """Mode of (rt_target - rt_file) over all m/z-matched anchor pairs within +/- W minutes.
    Returns (delta, support, sigma_mode)."""
    _, _, d = _pairs(np.asarray(mz_f, float), np.asarray(rt_f, float), np.asarray(mz_t, float),
                     np.asarray(rt_t, float), ppm)
    d = d[np.abs(d) <= W]
    if len(d) == 0:
        return 0.0, 0, float("nan")
    edges = np.arange(-W - bin_width, W + 2 * bin_width, bin_width)
    h, _ = np.histogram(d, edges)
    hs = np.convolve(h, np.ones(3), mode="same")
    k = int(np.argmax(hs))
    centre = 0.5 * (edges[k] + edges[k + 1])
    near = d[np.abs(d - centre) <= 1.5 * bin_width]
    support = int(len(near))
    if support == 0:
        return 0.0, 0, float("nan")
    delta = float(np.median(near))
    wide = d[np.abs(d - delta) <= 3 * bin_width]
    sigma = 1.4826 * mad(wide) if len(wide) > 2 else bin_width
    return delta, support, float(max(sigma, 0.25 * bin_width))


def _mz_mode(d, search_ppm: float, bin_ppm: float):
    """(centre, half-width) of the strongest mode of the ppm differences d: the peak of their histogram (bins of
    bin_ppm, smoothed over 5), refined to the median of the differences within 3 ppm of it; the half-width is
    3 robust sd of those, 1 to 5 ppm"""
    edges = np.arange(-search_ppm, search_ppm + bin_ppm / 2, bin_ppm)
    h, _ = np.histogram(d, edges)
    k = int(np.argmax(np.convolve(h, np.ones(5), mode="same")))
    near = d[np.abs(d - 0.5 * (edges[k] + edges[k + 1])) <= 3.0]
    return float(np.median(near)), float(np.clip(3 * 1.4826 * mad(near), 1.0, 5.0))


def coarse_mz_offset(mz_f, rt_f, mz_t, rt_t, search_ppm: float, W: float, bin_ppm: float = 0.5):
    """Modes of the m/z difference (ppm, file minus target) over all anchor pairs within +/- search_ppm and
    +/- W minutes: a file's m/z offset, found before anchors are matched within the narrow tolerance, which
    sees only offsets well inside it. Returns (modes, background): up to two (offset, support, half-width), the
    strongest mode first (offset = median of the pairs within its half-width, support = their number), then the
    strongest mode of the pairs beyond twice that half-width (a file whose calibration jumps mid-run has two);
    background = how many of the pairs outside the first mode a uniform spread over the search range would put
    within its half-width."""
    mz_f, mz_t = np.asarray(mz_f, float), np.asarray(mz_t, float)
    i, j, d_rt = _pairs(mz_f, np.asarray(rt_f, float), mz_t, np.asarray(rt_t, float), search_ppm)
    keep = np.abs(d_rt) <= W
    if not keep.any():
        return [], 0.0
    d = (mz_f[i[keep]] - mz_t[j[keep]]) / mz_t[j[keep]] * 1e6
    modes, rest, half1 = [], d, None
    for _ in range(2):
        if len(rest) == 0:
            break
        c, half = _mz_mode(rest, search_ppm, bin_ppm)
        near = np.abs(d - c) <= half
        modes.append((float(np.median(d[near])), int(near.sum()), half))
        half1 = half if half1 is None else half1
        rest = rest[np.abs(rest - c) > 2 * half]
    background = (len(d) - modes[0][1]) * half1 / max(search_ppm - half1, 1e-9)
    return modes, float(background)

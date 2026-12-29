"""Study-level RT alignment: a medoid reference whose native axis is the output axis. Each file's correction is the curve that
its landmarks agree on (landmarks.py: its tallest unambiguous peaks along the run, no single one decisive), first against the
medoid's landmarks, then against those of all files on the corrected axis; how far landmarks scatter and how fast a file's shift
may change is learned from the study on the way. Peaks that are not landmarks never move the curve; at the end all
clear peaks only report how well the files fit together. Each file's m/z offset is found first, coarsely, against the medoid
within MZ_SEARCH_PPM and removed before landmarks are matched within the narrow tolerance; the fine offset is measured on
the landmarks, and the file's offset (mz_offset_ppm) is the sum."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .anchors import _isolated
from .grouping import group_features
from .landmarks import (MIN_LANDMARKS, MIN_PAIRS, N_CLASS, RATES, ShiftFit, first_errors, landmark_candidates, landmark_errors,
                        landmark_weights, rate_prior, window)
from .warp import FitDiag, TableWarp, _pairs, coarse_mz_offset, coarse_shift, mad


CONSENSUS_MIN_FILES = 3    # a target landmark must be present in at least this many files ...
CONSENSUS_SHARE = 0.1      # ... and this share of them
MZ_SEARCH_PPM = 50.0       # how far the coarse m/z offset search looks, either side (ppm)
PROBE_BINS, PROBE_PER_BIN = 50, 40   # mz_probe_features: the run in equal RT bins, the tallest per bin
ANCHOR_MATCH_MIN = 0.8     # a file matching fewer landmarks than this share of the median file's is flagged
CHECK_MIN = 25             # clear peaks a file's check needs, at least
RT_RESIDUAL_RATIO = 4.0    # a file whose clear peaks stay this many times the study's median deviation from the
                           # other files after correction is flagged rt_residual_high (benchmark studies: <= 1.8 x)
RT_RESIDUAL_MIN_FILES = 8  # ... when at least this many files were checked (the median of a few means little)
WARN_FLAGS = ("few_anchors_matched", "rt_residual_high")   # shown first in FileAlignment.flag, so the report marks the file


@dataclass
class AlignParams:
    ppm: float = 5.0
    rt_tol_max: float = 0.25
    n_iter: int = 4            # rounds of fitting every file and rebuilding the target
    n_medoid_candidates: int = 25
    holdout: bool = False
    # m/z: the five below are on by default since 2026-10-31 (judged on the PR002464 m/z error test: 25 injections
    # whose calibration jumps mid-run; no change on the 12 clean benchmark datasets); all off = one offset per file
    mz_dynamic: bool = True    # each file's m/z offset as a curve over its run time (running median over its
                               # anchors, coarse and fine) instead of one number: calibration that drifts or jumps
    mz_relaxed_second_mode: bool = True   # a second coarse m/z mode needs >= 10 pairs, not >= 10 % of the anchors:
                               # a calibration jump early or late in the run leaves its short part too few pairs
    mz_step_curve: bool = True    # mz_dynamic: a file with two coarse modes gets a step at the time its pairs
                               # switch mode (when a step fits them as well as the running median does), not a
                               # curve interpolated across a stretch without pairs
    mz_fallback_ref: bool = True    # a file with no coarse mode against the reference is searched against the
                               # files on a known scale (one mode) and takes the one it shares most pairs with:
                               # a U-13C-only sample has no partners in a 12C reference
    mz_probe_features: bool = True    # mz_dynamic + mz_step_curve: look for a calibration jump again with the
                               # strongest features over the whole run (PROBE_BINS x PROBE_PER_BIN), not only the
                               # anchors, which leave out the run's ends and can have gaps


@dataclass
class FileAlignment:
    stem: str
    warp: TableWarp
    role: str = "other"
    n_anchors: int = 0             # its landmarks (the output files keep the name anchors)
    anchor_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    anchor_w: np.ndarray = field(default_factory=lambda: np.zeros(0))   # weight per landmark (landmark_weights)
    anchor_score: float = float("nan")   # quality score its landmarks were required to have (landmarks.LM_SCORES)
    diag: FitDiag = field(default_factory=FitDiag)
    flags: list = field(default_factory=list)
    matched: pd.DataFrame | None = None
    holdout: dict | None = None
    dt: float = float("nan")
    span: float = float("nan")
    mz_offset_ppm: float = 0.0     # file m/z minus consensus m/z: coarse + median over landmarks on the curve
    mz_coarse_ppm: float = 0.0     # the coarse part, removed before landmarks are matched (0: no clear mode)
    mz_coarse_support: int = 0     # landmark pairs at the coarse mode
    rate_s: float = float("nan")   # how fast its shift was found to change (s in one minute, one of landmarks.RATES)
    half: np.ndarray | None = None      # 68 % half-width of the correction per scan of the native grid (min)
    check: dict | None = None      # its clear peaks: their number and |deviation| from the other files, before/after
    match_ratio: float = float("nan")   # anchors matched / the median file's (not the medoid)
    mz_coarse_curve: np.ndarray | None = None   # mz_dynamic: the coarse offset per scan of the native grid
    mz_curve: np.ndarray | None = None          # mz_dynamic: the offset (coarse + fine) per scan of the native grid

    def mz_offset_at(self, rt):
        """the file's m/z offset (ppm) at native times rt: its curve (mz_dynamic), else the one number"""
        rt = np.asarray(rt, np.float64)
        if self.mz_curve is None:
            return np.full(rt.shape, self.mz_offset_ppm)
        return np.interp(rt, self.warp.native, self.mz_curve)

    @property
    def flag(self):
        base = "medoid" if self.role == "medoid" else self.diag.flag
        warn = [f for f in self.flags if f in WARN_FLAGS]
        return ";".join(warn + [base] + [f for f in self.flags if f not in WARN_FLAGS])


@dataclass
class AlignResult:
    files: dict
    medoid: str | None
    skipped: bool
    ppm_tol: float
    rt_tol: float
    dt_median: float
    pooled_mad_s: float
    n_iter_done: int
    notes: list = field(default_factory=list)


def _file_grid_info(scan_rt):
    g = np.asarray(scan_rt, dtype=np.float64)
    dt = float(np.median(np.diff(g))) if len(g) > 1 else 0.01
    return float(g[0]), float(g[-1]), dt, float(g[-1] - g[0])


def _mz(fa: FileAlignment, feats: pd.DataFrame, idx=None):
    """the file's feature m/z (all rows, or rows idx) with its coarse m/z offset removed (at each feature's time,
    with mz_dynamic)"""
    mz = feats["mz"].values if idx is None else feats["mz"].values[idx]
    if fa.mz_coarse_curve is None:
        return mz * (1.0 - fa.mz_coarse_ppm * 1e-6)
    rt = feats["rt"].values if idx is None else feats["rt"].values[idx]
    return mz * (1.0 - np.interp(rt, fa.warp.native, fa.mz_coarse_curve) * 1e-6)


def _mz_curve(x, y, grid):
    """running median of y (ppm) over x (native RT) in windows of k points (a quarter of them, 9 to 51, odd; moved
    inward at the ends rather than padded), tabulated on grid and flat beyond the ends: a calibration drift is
    followed and a jump stays a step (the median switches where the window's majority does), while on a steady
    file the curve stays within the median's own noise; None with fewer than 10 points"""
    n = len(x)
    if n < 10:
        return None
    o = np.argsort(x, kind="stable")
    x, y = np.asarray(x, np.float64)[o], np.asarray(y, np.float64)[o]
    k = min(n, int(np.clip(n // 4, 9, 51)) | 1)
    windows = np.median(np.lib.stride_tricks.sliding_window_view(y, k), axis=1)
    return np.interp(grid, x, windows[np.clip(np.arange(n) - k // 2, 0, n - k)])


def _mz_step(x, y, modes, grid):
    """a calibration jump as one step on grid: each point (native RT x, ppm y) is labelled by the nearer of the two
    modes, the step sits where the labels switch with fewest points on the wrong side (either order), and each side
    takes the median of its own label's points; None when the labels interleave (either side < 80 % its own label)
    or a side holds < 5 points of its label"""
    n = len(x)
    if n < 10:
        return None
    o = np.argsort(x, kind="stable")
    x, y = np.asarray(x, np.float64)[o], np.asarray(y, np.float64)[o]
    lab = np.argmin([np.abs(y - m) for m, _, _ in modes[:2]], axis=0)
    best = None
    for first in (0, 1):
        is_first = lab == first
        wrong = np.cumsum(~is_first)[:-1] + (is_first.sum() - np.cumsum(is_first)[:-1])   # split after i
        i = int(np.argmin(wrong))
        if best is None or wrong[i] < best[0]:
            best = (int(wrong[i]), i + 1, first)
    _, cut, first = best
    left, right = y[:cut][lab[:cut] == first], y[cut:][lab[cut:] != first]
    if len(left) < 0.8 * cut or len(right) < 0.8 * (n - cut) or len(left) < 5 or len(right) < 5:
        return None
    t_c = 0.5 * (x[cut - 1] + x[cut])
    return np.where(np.asarray(grid) < t_c, float(np.median(left)), float(np.median(right)))


def _step_or_curve(x, y, modes, grid):
    """(curve, True) when a step (_mz_step) explains the points about as well as the running median (_mz_curve):
    within 1.25x its median absolute residual, or 0.5 ppm, so a jump; a gradual drift between two levels fits the
    running median clearly better and keeps it: (curve, False); (None, False) without enough points"""
    med = _mz_curve(x, y, grid)
    st = _mz_step(x, y, modes, grid)
    if st is None or med is None:
        return med, False
    x, y, grid = np.asarray(x, np.float64), np.asarray(y, np.float64), np.asarray(grid, np.float64)
    r_st = np.median(np.abs(y - np.interp(x, grid, st)))
    r_med = np.median(np.abs(y - np.interp(x, grid, med)))
    return (st, True) if r_st <= max(1.25 * r_med, 0.5) else (med, False)


def _probe_idx(feats: pd.DataFrame, grid):
    """the strongest clean monoisotopic features spread over the whole run: the run in PROBE_BINS equal RT bins, the
    PROBE_PER_BIN tallest of each (score >= 0.5, S/N >= 5, >= 4 scans); no isolation rule and no margin at the ends,
    unlike the landmarks (landmarks.landmark_candidates)"""
    ok = (feats["score"].values >= 0.5) & (feats["snr"].values >= 5) & (feats["n_scans"].values >= 4) \
        & (feats["iso_offset"].values == 0)
    cand = np.flatnonzero(ok)
    t0, t1 = float(grid[0]), float(grid[-1])
    b = np.clip(((feats["rt"].values[cand] - t0) / max(t1 - t0, 1e-9) * PROBE_BINS).astype(int), 0, PROBE_BINS - 1)
    h = feats["height"].values[cand]
    o = np.lexsort((-h, b))
    rank = np.arange(len(o)) - np.searchsorted(b[o], b[o])          # position within its bin, tallest first
    return np.sort(cand[o[rank < PROBE_PER_BIN]])


def _labelled_pairs(mz_f, rt_f, mz_t, rt_t, modes, W):
    """per file anchor, its pair (within MZ_SEARCH_PPM and W) nearest one of the file's credible modes (offset,
    support, half-width), when within that mode's half-width: (anchor RT, ppm difference)"""
    i, j, d_rt = _pairs(mz_f, rt_f, mz_t, rt_t, MZ_SEARCH_PPM)
    keep = np.abs(d_rt) <= W
    i, j = i[keep], j[keep]
    d = (mz_f[i] - mz_t[j]) / mz_t[j] * 1e6
    dist = np.min([np.abs(d - m) - h for m, _, h in modes], axis=0) if len(d) else d
    sel = dist <= 0
    i, d, dist = i[sel], d[sel], dist[sel]
    o = np.lexsort((dist, i))
    first = o[np.r_[True, np.diff(i[o]) != 0]] if len(o) else o
    return rt_f[i[first]], d[first]


def _coarse_mz(files, features, stems, ref, ppm: float, dynamic: bool = False, relaxed_second: bool = False,
               step: bool = False, fallback: bool = False, probes: bool = False):
    """every file's coarse m/z offset against the anchors of file ref (coarse_mz_offset within MZ_SEARCH_PPM and
    the file's coarse RT window). A mode is credible when it holds >= 10 pairs and >= 10 % of the smaller anchor
    set and stands 4x above the chance pairs; a second mode also needs >= 25 % of the first's pairs and must lie
    >= ppm (the narrow tolerance) from it. The study's centre is the median offset of the files with exactly one
    credible mode (ref: 0). A file with two (its calibration jumps mid-run, as in 23 PR002464 ST004502 files:
    0 ppm before ~4 min, -22 after; one offset cannot fit both parts) takes the mode nearer the centre, flagged
    two_mz_modes; a file with none takes the centre, flagged no_mz_mode. All are then expressed against the
    centre, so the study's scale is its typical file's, whichever file was the reference. Anchors matched within
    the narrow tolerance see only offsets well inside it: a file 5 ppm off loses a third of its matches and its
    fine offset can fall far short, one 10 ppm off loses nearly all, and with them its RT alignment and its chance
    to be the medoid. dynamic: the offset is a curve over the file's RT instead (_mz_curve of each anchor's pair
    nearest a credible mode: a file whose calibration jumps keeps both parts). relaxed_second: the second mode
    needs >= 10 pairs instead of >= 10 % of the smaller anchor set (the other tests stay). step: with dynamic, a file
    with two modes gets a step (_mz_step) instead of the running median. fallback: a file with no mode against ref is
    searched against every file on a known scale (one mode, or ref) and takes the modes of the one it shares most
    pairs with, moved by that file's own offset (flag mz_mode_via_other_file). probes (with dynamic and step): every
    file is searched again with its probe features (_probe_idx) against those of the file its modes came from; a
    second mode found there (>= 10 pairs, 4x the chance pairs, >= ppm from the first) that splits the run in two
    (_mz_step) gives the file that step, placed by the denser probe pairs (flag mz_step_from_probes)."""
    ma = files[ref].anchor_idx
    mz_m, rt_m = features[ref]["mz"].values[ma], features[ref]["rt"].values[ma]

    def anchors(s):
        b = files[s].anchor_idx
        return features[s]["mz"].values[b], features[s]["rt"].values[b]

    def credible(s, mz_t, rt_t):
        """the credible coarse modes of file s against anchors (mz_t, rt_t): up to two (offset, support, half)"""
        mz_s, rt_s = anchors(s)
        modes, bg = coarse_mz_offset(mz_s, rt_s, mz_t, rt_t, MZ_SEARCH_PPM, float(np.clip(0.1 * files[s].span, 0.3, 4.0)))
        need = max(10, 0.1 * min(len(mz_s), len(mz_t)))
        ok = [m for m in modes[:1] if m[1] >= need and m[1] >= 4 * bg]
        if ok and len(modes) > 1:
            m2 = modes[1]
            need2 = 10 if relaxed_second else need
            if m2[1] >= max(need2, 0.25 * ok[0][1], 4 * bg) and abs(m2[0] - ok[0][0]) >= ppm:
                ok.append(m2)
        return ok

    def _probe_step(s, g, shift):
        """a step for file s from its probe features against file g's (g's offset shift added), or None"""
        ps = _probe_idx(features[s], files[s].warp.native)
        pg = _probe_idx(features[g], files[g].warp.native)
        mz_s, rt_s = features[s]["mz"].values[ps], features[s]["rt"].values[ps]
        mz_g, rt_g = features[g]["mz"].values[pg], features[g]["rt"].values[pg]
        W = float(np.clip(0.1 * files[s].span, 0.3, 4.0))
        modes, bg = coarse_mz_offset(mz_s, rt_s, mz_g, rt_g, MZ_SEARCH_PPM, W)
        if len(modes) < 2:
            return None
        m1, m2 = modes[0], modes[1]
        if not (m1[1] >= max(10, 4 * bg) and m2[1] >= max(10, 4 * bg) and abs(m2[0] - m1[0]) >= ppm):
            return None
        x, d = _labelled_pairs(mz_s, rt_s, mz_g, rt_g, [m1, m2], W)
        c, is_step = _step_or_curve(x, d + shift, [(m1[0] + shift,) + m1[1:], (m2[0] + shift,) + m2[1:]],
                                    files[s].warp.native)
        return c if is_step else None

    found = {}
    via = {}            # fallback: file -> (the file its modes were measured against, that file's offset)
    for s in stems:
        if s == ref:
            found[s] = [(0.0, len(ma))]
        elif len(files[s].anchor_idx) and len(ma):
            found[s] = credible(s, mz_m, rt_m)
    if fallback:
        known = [g for g in stems if len(found.get(g, [])) == 1]
        for s in [s for s in stems if s != ref and s in found and not found[s]]:
            best, best_ok = None, []
            for g in known:
                if g != s and len(files[g].anchor_idx):
                    ok = credible(s, *anchors(g))
                    if ok and (not best_ok or ok[0][1] > best_ok[0][1]):
                        best, best_ok = g, ok
            if best_ok:
                shift = found[best][0][0]
                found[s] = [(o + shift, n, h) for o, n, h in best_ok]
                via[s] = (best, shift)
                files[s].flags.append("mz_mode_via_other_file")
    for s, m in found.items():
        if s != ref and not m:
            files[s].flags.append("no_mz_mode")
        elif s != ref and len(m) == 2:
            files[s].flags.append("two_mz_modes")
    single = [m[0][0] for m in found.values() if len(m) == 1]
    centre = float(np.median(single)) if single else 0.0
    chosen = {s: min(m, key=lambda x: abs(x[0] - centre))[:2] for s, m in found.items() if m}
    if dynamic:
        # each file's offset against ref over its RT, then the study's centre at each time: the median over the
        # files (ref: 0) of their offsets there, so the scale follows the typical file even when ref itself jumps
        curves = {}
        for s, m in found.items():
            if m and s != ref:
                g, shift = via.get(s, (ref, 0.0))
                mz_t, rt_t = (mz_m, rt_m) if g == ref else anchors(g)
                x, d = _labelled_pairs(*anchors(s), mz_t, rt_t, [(o - shift, n, h) for o, n, h in m],
                                       float(np.clip(0.1 * files[s].span, 0.3, 4.0)))
                d = d + shift
                c = None
                if probes and step:
                    c = _probe_step(s, g, shift)
                    if c is not None:
                        if "two_mz_modes" not in files[s].flags:
                            files[s].flags.append("two_mz_modes")
                        files[s].flags.append("mz_step_from_probes")
                if c is None and step and len(m) == 2:
                    c, is_step = _step_or_curve(x, d, m, files[s].warp.native)
                    c = c if is_step else None
                if c is None:
                    c = _mz_curve(x, d, files[s].warp.native)
                if c is not None:
                    curves[s] = c
        g = np.linspace(min(files[s].warp.native[0] for s in stems), max(files[s].warp.native[-1] for s in stems), 256)
        at_g = [np.interp(g, files[s].warp.native, curves[s]) if s in curves else np.full(len(g), chosen[s][0])
                for s in chosen]
        centre_g = np.median(np.vstack(at_g), axis=0) if at_g else np.zeros(len(g))
    for s in stems:
        fa = files[s]
        off, sup = chosen.get(s, (centre, 0))
        fa.mz_coarse_ppm, fa.mz_coarse_support = off - centre, sup
        fa.mz_offset_ppm = fa.mz_coarse_ppm
        if dynamic:
            cg = np.interp(fa.warp.native, g, centre_g)
            own = curves[s] if s in curves else (off if s in chosen else cg)       # no mode: the study's scale
            fa.mz_coarse_curve = own - cg
            fa.mz_curve = fa.mz_coarse_curve.copy()
            fa.mz_coarse_ppm = fa.mz_offset_ppm = float(np.median(fa.mz_coarse_curve))


def _loo_median(gid, u):
    """per member, the median of u over the OTHER members of its group (groups of >= 2)"""
    o = np.lexsort((u, gid))
    g, v = gid[o], u[o]
    start = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    size = np.diff(np.r_[start, len(g)])
    s0, n = np.repeat(start, size), np.repeat(size, size)
    rank = np.arange(len(g)) - s0
    m = n - 1                                  # the others, sorted: the full list without rank

    def other(k):                              # k-th of the others = k-th of the full list, skipping rank
        return v[s0 + k + (k >= rank)]
    out = np.empty(len(g))
    out[o] = 0.5 * (other((m - 1) // 2) + other(m // 2))
    return out


def _check_files(files, features, stems, medoid, P: AlignParams, dt_med, share: float = 0.5):
    """FileAlignment.check: how far a file's clear peaks, landmark or not, lie from the other files, before and after
    correction. No single peak moves the curve, so where they stay apart it does not hold. Every monoisotopic peak
    (S/N >= 3, >= 4 scans) with no other peak of its m/z (2 x ppm) within 2 W in its own file, grouped across files on the
    corrected axis within W, in at least share of the files (all of 2-3 files, else >= 3): deviation from the median of the other
    files, with 2-3 files from the medoid (the 'median' of two others is their mean, which one bad file shifts)."""
    N = len(stems)
    W = max(0.1, 6 * dt_med)
    parts = []
    for k, s in enumerate(stems):
        f = features[s]
        ok = (f["iso_offset"].values == 0) & (f["snr"].values >= 3.0) & (f["n_scans"].values >= 4)
        cand = np.flatnonzero(ok)
        if len(cand):
            cand = cand[_isolated(f["mz"].values, f["rt"].values, cand, 2 * P.ppm, 2 * W)]
        x = f["rt"].values[cand]
        parts.append(pd.DataFrame({"mz": _mz(files[s], f, cand), "x": x, "u": files[s].warp.forward(x),
                                   "h": f["height"].values[cand], "file": k}))
    V = pd.concat(parts, ignore_index=True)
    if len(V) == 0:
        return
    u = V["u"].values
    gid, cons = group_features(V["mz"].values, u, u, u, V["h"].values, V["file"].values, N, P.ppm, W)
    need = N if N <= 3 else max(3, int(np.ceil(share * N)))
    keep = np.asarray(cons["n_detected"])[gid] >= max(need, 2)
    if not keep.any():
        return
    V, gid = V[keep], gid[keep]
    x, u, k = V["x"].values, V["u"].values, V["file"].values
    ref = _loo_median(gid, u)
    if N <= 3:
        med = np.full(int(gid.max()) + 1, np.nan)
        m = k == stems.index(medoid)
        med[gid[m]] = u[m]
        ref = np.where(np.isfinite(med[gid]), med[gid], ref)
    for q, s in enumerate(stems):
        m = k == q
        if s != medoid and m.sum() >= CHECK_MIN:
            files[s].check = dict(n=int(m.sum()), dev_native_s=60 * float(np.mean(np.abs(x[m] - ref[m]))),
                                  dev_applied_s=60 * float(np.mean(np.abs(u[m] - ref[m]))))


def flag_rt_residual(files, stems, medoid, dt_med) -> list:
    """Flag rt_residual_high on the files whose clear peaks (_check_files) still sit >= RT_RESIDUAL_RATIO x the study's
    median deviation from the other files after correction, and >= 2 scans: their retention changed in a way the
    correction could not follow (in MX831181, compound-specific shifts of 1.5-4.6 s in the first injections after the column sat
    idle, which a function of RT alone cannot undo). Needs the check of >= RT_RESIDUAL_MIN_FILES files. Returns
    the flagged stems."""
    dev = {s: files[s].check["dev_applied_s"] for s in stems if s != medoid and files[s].check}
    if len(dev) < RT_RESIDUAL_MIN_FILES:
        return []
    cut = max(RT_RESIDUAL_RATIO * float(np.median(list(dev.values()))), 2 * 60 * dt_med)
    out = [s for s, d in dev.items() if np.isfinite(d) and d >= cut]
    for s in out:
        if "rt_residual_high" not in files[s].flags:
            files[s].flags.append("rt_residual_high")
    return out


def _target(files, features, fits, stems, P: AlignParams, tol):
    """the landmarks of all files on the corrected axis, grouped across files, as the target of the next round; None when
    too few are shared"""
    N = len(stems)
    mz = np.concatenate([fits[s].mz for s in stems])
    rt = np.concatenate([fits[s].warp.forward(fits[s].x) for s in stems])
    h = np.concatenate([features[s]["height"].values[files[s].anchor_idx] for s in stems])
    k = np.repeat(np.arange(N), [len(fits[s].x) for s in stems])
    # landmarks are strong, well-defined peaks: grouped on apex RT alone (zero width disables the overlap rule used for
    # ordinary features) so the target stays sharp
    _, cons = group_features(mz, rt, rt, rt, h, k, N, P.ppm, tol)
    keep = cons["n_detected"] >= min(N, max(CONSENSUS_MIN_FILES, int(np.ceil(CONSENSUS_SHARE * N))))
    if keep.sum() < 10:
        return None
    return dict(mz=cons["mz"][keep], rt=cons["rt"][keep], n=cons["n_detected"][keep].astype(float))


def _report_fit(fa: FileAlignment, fit: ShiftFit, feats, tgt, err, P: AlignParams):
    """the applied curve, the landmarks matched along it (with a partner within the window of the final curve; inlier: within
    4 x their scatter), and the file's m/z offset on the inliers"""
    fa.warp, fa.half = fit.warp, fit.half
    fa.rate_s = 60 * float(RATES[fit.rate]) if fit.rate is not None else float("nan")
    i, j, d = fit.nearest(tgt, P.ppm, max(0.1, 6 * fa.dt))
    x, y, d0 = fit.x[i], tgt["rt"][j], tgt["rt"][j] - fit.x[i]
    s, miss = err["scatter"][fit.q[i]], err["miss"][fit.q[i]]
    inl = np.abs(d) <= 4 * np.maximum(s, err["typical"])
    on = (1 - miss) * np.exp(-0.5 * (d / s) ** 2) / (np.sqrt(2 * np.pi) * s)
    fa.diag = FitDiag(flag="medoid" if fa.role == "medoid" else fit.flag, n=len(i), n_inlier=int(inl.sum()))
    if len(i):
        fa.diag.mad_before_s = 60 * 1.4826 * mad(d0)
        fa.diag.mad_after_s = 60 * 1.4826 * mad(d[inl]) if inl.any() else float("nan")
    if fa.role != "medoid":
        a = fa.anchor_idx[i]
        fa.matched = pd.DataFrame({
            "feature_id": feats["feature_id"].values[a], "mz": feats["mz"].values[a], "rt_native": x,
            "rt_corr": fit.warp.forward(x), "consensus_rt": y, "residual_before_s": 60 * d0, "residual_after_s": 60 * d,
            "weight": on / (on + miss / (2 * fit.W)), "is_inlier": inl, "cluster_w": fit.w[i]})
    if inl.sum() >= 5:
        r = (fit.mz[i] - tgt["mz"][j])[inl] / tgt["mz"][j][inl] * 1e6
        fine = float(np.median(r))
        fa.mz_offset_ppm = fa.mz_coarse_ppm + fine
        if P.mz_dynamic:
            coarse = fa.mz_coarse_curve if fa.mz_coarse_curve is not None else fa.mz_coarse_ppm
            curve = _mz_curve(x[inl], r, fa.warp.native)         # None (too few inliers): the fine offset, flat
            fa.mz_curve = np.zeros(len(fa.warp.native)) + coarse + (curve if curve is not None else fine)
            fa.mz_offset_ppm = float(np.median(fa.mz_curve))


def _holdout(fa: FileAlignment, fit: ShiftFit, tgt, err, prior, ppm):
    """the curve fitted without every other matched landmark, checked on those"""
    m = fa.matched
    if m is None or len(m) < 2 * MIN_PAIRS:
        return None
    o = np.argsort(m["rt_native"].values, kind="stable")
    x, y = m["rt_native"].values[o], m["consensus_rt"].values[o]
    out = np.isin(fit.x, x[1::2])
    f = ShiftFit(fit.grid, fit.mz[~out], fit.x[~out], fit.w[~out], fit.q[~out], fit.dt).fit(tgt, err, ppm, prior)
    r = y - f.warp.forward(x)
    return dict(n_fit=len(x[::2]), n_eval=len(x[1::2]), mad_in_s=60 * 1.4826 * mad(r[::2]), mad_out_s=60 * 1.4826 * mad(r[1::2]),
                mad_none_s=60 * 1.4826 * mad((y - x)[1::2]), flag=f.flag)


def align_run(features: dict, scan_rt: dict, P: AlignParams | None = None) -> AlignResult:
    """features: stem -> per-file feature table (picker columns); scan_rt: stem -> MS1 grid (min)."""
    P = P or AlignParams()
    stems = list(features)
    N = len(stems)
    files = {}
    for s in stems:
        g = np.asarray(scan_rt[s], dtype=np.float64)
        t0, t_end, dt, span = _file_grid_info(g)
        fa = files[s] = FileAlignment(stem=s, warp=TableWarp.identity(g), dt=dt, span=span)
        f = features[s]
        a, fa.anchor_score = landmark_candidates(f, t0, t_end, P.ppm, window(span))
        fa.anchor_idx = a
        fa.n_anchors = len(a)
        fa.anchor_w = landmark_weights(f["rt"].values[a], (f["rt_max"] - f["rt_min"]).values[a])
        if len(a) < MIN_LANDMARKS:
            fa.flags.append("anchor_poor")
    dt_med = float(np.median([files[s].dt for s in stems]))
    if N == 1:
        fa = files[stems[0]]
        fa.role = "single"
        fa.diag = FitDiag(flag="identity:single_file", n=0)
        return AlignResult(files, None, True, P.ppm, 2 * dt_med, dt_med, float("nan"), 0,
                           notes=["alignment skipped (single file)"])

    # coarse m/z offsets first (against the file with most landmarks), so that no step below sees them
    rich = sorted(stems, key=lambda s: -files[s].n_anchors)[:P.n_medoid_candidates]
    _coarse_mz(files, features, stems, rich[0], P.ppm, P.mz_dynamic, P.mz_relaxed_second_mode, P.mz_step_curve,
               P.mz_fallback_ref, P.mz_probe_features)
    # medoid: among the files with most landmarks, the one whose coarse match support to the others is largest
    lm = {s: (_mz(files[s], features[s], files[s].anchor_idx), features[s]["rt"].values[files[s].anchor_idx]) for s in stems}
    medoid, best = None, -1.0
    for c in rich:
        if files[c].n_anchors < MIN_LANDMARKS:
            continue
        sup = [coarse_shift(*lm[s], *lm[c], P.ppm, window(files[s].span), max(2 * files[s].dt, 0.5 / 60))[1]
               if files[s].n_anchors else 0 for s in stems if s != c]
        if np.median(sup) > best:
            medoid, best = c, float(np.median(sup))
    notes = []
    if medoid is None:   # no file has enough landmarks: everything stays on its native axis and m/z
        for fa in files.values():
            fa.diag = FitDiag(flag="identity:no_anchors", n=0)
            fa.mz_offset_ppm = fa.mz_coarse_ppm = 0.0
            fa.mz_coarse_curve = fa.mz_curve = None
        notes.append(f"no file had >= {MIN_LANDMARKS} anchors; alignment skipped")
        return AlignResult(files, None, True, P.ppm, 2 * dt_med, dt_med, float("nan"), 0, notes)
    files[medoid].role = "medoid"

    snr = {s: features[s]["snr"].values[files[s].anchor_idx] for s in stems}
    cut = np.quantile(np.concatenate(list(snr.values())), np.arange(1, N_CLASS) / N_CLASS)
    fits = {s: ShiftFit(scan_rt[s], *lm[s], files[s].anchor_w, np.searchsorted(cut, snr[s]), files[s].dt) for s in stems}
    others = [s for s in stems if s != medoid]
    tgt = dict(mz=lm[medoid][0], rt=lm[medoid][1], n=np.ones(len(lm[medoid][0])))
    err, prior = first_errors(dt_med), np.full(len(RATES), 1.0 / len(RATES))
    for it in range(P.n_iter):
        if it:
            tgt = _target(files, features, fits, stems, P, max(3 * err["typical"], 2 * dt_med)) or tgt
            err = landmark_errors(fits.values(), tgt, P.ppm, 0.5 * dt_med)
        for s in others:
            fits[s].fit(tgt, err, P.ppm, prior)
        used, prior = prior, rate_prior([fits[s] for s in others], prior)

    for s in stems:
        _report_fit(files[s], fits[s], features[s], tgt, err, P)
    # a file that matched far fewer landmarks than the typical one is aligned (in RT and m/z) on little evidence
    typical = float(np.median([files[s].diag.n for s in others]))
    for s in others:
        if typical > 0:
            files[s].match_ratio = files[s].diag.n / typical
            if files[s].match_ratio < ANCHOR_MATCH_MIN:
                files[s].flags.append("few_anchors_matched")
    _check_files(files, features, stems, medoid, P, dt_med)
    high = flag_rt_residual(files, stems, medoid, dt_med)
    if high:
        notes.append(f"rt_residual_high: {len(high)} file(s) whose features stay far from the other files after RT "
                     f"correction: {', '.join(high[:5])}{' ...' if len(high) > 5 else ''}")
    if P.holdout:
        for s in others:
            files[s].holdout = _holdout(files[s], fits[s], tgt, err, used, P.ppm)
    sd = np.concatenate([features[s]["mz_sd_ppm"].values[files[s].anchor_idx] for s in stems])
    ppm_tol = float(np.clip(max(P.ppm, 3 * np.median(sd)), 5.0, 15.0))
    rt_tol = float(np.clip(3 * err["typical"], 2 * dt_med, P.rt_tol_max))
    return AlignResult(files, medoid, False, ppm_tol, rt_tol, dt_med, 60 * err["typical"], P.n_iter, notes)


def summary_table(res: AlignResult) -> pd.DataFrame:
    rows = []
    for s, fa in res.files.items():
        sh = fa.warp.shift(fa.warp.native)
        c = fa.check or {}
        rows.append(dict(file=s, role=fa.role, n_anchors=fa.n_anchors, anchor_min_score=fa.anchor_score, n_matched=fa.diag.n, match_vs_median=fa.match_ratio,
                         n_inlier=fa.diag.n_inlier, max_abs_shift_s=60 * float(np.max(np.abs(sh))) if len(sh) else 0.0,
                         shift_range_s=60 * float(np.ptp(sh)) if len(sh) else 0.0, shift_rate_s=fa.rate_s,
                         uncertainty_s=60 * float(np.median(fa.half)) if fa.half is not None else np.nan,
                         mad_before_s=fa.diag.mad_before_s, mad_after_s=fa.diag.mad_after_s,
                         mz_offset_ppm=fa.mz_offset_ppm, mz_coarse_ppm=fa.mz_coarse_ppm, check_n=c.get("n", 0),
                         check_dev_native_s=c.get("dev_native_s", np.nan), check_dev_applied_s=c.get("dev_applied_s", np.nan),
                         flag=fa.flag))
    return pd.DataFrame(rows)


def anchors_table(res: AlignResult) -> pd.DataFrame:
    parts = []
    for s, fa in res.files.items():
        if fa.matched is not None and len(fa.matched):
            parts.append(fa.matched.assign(file=s))
    cols = ["file", "feature_id", "mz", "rt_native", "rt_corr", "consensus_rt", "residual_before_s",
            "residual_after_s", "weight", "is_inlier", "cluster_w"]
    if not parts:
        return pd.DataFrame(columns=cols)
    return pd.concat(parts, ignore_index=True)[cols]

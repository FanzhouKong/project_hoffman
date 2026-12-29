"""Which peaks stand alone at their m/z, and which elute together."""
from __future__ import annotations

import numpy as np


def _isolated(mz, rt, cand_idx, tol_ppm, W):
    """True for candidates with no other feature within +/- tol_ppm in m/z and +/- W in RT"""
    o = np.argsort(mz, kind="stable")
    smz, srt = mz[o], rt[o]
    cand_idx = np.asarray(cand_idx, dtype=np.int64)
    cm, crt = mz[cand_idx], rt[cand_idx]
    lo = np.searchsorted(smz, cm * (1 - tol_ppm * 1e-6))
    hi = np.searchsorted(smz, cm * (1 + tol_ppm * 1e-6), side="right")
    cnt = hi - lo
    owner = np.repeat(np.arange(len(cand_idx)), cnt)
    j = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt) + np.repeat(lo, cnt)
    near = np.abs(srt[j] - crt[owner]) <= W
    return np.bincount(owner[near], minlength=len(cand_idx)) <= 1   # itself


def _clusters(r, tol):
    """cluster index per element of the ascending times r: a cluster starts at its first element and takes the
    following ones within tol of that start"""
    tol = max(tol, 1e-6)
    cid = np.zeros(len(r), np.int64)
    start = r[0] if len(r) else 0.0
    for i in range(1, len(r)):
        if r[i] - start <= tol:
            cid[i] = cid[i - 1]
        else:
            cid[i] = cid[i - 1] + 1
            start = r[i]
    return cid

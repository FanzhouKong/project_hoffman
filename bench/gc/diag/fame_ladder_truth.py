"""Where the saturated FAMEs of the DeepCPR fatty-acid runs elute, from the raw traces alone (the truth of the FAME
ladder check, 2026-11-30).

The runs (Yu et al., Anal. Chem. 2026, doi 10.1021/acs.analchem.6c04440; data.zip of github.com/YuChuanxiu/DeepCPR
v1.2.0, data/fatty acids/zhi*.CDF) hold the 37-FAME standard mix at five dilutions; methyl butyrate (C4) and
hexanoate (C6) fall in the solvent delay (the paper's methods). Its saturated members are C8, C10-C18 and C20-C24,
methyl esters C(n+1)H(2n+2)O2 with molecular ion 14 n + 46 (nominal).

A member is found at a scan where the trace of its molecular ion has a local maximum and the FAME series ions
m/z 74 (McLafferty ion, base peak) and 87, and [M-31]+ (loss of OCH3), peak within one scan of it; of those, the
strongest molecular-ion apex. The members must elute in carbon order: the order-preserving choice with the largest
summed log height is kept, a member without a qualifying apex is missing. Peaks of unsaturated FAMEs share 74 and
87 but not the molecular ion (C18:1 at 296; its M+2 isotope on 298 is a hundredth of C18:0's own).

    python -I bench/gc/diag/fame_ladder_truth.py "data/raw/DEEPCPR_GC/data/fatty acids" OUT.tsv
Writes one row per file and member: file, carbon, mz_m, rt_s, scan, h_m, h_74, h_87, h_m31 (empty: not found)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from peak3d.cdf import noise_floor, read_cdf, unit_matrix  # noqa: E402

CARBONS = [8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24]


def molecular(n: int) -> int:
    return 14 * n + 46


def _trace(X, masses, m):
    k = np.flatnonzero(masses == m)
    return X[:, k[0]] if len(k) else np.zeros(X.shape[0])


def _apexes(y, floor):
    """local maxima (>= both neighbours, > one of them) above floor"""
    i = np.arange(1, len(y) - 1)
    ok = (y[i] >= y[i - 1]) & (y[i] >= y[i + 1]) & ((y[i] > y[i - 1]) | (y[i] > y[i + 1])) & (y[i] > floor)
    return i[ok]


def _near_max(y, s, w=1):
    """the trace has a local maximum within w scans of s"""
    lo, hi = max(1, s - w), min(len(y) - 2, s + w)
    for j in range(lo, hi + 1):
        if y[j] >= y[j - 1] and y[j] >= y[j + 1] and y[j] > 0:
            return True
    return False


def members(path: Path) -> pd.DataFrame:
    rt, off, mz, it = read_cdf(path)
    fl = noise_floor(it)
    masses, X = unit_matrix(rt, off, mz, np.where(it >= fl, it, 0.0))
    t74, t87 = _trace(X, masses, 74), _trace(X, masses, 87)
    level = 5.0 * max(fl, 1.0)
    cand = []                       # per carbon: [(scan, h_m)]
    for n in CARBONS:
        tm, t31 = _trace(X, masses, molecular(n)), _trace(X, masses, molecular(n) - 31)
        c = [(int(s), float(tm[s])) for s in _apexes(tm, level)
             if _near_max(t74, s) and _near_max(t87, s) and _near_max(t31, s) and t74[s] > tm[s]]
        cand.append(c)
    # order-preserving choice: dynamic programme over carbons, each taking one apex later than the previous one
    best = {(-1, -1): (0.0, None)}        # (carbon index, scan) -> (score, back)
    frontier = [(-1, -1, 0.0)]
    for k, c in enumerate(cand):
        new = []
        for s, h in c:
            prev = [(sc, (kk, ss)) for kk, ss, sc in frontier if ss < s]
            if prev:
                sc, back = max(prev)
                best[(k, s)] = (sc + np.log10(max(h, 1.0)), back)
                new.append((k, s, sc + np.log10(max(h, 1.0))))
        frontier = frontier + new           # a carbon may be skipped (missing)
    end = max(frontier, key=lambda x: x[2])
    chosen = {}
    node = (end[0], end[1])
    while node != (-1, -1):
        chosen[node[0]] = node[1]
        node = best[node][1]
    rows = []
    for k, n in enumerate(CARBONS):
        s = chosen.get(k)
        if s is None:
            rows.append(dict(file=path.stem, carbon=n, mz_m=molecular(n), rt_s=np.nan, scan=-1))
            continue
        rows.append(dict(file=path.stem, carbon=n, mz_m=molecular(n), rt_s=round(float(rt[s]), 3), scan=s,
                         h_m=float(_trace(X, masses, molecular(n))[s]), h_74=float(t74[s]), h_87=float(t87[s]),
                         h_m31=float(_trace(X, masses, molecular(n) - 31)[s])))
    return pd.DataFrame(rows)


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    t = pd.concat([members(f) for f in sorted(src.glob("*.CDF"))], ignore_index=True)
    t.to_csv(out, sep="\t", index=False, float_format="%.6g")
    w = t.pivot(index="carbon", columns="file", values="rt_s")
    print(w.to_string(), flush=True)
    print(f"found {int(t['rt_s'].notna().sum())} of {len(t)}", flush=True)


if __name__ == "__main__":
    main()

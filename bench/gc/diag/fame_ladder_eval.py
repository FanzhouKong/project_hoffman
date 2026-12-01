"""Score the FAME ladder of Mosa's GC stage against the raw-trace truth (fame_ladder_truth.py), file by file.

    python -I bench/gc/diag/fame_ladder_eval.py TRUTH.tsv OUT_DIR [--ri MODULE.py] [--carbons 8,10-18,20-24]
        [--cut M] [--spectra]

Truth time of a member = the median over the files where the raw traces found it (one mix at five dilutions:
the times agree within 0.4 s). A ladder entry is right when its carbon's truth time is within --tol s of its own
time, wrong when not, and a truth member without an entry is missed. --ri: another version of peak3d/gc/ri.py (the
code before the change); --cut M: the component spectra cut to m/z >= M first (a run that did not acquire below M);
--spectra: also print the FAME components' series and molecular ions."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def load_ri(path):
    if not path:
        from peak3d.gc import ri
        return ri
    spec = importlib.util.spec_from_file_location("ri_alt", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("truth", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--ri", default=None); ap.add_argument("--carbons", default="8,10-18,20-24",
                                                            help='"" for the FiehnLib default set')
    ap.add_argument("--cut", type=float, default=0.0); ap.add_argument("--tol", type=float, default=1.0)
    ap.add_argument("--spectra", action="store_true"); ap.add_argument("--label", default="")
    a = ap.parse_args()
    RI = load_ri(a.ri)
    carbons = RI.parse_carbons(a.carbons) if a.carbons else RI.default_carbons("fame")
    truth = pd.read_csv(a.truth, sep="\t")
    t_rt = truth.groupby("carbon")["rt_s"].median()
    gc_dir = a.out / "gc"
    params = json.loads((gc_dir / "params.json").read_text())
    lo_of = {f["file"]: f["mz_lo"] for f in params["files"]}
    rows = []
    for stem in sorted(p.name[:-4] for p in (gc_dir / "components").glob("*.npz")):
        c = pd.read_csv(gc_dir / "components" / f"{stem}.tsv", sep="\t")
        with np.load(gc_dir / "components" / f"{stem}.npz") as z:
            off, mz, ab = z["off"], z["mz"], z["abundance"]
        lo = lo_of.get(stem, 0.0)
        if a.cut > 0:
            keep = mz >= a.cut
            cnt = np.add.reduceat(keep.astype(np.int64), off[:-1]) if len(mz) else np.zeros(len(off) - 1, np.int64)
            cnt[np.diff(off) == 0] = 0
            off = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
            mz, ab = mz[keep], ab[keep]
            lo = max(lo, a.cut)
        kw = {"mz_lo": lo} if "mz_lo" in RI.find_ladder.__code__.co_varnames else {}
        tab, note = RI.find_ladder(c["rt"].values, off, mz, ab, "fame", carbons, unit=True, **kw)
        got = {int(n): float(t) * 60 for n, t in zip(tab["carbon"], tab["rt"])}
        right = sum(1 for n, t in got.items() if n in t_rt and abs(t - t_rt[n]) <= a.tol)
        wrong = [(n, round(t, 1), round(float(t_rt.get(n, np.nan)), 1)) for n, t in got.items()
                 if not (n in t_rt and abs(t - t_rt[n]) <= a.tol)]
        # a member counts when the index has a value for it (FiehnLib FAME indices: C8-C10 and the even ones)
        missed = [n for n in carbons if n in t_rt and n not in got and np.isfinite(RI.ladder_ri("fame", n))]
        named = int(tab["molecular_ion"].sum()) if len(tab) else 0
        rows.append(dict(variant=a.label, file=stem, found=len(got), right=right, wrong=len(wrong), missed=len(missed),
                         named=named, wrong_list=wrong, missed_list=missed))
        print(f"{a.label}\t{stem}\tfound {len(got)}\tright {right}\twrong {wrong}\tmissed {missed}\t| {note}", flush=True)
        if a.spectra:
            for n in carbons:
                if n not in t_rt:
                    continue
                k = int(np.argmin(np.abs(c["rt"].values * 60 - t_rt[n])))
                m, v = mz[off[k]:off[k + 1]], ab[off[k]:off[k + 1]]
                if not len(m):
                    continue
                top = v.max()
                at = lambda x: float(v[m == x].max() / top) if np.any(m == x) else 0.0
                M = 14 * n + 46
                print(f"   C{n} truth {t_rt[n]:.1f} comp {k} at {c['rt'].values[k] * 60:.1f} ions {len(m)} base {m[np.argmax(v)]:.0f}"
                      f" | 74 {at(74):.2f} 87 {at(87):.2f} 143 {at(143):.2f} M-43 {at(M - 43):.2f} M-31 {at(M - 31):.2f}"
                      f" M {at(M):.3f} M-1 {at(M - 1):.3f} | share87 {float(v[m == 87].sum()) / v.sum():.2f}"
                      f" share74+87 {float(v[(m == 87) | (m == 74)].sum()) / v.sum():.2f}", flush=True)
    t = pd.DataFrame(rows)
    n_target = sum(1 for n in carbons if n in t_rt and np.isfinite(RI.ladder_ri("fame", n))) * len(t)
    print(f"{a.label}\tTOTAL\tfound {t['found'].sum()}\tright {t['right'].sum()}\twrong {t['wrong'].sum()}\t"
          f"missed {t['missed'].sum()}\tof {n_target} members", flush=True)


if __name__ == "__main__":
    main()

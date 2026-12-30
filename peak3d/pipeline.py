"""Pipeline stages behind the CLI: pick files (one worker per file), align, group, gap-fill, write.

Worker pools use the ``spawn`` start method: numba's thread pool is not fork-safe once the parent
has run a parallel kernel (the JIT warm-up), and forked children deadlock. Spawned workers load
the compiled kernels from the on-disk numba cache instead."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .align import AlignParams, AlignResult, FileAlignment, align_run, anchors_table, summary_table
from .features import COLUMNS, MZ_TEXT, build_features, precise_mz, write_features
from .estimate import (apply_scan_gains, estimate, parse_overrides, refit_after_gains, scan_gains, sigma_ppm,
                       variant_label)
from .gapfill import fill_file
from .grouping import chance_p, consensus, group_features, merge_complementary
from .splits import join_split_rows
from . import copies, rownet
from .isomers import clip_windows, proven_pairs, territories
from .compounds import cluster_compounds, group_iso_parent as _group_iso_parent, write_compounds
from .io import Cloud, load_cloud
from .ms2 import Collector, from_collected, save as save_ms2
from .pick import pick_cloud
from .tsv import write_tsv
from .warp import FitDiag, TableWarp

RESERVED = {"group_id", "mz", "rt", "rt_min", "rt_max", "n_detected", "n_filled", "mz_ppm_spread", "rt_sd",
            "iso_offset", "charge", "compound_id", "role", "neutral_mass", "is_base", "n_members"}


def log(msg):
    print(f"[peak3d] {msg}", flush=True)


# ------------------------------------------------------------------ picking ----
BLAS_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def _limit_library_threads(threads: int) -> None:
    """worker processes are spawned after this and read it at import: each worker's numpy / scipy linear algebra
    gets its share of the cores, not every core of the node (8 workers x 8 BLAS threads spin against each other)"""
    for k in BLAS_ENV:
        os.environ[k] = str(threads)


def _warm_jit():
    from .synth import Peak, make_cloud
    cloud, _ = make_cloud([Peak(300.0, 0.5, 1e5, 0.05), Peak(400.0, 0.7, 5e4, 0.05, iso=(0.1,))],
                          n_scans=200, dt=0.005, floor=50.0, n_noise=2000, thresh=20.0)
    b = pick_cloud(cloud)
    build_features(cloud, b)
    # a file with saturation factors hands the kernels per-centroid arrays where this small cloud hands None: compile
    # those variants here too, once, not in every worker
    from dataclasses import replace
    Pw = replace(b.params, sat_lg_top=float(np.log10(cloud.inten.max())), sat_f=[2.0, 1.0, 1.0, 1.0])
    build_features(cloud, pick_cloud(cloud, Pw))
    # ... and the per-scan m/z shift (Params.scan_mz), on a cloud with ions that last the whole run
    from .estimate import scan_mz_shifts
    from . import kernels as _K
    c2, _ = make_cloud([Peak(100.0 + 90.0 * i, 0.5, 2e4, 1e4) for i in range(8)] + [Peak(455.0, 0.5, 5e6, 0.05)],
                       n_scans=200, dt=0.005, floor=50.0, n_noise=2000, thresh=20.0)
    sh = scan_mz_shifts(c2)
    if sh is not None:
        _K.apply_scan_shifts(c2.off, c2.mz, sh["a"], sh["b"], sh["m_lo"], sh["m_hi"])
    # the wide-view gates (Params.wide_background / plateau_edge) run only on candidates that pass the basin gates:
    # compile their kernel whether or not this small cloud has one
    from . import kernels as K
    one = lambda v: np.array([v], np.int64)
    K.wide_view(cloud.off, cloud.mz, cloud.inten, np.array([300.0]), np.array([1.5e-3]), np.array([4.5e-3]),
                one(100), one(95), one(105), one(5), one(15))
    K.persistent_view(cloud.off, cloud.mz, cloud.inten, cloud.rt, np.array([300.0]), np.array([1.5e-3]), one(100),
                      np.array([0.05]), 0.05, 0.0)
    from .gapfill import fill_file as _ff
    _ff(cloud, TableWarp.identity(cloud.rt), np.array([300.0]), np.array([0.5]), np.array([0.05]), 5.0)
    seen = rownet.Rows(1)
    seen.add(rownet.look(cloud, cloud.rt, [300.0], [0.5], 5.0, 0.05, [2e4]), [True],
             rownet.course(cloud, cloud.rt, [300.0], [0.5], [2e4], 5.0, 0.05))
    rownet.network(seen, rownet.load())
    # the halogen check runs in spawned workers too: its kernels (window sums, the M-dropout scan with a floor, the
    # composition balance) once here; a full test and a vote-only one, and a fit with the halogen hypotheses
    from . import halogen as _H
    _H.test_groups(cloud, cloud.rt, np.array([300.0, 400.0]), np.array([0.5, 0.7]), np.array([0.45, 0.65]),
                   np.array([0.55, 0.75]), np.ones(2, np.int64), 5.0, 0.0, full=np.array([True, False]))
    _H.halogen_test(np.array([1.0, 0.11, 0.34, 0.03, 0.01, 0.0]), np.array([0.0, 1.0034, 1.9971, 3.0005, 4.0, 5.0]),
                    300.0, 1, 5.0, polarity="pos", quick=True)
    from .tsv import warm
    warm()


def _load_model(path):
    if path is None:
        return None
    with open(path, "rb") as fh:
        model = pickle.load(fh)
    if not hasattr(model, "predict_proba") or not hasattr(model, "feature_columns"):
        raise ValueError("re-scorer must expose predict_proba() and feature_columns")
    return model


def _apply_model(feats, model):
    X = feats[list(model.feature_columns)].values
    feats["score_model"] = model.predict_proba(X)[:, 1]
    feats["score"] = feats["score_model"]
    return feats


def _pick_one(job):
    path, features_dir, cache_dir, min_score, keep_rejected, polarity, threads, model_path, overrides, ms2_dir = job
    import numba
    numba.set_num_threads(max(1, int(threads)))
    t = {}
    tic = time.perf_counter()
    spectra = Collector()
    cloud = load_cloud(path, polarity, spectra)     # MS2 spectra come along in the same pass
    t["parse"] = time.perf_counter() - tic
    stem = cloud.name
    if spectra:
        save_ms2(from_collected(spectra, cloud.polarity), Path(ms2_dir) / f"{stem}.npz")
    tic = time.perf_counter()
    P = estimate(cloud, overrides=overrides)     # with scan_mz: the scans' m/z shifts are taken out of the cloud here
    t["estimate"] = time.perf_counter() - tic
    if P.scan_gain:
        # correct the scan-wide gain before anything else, then refit what it changes (floor, noise law) on the
        # corrected cloud; the cache holds the corrected cloud, so gap filling and alignment see the same intensities
        tic = time.perf_counter()
        g, g_sd, g_n = scan_gains(cloud, P)
        apply_scan_gains(cloud, g)
        P = refit_after_gains(cloud, P)
        P.gain_sd, P.n_gain_scans = g_sd, g_n
        t["scan_gain"] = time.perf_counter() - tic
    tic = time.perf_counter()
    cloud.save_npz(Path(cache_dir) / f"{stem}.npz")
    t["cache"] = time.perf_counter() - tic
    tic = time.perf_counter()
    b = pick_cloud(cloud, P)
    t.update({f"pick_{k}": v for k, v in b.timings.items()})
    t["pick"] = time.perf_counter() - tic
    tic = time.perf_counter()
    feats, rej = build_features(cloud, b, min_score, keep_rejected)
    model = _load_model(model_path)
    if model is not None:
        feats = _apply_model(feats, model)
        feats = feats[feats["score"] >= min_score].reset_index(drop=True)
    t["features"] = time.perf_counter() - tic
    write_features(feats, Path(features_dir) / f"{stem}.tsv")
    if rej is not None:
        write_tsv(rej, Path(features_dir) / f"{stem}.rejected.tsv", "%.6g", text_formats=MZ_TEXT)
    params = b.params.to_dict()
    params.update(n_scans=int(cloud.n_scans), n_centroids=int(cloud.n_points), polarity=cloud.polarity,
                  n_basins_initial=b.n_basins_initial, n_after_merge=b.n_after_merge,
                  n_candidates=int(len(b.basin_id)), n_features=int(len(feats)),
                  timings_s={k: round(float(v), 4) if isinstance(v, float) else v for k, v in t.items()},
                  peak3d_version=__version__)
    (Path(features_dir) / f"{stem}.params.json").write_text(json.dumps(params, indent=1))
    return dict(stem=stem, path=str(path), n_features=int(len(feats)), n_centroids=int(cloud.n_points),
                n_scans=int(cloud.n_scans), n_ms2=len(spectra), parse_s=round(t["parse"], 3), pick_s=round(t["pick"], 3),
                features_s=round(t["features"], 3))


def pick_files(files, output: Path, args, cache_dir: Path | None = None):
    output = Path(output)
    features_dir = output / "features"
    cache_dir = Path(cache_dir or getattr(args, "cache_dir", None) or output / ".cache")
    ms2_dir = output / "ms2"
    features_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ms2_dir.mkdir(parents=True, exist_ok=True)
    files = [Path(f) for f in files]
    stems = [f.stem for f in files]
    if len(set(stems)) != len(stems):
        raise ValueError("input file stems must be unique")
    for s in stems:
        if s in RESERVED:
            raise ValueError(f"file stem {s!r} collides with a reserved column name")
        (ms2_dir / f"{s}.npz").unlink(missing_ok=True)      # a re-run must not inherit an earlier run's spectra
    overrides = parse_overrides(getattr(args, "set", None))   # fail before any work on a bad --set
    n_workers = max(1, min(len(files), args.cores))
    threads = max(1, args.cores // n_workers)
    _limit_library_threads(threads)
    tic = time.perf_counter()
    _warm_jit()
    log(f"JIT warm-up {time.perf_counter() - tic:.1f} s; picking {len(files)} files with {n_workers} workers x {threads} threads")
    jobs = [(str(f), str(features_dir), str(cache_dir), args.min_score, args.keep_rejected, args.polarity, threads,
             str(args.model) if args.model else None, overrides, str(ms2_dir)) for f in files]
    tic = time.perf_counter()
    if n_workers == 1:
        results = [_pick_one(j) for j in jobs]
    else:
        with get_context("spawn").Pool(n_workers) as pool:
            results = pool.map(_pick_one, jobs, chunksize=1)
    man = pd.DataFrame(results)
    man.to_csv(features_dir / "manifest.tsv", sep="\t", index=False)
    log(f"picked {len(files)} files in {time.perf_counter() - tic:.1f} s: "
        f"{man['n_features'].sum()} features, median {man['pick_s'].median():.2f} s pick / {man['parse_s'].median():.2f} s parse per file")
    return results


# ------------------------------------------------------------------ align ----
def _read_features(features_dir: Path):
    feats = {}
    for f in sorted(Path(features_dir).glob("*.tsv")):
        if f.name == "manifest.tsv" or f.name.endswith(".rejected.tsv"):
            continue
        df = pd.read_csv(f, sep="\t")
        keep = list(COLUMNS)
        feats[f.stem] = df[keep] if all(c in df.columns for c in COLUMNS) else df
    return feats


def _scan_rt(cache_dir: Path, stem: str):
    with np.load(Path(cache_dir) / f"{stem}.npz", allow_pickle=False) as z:
        return z["rt"]


def _identity_result(feats, grids, dt_med, ppm):
    files = {s: FileAlignment(stem=s, warp=TableWarp.identity(grids[s]), role="none",
                              diag=FitDiag(flag="identity:disabled")) for s in feats}
    return AlignResult(files, None, True, ppm, 2 * dt_med, dt_med, float("nan"), 0, ["rt correction disabled"])


def _fill_one(job):
    stem, cache_dir, native, corr, g_mz, g_rt, g_half, ppm_tol, miss_idx, threads, noise_ref, h_ref, fwhm_scans, judged = job
    import numba
    numba.set_num_threads(max(1, int(threads)))
    cloud = Cloud.load_npz(Path(cache_dir) / f"{stem}.npz")
    warp = TableWarp(native, corr)
    h, a, c = fill_file(cloud, warp, g_mz, g_rt, g_half, ppm_tol, noise_ref, h_ref, fwhm_scans)
    seen = None                # what the network is shown of this file, in the same pass over it: rownet.py
    if judged is not None:
        j_mz, j_rt, j_ppm, j_width, j_height = judged
        seen = rownet.look(cloud, corr, *judged), rownet.course(cloud, corr, j_mz, j_rt, j_height, j_ppm, j_width)
    return stem, miss_idx, h, a, c, seen


def _halogen_one(job):
    stem, cache_dir, native, corr, g_mz, g_rt, g_lo, g_hi, g_z, ppm, idx, noise, slot = job
    from .halogen import test_groups
    cloud = Cloud.load_npz(Path(cache_dir) / f"{stem}.npz")
    code, best = test_groups(cloud, corr, g_mz, g_rt, g_lo, g_hi, g_z, ppm, noise, full=slot == 0)
    return idx, slot, code, best


def _halogen_columns(stems, cache_dir, res, cons, H, keep_g, g_iso, g_z, g_noise, ppm, cores, log):
    """possible_halogen (yes / maybe / no, empty = not tested) and halogen_pattern (the best hypothesis) per group:
    the MS1 isotope pattern of every kept monoisotopic group in the file where it is strongest (peak3d.halogen), and
    in its next strongest files: a group the strongest file does not call is still a halogen when most of its
    VOTE_FILES strongest files with a readable pattern call it (halogen.vote; the strongest file's own pattern can be
    spoiled, e.g. by an interference or a flat background trace). Returns (verdicts, best names, groups tested,
    groups called by the vote)."""
    from .halogen import VERDICTS, VOTE_FILES, vote
    G, N = H.shape
    code = np.zeros(G, np.uint8)
    best = np.array([""] * G, dtype=object)
    rows = np.flatnonzero(keep_g & (g_iso == 0) & (H.max(axis=1) > 0))
    if len(rows) == 0:
        return np.array([VERDICTS[c] for c in code], dtype=object), best, 0, 0
    nv = min(VOTE_FILES, N)
    Ht = H[rows]
    top = np.argpartition(-Ht, nv - 1, axis=1)[:, :nv] if nv < N else np.tile(np.arange(N), (len(rows), 1))
    ht = np.take_along_axis(Ht, top, axis=1)
    o = np.lexsort((top, -ht), axis=-1)              # strongest first; ties to the lower file index, like argmax
    top = np.take_along_axis(top, o, axis=1)
    has = np.take_along_axis(ht, o, axis=1) > 0
    r_i = np.repeat(np.arange(len(rows)), nv)[has.ravel()]
    slot = np.tile(np.arange(nv), len(rows))[has.ravel()]
    f_i = top.ravel()[has.ravel()]
    order = np.argsort(f_i, kind="stable")
    r_i, slot, f_i = r_i[order], slot[order], f_i[order]
    cut = np.flatnonzero(np.diff(f_i)) + 1
    jobs = []
    for a, b_ in zip(np.r_[0, cut], np.r_[cut, len(f_i)]):         # one job per file
        if b_ <= a:
            continue
        s = stems[int(f_i[a])]
        idx = rows[r_i[a:b_]]
        fa = res.files[s]
        native = np.interp(cons["rt"][idx], fa.warp.corr, fa.warp.native)
        own_mz = cons["mz"][idx] / (1.0 - fa.mz_offset_at(native) * 1e-6)    # on this file's own scale
        jobs.append((s, str(cache_dir), fa.warp.native, fa.warp.corr, own_mz, cons["rt"][idx], cons["rt_min"][idx],
                     cons["rt_max"][idx], g_z[idx], ppm, r_i[a:b_], g_noise[idx], slot[a:b_]))
    n_workers = max(1, min(len(jobs), cores))
    if n_workers == 1 or len(jobs) <= 1:
        out = [_halogen_one(j) for j in jobs]
    else:
        with get_context("spawn").Pool(n_workers) as pool:
            out = pool.map(_halogen_one, jobs, chunksize=1)
    C = np.zeros((len(rows), nv), np.uint8)
    B = np.full((len(rows), nv), "", dtype=object)
    for ri, sl, c, b in out:
        C[ri, sl] = c
        B[ri, sl] = b
    code[rows] = C[:, 0]
    best[rows] = B[:, 0]
    rescued = (C[:, 0] != 3) & vote(C)
    if rescued.any():
        first_yes = np.argmax(C[rescued] == 3, axis=1)              # the strongest file that shows the pattern
        code[rows[rescued]] = 3
        best[rows[rescued]] = B[rescued][np.arange(int(rescued.sum())), first_yes]
    return np.array([VERDICTS[c] for c in code], dtype=object), best, len(rows), int(rescued.sum())


def align_and_group(output: Path, cache_dir: Path, args, stage_times: dict | None = None):
    output = Path(output)
    cache_dir = Path(cache_dir)
    features_dir = output / "features"
    stage_times = stage_times if stage_times is not None else {}
    feats = _read_features(features_dir)
    if not feats:
        raise FileNotFoundError(f"no feature tables in {features_dir}")
    stems = list(feats)
    grids = {s: _scan_rt(cache_dir, s) for s in stems}
    dts = [float(np.median(np.diff(g))) if len(g) > 1 else 0.01 for g in grids.values()]
    dt_med = float(np.median(dts))
    dyn = not bool(getattr(args, "mz_static", False))       # --mz-static: one offset per file, no jump handling
    P = AlignParams(ppm=args.ppm, rt_tol_max=args.rt_tol_max, holdout=args.holdout, mz_dynamic=dyn,
                    mz_relaxed_second_mode=dyn, mz_step_curve=dyn, mz_fallback_ref=dyn, mz_probe_features=dyn)

    tic = time.perf_counter()
    if args.no_rt_correction:
        res = _identity_result(feats, grids, dt_med, args.ppm)
    else:
        res = align_run(feats, grids, P)
    stage_times["align_s"] = round(time.perf_counter() - tic, 3)
    for note in res.notes:
        log(note)
    log(f"alignment: medoid={res.medoid} iterations={res.n_iter_done} ppm_tol={res.ppm_tol:.2f} "
        f"rt_tol={60 * res.rt_tol:.2f} s pooled_mad={res.pooled_mad_s:.2f} s ({stage_times['align_s']} s)")

    # apply warps, write per-file correction tables
    rtc_dir = output / "rt_correction"
    rtc_dir.mkdir(exist_ok=True)
    for s in stems:
        fa = res.files[s]
        df = feats[s]
        df["rt_corr"] = fa.warp.forward(df["rt"].values)
        df["rt_min_corr"] = fa.warp.forward(df["rt_min"].values)
        df["rt_max_corr"] = fa.warp.forward(df["rt_max"].values)
        is_anchor = np.zeros(len(df), bool)
        is_anchor[fa.anchor_idx] = True
        df["is_anchor"] = is_anchor
        df["mz_corr"] = df["mz"].values * (1.0 - fa.mz_offset_at(df["rt"].values) * 1e-6)
        pd.DataFrame({"scan": np.arange(len(fa.warp.native)), "rt_native": fa.warp.native, "rt_corr": fa.warp.corr,
                      "mz_offset_ppm": fa.mz_offset_at(fa.warp.native)}) \
            .to_csv(rtc_dir / f"{s}.tsv", sep="\t", index=False, float_format="%.6f")
    summary_table(res).to_csv(rtc_dir / "summary.tsv", sep="\t", index=False, float_format="%.4g")
    anchors_table(res).to_csv(rtc_dir / "anchors.tsv", sep="\t", index=False, float_format="%.6g")
    if args.holdout:
        rows = [dict(file=s, **fa.holdout) for s, fa in res.files.items() if fa.holdout]
        (output / "qc").mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(output / "qc" / "holdout.tsv", sep="\t", index=False, float_format="%.4g")

    # grouping on the corrected axis. Tolerances: m/z per pair from each feature's own
    # intensity-dependent sigma (its file's error model); RT = the larger of 3x the anchor residual
    # MAD and half the study's median peak width (apexes of one compound in two files cannot be
    # further apart than that if the peaks overlap), floored at 2 scans, capped at --rt-tol-max.
    tic = time.perf_counter()
    parts = []
    fwhms = []
    fwhm_scans = {}
    for k, s in enumerate(stems):
        df = feats[s]
        pj = features_dir / f"{s}.params.json"
        fp = json.loads(pj.read_text()) if pj.exists() else {}
        a_, b_ = fp.get("sig_a", 0.5), fp.get("sig_b", 0.0)
        fwhm_scans[s] = float(fp.get("fwhm_scans", 0.0))
        if np.isfinite(fp.get("fwhm_med", np.nan)):
            fwhms.append(fp["fwhm_med"])
        parts.append(pd.DataFrame({"mz": df["mz_corr"].values, "rt": df["rt_corr"].values, "rt_min": df["rt_min_corr"].values,
                                   "rt_max": df["rt_max_corr"].values, "height": df["height"].values,
                                   "area": df["area"].values, "noise": df["noise"].values,
                                   "fwhm": df["fwhm"].values, "valley": 1.0 - df["persistence_rel"].values, "file": k, "row": np.arange(len(df)),
                                   "iso_offset": df["iso_offset"].values.astype(np.int64),
                                   "charge": df["charge"].values.astype(np.int64),
                                   "iso_parent": df["iso_parent"].values.astype(np.int64),
                                   "mz_native": df["mz"].values, "scan_lo": df["scan_min"].values.astype(np.int64),
                                   "scan_hi": df["scan_max"].values.astype(np.int64),
                                   "scan_apex": df["scan_apex"].values.astype(np.int64),
                                   # tables written before these columns existed: taken as clear peaks
                                   "ripple_ratio": (df["ripple_ratio"].values if "ripple_ratio" in df
                                                    else np.full(len(df), np.inf)),
                                   "far_level": df["far_level"].values if "far_level" in df else np.zeros(len(df)),
                                   "score": df["score"].values if "score" in df else np.ones(len(df)),
                                   "sat": (df["flags"].fillna("").astype(str).str.contains("saturated").values
                                           if "flags" in df else np.zeros(len(df), bool)),
                                   "persistent": (df["flags"].fillna("").astype(str).str.contains("persistent").values
                                                  if "flags" in df else np.zeros(len(df), bool)),
                                   "sig": sigma_ppm(a_, b_, np.maximum(df["height"].values, 1e-9),
                                                    fp.get("sat_lg_top", 0.0), fp.get("sat_f") or [])}))
    A = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    N = len(stems)
    fwhm_study = float(np.median(fwhms)) if fwhms else float("nan")
    rt_tol = res.rt_tol
    if np.isfinite(fwhm_study):
        rt_tol = float(np.clip(max(res.rt_tol, 0.5 * fwhm_study), 2 * dt_med, args.rt_tol_max))
    res.rt_tol = rt_tol
    offs = np.array([fa.mz_offset_ppm for fa in res.files.values()])
    log(f"grouping tolerances: rt >= {60 * rt_tol:.2f} s or half the narrower peak width (study FWHM {60 * fwhm_study:.2f} s), "
        f"m/z >= {res.ppm_tol:.1f} ppm per-pair sigma; per-file m/z offsets median {np.median(np.abs(offs)):.2f} ppm, max {np.abs(offs).max():.2f} ppm")
    gid, cons = group_features(A["mz"].values, A["rt"].values, A["rt_min"].values, A["rt_max"].values,
                               A["height"].values, A["file"].values, N, res.ppm_tol, rt_tol, sig=A["sig"].values)
    G0 = len(cons["mz"])
    if N > 1:
        # per-group sigma: that of its strongest member (the seed), via a height-weighted pick
        g_sig = np.zeros(G0)
        order_h = np.argsort(A["height"].values)           # ascending: the last write per group wins = strongest
        g_sig[gid[order_h]] = A["sig"].values[order_h]
        gid = merge_complementary(gid, cons, A["file"].values, N, res.ppm_tol, rt_tol, g_sig)
        cons = consensus(gid, A["mz"].values, A["rt"].values, A["rt_min"].values, A["rt_max"].values, A["height"].values)
    G = len(cons["mz"])
    log(f"complementary merge: {G0} -> {G} groups")
    # a peak the intensity of which dropped for a scan or two in a few files was picked there as two; the second piece
    # founded a row of its own, joined here to its compound's row (peak3d/splits.py). A keeps one pick per row and file
    # from here on, A_all every pick
    A_all = A
    gid_all = gid
    pieces = None        # m/z, RT and unflagged picks of the joined rows
    if N > 2:
        n_clear = np.bincount(gid[~A["persistent"].values.astype(bool)], minlength=G)

        def load(k):
            fa = res.files[stems[k]]
            own = lambda mz, rt: mz / (1.0 - fa.mz_offset_at(np.interp(rt, fa.warp.corr, fa.warp.native)) * 1e-6)
            return Cloud.load_npz(Path(cache_dir) / f"{stems[k]}.npz"), fa.warp.corr, own
        gid_all, whole, A_all, joined, split_rate = join_split_rows(gid, A, cons, res.ppm_tol, dt_med, N, load, args.cores)
        write_tsv(joined[["group_id", "mz", "rt", "rt_side", "n_a", "n_b", "both", "log_odds"]].rename(
            columns={"n_a": "n_detected", "n_b": "n_side", "both": "n_split"}), output / "joined_rows.tsv", "%.6g",
            text_formats=MZ_TEXT)
        if len(joined):
            side = joined["b"].to_numpy(np.int64)
            pieces = (cons["mz"][side], cons["rt"][side], n_clear[side])
            A, gid = A_all[whole].reset_index(drop=True), gid_all[whole]
            cons = consensus(gid, A["mz"].values, A["rt"].values, A["rt_min"].values, A["rt_max"].values, A["height"].values)
            G = len(cons["mz"])
        stage_times["n_rows_joined"] = int(len(joined))
        log(f"split peaks: {len(joined)} rows were pieces of another row's peak and joined to it ({int((~whole).sum())} "
            f"peaks split within a file, {100 * split_rate:.1f} % of the picks of such rows) -> {G} groups")
    A["gid"] = gid
    for k, s in enumerate(stems):                # the lists are written once, with group_kept, after the presence rule
        sel = A_all["file"].values == k
        g = np.empty(len(feats[s]), np.int64)
        g[A_all["row"].values[sel]] = gid_all[sel]
        feats[s]["group_id"] = g
    stage_times["group_s"] = round(time.perf_counter() - tic, 3)
    log(f"grouped {len(A)} features from {N} files into {G} groups ({stage_times['group_s']} s)")

    # isomer rows: groups at the same m/z that the table proves to be different compounds (picked as separate peaks in
    # the same injections, in a consistent order) gap-fill only from their own side of the midpoint between them, so a
    # missing isomer is not filled with its neighbour's peak (peak3d/isomers.py); other groups are filled as before
    iso_lo, iso_hi = np.full(G, -np.inf), np.full(G, np.inf)
    if N > 1 and not args.no_gap_fill and not getattr(args, "no_isomer_fill", False):
        tic = time.perf_counter()
        half_fill = np.maximum(res.rt_tol, 0.5 * (cons["rt_max"] - cons["rt_min"]))
        pairs = proven_pairs(gid, A["file"].values, A["rt"].values, cons["mz"], cons["rt"], half_fill, res.ppm_tol,
                             res.rt_tol, min_codetected=int(getattr(args, "isomer_min_codetected", 3)),
                             min_share=float(getattr(args, "isomer_min_share", 0.5)))
        iso_lo, iso_hi, iso_pos = territories(pairs, gid, A["file"].values, A["rt"].values, G)
        a_, b_ = pairs["a"].to_numpy(np.int64), pairs["b"].to_numpy(np.int64)
        write_tsv(pd.DataFrame({"group_a": a_, "group_b": b_, "mz": cons["mz"][a_], "rt_a": cons["rt"][a_],
                                "rt_b": cons["rt"][b_], "position_a": iso_pos[a_], "position_b": iso_pos[b_],
                                "boundary": 0.5 * (iso_pos[a_] + iso_pos[b_]), "n_codetected": pairs["n_codetected"].values,
                                "share_codetected": pairs["share"].values, "gap_s": pairs["gap_s"].values}),
                  output / "isomer_pairs.tsv", "%.6g", text_formats=MZ_TEXT)
        stage_times["isomer_s"] = round(time.perf_counter() - tic, 3)
        stage_times["isomer_pairs"] = int(len(pairs))
        log(f"isomer pairs: {len(pairs)} proven, {int(np.isfinite(iso_pos).sum())} groups gap-fill only from their own "
            f"side ({stage_times['isomer_s']} s)")

    # matrices
    H = np.zeros((G, N), np.float32)
    AR = np.zeros((G, N), np.float32)
    detected = np.zeros((G, N), bool)
    H[gid, A["file"].values] = A["height"].values
    AR[gid, A["file"].values] = A["area"].values
    detected[gid, A["file"].values] = True

    # gap filling, with confirmation: a missing cell whose smoothed EIC holds a real peak at the group's
    # position counts as presence of the group in that file; each file is read at the group m/z on its own
    # scale (the group m/z is on the corrected one, the cached centroids are not)
    n_filled = np.zeros(G, np.int64)
    confirmed = np.zeros((G, N), bool)
    p_real = np.full(G, np.nan)         # not judged: kept
    if not args.no_gap_fill and N > 0:
        tic = time.perf_counter()
        half = np.maximum(res.rt_tol, 0.5 * (cons["rt_max"] - cons["rt_min"]))
        fill_rt, half, _ = clip_windows(cons["rt"], half, iso_lo, iso_hi)     # isomer rows: their own side only
        # per group: reference height (strongest member) and that member's cell noise
        order_h = np.argsort(A["height"].values)
        g_h = np.zeros(G)
        g_noise = np.zeros(G)
        g_h[gid[order_h]] = A["height"].values[order_h]
        g_noise[gid[order_h]] = A["noise"].values[order_h]
        n_workers = max(1, min(N, args.cores))
        threads = max(1, args.cores // n_workers)
        # the rows are looked at by the network, next to the gap filling
        clear = np.bincount(gid[~A["persistent"].values.astype(bool)], minlength=G) > 0
        judged = np.flatnonzero(clear & (N >= rownet.MIN_FILES))
        if not np.isfinite(fwhm_study):
            judged = judged[:0]
        looked = rownet.Rows(len(judged))
        jobs = []
        for k, s in enumerate(stems):
            miss = np.flatnonzero(~detected[:, k])
            if len(miss) == 0 and len(judged) == 0:
                continue
            fa = res.files[s]
            show = None
            if len(judged):
                nat = np.interp(cons["rt"][judged], fa.warp.corr, fa.warp.native)
                show = (cons["mz"][judged] / (1.0 - fa.mz_offset_at(nat) * 1e-6), cons["rt"][judged], res.ppm_tol,
                        fwhm_study, g_h[judged])
            native = np.interp(fill_rt[miss], fa.warp.corr, fa.warp.native)
            own_mz = cons["mz"][miss] / (1.0 - fa.mz_offset_at(native) * 1e-6)    # on this file's own scale
            jobs.append((s, str(cache_dir), fa.warp.native, fa.warp.corr, own_mz, fill_rt[miss],
                         half[miss], res.ppm_tol, miss, threads, g_noise[miss], g_h[miss], fwhm_scans.get(s, 0.0), show))
        idx = {s: k for k, s in enumerate(stems)}

        def collect(s, miss, h, a, c, seen):
            k = idx[s]
            H[miss, k] = h
            AR[miss, k] = a
            confirmed[miss, k] = c > 0
            if seen is not None:
                looked.add(seen[0], detected[judged, k], seen[1])
        if n_workers == 1 or len(jobs) <= 1:
            for j in jobs:
                collect(*_fill_one(j))
        else:
            with get_context("spawn").Pool(n_workers) as pool:
                for r in pool.imap(_fill_one, jobs, chunksize=1):      # taken in as they come: the traces are large
                    collect(*r)
        n_filled = ((~detected) & (H > 0)).sum(axis=1)
        if len(judged):
            first = np.zeros(G, np.int64)
            first[gid[order_h]] = order_h           # each row's tallest pick
            first = first[judged]
            w = rownet.load()
            p_real[judged] = rownet.real(rownet.network(looked, w), A["ripple_ratio"].values[first],
                                         A["far_level"].values[first], A["score"].values[first],
                                         cons["n_detected"][judged], looked.course(), w)
            write_tsv(pd.DataFrame({"group_id": judged, "mz": cons["mz"][judged], "rt": cons["rt"][judged],
                                    "n_detected": cons["n_detected"][judged].astype(int), "p_real": p_real[judged]}),
                      output / "network_rows.tsv", "%.4g", text_formats=MZ_TEXT)
            del looked
        stage_times["gapfill_s"] = round(time.perf_counter() - tic, 3)
        log(f"gap-filled {int((~detected).sum())} cells in {len(jobs)} files, {int(confirmed.sum())} hold a confirmed peak "
            f"({stage_times['gapfill_s']} s)")
    n_confirmed = confirmed.sum(axis=1)
    # presence rule: a group must be detected or confirmed in >= min_presence files (capped at the file count)
    need = max(1, min(int(getattr(args, "min_presence", 2)), N))
    present = cons["n_detected"].astype(int) + n_confirmed
    keep_g = present >= need
    log(f"presence rule (>= {need} of {N} files, detected or confirmed): {int(keep_g.sum())} of {G} groups kept, "
        f"{int((~keep_g).sum())} dropped")
    # fluctuations of ions that are there all along: a group whose picks all carry the flag "persistent" (written with
    # persistent_mark) is dropped, and with --chance-p > 0 also one whose other picks meet no more often than the ion's
    # scattered picks do by chance. Then the groups in whose traces the network sees no peak (rownet.py), and last, among
    # what is left, the side peaks of very intense ions (copies.py): background rows would raise their chance level. A
    # group that stays keeps all its picks, flagged or not
    chance = float(getattr(args, "chance_p", 0.0) or 0.0)
    marked = A["persistent"].values.astype(bool)
    by_net = rownet.dropped(p_real, cons["n_detected"], N)
    if len(A):
        n_clear = np.bincount(gid[~marked], minlength=G)
        first, last = np.full(G, np.inf), np.full(G, -np.inf)          # the RT range of each group's unflagged picks
        np.minimum.at(first, gid[~marked], A["rt"].values[~marked])
        np.maximum.at(last, gid[~marked], A["rt"].values[~marked])
        p_ch = (chance_p(cons["mz"], cons["rt"], n_clear, N, res.ppm_tol, 2.0 * rt_tol,
                         np.where(n_clear > 0, last - first, 0.0), pieces)
                if chance > 0 else (n_clear == 0).astype(float))
        by_mark = keep_g & (n_clear == 0)
        by_chance = keep_g & ~by_mark & (p_ch > chance) & (chance > 0)
        by_net &= keep_g & ~by_mark & ~by_chance
        copy_of, n_copies, n_copies_chance = copies.copies(cons["mz"], cons["rt"], H,
                                                           keep_g & ~by_mark & ~by_chance & ~by_net, dt_med)
        by_copy = copy_of >= 0
        drop = by_mark | by_chance | by_net | by_copy
        if marked.any() or chance > 0 or drop.any():
            write_tsv(pd.DataFrame({"group_id": np.arange(G), "mz": cons["mz"], "rt": cons["rt"],
                                    "n_detected": cons["n_detected"].astype(int), "n_unflagged": n_clear,
                                    "p_chance": p_ch, "p_real": p_real,
                                    "reason": np.select([by_mark, by_chance, by_net], ["persistent", "chance", "network"],
                                                        "copy"),
                                    "copy_of": copy_of})[drop],
                      output / "background_groups.tsv", "%.4g", text_formats=MZ_TEXT)
        keep_g &= ~drop
        stage_times["n_groups_persistent"], stage_times["n_groups_chance"] = int(by_mark.sum()), int(by_chance.sum())
        stage_times["n_groups_network"], stage_times["n_groups_copy"] = int(by_net.sum()), int(by_copy.sum())
        log(f"background ions: {int(marked.sum())} of {len(A)} picks flagged persistent; {int(by_mark.sum())} groups hold only "
            f"those, {int(by_chance.sum())} recur no more than by chance (p > {chance:g}), "
            f"{int(by_net.sum())} of {int(np.isfinite(p_real).sum())} looked at show no peak, "
            f"{int(by_copy.sum())} are copies beside a much taller ion ({n_copies} found, {n_copies_chance:g} expected by "
            f"chance): dropped, {int(keep_g.sum())} groups kept")
    # group-level isotope labels: the members' majority iso_offset (0 = monoisotopic or unknown) and charge
    def _mode(values, n_levels):
        counts = np.bincount(gid * n_levels + np.clip(values, 0, n_levels - 1), minlength=G * n_levels).reshape(G, n_levels)
        return counts.argmax(axis=1)
    g_iso = _mode(A["iso_offset"].values, 4)
    g_z = _mode(A["charge"].values, 4)
    g_iso_parent = _group_iso_parent(A_all, gid_all, G, g_iso)

    # compound groups: adducts, in-source fragments, multimers and their isotopes of one compound
    comp = None
    if getattr(args, "compounds", False):
        tic = time.perf_counter()
        comp, comp_pairs, comp_info = cluster_compounds(
            cons, H, detected | confirmed, detected, A, stems, cache_dir, fwhm_scans, fwhm_study, dt_med, rt_tol,
            res.ppm_tol, g_iso, g_z, g_iso_parent, cores=args.cores, log=log,
            int_veto=getattr(args, "compound_veto", "auto"), shape_mode=getattr(args, "compound_shape", "weighted"),
            shape_files=getattr(args, "compound_shape_files", 0), cluster_mode=getattr(args, "compound_cluster", "star"))
        stage_times["compounds_s"] = round(time.perf_counter() - tic, 3)
        stage_times["compounds"] = {k: (v.item() if hasattr(v, "item") else v) for k, v in comp_info.items()}
        log(f"compounds: {comp_info['n_candidates']} co-eluting pairs, {comp_info['n_edges']} joined "
            f"(shape cut {comp_info['shape_cut']:.2f}, related {comp_info['shape_cut_related']:.2f}, "
            f"isotope pairs passing {comp_info.get('iso_pass_shape', float('nan')):.2f}; intensity veto "
            f"{'on' if comp_info['int_active'] else 'off'}) -> {comp_info['n_compounds']} compounds, "
            f"{comp_info['n_multi']} with several ions ({stage_times['compounds_s']} s)")
        precise_mz(comp_pairs.assign(mz_a=cons["mz"][comp_pairs["gid_a"].values], mz_b=cons["mz"][comp_pairs["gid_b"].values])) \
            .to_csv(output / "compound_pairs.tsv", sep="\t", index=False, float_format="%.4g")
        write_compounds(output / "compounds.tsv", comp, cons, keep_g)
    for k, s in enumerate(stems):
        feats[s]["group_kept"] = keep_g[feats[s]["group_id"].values]
        if comp is not None:
            feats[s]["compound_id"] = comp["compound_id"].values[feats[s]["group_id"].values]
            feats[s]["role"] = comp["role"].values[feats[s]["group_id"].values]
        write_features(feats[s], features_dir / f"{s}.tsv")

    # halogen check: the MS1 isotope pattern of every kept monoisotopic group, in its strongest files
    hal = np.array([""] * G, dtype=object)
    hal_best = np.array([""] * G, dtype=object)
    if not getattr(args, "no_halogen_test", False) and N > 0:
        tic = time.perf_counter()
        order_n = np.argsort(A["height"].values)
        g_noise = np.zeros(G)
        g_noise[gid[order_n]] = A["noise"].values[order_n]       # the strongest member's cell noise
        hal, hal_best, n_tested, n_voted = _halogen_columns(stems, cache_dir, res, cons, H, keep_g, g_iso, g_z,
                                                            g_noise, float(getattr(args, "ppm", 5.0)), args.cores, log)
        stage_times["halogen_s"] = round(time.perf_counter() - tic, 3)
        log(f"halogen check: {int((hal == 'yes').sum())} halogen patterns ({n_voted} from the strongest files' vote) and "
            f"{int((hal == 'maybe').sum())} possible among {n_tested} monoisotopic groups ({stage_times['halogen_s']} s)")
    # tables
    base = pd.DataFrame({"group_id": np.arange(G), "mz": cons["mz"], "rt": cons["rt"], "rt_min": cons["rt_min"],
                         "rt_max": cons["rt_max"], "n_detected": cons["n_detected"].astype(int),
                         "n_confirmed": n_confirmed.astype(int),
                         "n_filled": n_filled.astype(int), "mz_ppm_spread": cons["mz_ppm_spread"],
                         "rt_sd": cons["rt_sd"], "iso_offset": g_iso.astype(int), "charge": g_z.astype(int),
                         "possible_halogen": hal, "halogen_pattern": hal_best})
    if np.isfinite(p_real).any():       # the network's probability that the row is a peak; empty: not judged
        base["peak_probability"] = np.round(p_real, 4)
    if comp is not None:
        for c in ("compound_id", "role", "neutral_mass", "is_base", "n_members"):
            base[c] = comp[c].values
    # presence of every group (before the rule) in every file: 2 detected, 1 confirmed peak, 0 absent
    pres = np.where(detected, 2, np.where(confirmed, 1, 0)).astype(np.int8)
    write_tsv(pd.concat([base[["group_id", "mz", "rt", "n_detected", "n_confirmed"]], pd.DataFrame(pres, columns=stems)],
                        axis=1), output / "presence_mask.tsv", text_formats=MZ_TEXT)
    main_is_height = getattr(args, "quant", "height") == "height"
    main = pd.concat([base, pd.DataFrame(H if main_is_height else AR, columns=stems)], axis=1)[keep_g]
    other = pd.concat([base, pd.DataFrame(AR if main_is_height else H, columns=stems)], axis=1)[keep_g]
    write_tsv(main, output / "aligned_feature_table.tsv", "%.6g", text_formats=MZ_TEXT)
    write_tsv(other, output / ("aligned_feature_area.tsv" if main_is_height else "aligned_feature_height.tsv"), "%.6g",
              text_formats=MZ_TEXT)
    write_tsv(pd.concat([base[["group_id"]], pd.DataFrame((~detected).astype(np.int8), columns=stems)], axis=1)[keep_g],
              output / "filled_mask.tsv")
    # saturated: the peak detected in that file has a scan where the file's centroids are distorted by detector
    # saturation (the "saturated" flag of its features table): its height and area are too low
    saturated = np.zeros((G, N), bool)
    if N > 0 and "sat" in A:
        m = A["sat"].values.astype(bool)
        saturated[gid[m], A["file"].values[m]] = True
    write_tsv(pd.concat([base[["group_id"]], pd.DataFrame(saturated.astype(np.int8), columns=stems)], axis=1)[keep_g],
              output / "saturated_mask.tsv")
    stage_times["n_saturated_cells"] = int(saturated[keep_g].sum())
    stage_times["n_groups_all"] = int(G)
    stage_times["n_groups_kept"] = int(keep_g.sum())
    return res, cons, stage_times


def _write_params(output: Path, args, res: AlignResult | None, stage_times: dict, files, extra=None):
    import numba
    import scipy
    p = dict(peak3d_version=__version__, numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__,
             pandas=pd.__version__, command=" ".join(sys.argv), options={k: (str(v) if isinstance(v, Path) else v)
                                                                            for k, v in vars(args).items() if k != "cmd"},
             input_files=[str(f) for f in files], stage_times_s=stage_times)
    if hasattr(args, "set"):    # process / pick: the picker variant behind these tables
        p["variant"] = variant_label(parse_overrides(args.set))
    else:                       # align regroups tables picked earlier: keep the variant that picked them
        try:
            old = json.loads((output / "params.json").read_text()).get("variant")
        except (OSError, ValueError):
            old = None
        if old:
            p["variant"] = old
    if res is not None:
        p.update(alignment=("skipped (single file)" if res.skipped and len(res.files) == 1 else
                            ("disabled" if args.no_rt_correction else "ok")),
                 medoid=res.medoid, n_iterations=res.n_iter_done, ppm_tol=res.ppm_tol, rt_tol_min=res.rt_tol,
                 pooled_anchor_mad_s=res.pooled_mad_s, notes=res.notes)
    if extra:
        p.update(extra)
    (output / "params.json").write_text(json.dumps(p, indent=1, default=str))


def _write_report(output: Path, cache_dir: Path, args):
    """report.html next to the tables, while the cache (chromatograms) still exists; never fails the run"""
    if getattr(args, "no_report", False):
        return
    tic = time.perf_counter()
    try:
        from .web.report import write_report
        log("writing report.html")
        path = write_report(output, cache_dir)
        log(f"report: {path} ({path.stat().st_size / 1e6:.1f} MB, {time.perf_counter() - tic:.1f} s)")
    except Exception as e:
        log(f"report skipped: {e!r}")


def check_library(args):
    """fail before any work when --library names a file that is not there"""
    libs = getattr(args, "library", None) or []
    for lib in [libs] if isinstance(libs, (str, Path)) else libs:
        if not Path(lib).expanduser().is_file():
            sys.exit(f"--library: no such file: {lib}")


def ms2_and_identify(output: Path, args, stage: dict) -> None:
    """MS2 spectra -> features (when the files had any), then the identity search when --library is given;
    neither fails a finished run. Called after the groups were (re)built, so the group ids of an earlier search and
    of the user's annotations no longer hold: the user's annotations are set aside, an earlier search without a
    library to repeat it is removed"""
    from .annotations import retire
    retire(output, keep_search=bool(getattr(args, "library", None)))
    tic = time.perf_counter()
    try:
        from .ms2 import map_to_groups
        map_to_groups(output, workers=max(1, int(getattr(args, "cores", 1) or 1)),
                      denoise=getattr(args, "denoise", "search") == "t0")
    except Exception as e:
        log(f"ms2 mapping skipped: {e!r}")
    stage["ms2_s"] = round(time.perf_counter() - tic, 3)
    if getattr(args, "library", None):
        tic = time.perf_counter()
        try:
            from .library import FRAGMENT_PPM, identify
            identify(output, args.library, args.similarity, args.precursor_ppm, args.fragment_tol, args.min_similarity,
                     workers=max(1, int(getattr(args, "cores", 1) or 1)), denoise=getattr(args, "denoise", "search"),
                     fragment_ppm=getattr(args, "fragment_ppm", FRAGMENT_PPM))
        except Exception as e:
            log(f"identify failed: {e!r}")
        stage["identify_s"] = round(time.perf_counter() - tic, 3)


def _reidentify(output: Path, stage: dict, cores: int = 1) -> None:
    """after a regroup the group ids change: repeat the last identity search with its own settings, or drop it"""
    path = output / "identifications.json"
    if not path.exists():
        return
    try:
        s = json.loads(path.read_text())
        libs = [d["path"] for d in s["libraries"]] if s.get("libraries") else [s["library"]]
        for lib in libs:
            if not Path(lib).is_file():
                raise FileNotFoundError(lib)
        args = argparse.Namespace(library=libs, similarity=s["method"], precursor_ppm=s["precursor_ppm"],
                                  fragment_tol=s["fragment_tol"], fragment_ppm=float(s.get("fragment_ppm") or 0.0),
                                  min_similarity=s["min_score"], cores=cores,
                                  denoise=s.get("denoise_mode") or ("t0" if s.get("denoise") else "off"))
    except (OSError, ValueError, KeyError, TypeError) as e:
        from .annotations import retire
        retire(output, keep_search=False)
        log(f"identifications removed (groups changed, library not available: {e!r})")
        return
    ms2_and_identify(output, args, stage)


def stamp_notes(output: Path) -> None:
    """before the tables of an earlier run in this folder are replaced: note where the user's annotated features are, so
    they can be found again in the new tables (carry.py). Never fails the run"""
    from .carry import stamp
    try:
        stamp(output)
    except Exception as e:
        log(f"the positions of your annotated features could not be saved, so they cannot be imported later: {e!r}")


def process(files, args, raw_files: dict | None = None):
    """the full run on these mzML files; raw_files: {stem: .raw path} of the ones converted from Thermo .raw files
    (recorded in params.json)"""
    check_library(args)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else output / ".cache"
    stage = {}
    stamp_notes(output)
    tic = time.perf_counter()
    results = pick_files(files, output, args, cache_dir)
    stage["pick_s"] = round(time.perf_counter() - tic, 3)
    res, cons, stage = align_and_group(output, cache_dir, args, stage)
    tic = time.perf_counter()
    try:
        from . import qc
        qc.write_qc(output, res, cons)
    except Exception as e:  # QC plots never fail the run
        log(f"qc plots skipped: {e!r}")
    stage["qc_s"] = round(time.perf_counter() - tic, 3)
    ms2_and_identify(output, args, stage)
    extra = dict(n_files=len(files), n_features_total=int(sum(r["n_features"] for r in results)))
    if raw_files:
        extra["raw_files"] = raw_files
    _write_params(output, args, res, stage, files, extra=extra)
    _write_report(output, cache_dir, args)
    if getattr(args, "no_keep_cache", False) and cache_dir == output / ".cache":
        shutil.rmtree(cache_dir, ignore_errors=True)


def align_existing(args):
    output = Path(args.output)
    cache_dir = Path(args.cache_dir) if args.cache_dir else output / ".cache"
    if not cache_dir.exists():
        sys.exit(f"cache directory {cache_dir} not found (process keeps it unless run with --no-keep-cache)")
    stage = {}
    stamp_notes(output)
    res, cons, stage = align_and_group(output, cache_dir, args, stage)
    try:
        from . import qc
        qc.write_qc(output, res, cons)
    except Exception as e:
        log(f"qc plots skipped: {e!r}")
    files = sorted(str(p) for p in (output / "features").glob("*.tsv") if not p.name.endswith("rejected.tsv")
                   and p.name != "manifest.tsv")
    if (output / "identifications.json").exists():
        _reidentify(output, stage, args.cores)
    else:
        ms2_and_identify(output, args, stage)
    _write_params(output, args, res, stage, files)
    _write_report(output, cache_dir, args)

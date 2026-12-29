import numpy as np
import pandas as pd
import pytest

from peak3d.align import AlignParams, align_run, anchors_table, summary_table
from peak3d.warp import coarse_mz_offset

T = 5.0
DT = 0.005
GRID = np.arange(0.0, T + DT / 2, DT)
COLS = ["feature_id", "mz", "rt", "rt_min", "rt_max", "height", "score", "snr", "n_scans", "mz_sd_ppm",
        "iso_offset", "iso_parent"]
# the m/z settings before 2026-10-31, one offset per file (AlignParams() now has every m/z option on)
STATIC = dict(mz_dynamic=False, mz_relaxed_second_mode=False, mz_step_curve=False, mz_fallback_ref=False,
              mz_probe_features=False)


def _truth(n=600, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"mz": np.sort(rng.uniform(100, 900, n)), "rt": rng.uniform(0.3, T - 0.3, n),
                         "height": 10 ** rng.uniform(4, 7, n)})


def _file(truth, warp_fn, presence=1.0, noise=0.2 * DT, n_decoy=0, seed=0):
    rng = np.random.default_rng(seed)
    keep = rng.random(len(truth)) < presence
    t = truth[keep].reset_index(drop=True)
    rt = warp_fn(t["rt"].values) + noise * rng.standard_normal(len(t))
    df = pd.DataFrame({"mz": t["mz"].values * (1 + 1e-6 * 0.3 * rng.standard_normal(len(t))), "rt": rt,
                       "height": t["height"].values * np.exp(0.2 * rng.standard_normal(len(t)))})
    if n_decoy:
        df = pd.concat([df, pd.DataFrame({"mz": rng.uniform(100, 900, n_decoy), "rt": rng.uniform(0, T, n_decoy),
                                          "height": 10 ** rng.uniform(4, 6, n_decoy)})], ignore_index=True)
    df["rt_min"] = df["rt"] - 0.03
    df["rt_max"] = df["rt"] + 0.03
    df["score"] = 0.9
    df["snr"] = 50.0
    df["n_scans"] = 12
    df["mz_sd_ppm"] = 0.4
    df["iso_offset"] = 0
    df["iso_parent"] = -1
    df["feature_id"] = np.arange(len(df))
    return df[COLS]


def _warps():
    return {"a": lambda t: t,
            "b": lambda t: t + 0.05 + 0.01 * t,
            # 4.8 s sinusoidal drift: ~3x the curvature measured on HZV029/LI2018; the warp is
            # piecewise-cubic between knots ~0.2 min apart, so far stronger curvature would show
            # interpolation error above half a scan
            "c": lambda t: t - 0.03 + 0.08 * np.sin(2 * np.pi * t / T)}


def test_three_files_align_to_medoid_axis_and_converge():
    truth = _truth()
    W = _warps()
    feats = {k: _file(truth, W[k], n_decoy=100, seed=i) for i, k in enumerate(W)}
    grids = {k: GRID for k in W}
    res = align_run(feats, grids, AlignParams())
    assert not res.skipped and res.medoid in W
    # every file's corrected RT of a truth feature agrees with the medoid's native RT
    med = res.medoid
    inside = (truth["rt"] > 0.6) & (truth["rt"] < T - 0.6)
    for k in W:
        if k == med:
            continue
        fa = res.files[k]
        assert fa.diag.flag == "ok", fa.diag.flag
        rt_native = W[k](truth["rt"].values[inside])
        corr = fa.warp.forward(rt_native)
        target = W[med](truth["rt"].values[inside])
        # within one scan: the test drift (4.8 s amplitude, up to 6 s/min) is far steeper than any
        # measured drift (< 1 s/min), and knots ~0.4 min apart leave ~0.3 s of interpolation error on it
        assert np.median(np.abs(corr - target)) < DT
        assert np.all(np.diff(fa.warp.corr) > 0)
    s = summary_table(res)
    assert set(s["role"]) == {"medoid", "other"}
    o = s[s["role"] == "other"]
    assert (o["mad_after_s"] <= o["mad_before_s"] + 1e-9).all()
    a = anchors_table(res)
    assert len(a) > 100 and a["is_inlier"].mean() > 0.7
    assert res.rt_tol >= 2 * DT - 1e-9


def test_heterogeneous_presence_still_aligns_all_files():
    truth = _truth()
    W = _warps()
    feats = {"a": _file(truth, W["a"], seed=1), "b": _file(truth, W["b"], seed=2),
             "c": _file(truth[truth["mz"] > 500], W["c"], seed=3)}   # half the anchors absent
    res = align_run(feats, {k: GRID for k in feats}, AlignParams())
    for k, fa in res.files.items():
        assert fa.role == "medoid" or fa.diag.flag == "ok"


def test_file_with_few_anchors_gets_global_shift_not_dropped():
    truth = _truth()
    W = _warps()
    feats = {"a": _file(truth, W["a"], seed=1), "b": _file(truth, W["b"], seed=2),
             "c": _file(truth.iloc[:6], W["b"], seed=3)}
    res = align_run(feats, {k: GRID for k in feats}, AlignParams())
    fa = res.files["c"]
    assert "anchor_poor" in fa.flags
    assert fa.diag.flag.startswith(("global_shift", "identity"))
    assert len(summary_table(res)) == 3


def test_single_and_two_files():
    truth = _truth()
    W = _warps()
    one = align_run({"a": _file(truth, W["a"])}, {"a": GRID}, AlignParams())
    assert one.skipped and one.files["a"].warp.is_identity and one.medoid is None
    two = align_run({"a": _file(truth, W["a"]), "b": _file(truth, W["b"], seed=2)}, {"a": GRID, "b": GRID})
    assert not two.skipped
    other = [k for k in two.files if k != two.medoid][0]
    assert two.files[other].diag.flag == "ok"


def test_holdout_reports_generalisation():
    truth = _truth()
    W = _warps()
    feats = {k: _file(truth, W[k], seed=i) for i, k in enumerate(W)}
    res = align_run(feats, {k: GRID for k in W}, AlignParams(holdout=True))
    for k, fa in res.files.items():
        if k == res.medoid:
            continue
        assert fa.holdout is not None
        assert fa.holdout["mad_out_s"] < 1.5 * max(fa.holdout["mad_in_s"], 60 * 0.1 * DT)
        assert fa.holdout["mad_out_s"] < fa.holdout["mad_none_s"]


def test_per_file_mz_offset_is_recovered():
    truth = _truth()
    W = _warps()
    feats = {k: _file(truth, W[k], seed=i) for i, k in enumerate(W)}
    feats["b"]["mz"] = feats["b"]["mz"] * (1 + 4e-6)          # file b reads 4 ppm high
    res = align_run(feats, {k: GRID for k in W}, AlignParams())
    offs = {k: fa.mz_offset_ppm for k, fa in res.files.items()}
    rel = offs["b"] - offs["a"]
    assert abs(rel - 4.0) < 0.6, offs
    assert abs(offs["c"] - offs["a"]) < 0.6, offs
    s = summary_table(res)
    assert "mz_offset_ppm" in s.columns


def test_coarse_mz_offset_finds_the_mode_and_rejects_chance():
    rng = np.random.default_rng(3)
    mz_t, rt_t = np.sort(rng.uniform(100, 900, 300)), rng.uniform(0.3, T - 0.3, 300)
    mz_f = mz_t * (1 + 1e-6 * (12.0 + 0.5 * rng.standard_normal(300)))
    modes, bg = coarse_mz_offset(mz_f, rt_t + 0.02, mz_t, rt_t, 50.0, 0.5)
    (off, sup, _), rest = modes[0], modes[1:]
    assert abs(off - 12.0) < 0.2 and sup >= 250 and sup > 20 * bg and all(n < 5 for _, n, _ in rest)
    # unrelated anchors: whatever mode there is does not stand out from the chance pairs
    mz_r, rt_r = np.sort(rng.uniform(100, 900, 300)), rng.uniform(0.3, T - 0.3, 300)
    modes, bg = coarse_mz_offset(mz_r, rt_r, mz_t, rt_t, 50.0, 0.5)
    assert modes[0][1] < max(10, 4 * bg)


@pytest.mark.parametrize("shift", [0.0, 2.0])
def test_file_with_two_mz_scales_takes_the_mode_nearer_the_study(shift):
    # calibration that jumps mid-run (23 PR002464 ST004502 files: 0 ppm early, -22 ppm late): one offset cannot fit
    # both parts; the file takes the mode that agrees with the other files (as the fine step alone did before), also
    # when the whole file is off as well (its early part then sits at +shift, not at 0), and is flagged
    truth = _truth()
    W = _warps()
    feats = {k: _file(truth, W[k], seed=i) for i, k in enumerate(W)}
    late = feats["c"]["rt"].values > 2.0
    feats["c"].loc[late, "mz"] = feats["c"]["mz"].values[late] * (1 - 22e-6)
    feats["c"]["mz"] = feats["c"]["mz"] * (1 + shift * 1e-6)
    res = align_run(feats, {k: GRID for k in W}, AlignParams(**STATIC))
    fc = res.files["c"]
    assert "two_mz_modes" in fc.flag
    assert abs(fc.mz_offset_ppm - res.files["a"].mz_offset_ppm - shift) < 0.5, fc.mz_offset_ppm


def test_file_without_a_mode_takes_the_study_scale():
    # the reference (most anchors) is a shifted file, and one file has no credible mode (its features are unrelated):
    # it must take the study's scale, not the reference's
    truth = _truth()
    W = dict(_warps(), d=lambda t: t)
    feats = {k: _file(truth, W[k], presence=1.0 if k == "c" else 0.4, seed=i) for i, k in enumerate("abc")}
    feats["c"]["mz"] = feats["c"]["mz"] * (1 + 10e-6)
    feats["d"] = _file(_truth(seed=9), W["d"], presence=0.5, seed=7)
    res = align_run(feats, {k: GRID for k in "abcd"}, AlignParams(**STATIC))
    assert res.files["c"].n_anchors > max(res.files[k].n_anchors for k in "abd")      # c is the reference
    off = {k: fa.mz_coarse_ppm for k, fa in res.files.items()}
    assert "no_mz_mode" in res.files["d"].flag and abs(off["d"] - off["a"]) < 0.5, off
    assert abs(off["c"] - off["a"] - 10.0) < 0.3, off


def test_dynamic_mz_offset_follows_a_jump_and_a_drift():
    # c's calibration jumps -22 ppm at 2 min (as in 23 PR002464 ST004502 files); b drifts from 0 to +8 ppm over the
    # run: as curves over RT both are followed, and c keeps the anchors of both parts
    truth = _truth()
    W = _warps()
    grids = {k: GRID for k in W}
    res0 = align_run({k: _file(truth, W[k], seed=i) for i, k in enumerate(W)}, grids, AlignParams(mz_dynamic=True))
    feats = {k: _file(truth, W[k], seed=i) for i, k in enumerate(W)}
    late = feats["c"]["rt"].values > 2.0
    feats["c"].loc[late, "mz"] = feats["c"]["mz"].values[late] * (1 - 22e-6)
    feats["b"]["mz"] = feats["b"]["mz"] * (1 + 8e-6 * feats["b"]["rt"].values / T)
    res = align_run(feats, grids, AlignParams(mz_dynamic=True))
    t = np.array([0.8, 1.5, 3.0, 4.2])                                       # native times, away from the jump
    rel = {k: res.files[k].mz_offset_at(t) - res.files["a"].mz_offset_at(t) for k in "bc"}
    assert np.all(np.abs(rel["c"] - np.where(t > 2.0, -22.0, 0.0)) < 1.0), rel
    assert np.all(np.abs(rel["b"] - 8.0 * t / T) < 1.0), rel
    assert res.files["c"].diag.n >= 0.9 * res0.files["c"].diag.n
    # the same jump with one offset per file: only one part is matched
    stat = align_run({k: f.copy() for k, f in feats.items()}, grids, AlignParams(**STATIC))
    assert stat.files["c"].diag.n < 0.8 * res0.files["c"].diag.n


def test_dynamic_mz_offset_keeps_the_study_scale_when_the_reference_jumps():
    # the file with the most anchors (the coarse search's reference) is the one whose calibration jumps: the other
    # files must stay flat at the study's scale, and only the jumping file gets the step
    truth = _truth()
    W = _warps()
    feats = {k: _file(truth, W[k], presence=1.0 if k == "b" else 0.5, seed=i) for i, k in enumerate(W)}
    late = feats["b"]["rt"].values > 2.0
    feats["b"].loc[late, "mz"] = feats["b"]["mz"].values[late] * (1 - 10e-6)
    res = align_run(feats, {k: GRID for k in W}, AlignParams(mz_dynamic=True))
    assert res.files["b"].n_anchors > max(res.files[k].n_anchors for k in "ac")
    t = np.array([1.0, 3.5])
    for k in "ac":
        assert np.all(np.abs(res.files[k].mz_offset_at(t)) < 1.0), (k, res.files[k].mz_offset_at(t))
    assert np.all(np.abs(res.files["b"].mz_offset_at(t) - [0.0, -10.0]) < 1.0), res.files["b"].mz_offset_at(t)


def test_relaxed_second_mode_keeps_a_short_part_before_a_jump():
    # as two PR002464 ST004502 injections: c shares few compounds with the others (most of its anchors are its own),
    # and its calibration jumps -22 ppm early in the run, so the part before the jump holds more than 10 anchor pairs
    # but fewer than 10 % of the anchors: the default rule drops that mode, the relaxed one keeps it, and the dynamic
    # offset then follows both parts
    truth = _truth()
    W = _warps()
    feats = {k: _file(truth, W[k], seed=i) for i, k in enumerate("ab")}
    own = _file(_truth(400, seed=9), W["c"], seed=5)
    feats["c"] = pd.concat([_file(truth, W["c"], presence=0.25, seed=2), own], ignore_index=True)
    feats["c"]["feature_id"] = np.arange(len(feats["c"]))
    late = feats["c"]["rt"].values > 1.4
    feats["c"].loc[late, "mz"] = feats["c"]["mz"].values[late] * (1 - 22e-6)
    grids = {k: GRID for k in W}
    assert "two_mz_modes" not in align_run({k: f.copy() for k, f in feats.items()}, grids, AlignParams(**STATIC)).files["c"].flag
    res = align_run({k: f.copy() for k, f in feats.items()}, grids,
                    AlignParams(**{**STATIC, "mz_dynamic": True, "mz_relaxed_second_mode": True}))
    assert "two_mz_modes" in res.files["c"].flag
    t = np.array([0.8, 3.0, 4.2])
    rel = res.files["c"].mz_offset_at(t) - res.files["a"].mz_offset_at(t)
    assert np.all(np.abs(rel - np.where(t > 1.4, -22.0, 0.0)) < 1.0), rel


def _short_part_before_jump():
    truth = _truth()
    W = _warps()
    feats = {k: _file(truth, W[k], seed=i) for i, k in enumerate("ab")}
    feats["c"] = pd.concat([_file(truth, W["c"], presence=0.35, seed=2), _file(_truth(seed=9), W["c"], seed=5)],
                           ignore_index=True)
    feats["c"]["feature_id"] = np.arange(len(feats["c"]))
    late = feats["c"]["rt"].values > 1.4
    feats["c"].loc[late, "mz"] = feats["c"]["mz"].values[late] * (1 - 22e-6)
    return feats, {k: GRID for k in W}


def test_step_curve_jumps_where_the_calibration_does():
    # as in the two vial-6 injections: no shared compound elutes for a while around the jump (1.2-1.8 min here, the
    # jump at 1.4), so the running median of the anchor pairs is interpolated across that gap and features there are
    # corrected by part of the step; the step curve puts the whole jump in the gap's middle
    feats, grids = _short_part_before_jump()
    c = feats["c"]
    n_own = len(_file(_truth(seed=9), _warps()["c"], seed=5))          # c's own compounds come after the shared ones
    shared = np.arange(len(c)) < len(c) - n_own
    feats["c"] = c[~(shared & (c["rt"].values > 1.2) & (c["rt"].values < 1.8))].reset_index(drop=True)
    feats["c"]["feature_id"] = np.arange(len(feats["c"]))
    t = np.array([1.1, 1.65, 1.9, 3.0])
    want = np.where(t > 1.4, -22.0, 0.0)
    res = align_run({k: f.copy() for k, f in feats.items()}, grids,
                    AlignParams(mz_dynamic=True, mz_relaxed_second_mode=True, mz_step_curve=True))
    rel = res.files["c"].mz_offset_at(t) - res.files["a"].mz_offset_at(t)
    assert np.all(np.abs(rel - want) < 1.0), rel
    ramp = align_run({k: f.copy() for k, f in feats.items()}, grids,
                     AlignParams(**{**STATIC, "mz_dynamic": True, "mz_relaxed_second_mode": True}))
    rel0 = ramp.files["c"].mz_offset_at(t) - ramp.files["a"].mz_offset_at(t)
    assert abs(rel0[1] - want[1]) > 3.0, rel0                          # the ramp the step replaces


@pytest.mark.parametrize("dynamic", [False, True])
def test_fallback_reference_gives_a_file_without_partners_its_offset(dynamic):
    # c shares no compound with the reference a (as a U-13C-only sample against a 12C one) but shares many with b,
    # which is on the study's scale: by default c has no mode and keeps the study's scale; with the fallback it is
    # measured against b and takes its true offset, +12 ppm (static), or 0 then -22 ppm after 3 min (dynamic)
    truth, other = _truth(), _truth(seed=9)
    W = _warps()
    feats = {"a": _file(truth, W["a"], n_decoy=200, seed=0),
             "b": pd.concat([_file(truth, W["b"], presence=0.4, seed=1), _file(other, W["b"], presence=0.4, seed=3)],
                            ignore_index=True),
             "c": _file(other, W["c"], presence=0.8, seed=2)}
    feats["b"]["feature_id"] = np.arange(len(feats["b"]))
    if dynamic:
        late = feats["c"]["rt"].values > 3.0
        feats["c"].loc[late, "mz"] = feats["c"]["mz"].values[late] * (1 - 22e-6)
    else:
        feats["c"]["mz"] = feats["c"]["mz"] * (1 + 12e-6)
    grids = {k: GRID for k in W}
    P = {**STATIC, "mz_dynamic": dynamic, "mz_relaxed_second_mode": True, "mz_step_curve": dynamic}
    t = np.array([1.0, 2.0, 4.0])
    want = np.where(t > 3.0, -22.0, 0.0) if dynamic else np.full(3, 12.0)
    base = align_run({k: f.copy() for k, f in feats.items()}, grids, AlignParams(**P))
    assert base.files["a"].n_anchors > max(base.files[k].n_anchors for k in "bc")      # a is the reference
    assert "no_mz_mode" in base.files["c"].flag
    res = align_run({k: f.copy() for k, f in feats.items()}, grids, AlignParams(**{**P, "mz_fallback_ref": True}))
    assert "mz_mode_via_other_file" in res.files["c"].flag
    rel = res.files["c"].mz_offset_at(t) - res.files["a"].mz_offset_at(t)
    assert np.all(np.abs(rel - want) < 1.0), rel


def test_probe_features_find_a_short_part_at_the_start():
    # as PR002464 ST004500 4_019_08: the calibration is right for the first stretch of the run and -22 ppm after it
    # (0.7 min of 5 here); that stretch holds too few anchor pairs for a second mode (< 25 % of the first), so the
    # anchors give one offset for the whole run; the probe features find the stretch and the step
    truth = _truth()
    W = _warps()
    feats = {k: _file(truth, W[k], seed=i) for i, k in enumerate(W)}
    late = feats["c"]["rt"].values > 0.7
    feats["c"].loc[late, "mz"] = feats["c"]["mz"].values[late] * (1 - 22e-6)
    grids = {k: GRID for k in W}
    P = {**STATIC, "mz_dynamic": True, "mz_relaxed_second_mode": True, "mz_step_curve": True, "mz_fallback_ref": True}
    t = np.array([0.45, 1.5, 3.5])
    want = np.where(t > 0.7, -22.0, 0.0)
    base = align_run({k: f.copy() for k, f in feats.items()}, grids, AlignParams(**P))
    rel0 = base.files["c"].mz_offset_at(t) - base.files["a"].mz_offset_at(t)
    assert abs(rel0[0] + 22.0) < 1.0, rel0                             # the anchors miss the first stretch
    res = align_run({k: f.copy() for k, f in feats.items()}, grids, AlignParams(**{**P, "mz_probe_features": True}))
    assert "mz_step_from_probes" in res.files["c"].flag
    rel = res.files["c"].mz_offset_at(t) - res.files["a"].mz_offset_at(t)
    assert np.all(np.abs(rel - want) < 1.0), rel


def test_probe_features_leave_steady_files_alone():
    truth = _truth()
    W = _warps()
    res = align_run({k: _file(truth, W[k], n_decoy=100, seed=i) for i, k in enumerate(W)}, {k: GRID for k in W},
                    AlignParams(mz_dynamic=True, mz_relaxed_second_mode=True, mz_step_curve=True, mz_fallback_ref=True,
                                mz_probe_features=True))
    for fa in res.files.values():
        assert "mz_step_from_probes" not in fa.flag and np.ptp(fa.mz_offset_at(GRID)) < 0.6


def test_dynamic_mz_offset_stays_flat_without_offsets():
    truth = _truth()
    W = _warps()
    res = align_run({k: _file(truth, W[k], seed=i) for i, k in enumerate(W)}, {k: GRID for k in W},
                    AlignParams(mz_dynamic=True))
    for fa in res.files.values():
        assert np.ptp(fa.mz_offset_at(GRID)) < 0.6 and abs(fa.mz_offset_ppm) < 0.3


def test_dynamic_mz_offset_with_few_matched_anchors_is_flat():
    # 5 to 9 inlier anchors: too few for a curve; the file's offset is then flat over its run (it once was a bare
    # number, which made mz_offset_at fail)
    truth = _truth()
    W = _warps()
    seen = set()
    for n in range(7, 20):                           # small files: some match 8 or 9 anchors (a fit, but no curve)
        feats = {k: _file(truth, W[k], seed=i) for i, k in enumerate(W)}
        feats["d"] = _file(truth.iloc[::len(truth) // n].reset_index(drop=True), W["a"], seed=5)
        res = align_run(feats, {k: GRID for k in [*W, "d"]}, AlignParams(mz_dynamic=True))
        seen.add(res.files["d"].diag.n)
        for fa in res.files.values():
            v = fa.mz_offset_at(np.array([0.5, 2.5, 4.5]))
            assert v.shape == (3,) and np.all(np.isfinite(v))
    assert seen & {8, 9}, seen


def test_file_matching_few_anchors_is_flagged_first():
    truth = _truth()
    W = _warps()
    feats = {k: _file(truth, W[k], seed=i) for i, k in enumerate(W)}
    feats["d"] = _file(truth, W["a"], presence=0.25, seed=5)            # a quarter of the compounds
    res = align_run(feats, {k: GRID for k in [*W, "d"]}, AlignParams())
    s = summary_table(res).set_index("file")
    assert s.loc["d", "flag"].startswith("few_anchors_matched") and s.loc["d", "match_vs_median"] < 0.8
    assert not any(s.loc[k, "flag"].startswith("few_anchors") for k in W)


def _late_start_files(n=1500, seed=21):
    """five files; b is on time until 1.3 min and 18 s late from 2.3 min on (a first injection: the early part of
    its run did not drift with the rest), the others drift by a second or two"""
    truth = _truth(n, seed=seed)
    W = {"a": lambda t: t, "b": lambda t: t + 0.3 * np.clip((t - 1.3) / 1.0, 0.0, 1.0),
         "c": lambda t: t - 0.02 + 0.004 * t, "d": lambda t: t + 0.015, "e": lambda t: t - 0.004 * t}
    feats = {k: _file(truth, W[k], n_decoy=100, seed=i) for i, k in enumerate(W)}
    return truth, feats, {k: GRID for k in W}


def _gap(res, feats, a, b, rows):
    """median |corrected RT in b - corrected RT in a| (min) over the truth rows `rows`"""
    return float(np.median(np.abs(res.files[b].warp.forward(feats[b]["rt"].values[rows])
                                  - res.files[a].warp.forward(feats[a]["rt"].values[rows]))))


def test_flag_rt_residual_rule():
    """rt_residual_high: applied held-out deviation >= 4 x the study median and >= 2 scans, with >= 8 files checked;
    the medoid and files without a check are not judged; the warning comes first in the flag"""
    from peak3d.align import FileAlignment, flag_rt_residual
    from peak3d.warp import TableWarp

    def files(devs):
        fs = {"m": FileAlignment("m", TableWarp.identity(GRID), role="medoid", check={"dev_applied_s": 9.0})}
        for i, d in enumerate(devs):
            fs[f"f{i}"] = FileAlignment(f"f{i}", TableWarp.identity(GRID), check=None if d is None else {"dev_applied_s": d})
        return fs

    fs = files([0.2] * 8 + [0.9, None])
    assert flag_rt_residual(fs, list(fs), "m", 0.0036) == ["f8"]
    assert fs["f8"].flag.split(";")[0] == "rt_residual_high" and not fs["m"].flags and not fs["f9"].flags
    assert flag_rt_residual(fs, list(fs), "m", 0.0036) == ["f8"] and fs["f8"].flags.count("rt_residual_high") == 1
    fs = files([0.2] * 8 + [0.7])                                      # 3.5 x the median
    assert flag_rt_residual(fs, list(fs), "m", 0.0036) == []
    fs = files([0.2] * 6 + [2.0])                                      # 7 files checked: too few
    assert flag_rt_residual(fs, list(fs), "m", 0.0036) == []
    fs = files([0.05] * 8 + [0.5])                                     # 10 x the median but under 2 scans (0.6 s)
    assert flag_rt_residual(fs, list(fs), "m", 0.005) == []


def test_rt_residual_high_flags_compound_specific_shifts():
    """a file whose compounds between 1 and 4 min each moved by their own amount (+-4.8 s; no function of RT can follow,
    as in the first injection after a HILIC column sat idle) keeps its held-out features far from the other files
    after correction: flagged rt_residual_high and named in the notes; the files that only drifted are not"""
    truth = _truth(800, seed=7)
    own = dict(zip(truth["rt"].values.round(9), np.random.default_rng(3).uniform(-0.08, 0.08, len(truth))))

    def scrambled(t):
        d = np.array([own[x] for x in np.round(t, 9)])
        return t + np.where((t > 1.0) & (t < 4.0), d, 0.0)

    W = {f"f{k}": (lambda t, k=k: t + 0.004 * k - 0.002 * k * t / T) for k in range(9)}
    W["bad"] = scrambled
    feats = {k: _file(truth, w, n_decoy=60, seed=i) for i, (k, w) in enumerate(W.items())}
    res = align_run({k: f.copy() for k, f in feats.items()}, {k: GRID for k in W}, AlignParams())
    flagged = [k for k, fa in res.files.items() if "rt_residual_high" in fa.flags]
    assert flagged == ["bad"], {k: fa.check for k, fa in res.files.items()}
    assert any(n.startswith("rt_residual_high: 1 file") for n in res.notes)
    assert summary_table(res).set_index("file").loc["bad", "flag"].startswith("rt_residual_high")


def _local_bump_files(n=700, n_alone=150, bump=5.0 / 60, seed=5):
    """five files on one scale but for b, whose compounds between 2.0 and 3.0 min come up to 5 s late (nothing before,
    nothing after): the cocoa run of 2026-12-23. Only n_alone of the ions have their m/z to themselves (the anchors: a
    handful in that minute); every other ion has a small isomer 0.35 min later, which up to 1.5.3 kept it from being used"""
    alone, pairs = _truth(n_alone, seed=seed), _truth(n, seed=seed + 1)
    there = np.flatnonzero((alone["rt"] > 1.9) & (alone["rt"] < 3.1))
    alone = alone.drop(index=there[5:])
    twin = pairs.assign(rt=pairs["rt"] + 0.35, height=0.1 * pairs["height"])
    truth = pd.concat([alone, pairs, twin[twin["rt"] < T - 0.3]], ignore_index=True)
    W = {k: (lambda t: t) for k in "acde"}
    W["b"] = lambda t: t + bump * np.interp(t, [2.0, 2.3, 2.7, 3.0], [0.0, 1.0, 1.0, 0.0])
    feats = {k: _file(truth, W[k], seed=i) for i, k in enumerate(sorted(W))}
    return truth, feats, {k: GRID for k in W}


def test_a_shift_of_one_minute_of_the_run_is_followed():
    """a file late by 5 s in one minute of its run only (up to 1.5.0: the few peaks there, though they agree, were rejected as
    outliers of a stiff curve, and one compound came out as two rows)"""
    truth, feats, grids = _local_bump_files()
    rt = truth["rt"].values
    top, away = np.flatnonzero((rt > 2.35) & (rt < 2.65)), np.flatnonzero((rt < 1.8) | (rt > 3.2))
    res = align_run(feats, grids)
    m = res.medoid
    assert m != "b" and res.files["b"].flag.startswith("ok")
    assert _gap(res, feats, m, "b", top) < 1 / 60 and _gap(res, feats, m, "b", away) < DT


def test_a_drift_that_starts_late_is_followed_over_the_whole_run():
    """file b: no shift before 1.3 min, 18 s after 2.3 min (up to 1.2.4 the early part was given the late part's shift)"""
    truth, feats, grids = _late_start_files()
    rt = truth["rt"].values
    res = align_run(feats, grids)
    m = res.medoid
    assert m != "b" and np.all(np.diff(res.files["b"].warp.corr) > 0)
    for lo, hi in ((0.4, 1.2), (1.5, 2.1), (2.5, T - 0.4)):
        assert _gap(res, feats, m, "b", np.flatnonzero((rt > lo) & (rt < hi))) < DT, (lo, hi)
    s = summary_table(res).set_index("file")
    assert s.loc["b", "shift_range_s"] > 15 and (s.drop(index="b")["shift_range_s"] < 5).all()


def _fit(x, d, mz=None, w=None, q=5, tgt_x=None):
    """ShiftFit of landmarks at native RT x whose partners in the target lie d min later"""
    from peak3d.landmarks import RATES, ShiftFit, first_errors
    mz = np.linspace(100, 900, len(x)) if mz is None else mz
    f = ShiftFit(GRID, mz, x, np.ones(len(x)) if w is None else w, np.full(len(x), q), DT)
    return f.fit(dict(mz=mz, rt=x + d, n=np.ones(len(x))), first_errors(DT), 5.0, np.full(len(RATES), 1 / len(RATES)))


def test_no_single_landmark_moves_the_curve():
    """1.5.3 cocoa: one compound at the end of the run dragged the last seconds of the correction by up to 7 s"""
    x = np.sort(np.random.default_rng(1).uniform(0.4, 4.0, 60))
    for d_last in (0.0, 0.04, -0.12):
        f = _fit(np.r_[x, 4.6], np.r_[np.full(60, 0.02), 0.02 + d_last])
        assert np.abs(f.warp.shift(GRID) - 0.02).max() < DT, d_last
    # several that agree do move it, there only
    f = _fit(np.r_[x, np.linspace(4.5, 4.7, 8)], np.r_[np.full(60, 0.02), np.full(8, 0.10)])
    assert abs(f.warp.shift(4.6) - 0.10) < DT and abs(f.warp.shift(3.0) - 0.02) < DT


def test_a_minority_that_moved_on_its_own_does_not_carry_the_others():
    rng = np.random.default_rng(3)
    x = np.sort(rng.uniform(0.4, 4.6, 200))
    moved = rng.random(200) < 0.3
    f = _fit(x, np.where(moved, 0.15, 0.0) + 0.2 * DT * rng.standard_normal(200))
    assert np.abs(f.warp.shift(GRID)).max() < DT


def test_too_few_landmarks_give_one_shift_or_none():
    x = np.linspace(1, 4, 6)
    f = _fit(x, np.full(6, 0.1))
    assert f.flag.startswith("global_shift") and np.allclose(f.warp.shift(GRID), 0.1)
    f = _fit(x, np.array([0.1, -0.2, 0.3, -0.35, 0.2, 0.0]))            # they do not agree
    assert f.flag.startswith("identity") and f.warp.is_identity
    assert _fit(x[:3], np.full(3, 0.1)).warp.is_identity


def test_small_neighbours_do_not_cost_a_landmark():
    """a tall peak with small peaks of its m/z next to it is a landmark (up to 1.5.3 any neighbour disqualified it); one
    with a rival that could be taken for it is not"""
    from peak3d.landmarks import landmark_candidates
    f = _file(_truth(100, seed=2), lambda t: t)
    f["height"] = 1e6
    f = f[(f["rt"] > 0.5) & (f["rt"] < T - 0.5)].reset_index(drop=True)
    small, rival = f.iloc[:10].assign(rt=f["rt"] + 0.2, height=2e5), f.iloc[10:20].assign(rt=f["rt"] + 0.2, height=5e5)
    g = pd.concat([f, small, rival], ignore_index=True)
    got = set(landmark_candidates(g, 0.0, T, 5.0, 0.5)[0])
    assert set(range(10)) <= got and not set(range(10, 20)) & got
    assert not set(range(len(f), len(g))) & got
    g["flags"] = np.where(np.arange(len(g)) < 5, "persistent", "")            # background ions never are
    assert not set(range(5)) & set(landmark_candidates(g, 0.0, T, 5.0, 0.5)[0])


def test_landmarks_have_a_high_score_unless_the_file_has_too_few():
    from peak3d.landmarks import LM_ENOUGH, landmark_candidates
    f = _file(_truth(1500, seed=4), lambda t: t).reset_index(drop=True)
    rng = np.random.default_rng(4)
    f["score"] = np.where(rng.random(len(f)) < 0.6, 0.95, 0.6)
    a, score = landmark_candidates(f, 0.0, T, 5.0, 0.5)
    assert score == 0.9 and len(a) >= LM_ENOUGH and (f["score"].values[a] >= 0.9).all()
    kept = np.flatnonzero(f["score"].values >= 0.7)                  # a run that keeps features from 0.7: the same landmarks
    b, _ = landmark_candidates(f.iloc[kept].reset_index(drop=True), 0.0, T, 5.0, 0.5)
    assert np.array_equal(kept[b], a)
    few = f.assign(score=np.where(np.arange(len(f)) % 100 == 0, 0.95, 0.75))        # hardly a good peak: down to 0.7
    c, score = landmark_candidates(few, 0.0, T, 5.0, 0.5)
    assert score == 0.7 and len(c) >= LM_ENOUGH
    c, score = landmark_candidates(f.iloc[:20], 0.0, T, 5.0, 0.5)    # next to nothing in the file: all there is
    assert score == 0.0 and len(landmark_candidates(f.iloc[:0], 0.0, T, 5.0, 0.5)[0]) == 0


def test_the_score_features_are_kept_from_does_not_move_the_correction():
    truth, W = _truth(1500, seed=12), _warps()
    feats = {k: _file(truth, W[k], n_decoy=300, seed=i) for i, k in enumerate(W)}
    for i, f in enumerate(feats.values()):
        rng = np.random.default_rng(i)
        f["score"] = np.where(rng.random(len(f)) < 0.5, 0.95, rng.uniform(0.5, 0.9, len(f)))
    grids = {k: GRID for k in W}
    kept = {k: f[f["score"] >= 0.75].reset_index(drop=True) for k, f in feats.items()}
    A, B = align_run(feats, grids, AlignParams()), align_run(kept, grids, AlignParams())
    assert A.medoid == B.medoid
    for k in W:
        assert np.allclose(A.files[k].warp.corr, B.files[k].warp.corr, atol=1e-6)


def test_dropping_small_peaks_does_not_move_the_correction():
    truth, W = _truth(900, seed=11), _warps()
    feats = {k: _file(truth, W[k], n_decoy=150, seed=i) for i, k in enumerate(W)}
    grids = {k: GRID for k in W}
    big = {k: f[f["height"] > 5e4].reset_index(drop=True) for k, f in feats.items()}
    t = np.linspace(0.4, T - 0.4, 200)

    def at(res):           # where compounds at t come out in b and c, on the axis of a (the reference may be another file)
        return [res.files["a"].warp.inverse(res.files[k].warp.forward(W[k](t))) for k in "bc"]
    for x, y in zip(at(align_run(feats, grids)), at(align_run(big, grids))):
        assert np.abs(x - t).max() < 3 * DT and np.abs(x - y).max() < 2 * DT


def test_loo_median_matches_brute_force():
    from peak3d.align import _loo_median
    rng = np.random.default_rng(0)
    gid, u = np.repeat(np.arange(40), rng.integers(2, 9, 40)), None
    u = rng.normal(size=len(gid))
    got = _loo_median(gid, u)
    for i in range(len(u)):
        assert np.isclose(got[i], np.median(u[(gid == gid[i]) & (np.arange(len(u)) != i)]))

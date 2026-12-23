"""Picks on an ion that is there all along: the per-file flag (Params.persistent_mark, kernels.persistent_view) and the
cross-file recurrence test (grouping.chance_p)."""
import numpy as np
import pandas as pd

from peak3d import kernels as K
from peak3d.estimate import Params, estimate
from peak3d.features import build_features, persistent_ion
from peak3d.grouping import chance_p
from peak3d.io import Cloud
from peak3d.pick import pick_cloud
from peak3d.synth import Peak, make_cloud

DT, FW, M = 0.005, 0.025, 300.1


def _cloud(e, m=M):
    """one ion with the intensity e[s] in scan s"""
    e = np.asarray(e, float)
    on = e > 0
    off = np.r_[0, np.cumsum(on)].astype(np.int64)
    return Cloud("t", DT * np.arange(len(e), dtype=float), off, np.full(on.sum(), m), e[on].astype(np.float32))


def _mark(e, apex, fwhm=FW, floor=100.0):
    P = Params(fwhm_med=FW, floor=floor)
    cand = pd.DataFrame(dict(mz=[M], sig_apex=[0.5], scan_apex=[apex], fwhm=[fwhm]))
    return bool(persistent_ion(cand, _cloud(e), P)[0])


def _gauss(h, at, n=400, fwhm=FW):
    return h * np.exp(-4 * np.log(2) * ((np.arange(n) - at) * DT / fwhm) ** 2)


def _background(level=1e5, rel=0.15, n=400, seed=1):
    return level * (1 + rel * np.random.default_rng(seed).standard_normal(n)).clip(0.2)


def test_one_scan_jump_of_a_background_ion_is_marked():
    e = _background()
    e[200] = 1.2e6                              # 12 x the ion's level, in one scan
    assert _mark(e, 200, fwhm=DT)


def test_ripple_of_a_background_ion_is_marked():
    e = _background(rel=0.3)
    k = 100 + int(np.argmax(e[100:300]))
    assert _mark(e, k)


def test_piece_of_a_jagged_tail_is_marked():
    t = np.arange(400) - 150.0
    tail = np.where(t > 0, 5e6 * np.exp(-t / 60.0), 0.0) + 1e4
    e = tail * np.random.default_rng(2).uniform(0.3, 1.7, 400)
    k = 190 + int(np.argmax(e[190:215]))
    assert _mark(e, k)


def test_real_peaks_are_not_marked():
    # on a background a fifth of its height; on a faint, very noisy background (the scatter counts at the background's
    # level, not at the peak's); on nothing; beside a five times larger peak of the same ion
    assert not _mark(_background() + _gauss(5e5, 200), 200)
    assert not _mark(_background(3e3, rel=0.7) + _gauss(1e5, 200), 200)
    assert not _mark(_gauss(1e5, 200) * (_gauss(1e5, 200) > 200), 200)
    two = _gauss(1e5, 200) + _gauss(5e5, 220) + 500.0
    assert not _mark(two, 200) and not _mark(two, 220)


def test_half_resolved_neighbours_are_not_each_others_scatter():
    # clean pairs 7 to 9 scans wide in a file whose typical peak is 1.6 scans wide, 1.4 to 1.8 widths apart: the window
    # around one peak is mostly the other one, whose flanks and height are no noise of the ion
    P = Params(fwhm_med=1.6 * DT, floor=100.0)
    for width in (7.0, 8.0, 9.0):
        for apart in (1.4, 1.6, 1.8):
            for ratio in (1.0, 0.5, 0.33):
                x = np.arange(60)
                b = 25 + int(round(apart * width))
                g = lambda at, h: h * np.exp(-4 * np.log(2) * ((x - at) / width) ** 2)
                e = g(25, 1e6) + g(b, 1e6 * ratio)
                e[e < 200] = 0
                cand = pd.DataFrame(dict(mz=[M, M], sig_apex=[0.5, 0.5], scan_apex=[25, b], fwhm=[width * DT] * 2))
                assert not persistent_ion(cand, _cloud(e), P).any(), (width, apart, ratio)


def test_a_peak_far_above_a_faint_jittery_trace_is_not_marked():
    # second of two sharp peaks with a valley between them, on a trace of the same ion at 2 % of its height that jumps
    # by its own size from scan to scan: that jitter belongs to the trace, not to the valley
    for seed in range(5):
        faint = 2e4 * np.random.default_rng(seed).uniform(0.1, 2.5, 400)
        e = faint + _gauss(2e6, 192) + _gauss(1e6, 200)
        assert e[193:200].min() < 0.8 * e[200]
        assert not _mark(e, 200)


def test_a_one_scan_blip_with_nothing_beside_it_is_not_judged():
    e = np.zeros(400)
    e[199:202] = [2e4, 1e5, 2e4]
    assert not _mark(e, 200)


def test_view_at_the_run_edge_uses_the_other_side():
    e = _background()
    c = _cloud(e)
    q = np.array([M])
    v = K.persistent_view(c.off, c.mz, c.inten, c.rt, q, q * 5e-6, np.array([2]), np.array([FW]), FW, 0.7)[0]
    assert v[K.PI_OCC] == 1.0 and v[K.PI_SCATTER] > 0
    short = _cloud(np.ones(5))
    v = K.persistent_view(short.off, short.mz, short.inten, short.rt, q, q * 5e-6, np.array([2]), np.array([FW]), FW, 0.7)[0]
    assert np.isnan(v).all()


def test_option_only_adds_the_flag():
    """same features, same values with the option on; off by default, no flag"""
    cloud, _ = make_cloud([Peak(400.2, 2.0, 1e6, 0.05), Peak(500.3, 1.0, 5e4, 0.05)], n_scans=800, dt=DT, thresh=200.0,
                          floor=100.0, n_noise=30000, sig_a=0.5, sig_b=30.0)
    a, _ = build_features(cloud, pick_cloud(cloud, estimate(cloud, overrides={"persistent_mark": False})))
    b, _ = build_features(cloud, pick_cloud(cloud, estimate(cloud, overrides={"persistent_mark": True})))
    pd.testing.assert_frame_equal(a.drop(columns="flags"), b.drop(columns="flags"))
    assert not a["flags"].str.contains("persistent").any()
    big = b[np.abs(b["mz"] / 400.2 - 1) < 5e-6]
    assert len(big) == 1 and "persistent" not in big["flags"].iloc[0]


def test_chance_p():
    """30 scattered single picks of one ion over 6 minutes in 100 files: singles are chance, a group of 6 files there is
    not, nor is a row most files have; a lone ion is never judged; a group without unflagged picks has p = 1"""
    rng = np.random.default_rng(0)
    rt = np.r_[rng.uniform(1, 7, 30), 4.0, 5.0, 3.0, 4.5]
    mz = np.r_[np.full(32, 300.1), 500.2, 300.1]
    n = np.r_[np.ones(30, int), 6, 80, 1, 0]
    p = chance_p(mz, rt, n, 100, 5.0, 0.15)
    assert (p[:30] > 0.05).all()
    assert p[30] < 0.01 and p[31] == 0.0 and p[32] == 0.0 and p[33] == 1.0
    # the same 6 files spread over a minute are what the scatter gives in a minute
    s = np.where(n == 6, 1.0, 0.0)
    q = chance_p(mz, rt, n, 100, 5.0, 0.15, s)
    assert q[30] > 0.01 and np.array_equal(np.delete(q, 30), np.delete(p, 30))
    assert (chance_p(mz, rt, n, 3, 5.0, 0.15)[:33] == 0.0).all()           # 3 files: no group is "few files"
    assert len(chance_p([], [], [], 10, 5.0, 0.1)) == 0


def test_align_drops_background_groups_and_keeps_their_neighbours(tmp_path):
    """end to end on written feature tables: a group whose picks are all flagged goes, a group with one unflagged pick
    keeps every pick, and without the options nothing is dropped or written"""
    import argparse
    from peak3d.features import write_features
    from peak3d.pipeline import align_and_group
    from peak3d.synth import Peak, make_cloud
    peaks = [Peak(200.0 + 7.013 * i, 0.4 + 0.05 * i, 2e5, 0.05) for i in range(60)]
    (tmp_path / "cache").mkdir()
    for on in (False, True):
        out = tmp_path / str(on)
        (out / "features").mkdir(parents=True)
        for f in range(3):
            cloud, _ = make_cloud(peaks, n_scans=800, dt=DT, floor=50.0, n_noise=3000, thresh=20.0, seed=f)
            cloud.name = f"s{f}"
            cloud.save_npz(tmp_path / "cache" / f"s{f}.npz")
            t, _ = build_features(cloud, pick_cloud(cloud))
            if on:
                a, b = np.abs(t["mz"] / peaks[10].mz - 1) < 5e-6, np.abs(t["mz"] / peaks[20].mz - 1) < 5e-6
                assert a.sum() == b.sum() == 1
                t.loc[a, "flags"] = "persistent"
                if f < 2:
                    t.loc[b, "flags"] = "gap;persistent"
            write_features(t, out / "features" / f"s{f}.tsv")
        args = argparse.Namespace(ppm=5.0, rt_tol_max=0.25, holdout=False, no_rt_correction=True, no_gap_fill=False, cores=1,
                                  min_presence=2, quant="height", no_halogen_test=True, chance_p=0.01 if on else 0.0)
        align_and_group(out, tmp_path / "cache", args)
        T = pd.read_csv(out / "aligned_feature_table.tsv", sep="\t")
        has = lambda p: int((np.abs(T["mz"] / p.mz - 1) < 5e-6).sum())
        assert has(peaks[10]) == (0 if on else 1) and has(peaks[20]) == 1
        assert T.loc[np.abs(T["mz"] / peaks[20].mz - 1) < 5e-6, "n_detected"].iloc[0] == 3
        assert (out / "background_groups.tsv").exists() == on
    G = pd.read_csv(out / "background_groups.tsv", sep="\t")
    assert len(G) == 1 and G["reason"].iloc[0] == "persistent" and abs(G["mz"].iloc[0] / peaks[10].mz - 1) < 5e-6

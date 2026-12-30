import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from peak3d.grouping import chance_p, consensus
from peak3d.splits import flank, join_split_rows, valley_floor
from peak3d.synth import Peak, make_cloud, write_mzml

ROOT = Path(__file__).resolve().parents[2]
DT, W = 0.007, 0.03        # min: scan time, peak FWHM


def _study(n, a_rt, pieces=(), side=(), seed=0, mz=300.0):
    """picks of one ion in n files: whole peaks at a_rt; pieces {file: (rt1, h1, rt2, h2, valley)} replace them; side:
    (file, rt, height, valley) adds a second peak next to the whole one. The first piece is in row 0, the second in row 1"""
    rng = np.random.default_rng(seed)
    pieces, side = dict(pieces), {f: v for f, *v in side}
    rows = []
    for f in range(n):
        if f in pieces:
            r1, h1, r2, h2, v = pieces[f]
            two = [(0, r1, h1, v if h1 < h2 else .9), (1, r2, h2, v if h2 <= h1 else .9)]
            rows += [dict(g=g, file=f, rt=r, height=h, valley=x, half=.5 * abs(r2 - r1)) for g, r, h, x in two]
        else:
            rows.append(dict(g=0, file=f, rt=a_rt + rng.normal(0, .003), height=1e6, valley=0.0, half=2 * W))
            if f in side:
                r, h, v = side[f]
                rows.append(dict(g=1, file=f, rt=r + rng.normal(0, .003), height=h, valley=v, half=W))
    A = pd.DataFrame(rows)
    A["mz"], A["fwhm"], A["area"] = mz, W, A["height"] * W
    A["rt_min"], A["rt_max"] = A["rt"] - A["half"], A["rt"] + A["half"]
    A["scan_lo"], A["scan_hi"] = (A["rt_min"] / DT).astype(int), (A["rt_max"] / DT).astype(int)
    A["sat"], A["persistent"] = False, False
    gid = A.pop("g").to_numpy()
    return gid, A, consensus(gid, A["mz"], A["rt"], A["rt_min"], A["rt_max"], A["height"])


def test_valley_floor():
    v = valley_floor(np.array([.5, 1, 2, 4]) * W, np.full(4, W), np.ones(4))
    assert v[0] == 1.0 and (np.diff(v) < 0).all() and v[3] < 0.01           # too close: no valley; far apart: to the base
    assert abs(valley_floor(np.array([2 * W]), np.array([W]), np.array([1.0]))[0] - 2 * 0.5 ** 4) < 0.01
    assert valley_floor(np.array([1.2 * W]), np.array([W]), np.array([0.2]))[0] > valley_floor(np.array([1.2 * W]), np.array([W]), np.array([1.0]))[0]


def test_peak_split_in_a_few_files_is_one_row_again():
    d = .7 * W
    cut = {3: (1.0 - d, 6e5, 1.0 + d, 9e5, .1), 17: (1.0 - d, 9e5, 1.0 + d, 5e5, .2)}
    gid, A, c = _study(40, 1.0, cut)
    new, keep, B, X, rate = join_split_rows(gid, A, c, 5.0, DT)
    assert len(X) == 1 and set(new) == {0} and int((~keep).sum()) == 2
    f3 = B[keep & (B["file"] == 3)].iloc[0]
    assert f3["height"] == 9e5 and np.isclose(f3["area"], 15e5 * W)          # the higher piece, the area of both
    assert np.isclose(f3["rt_min"], 1 - 2 * d) and np.isclose(f3["rt_max"], 1 + 2 * d)
    assert B[keep].groupby("file").size().eq(1).all() and len(A) == len(B) and A["area"].max() < 15e5 * W   # A itself untouched
    assert X["both"].iloc[0] == 2 and abs(rate - 2 / 40) < 1e-9


def test_isomers_stay_apart():
    v = float(valley_floor(np.array([1.5 * W]), np.array([W]), np.array([.5]))[0])
    # in most files, and an isomer of a few samples only: a's piece stays where a always is, the valley is one of two peaks
    for files in (range(30), range(3)):
        gid, A, c = _study(40, 1.0, side=[(f, 1.0 + 1.5 * W, 5e5, v + .05) for f in files])
        new, keep, B, X, _ = join_split_rows(gid, A, c, 5.0, DT)
        assert len(X) == 0 and {"group_id", "mz", "rt", "rt_side", "n_b"} <= set(X.columns) and keep.all() and np.array_equal(new, gid) and B is A
    # often picked apart, always at the same two places: two compounds even with a deep valley (narrower peaks than usual)
    gid, A, c = _study(40, 1.0, side=[(f, 1.0 + 1.5 * W, 5e5, .02) for f in range(30)])
    assert len(join_split_rows(gid, A, c, 5.0, DT)[3]) == 0


def test_other_mz_or_too_few_files_is_left_alone():
    d = .7 * W
    gid, A, c = _study(40, 1.0, {3: (1.0 - d, 6e5, 1.0 + d, 9e5, .1)})
    A.loc[gid == 1, "mz"] = 300.01                                             # 33 ppm
    c = consensus(gid, A["mz"], A["rt"], A["rt_min"], A["rt_max"], A["height"])
    assert len(join_split_rows(gid, A, c, 5.0, DT)[3]) == 0
    gid, A, c = _study(2, 1.0, {1: (1.0 - d, 6e5, 1.0 + d, 9e5, .1)})          # whole in one file: no usual place to compare with
    assert len(join_split_rows(gid, A, c, 5.0, DT)[3]) == 0


def test_joined_rows_still_count_as_scattered_picks():
    # an ion picked here and there: six sparse rows, one of them joined to a main row since
    mz, rt, n = np.full(6, 300.0), np.array([1.0, 1.1, 1.2, 1.3, 1.4, 1.5]), np.array([2, 1, 1, 1, 1, 4])
    before = chance_p(mz, rt, n, 100, 5.0, 0.03)
    now = chance_p(mz[:5], rt[:5], n[:5], 100, 5.0, 0.03, None, (mz[5:], rt[5:], n[5:]))
    assert np.allclose(now, before[:5]) and now[0] > chance_p(mz[:5], rt[:5], n[:5], 100, 5.0, 0.03)[0]
    assert np.allclose(chance_p(mz[:5], rt[:5], n[:5], 100, 5.0, 0.03, np.zeros(5), (mz[5:], rt[5:], n[5:])), before[:5])


def test_viewer_span_holds_both_pieces(tmp_path):
    from peak3d.web.bundle import _feature_spans
    (tmp_path / "features").mkdir()
    pd.DataFrame({"group_id": [0, 1, 0], "mz": [300.0, 400.0, 300.001], "mz_min": [299.998, 399.999, 300.0005],
                  "mz_max": [300.002, 400.001, 300.0015]}).to_csv(tmp_path / "features" / "F.tsv", sep="\t", index=False)
    lo, hi, rel_lo, rel_hi = _feature_spans(tmp_path, ["F", "missing"], [1, 0, 2])
    assert np.allclose(lo[:2, 0], [399.999, 299.998]) and np.allclose(hi[:2, 0], [400.001, 300.002])
    assert np.allclose(rel_lo[:2, 0], [2.5, 0.002 / 300 * 1e6]) and np.allclose(rel_hi[:2, 0], [2.5, 0.002 / 300 * 1e6])
    assert np.isnan(lo[2]).all() and np.isnan(hi[:, 1]).all() and np.isnan(rel_lo[2, 0])


def test_end_to_end_dropout_in_one_file(tmp_path):
    # 8 injections of 30 compounds; in one of them the intensity of m/z 412.1717 falls to a tenth for three scans in the peak
    rng = np.random.default_rng(3)
    base = [(float(m), float(r), float(h)) for m, r, h in
            zip(rng.uniform(150, 900, 30), rng.uniform(0.6, 3.4, 30), 10 ** rng.uniform(4.5, 6.0, 30))]
    d = tmp_path / "data"
    d.mkdir()
    for k in range(8):
        sh = 0.004 * (k % 3 - 1)
        peaks = [Peak(m, r + sh, h, 0.02, iso=(0.15,)) for m, r, h in base if abs(m - 412.1717) > .05] + [Peak(412.1717, 1.8 + sh, 2e6, 0.02)]
        cloud, _ = make_cloud(peaks, n_scans=800, dt=0.005, thresh=200.0, floor=100.0, n_noise=15000, seed=k, name=f"S{k}")
        if k == 5:
            s = cloud.scan_index()
            c = int(np.argmin(np.abs(cloud.rt - (1.8 + sh))))
            cloud.inten[(np.abs(cloud.mz - 412.1717) < .005) & (np.abs(s - c) <= 1)] *= 0.1
        write_mzml(cloud, d / f"S{k}.mzML")
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-m", "peak3d", "process", "--input", str(d), "--output", str(out), "--no-report", "--cores", "2"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    t = pd.read_csv(out / "aligned_feature_table.tsv", sep="\t")
    near = t[((t["mz"] - 412.1717).abs() < 0.002) & ((t["rt"] - 1.8).abs() < 0.1)]
    f = pd.read_csv(out / "features" / "S5.tsv", sep="\t")
    two = f[((f["mz"] - 412.1717).abs() < 0.004) & ((f["rt"] - 1.8).abs() < 0.1)]
    assert len(two) == 2                                                        # the picker does split it there
    assert len(near) == 1 and near["n_detected"].iloc[0] == 8
    assert (two["group_id"] == near["group_id"].iloc[0]).all()
    assert np.isclose(near["S5"].iloc[0], two["height"].max(), rtol=1e-4)
    area = pd.read_csv(out / "aligned_feature_area.tsv", sep="\t").set_index("group_id").loc[near["group_id"].iloc[0], "S5"]
    assert np.isclose(area, two["area"].sum(), rtol=1e-4)
    j = pd.read_csv(out / "joined_rows.tsv", sep="\t")
    assert list(j["group_id"]) == [near["group_id"].iloc[0]] and j["n_split"].iloc[0] == 1


class _Cloud:
    def __init__(self, y):
        self.off, self.mz, self.inten = np.arange(len(y) + 1), np.full(len(y), 300.0), np.asarray(y, float)


def _flank(shape, both, rows=(1.0, 1.0 + 1.5 * W), n=20, side=None):
    """pairs called one compound; shape(file, rt) = trace; both rows picked in the files `both`, the main row in all"""
    t = np.arange(0.7, 1.4, DT)
    A = pd.DataFrame([dict(g=0, file=f, rt=rows[0]) for f in range(n)] + [dict(g=1, file=f, rt=(side or {}).get(f, rows[1]))
                                                                        for f in both])
    A["fwhm"] = W
    cons = dict(mz=np.full(2, 300.0), rt=np.array(rows))
    X = pd.DataFrame(dict(a=[0], b=[1], dip=[1.0]))
    return bool(flank(X, A["g"].to_numpy(), A, cons, n, 5.0, lambda k: (_Cloud(shape(k, t)), t, lambda mz, rt: mz), 2)[0])


def _g(t, at, h=1e6, w=W):
    return h * np.exp(-4 * np.log(2) * ((t - at) / w) ** 2)


def _tail(t):
    return _g(t, 1.0) + np.where(t > 1.0, 5e5 * np.exp(-(t - 1.0) / .05), 0)


def test_tail_picked_again_and_again_is_joined():
    rng = np.random.default_rng(1)
    dips = {f: 1.0 + rng.uniform(.8, 1.4) * W for f in range(9)}        # a drop at another time in each file

    def shape(f, t):
        y = _tail(t)
        return np.where(np.abs(t - dips[f]) < .6 * DT, .3 * y, y) if f in dips else y
    assert _flank(shape, range(9))


def test_second_compound_of_a_few_samples_stays():
    assert not _flank(lambda f, t: _g(t, 1.0) + (_g(t, 1.0 + 1.5 * W, 8e5) if f < 3 else 0), range(3))


def test_second_compound_seen_in_all_files_stays():
    assert not _flank(lambda f, t: _g(t, 1.0) + _g(t, 1.0 + 1.5 * W, 3e5), range(1))


def test_drop_in_a_single_file_is_joined():
    shape = lambda f, t: np.where((f == 4) & (np.abs(t - 1.0 - W) < 1.1 * DT), .2, 1.0) * _tail(t)
    near = (1.0, 1.0 + .5 * W)
    assert _flank(shape, [4], near)
    assert not _flank(shape, [4])                                        # further off than a drop in one peak can be
    assert not _flank(shape, [4], near, n=6)                             # too few files to lay over each other


def test_second_compound_blurred_by_other_files_stays():
    """steady second peak in most of the files with both picked; in the others the tail is picked elsewhere"""
    rows, n = (1.0, 1.0 + 1.5 * W), 40

    def shape(f, t):
        y = _g(t, 1.0) + np.where(t > 1.0, 7e5 * np.exp(-(t - 1.0) / .08), 0)
        return _g(t, 1.0) + _g(t, rows[1], 6e5) if f < 8 else y
    side = {f: rows[1] + (0.0 if f < 8 else (-1) ** f * .02) for f in range(14)}
    assert not _flank(shape, range(14), rows, n, side)
    assert _flank(lambda f, t: shape(39, t), range(14), rows, n, side)       # the same picks on a bare tail

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from peak3d import copies as rc
from peak3d.synth import Peak, make_cloud, write_mzml

ROOT = Path(__file__).resolve().parents[2]


def _table(n=60, n_files=20, seed=0):
    """n tall ions at their own times, each with a 100 times smaller row 30 ppm above it"""
    r = np.random.default_rng(seed)
    mz, rt = np.sort(r.uniform(100, 900, n)), r.uniform(1, 10, n)
    H = 1e8 * r.uniform(0.5, 1.5, (n, n_files))
    return np.r_[mz, mz * (1 + 30e-6)], np.r_[rt, rt + 0.001], np.r_[H, 0.01 * H]


def test_copies_are_found_and_point_to_the_tall_ion():
    mz, rt, H = _table()
    out, n, chance = rc.copies(mz, rt, H, np.ones(120, bool))
    assert n == 60 and chance <= 2
    assert (out[:60] == -1).all() and (out[60:] == np.arange(60)).all()


def test_other_time_other_height_or_other_ion_is_no_copy():
    mz, rt, H = _table()
    every = np.ones(120, bool)
    assert (rc.copies(mz, np.r_[rt[:60], rt[60:] + 0.05], H, every)[0] < 0).all()
    assert (rc.copies(mz, rt, np.r_[H[:60], 10 * H[60:]], every)[0] < 0).all()
    assert (rc.copies(np.r_[mz[:60], mz[:60] * (1 + 200e-6)], rt, H, every)[0] < 0).all()


def test_row_that_stands_alone_in_other_files_is_no_copy():
    mz, rt, H = _table()
    H[60, :10] = 0.015 * H[0].max()         # in half of the files the tall ion is not there
    H[0, :10] = 0
    out, _, _ = rc.copies(mz, rt, H, np.ones(120, bool))
    assert out[60] == -1 and (out[61:] >= 0).all()


def test_a_crowded_table_calls_nothing_a_copy():
    r = np.random.default_rng(1)
    n = 4000
    mz, rt = r.uniform(300, 300.3, n), r.uniform(1, 10, n)
    H = 10.0 ** r.uniform(3, 9, (n, 1))
    out, found, chance = rc.copies(mz, rt, H, np.ones(n, bool))
    assert found >= rc.COPY_MIN and chance > rc.COPY_CHANCE * found
    assert (out < 0).all()


def test_dropped_rows_are_neither_copies_nor_parents():
    mz, rt, H = _table()
    k = np.ones(120, bool)
    k[0] = False
    out, _, _ = rc.copies(mz, rt, H, k)
    assert out[60] == -1 and out[0] == -1


def test_end_to_end_probability_and_copies(tmp_path):
    """ten injections of 30 compounds, 25 of them intense with a side peak 40 ppm above: the side peaks go with the reason
    copy, every row left has a probability, and the viewer gets it under the same rows"""
    from peak3d.web import bundle
    rng = np.random.default_rng(4)
    mz, rt = np.linspace(200, 900, 30) + rng.uniform(0, 5, 30), rng.uniform(0.6, 3.4, 30)
    d, out = tmp_path / "data", tmp_path / "out"
    d.mkdir()
    for k in range(10):
        peaks = [Peak(m, r, 2e7, 0.02) for m, r in zip(mz, rt)] + [Peak(m * (1 + 40e-6), r, 1e5, 0.02) for m, r in zip(mz[:25], rt[:25])]
        cloud, _ = make_cloud(peaks, n_scans=800, dt=0.005, thresh=200.0, floor=100.0, n_noise=15000, seed=k, name=f"S{k}")
        write_mzml(cloud, d / f"S{k}.mzML")
    r = subprocess.run([sys.executable, "-m", "peak3d", "process", "--input", str(d), "--output", str(out), "--no-report", "--cores", "4"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    t, b, q = (pd.read_csv(out / f"{n}.tsv", sep="\t") for n in ("aligned_feature_table", "background_groups", "network_rows"))
    c = b[b["reason"] == "copy"]
    assert len(c) >= rc.COPY_MIN and (b.loc[b["reason"] != "copy", "copy_of"] == -1).all()
    parent = t.set_index("group_id").loc[c["copy_of"], "mz"].to_numpy()
    assert np.allclose((c["mz"].to_numpy() / parent - 1) * 1e6, 40, atol=3)
    assert t["peak_probability"].between(0, 1).all()
    near = np.abs(t["mz"].to_numpy()[:, None] / mz - 1).min(axis=0)
    assert (near < 5e-6).all()                                                   # no compound is lost
    p = q.set_index("group_id")["p_real"].reindex(t["group_id"]).to_numpy()
    assert np.allclose(p, t["peak_probability"], atol=2e-3)
    head, a = bundle.unpack(bundle.build(out))
    order = t.set_index("group_id")["peak_probability"].loc[a["g_id"]].to_numpy()
    assert np.allclose(a["g_prob"], order, atol=1e-6) and head["title"]

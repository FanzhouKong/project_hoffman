import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from peak3d.io import load_cloud
from peak3d.synth import Peak, make_cloud, write_mzml

ROOT = Path(__file__).resolve().parents[2]
DT = 0.005


def _study(tmp_path, shifts=(0.0, 0.05, -0.04), n=60, seed=0):
    rng = np.random.default_rng(seed)
    base = [(float(m), float(r), float(h)) for m, r, h in
            zip(rng.uniform(150, 900, n), rng.uniform(0.6, 3.4, n), 10 ** rng.uniform(4.5, 6.5, n))]
    d = tmp_path / "data"
    d.mkdir()
    for k, sh in enumerate(shifts):
        peaks = [Peak(m, r + sh + 0.01 * r * k, h, 0.05, iso=(0.15,)) for m, r, h in base]
        cloud, _ = make_cloud(peaks, n_scans=800, dt=DT, thresh=200.0, floor=100.0, n_noise=20000, seed=k,
                              name=f"S{k}")
        write_mzml(cloud, d / f"S{k}.mzML")
    return d, base


def test_mzml_roundtrip(tmp_path):
    cloud, _ = make_cloud([Peak(300.0, 1.0, 1e5, 0.05)], n_scans=100, dt=DT, floor=50.0, n_noise=300, name="rt")
    p = tmp_path / "rt.mzML"
    write_mzml(cloud, p)
    back = load_cloud(p)
    assert back.n_scans == cloud.n_scans and back.n_points == cloud.n_points
    assert np.allclose(back.mz, cloud.mz) and np.allclose(back.inten, cloud.inten)
    assert np.allclose(back.rt, cloud.rt, atol=1e-6) and back.polarity == "pos"


def _run(*argv):
    return subprocess.run([sys.executable, "-m", "peak3d", *argv], cwd=ROOT, capture_output=True, text=True)


def test_unknown_option_and_bad_value_fail():
    r = _run("process", "--input", "x", "--output", "y", "--bogus")
    assert r.returncode != 0 and "unrecognized" in r.stderr
    r = _run("process", "--input", "x", "--output", "y", "--min-score", "1.5")
    assert r.returncode != 0 and "must be in [0, 1]" in r.stderr


def test_end_to_end_process_and_align(tmp_path):
    d, base = _study(tmp_path)
    out = tmp_path / "out"
    r = _run("process", "--input", str(d), "--output", str(out), "--cores", "2", "--keep-cache", "--holdout")
    assert r.returncode == 0, r.stderr + r.stdout
    for f in ["aligned_feature_table.tsv", "aligned_feature_area.tsv", "filled_mask.tsv", "saturated_mask.tsv", "params.json",
              "features/S0.tsv", "features/S1.tsv", "features/S2.tsv", "features/manifest.tsv",
              "rt_correction/S0.tsv", "rt_correction/summary.tsv", "rt_correction/anchors.tsv",
              "qc/drift_curves.png", "qc/anchor_residuals.png", "qc/presence_hist.png", "qc/holdout.tsv"]:
        assert (out / f).exists(), f
    t = pd.read_csv(out / "aligned_feature_table.tsv", sep="\t")
    assert {"S0", "S1", "S2", "mz", "rt", "n_detected", "iso_offset", "charge"} <= set(t.columns)
    assert (t["iso_offset"] == 1).sum() >= 0.8 * 60      # the injected M+1 partners are labelled, not merged
    # the 60 injected monoisotopic peaks are present in all three files after correction, at the
    # medoid file's native RT (the output axis is the medoid's axis, not the generator's)
    s = pd.read_csv(out / "rt_correction/summary.tsv", sep="\t")
    assert (s["role"] == "medoid").sum() == 1 and len(s) == 3
    k = int(s.loc[s["role"] == "medoid", "file"].iloc[0][1:])
    shifts = (0.0, 0.05, -0.04)
    full = t[t["n_detected"] == 3]
    found = 0
    for m, r, h in base:
        exp_rt = r + shifts[k] + 0.01 * r * k
        hit = full[(np.abs(full["mz"] - m) / m * 1e6 <= 5) & (np.abs(full["rt"] - exp_rt) <= 0.02)]
        found += len(hit) > 0
    assert found >= 0.9 * len(base)
    others = s[s["role"] != "medoid"]
    assert (others["mad_after_s"] < others["mad_before_s"]).all()
    p = json.loads((out / "params.json").read_text())
    assert p["alignment"] == "ok" and "stage_times_s" in p and p["variant"] == "GLRSZWMP"
    # heights are untouched by alignment: features table height equals the matrix entry
    f0 = pd.read_csv(out / "features/S0.tsv", sep="\t")
    g = f0.iloc[0]
    assert t.loc[t["group_id"] == g["group_id"], "S0"].iloc[0] == pytest.approx(g["height"], rel=1e-5)
    # re-run alignment without correction from the cached output
    out2 = tmp_path / "out"
    r = _run("align", "--output", str(out2), "--no-rt-correction", "--no-gap-fill")
    assert r.returncode == 0, r.stderr + r.stdout
    p2 = json.loads((out / "params.json").read_text())
    assert p2["alignment"] == "disabled" and p2["variant"] == "GLRSZWMP"     # align keeps the variant that picked
    m = pd.read_csv(out / "filled_mask.tsv", sep="\t")
    t2 = pd.read_csv(out / "aligned_feature_table.tsv", sep="\t")
    assert ((t2[["S0", "S1", "S2"]].values == 0) >= m[["S0", "S1", "S2"]].values.astype(bool)).all()


def test_single_file_run(tmp_path):
    d, base = _study(tmp_path, shifts=(0.0,))
    out = tmp_path / "one"
    r = _run("process", "--input", str(d), "--output", str(out))
    assert r.returncode == 0, r.stderr + r.stdout
    p = json.loads((out / "params.json").read_text())
    assert p["alignment"].startswith("skipped")
    t = pd.read_csv(out / "aligned_feature_table.tsv", sep="\t")
    assert (t["n_detected"] == 1).all() and "S0" in t.columns
    rc = pd.read_csv(out / "rt_correction/S0.tsv", sep="\t")
    assert np.allclose(rc["rt_native"], rc["rt_corr"])


def test_profile_mode_is_refused(tmp_path):
    cloud, _ = make_cloud([Peak(300.0, 1.0, 1e5, 0.05)], n_scans=50, dt=DT, name="prof")
    p = tmp_path / "prof.mzML"
    write_mzml(cloud, p)
    p.write_text(p.read_text().replace('accession="MS:1000127" name="centroid spectrum"',
                                       'accession="MS:1000128" name="profile spectrum"'))
    with pytest.raises(ValueError, match="profile mode"):
        load_cloud(p)


def test_lowercase_extension_and_missing_input(tmp_path):
    d, _ = _study(tmp_path, shifts=(0.0,))
    (d / "S0.mzML").rename(d / "S0.mzml")
    r = _run("process", "--input", str(d), "--output", str(tmp_path / "out"))
    assert r.returncode == 0, r.stderr + r.stdout
    assert "S0" in pd.read_csv(tmp_path / "out/aligned_feature_table.tsv", sep="\t").columns
    r = _run("process", "--input", str(tmp_path / "nope"), "--output", str(tmp_path / "out2"))
    assert r.returncode != 0 and "must be a directory" in r.stderr


def test_demo(tmp_path):
    r = _run("demo", "--output", str(tmp_path), "--cores", "2")
    assert r.returncode == 0, r.stderr + r.stdout
    assert sorted(p.name for p in (tmp_path / "demo_mzml").iterdir()) == ["demo1.mzML", "demo2.mzML", "demo3.mzML"]
    t = pd.read_csv(tmp_path / "peak3d_out/aligned_feature_table.tsv", sep="\t")
    assert ((t["n_detected"] == 3) & (t["iso_offset"] == 0)).sum() >= 54   # 60 injected compounds, found in all runs
    assert "compound_id" in t.columns and (tmp_path / "peak3d_out/.cache").is_dir()   # demo shows groups; cache kept
    # MS2 mapped to the features and searched: every metabolite named on its own feature, leucine before isoleucine
    from peak3d.demo import COMPOUNDS
    assert pd.read_csv(tmp_path / "peak3d_out/ms2_map.tsv", sep="\t")["group_id"].nunique() >= 40
    ids = pd.read_csv(tmp_path / "peak3d_out/identifications.tsv", sep="\t")
    best = ids[(ids["spectrum"] == "consensus_denoised") & (ids["rank"] == 1)].set_index("group_id")["name"]
    for c in COMPOUNDS:
        g = t.loc[(abs(t["mz"] - c.mz) / c.mz * 1e6 < 10) & (t["iso_offset"] == 0), "group_id"]
        assert len(g) == 1 and best.get(int(g.iloc[0])) == c.name, c.name
    assert set(best) == {c.name for c in COMPOUNDS}
    leu = ids[(ids["spectrum"] == "consensus_denoised") & ids["name"].isin(["L-Leucine", "L-Isoleucine"])]
    assert leu.sort_values("rank")["name"].tolist() == ["L-Leucine", "L-Isoleucine"]


def test_saturated_peak_in_the_aligned_output(tmp_path):
    """1.2.9: a peak whose top scans sit at the detector's ceiling (their m/z 25-45 ppm high) is one row of the aligned
    table at its flank m/z, flagged "saturated" in each file's features table and marked in saturated_mask.tsv"""
    rng = np.random.default_rng(0)
    peaks = [Peak(205.0972, 1.5, 7.0e6, 0.02)]
    peaks += [Peak(float(rng.uniform(100, 900)), float(rng.uniform(0.2, 2.8)), float(10 ** rng.uniform(3.0, 5.5)), 0.02)
              for _ in range(300)]
    peaks += [Peak(float(rng.uniform(100, 900)), float(rng.uniform(0.2, 2.8)), float(10 ** rng.uniform(5.6, 6.9)), 0.02)
              for _ in range(160)]
    d = tmp_path / "data"
    d.mkdir()
    for k in range(3):
        cloud, _ = make_cloud(peaks, n_scans=600, dt=DT, sig_a=3.0, sig_b=150.0, thresh=150.0, floor=200.0, n_noise=20000,
                              seed=k, name=f"S{k}", sat_I=2.0e6, sat_ppm=60.0)
        write_mzml(cloud, d / f"S{k}.mzML")
    out = tmp_path / "out"
    r = _run("process", "--input", str(d), "--output", str(out), "--cores", "2")
    assert r.returncode == 0, r.stderr + r.stdout
    t = pd.read_csv(out / "aligned_feature_table.tsv", sep="\t")
    m = pd.read_csv(out / "saturated_mask.tsv", sep="\t")
    stems = ["S0", "S1", "S2"]
    assert list(m.columns) == ["group_id", *stems] and list(m["group_id"]) == list(t["group_id"])
    row = t[(np.abs(t["mz"] - 205.0972) / 205.0972 * 1e6 < 60) & (np.abs(t["rt"] - 1.5) < 0.1)]
    assert len(row) == 1 and abs(row["mz"].iloc[0] - 205.0972) / 205.0972 * 1e6 < 3.0
    assert (row[stems].values > 6.0e6).all()
    assert m.loc[row.index[0], stems].tolist() == [1, 1, 1]
    # only strong peaks are marked, and only where a peak was detected
    marked = m[stems].values.astype(bool)
    assert 20 * 3 <= marked.sum() < 0.5 * marked.size
    assert t[stems].values[marked].min() > 2.0e6
    f0 = pd.read_csv(out / "features" / "S0.tsv", sep="\t")
    sat = f0["flags"].fillna("").str.contains("saturated")
    assert sat.sum() == marked[:, 0].sum() or sat.sum() >= marked[:, 0].sum()      # a flagged feature of a dropped group is not in the mask
    assert f0.loc[sat, "height"].min() > 2.0e6

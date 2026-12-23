"""Annotations of an earlier run brought to the features of a new one (carry.py)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from peak3d import annotations as A
from peak3d import carry as C

ROOT = Path(__file__).resolve().parents[2]
FILES = [f"S{k}" for k in range(6)]


def _out(path, feats, shift=0.0, files=FILES, reported=None, polarity="pos"):
    """an output folder: feats = {group id: (m/z, native rt, files or None = all)}; the aligned RT carries shift, as another
    RT correction would give; reported: the groups in the aligned table (all)"""
    (path / "features").mkdir(parents=True)
    t = [(g, m, r + shift) for g, (m, r, *_) in feats.items() if reported is None or g in reported]
    pd.DataFrame(t, columns=["group_id", "mz", "rt"]).to_csv(path / C.TABLE, sep="\t", index=False)
    for k, s in enumerate(files):
        rows = [(m * (1 + 1e-6 * (k - 2)), r + 0.01 * k, 0.05, 1e5 + g, g) for g, (m, r, *w) in feats.items()
                if not w or s in w[0]]
        pd.DataFrame(rows, columns=["mz", "rt", "fwhm", "height", "group_id"]).to_csv(path / "features" / f"{s}.tsv", sep="\t",
                                                                                    index=False)
    pd.DataFrame({"stem": files}).to_csv(path / "features" / "manifest.tsv", sep="\t", index=False)
    (path / "params.json").write_text(json.dumps({"options": {"polarity": polarity}}))
    return path


def _choice(name):
    return {"status": "user", "confirmed": True, "name": name, "score": 0.9, "rank": 1, "spectrum": "consensus"}


OLD = {0: (150.0, 2.0), 1: (200.1, 5.0), 2: (200.1, 5.08), 3: (300.2, 6.0), 4: (400.3, 7.0), 5: (500.4, 8.0)}
NOTES = {0: {"annotation": _choice("A"), "comment": "check", "stars": ["red"]}, 1: {"annotation": _choice("isomer 1")},
         2: {"annotation": _choice("isomer 2")}, 3: {"annotation": {"status": "unknown"}}, 4: {"stars": ["blue"]},
         5: {"comment": "gone"}}


def test_notes_follow_the_peaks_not_the_numbers(tmp_path):
    """renumbered groups under another RT correction (0.3 min, more than any position match would allow): isomers 5 s apart
    keep their own notes; a feature the new run dropped and one it does not have are named, not guessed"""
    old = _out(tmp_path / "old", OLD)
    new = _out(tmp_path / "new", {10: OLD[2], 11: OLD[1], 12: OLD[0], 13: OLD[3], 14: OLD[4], 15: (333.0, 1.0)}, shift=0.3,
               reported={10, 11, 12, 13, 15})
    A._save_user(old, NOTES)
    before = (old / A.USER_FILE).read_bytes()
    r = C.import_notes(new, old, apply=False)
    assert not (new / A.USER_FILE).exists() and not (new / C.LOG_FILE).exists()      # a look changes nothing
    assert (r["n"], r["n_matched"], r["n_imported"], r["n_not_reported"], r["n_not_found"]) == (6, 4, 4, 1, 1)
    r = C.import_notes(new, old)
    got = A.load_user(new)
    assert set(got) == {10, 11, 12, 13}
    assert got[11]["annotation"]["name"] == "isomer 1" and got[10]["annotation"]["name"] == "isomer 2"
    assert {k: got[12][k] for k in A.PARTS} == NOTES[0] and got[12]["imported"]["group_id"] == 0
    assert got[13]["annotation"]["status"] == "unknown"
    assert (old / A.USER_FILE).read_bytes() == before                                   # the source is only read
    t = pd.read_csv(new / A.TABLE_FILE, sep="\t").set_index("group_id")
    assert t.loc[11, "annotation"] == "isomer 1" and t.loc[12, "comment"] == "check"
    log = pd.read_csv(new / C.LOG_FILE, sep="\t").set_index("group_id")
    assert log.loc[4, "status"] == "not reported" and log.loc[5, "status"] == "not found" and log.loc[1, "n_same"] == 6
    again = C.import_notes(new, old)
    assert again["n_imported"] == 0 and again["n_kept"] == 0 and "the same here already" in again["text"]


def test_a_note_made_here_stays_unless_replaced(tmp_path):
    old, new = _out(tmp_path / "old", OLD), _out(tmp_path / "new", {7: OLD[0]})
    A._save_user(old, {0: NOTES[0]})
    A._save_user(new, {7: {"annotation": _choice("mine")}})
    r = C.import_notes(new, old)
    e = A.load_user(new)[7]
    assert r["n_kept"] == 1 and e["annotation"]["name"] == "mine" and e["comment"] == "check" and e["stars"] == ["red"]
    C.import_notes(new, old, replace=True)
    assert A.load_user(new)[7]["annotation"]["name"] == "A"
    A.set_note(new, 7, comment="", stars=[])
    assert A.set_user(new, 7, None) is None and not (new / A.USER_FILE).exists()    # an import leaves no empty notes behind


def test_split_and_merged_features(tmp_path):
    half = (FILES[:3], FILES[3:])
    old = _out(tmp_path / "old", {0: (150.0, 2.0), 1: (200.0, 3.0, FILES[:4]), 2: (200.0, 3.2, FILES[4:])})
    A._save_user(old, {0: {"comment": "x"}, 1: {"annotation": _choice("big")}, 2: {"annotation": _choice("small"), "stars": ["red"]}})
    new = _out(tmp_path / "new", {5: (150.0, 2.0, half[0]), 6: (150.0, 2.0, half[1]), 7: (200.0, 3.0, FILES[:4])})
    for s in FILES[4:]:                                 # group 7 now holds the peaks of both old features
        p = new / "features" / f"{s}.tsv"
        q = pd.read_csv(old / "features" / f"{s}.tsv", sep="\t").query("group_id == 2").assign(group_id=7)
        pd.concat([pd.read_csv(p, sep="\t"), q]).to_csv(p, sep="\t", index=False)
    r = C.import_notes(new, old)
    got = A.load_user(new)
    assert set(got) == {7} and r["n_unclear"] == 1 and r["n_merged"] == 1              # split evenly: not guessed
    assert got[7]["annotation"]["name"] == "big" and got[7]["stars"] == ["red"]


def test_other_files_match_by_position_only_when_unmistakable(tmp_path):
    old = _out(tmp_path / "old", {0: (150.0, 2.0), 1: (200.0, 3.0), 2: (250.0, 4.0)})
    A._save_user(old, {g: {"stars": ["red"]} for g in range(3)})
    new = _out(tmp_path / "new", {3: (150.0005, 2.05), 4: (200.0, 2.96), 5: (200.0, 3.05), 6: (250.0, 4.5)}, files=["T0", "T1"])
    r = C.import_notes(new, old)
    assert set(A.load_user(new)) == {3} and r["n_unclear"] == 1 and r["n_not_found"] == 1
    neg = _out(tmp_path / "neg", {3: (150.0, 2.0)}, files=["T0"], polarity="neg")
    with pytest.raises(C.NotesError, match="ion modes"):
        C.import_notes(neg, old)


def test_what_cannot_be_imported_says_why(tmp_path):
    old, new = _out(tmp_path / "old", OLD), _out(tmp_path / "new", OLD)
    for src, why in ((old, "no annotations"), (tmp_path / "nowhere", "not a results folder"), (new, "no annotations were set aside")):
        with pytest.raises(C.NotesError, match=why):
            C.import_notes(new, src)
    (new / "user_annotations.20261101-120000.json").write_text(json.dumps({"version": 2, "features": {"1": {"stars": ["red"]}}}))
    with pytest.raises(C.NotesError, match="1.4.1"):          # set aside by a version that did not save the positions
        C.import_notes(new, new)
    assert C.sources(new)[0]["usable"] is False


def test_processing_again_in_the_same_folder_keeps_the_notes_importable(tmp_path):
    """the whole way: process, annotate, process again into the same folder with other settings, import"""
    from peak3d.demo import write_demo
    out = tmp_path / "out"
    data = write_demo(tmp_path / "d")
    env = dict(os.environ, PYTHONPATH=str(ROOT))

    def run(*a):
        r = subprocess.run([sys.executable, "-m", "peak3d", *map(str, a)], cwd=ROOT, env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout
    run("process", "--input", data, "--output", out, "--cores", 2, "--no-report")
    t = pd.read_csv(out / C.TABLE, sep="\t")
    pick = t[t["n_detected"] == 3].sort_values("mz").iloc[::4].head(12)
    for g, m in zip(pick["group_id"], pick["mz"]):
        A.set_note(out, g, comment=f"{m:.5f}", stars=["blue"])
    log = run("process", "--input", data, "--output", out, "--cores", 2, "--no-report", "--no-rt-correction", "--min-score", 0.3)
    assert "import-notes" in log and not (out / A.USER_FILE).exists() and C.sources(out)[0]["usable"]
    assert "can be imported" in run("import-notes", out, "--from", out, "--dry-run") and not (out / A.USER_FILE).exists()
    run("import-notes", out, "--from", out)
    new, notes = pd.read_csv(out / C.TABLE, sep="\t").set_index("group_id"), A.load_user(out)
    assert len(notes) == len(pick)
    for g, e in notes.items():
        assert abs(new.at[g, "mz"] / float(e["comment"]) - 1) < 5e-6 and e["stars"] == ["blue"]

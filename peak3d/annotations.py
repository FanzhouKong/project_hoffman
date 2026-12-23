"""Feature annotations: the library search's result and the user's own choice, kept apart.

identifications.tsv lists every library hit of the MS2 copies of each feature (library.identify: the consensus and
the highest-TIC spectrum, each raw and denoised). A feature's default annotation is the better of its best hits on
the search's default copies (identifications.json default_spectra: the denoised consensus and the denoised
highest-TIC spectrum; the raw ones for searches without denoising; before 1.2.6 only the consensus counted, and its
results are now read the same way) when that scores at least the search's min_score; on a tie the consensus wins.
A user can replace it with any other listed hit
or mark the feature unknown (or confirm the library's hit), and add a comment and stars (red, blue, yellow) to any
feature; all of it lives in user_annotations.json, keyed by group id, with a chosen hit's library fields copied
in, so it outlasts a new search; carry.py brings it over when the data are processed again.
feature_annotations.tsv holds, for every feature with MS2 or notes, the annotation in force and where it came from (library, user, or unknown set by the user), whether the user reviewed
it, the stars and the comment; the report and the exported tables use it."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

USER_FILE = "user_annotations.json"
TABLE_FILE = "feature_annotations.tsv"
COLUMNS = ["group_id", "annotation", "source", "reviewed", "score", "spectrum", "adduct", "formula", "inchikey",
           "smiles", "best_hit", "best_score", "stars", "comment"]
TEXT = ("name", "precursor_type", "formula", "inchikey", "smiles", "spectrum")
STARS = ("red", "blue", "yellow")       # three marks a user can give a feature, each for a rule of their own
MAX_COMMENT = 4000
PARTS = ("annotation", "comment", "stars")     # what a user can set; an entry with none of them is no note


def load_user(output) -> dict[int, dict]:
    """the user's notes per feature: {group_id: {"annotation": {"status": "user" | "unknown", ...hit fields},
    "comment": text, "stars": [...]}}, each key present only when set (files of the first format, one
    annotation per feature, are read too)"""
    p = Path(output) / USER_FILE
    if not p.exists():
        return {}
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if "features" in d:         # "where" (carry.stamp: the feature's peaks, for a later import) stays in the file
        return {int(k): {n: x for n, x in v.items() if n != "where"} for k, v in d["features"].items()}
    return {int(k): {"annotation": v} for k, v in (d.get("annotations") or {}).items()}


def _save_user(output, notes: dict) -> None:
    p = Path(output) / USER_FILE
    notes = {g: e for g, e in notes.items() if any(e.get(k) for k in PARTS)}
    if not notes:
        p.unlink(missing_ok=True)
        return
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps({"version": 2, "features": {str(k): notes[k] for k in sorted(notes)}}, indent=1),
                   encoding="utf-8")
    tmp.replace(p)                      # never a half-written file, even if the app is closed mid-save


_HITS: dict = {}          # the last identifications.tsv read, by (path, size, mtime): one entry, a few MB


def read_hits(output) -> pd.DataFrame | None:
    """identifications.tsv with text columns as text and a spectrum column (single for older outputs); None if absent.
    Kept until the file changes (a user annotating feature after feature reads it every time); do not modify"""
    p = Path(output) / "identifications.tsv"
    if not p.exists():
        return None
    st = p.stat()
    key = (str(p.resolve()), st.st_size, st.st_mtime_ns)
    if key in _HITS:
        return _HITS[key]
    h = pd.read_csv(p, sep="\t", dtype={c: str for c in TEXT})
    if "spectrum" not in h:
        h["spectrum"] = "single"
    h = h.fillna({c: "" for c in TEXT if c in h})
    _HITS.clear()
    _HITS[key] = h
    return h


def _search_info(output) -> dict:
    p = Path(output) / "identifications.json"
    try:
        return json.loads(p.read_text()) if p.exists() else {}
    except ValueError:
        return {}


# searches before 1.2.6 name one default copy: its kind (denoised or raw) on both spectra
_PAIR = {"consensus_denoised": ["consensus_denoised", "single_denoised"],
         "single_denoised": ["consensus_denoised", "single_denoised"],
         "consensus": ["consensus", "single"], "single": ["consensus", "single"]}


def default_copies(output) -> list[str]:
    """the copies whose best hits compete for the default annotation, consensus first: those the last search named,
    or for searches made before 1.2.6 its default copy's kind (denoised or raw) on both spectra"""
    info = _search_info(output)
    d = info.get("default_spectra")
    if isinstance(d, list) and d:
        return [str(x) for x in d]
    one = str(info.get("default_spectrum") or "single")
    return list(_PAIR.get(one, [one]))


def default_hits(hits: pd.DataFrame, copies) -> pd.DataFrame:
    """each feature's default hit: of the rank-1 hits on the copies, the highest-scoring (on a tie the earlier copy:
    the consensus); one row per group_id of hits"""
    copies = list(copies)
    top = hits[(hits["rank"] == 1) & hits["spectrum"].isin(copies)]
    order = top["spectrum"].map({c: i for i, c in enumerate(copies)}).to_numpy()
    top = top.assign(_o=order).sort_values(["group_id", "score", "_o"], ascending=[True, False, True], kind="stable")
    return top.drop_duplicates("group_id").drop(columns="_o")


def set_user(output, group_id: int, choice) -> dict | None:
    """record the user's annotation of one feature. choice: {"spectrum": ..., "rank": ...} = that listed hit
    (picking the default hit confirms it); "unknown" = no compound; None = back to the library result. Rewrites
    feature_annotations.tsv; returns the feature's notes (None when nothing is left). KeyError when the hit is not
    in identifications.tsv."""
    output = Path(output)
    notes = load_user(output)
    g = int(group_id)
    entry = dict(notes.get(g) or {})
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    if choice is None:
        entry.pop("annotation", None)
    elif choice == "unknown":
        entry["annotation"] = {"status": "unknown", "set": stamp}
    else:
        h = read_hits(output)
        spec, rank = str(choice.get("spectrum", "")), int(choice.get("rank", 0))
        row = None if h is None else h[(h["group_id"] == g) & (h["spectrum"] == spec) & (h["rank"] == rank)]
        if row is None or not len(row):
            raise KeyError(f"feature {g} has no hit {rank} on the {spec} spectrum")
        r = row.iloc[0]
        info = _search_info(output)
        where = {d.get("name"): d.get("path") for d in info.get("libraries") or [] if isinstance(d, dict)}
        best = default_hits(h[h["group_id"] == g], default_copies(output))
        entry["annotation"] = {"status": "user", "confirmed": rank == 1 and len(best) > 0 and
                               spec == str(best["spectrum"].iloc[0]),
                               **{c: str(r[c]) for c in TEXT}, "rank": rank, "score": float(r["score"]),
                               "library_index": int(r["library_index"]),
                               "library": where.get(r.get("library"), info.get("library", "")),   # the hit's own
                               "method": info.get("method", ""), "set": stamp}
    notes[g] = entry
    _save_user(output, notes)
    write_table(output)
    return entry if any(entry.get(k) for k in PARTS) else None


def set_note(output, group_id: int, comment: str | None = None, stars=None) -> dict | None:
    """the user's comment and stars on one feature (None leaves that part as it is; "" / [] clear it). Rewrites
    feature_annotations.tsv; returns the feature's notes (None when nothing is left). ValueError on an unknown star."""
    output = Path(output)
    notes = load_user(output)
    g = int(group_id)
    entry = dict(notes.get(g) or {})
    if comment is not None:
        text = str(comment).strip()[:MAX_COMMENT]
        if text:
            entry["comment"] = text
        else:
            entry.pop("comment", None)
    if stars is not None:
        bad = [s for s in stars if s not in STARS]
        if bad:
            raise ValueError(f"unknown star {bad[0]!r}; one of {', '.join(STARS)}")
        keep = [s for s in STARS if s in set(stars)]
        if keep:
            entry["stars"] = keep
        else:
            entry.pop("stars", None)
    notes[g] = entry
    _save_user(output, notes)
    write_table(output)
    return entry if any(entry.get(k) for k in PARTS) else None


def effective(output) -> pd.DataFrame:
    """the annotation in force for every feature with MS2 and every feature with notes: COLUMNS. reviewed is "yes"
    when the user decided the annotation (picked or confirmed a hit, or marked the feature unknown)"""
    output = Path(output)
    mp = output / "ms2_map.tsv"
    groups = set(pd.read_csv(mp, sep="\t", usecols=["group_id"])["group_id"].astype(int)) if mp.exists() else set()
    notes = load_user(output)
    groups |= set(notes)
    best: dict[int, tuple] = {}
    h = read_hits(output)
    min_score = float(_search_info(output).get("min_score", 0.7))
    if h is not None and len(h):
        top = default_hits(h, default_copies(output))
        best = {int(r.group_id): r for r in top.itertuples(index=False)}
    rows = []
    for g in sorted(groups):
        b = best.get(g)
        e = notes.get(g) or {}
        row = {"group_id": g, "annotation": "", "source": "", "reviewed": "no", "score": np.nan, "spectrum": "",
               "adduct": "", "formula": "", "inchikey": "", "smiles": "", "best_hit": b.name if b is not None else "",
               "best_score": float(b.score) if b is not None else np.nan, "stars": ";".join(e.get("stars", [])),
               "comment": e.get("comment", "")}
        u = e.get("annotation")
        if u and u.get("status") == "unknown":
            row.update(annotation="unknown", source="user", reviewed="yes")
        elif u:
            row.update(annotation=u.get("name", ""), source="user", reviewed="yes", score=u.get("score", np.nan),
                       spectrum=u.get("spectrum", ""), adduct=u.get("precursor_type", ""), formula=u.get("formula", ""),
                       inchikey=u.get("inchikey", ""), smiles=u.get("smiles", ""))
        elif b is not None and b.score >= min_score:
            row.update(annotation=b.name, source="library", score=float(b.score), spectrum=b.spectrum,
                       adduct=b.precursor_type, formula=b.formula, inchikey=b.inchikey, smiles=b.smiles)
        rows.append(row)
    return pd.DataFrame(rows, columns=COLUMNS)


def write_table(output) -> Path:
    p = Path(output) / TABLE_FILE
    t = effective(output)
    t["comment"] = t["comment"].str.replace(r"[\t\r\n]+", " ", regex=True)      # one line per feature in a TSV
    t.to_csv(p, sep="\t", index=False, float_format="%.4f")
    return p


SEARCH_FILES = ("identifications.tsv", "identifications.msp", "identifications.json", "identifications_denoise.npz",
                TABLE_FILE)


def retire(output, keep_search: bool) -> None:
    """after the groups were rebuilt: move user_annotations.json aside (user_annotations.<time>.json, the ids it
    names now point at other features) and remove the earlier search's files (keep_search: it is about to be
    repeated, so say nothing)"""
    from .pipeline import log
    output = Path(output)
    p = output / USER_FILE
    if p.exists():
        old = output / f"user_annotations.{time.strftime('%Y%m%d-%H%M%S')}.json"
        p.replace(old)
        log(f"groups rebuilt: your annotations were moved to {old.name}; bring them back with Import annotations in the "
            f"app (Results), or: peak3d import-notes {output} --from {output}")
    gone = [n for n in SEARCH_FILES if (output / n).exists()]
    for n in gone:
        (output / n).unlink()
    if gone and not keep_search:
        log("groups rebuilt: the earlier identity search was removed (run it again with --library)")

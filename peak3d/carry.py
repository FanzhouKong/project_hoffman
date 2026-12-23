"""Carry the user's annotations, comments and stars over to another run of the same data.

Group ids mean nothing outside their own run, so every noted feature is found again by its peaks. The raw files are the
same whatever version of the picker read them: a feature's peak in a file has the same m/z and the same native (not
corrected) retention time in both runs' per-file tables. Each file in which the old feature was picked names the new
feature that holds that peak, and the new feature most files name gets the notes. Isomers stay apart, and a different
RT correction changes nothing. Only when the two runs share no per-file tables (other files, or another kernel) are
the aligned m/z and RT compared, and then only an unmistakable neighbour is taken.

Nothing is guessed: a feature whose files disagree, or that the new run does not report, is listed and left out. The
source is never changed. A run into a folder that holds notes first writes each noted feature's peaks into the notes
("where", stamp), because the tables that say what its group ids mean are about to be replaced; annotations.retire then
sets those notes aside as user_annotations.<time>.json, from which they can be imported again."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .annotations import PARTS, STARS, USER_FILE, _save_user, load_user, write_table

TABLE = "aligned_feature_table.tsv"
LOG_FILE = "annotation_import.tsv"
PPM = 10.0              # a peak's m/z in two versions (they can correct it differently: scan_mz, flank m/z of a saturated peak)
RT_MIN, RT_MAX = 0.02, 0.1   # min; within these, half the narrower of the two peaks' widths
POSITION_RT = 0.15      # min; aligned RT, only when no file is shared
MIN_SHARE = 0.3         # a match needs the peak found again in at least this share of the files compared
MAX_FILES = 40          # files kept per feature, its strongest


class NotesError(ValueError):
    """why nothing can be imported, in words for the user"""


def _tables(output) -> dict[str, Path]:
    """{file stem: per-file feature table}"""
    d = Path(output) / "features"
    return {p.name[:-4]: p for p in sorted(d.glob("*.tsv")) if p.name != "manifest.tsv" and not p.name.endswith("rejected.tsv")}


def _picks(tables: dict[str, Path]) -> dict[str, pd.DataFrame]:
    """the grouped picks of these files: mz, rt (native, min), fwhm, height, group_id; files not grouped yet are left out"""
    want = ("mz", "rt", "fwhm", "height", "group_id")

    def one(item):
        try:
            d = pd.read_csv(item[1], sep="\t", usecols=lambda c: c in want)
        except (OSError, ValueError):
            return item[0], None
        return item[0], d if set(want) <= set(d.columns) else None
    with ThreadPoolExecutor(8) as ex:
        return {s: d for s, d in ex.map(one, tables.items()) if d is not None}


def _positions(output) -> pd.DataFrame:
    return pd.read_csv(Path(output) / TABLE, sep="\t", usecols=["group_id", "mz", "rt"]).set_index("group_id")


def where(output, groups, stems=None) -> dict[int, dict]:
    """{group id: {"mz", "rt" (aligned, min), "files": {stem: [mz, native rt, fwhm]}}} of these groups of an output; stems:
    only these files. At most MAX_FILES files each, the strongest"""
    groups = {int(g) for g in groups}
    pos = _positions(output)
    out = {g: {"mz": float(pos.at[g, "mz"]), "rt": float(pos.at[g, "rt"]), "files": {}} for g in groups if g in pos.index}
    tables = {s: p for s, p in _tables(output).items() if stems is None or s in stems}
    rows = []
    for s, d in _picks(tables).items():
        d = d[d["group_id"].isin(groups)].sort_values("height", ascending=False).drop_duplicates("group_id")
        rows += [(int(g), float(h), s, float(m), float(r), float(w) if w == w else 0.0) for g, h, m, r, w in
                 zip(d["group_id"], d["height"], d["mz"], d["rt"], d["fwhm"])]
    for g, _, s, m, r, w in sorted(rows, key=lambda x: (x[0], -x[1], x[2])):
        if g in out and len(out[g]["files"]) < MAX_FILES:
            out[g]["files"][s] = [round(m, 6), round(r, 6), round(w, 6)]
    return out


def _read(path: Path) -> dict:
    """{group id: entry as in the file, "where" included} of a notes file"""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise NotesError(f"{path.name} could not be read: {e}") from None
    if "features" in d:
        return {int(k): dict(v) for k, v in d["features"].items()}
    return {int(k): {"annotation": v} for k, v in (d.get("annotations") or {}).items()}


def stamp(output) -> int:
    """write into user_annotations.json where each noted feature's peaks are ("where"), from this output's own tables;
    returns how many. To be called while those tables still belong to the notes"""
    p = Path(output) / USER_FILE
    if not p.exists() or not (Path(output) / TABLE).exists():
        return 0
    notes = _read(p)
    at = where(output, [g for g, e in notes.items() if "where" not in e])
    for g, w in at.items():
        notes[g]["where"] = w
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps({"version": 2, "features": {str(k): notes[k] for k in sorted(notes)}}), encoding="utf-8")
    tmp.replace(p)
    return len(at)


def set_aside(output) -> list[Path]:
    """the notes earlier runs in this folder set aside, newest first"""
    return sorted(Path(output).glob("user_annotations.*.json"), key=lambda p: p.name, reverse=True)


def sources(output) -> list[dict]:
    """the notes set aside in this folder: {"name", "n" notes, "usable": their positions were saved, "when"}"""
    out = []
    for p in set_aside(output):
        try:
            notes = _read(p)
        except NotesError:
            continue
        out.append({"name": p.name, "n": len(notes), "usable": any("where" in e for e in notes.values()),
                    "when": time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))})
    return out


def _polarity(output) -> str | None:
    try:
        return (json.loads((Path(output) / "params.json").read_text(encoding="utf-8")).get("options") or {}).get("polarity")
    except (OSError, ValueError):
        return None


def load_source(source, target, name: str | None = None) -> tuple[dict, str]:
    """({old group id: entry with "where"}, what it was read from). source: a results folder; its current notes, or for the
    target itself (or a folder without current notes) those set aside there: name, else the newest usable one"""
    source, target = Path(source), Path(target)
    if not source.is_dir():
        raise NotesError(f"not a results folder: {source}")
    live = source / USER_FILE
    same = source.resolve() == target.resolve()
    if live.exists() and not same and not name:
        if not (source / TABLE).exists():
            raise NotesError(f"{source} has notes but no {TABLE} to say which features they are for")
        a, b = _polarity(source), _polarity(target)
        if a and b and a != b:
            raise NotesError(f"these results are in different ion modes ({a} and {b})")
        notes = _read(live)
        stems = set(_tables(source)) & set(_tables(target))
        at = where(source, notes, stems or None)
        return {g: {**{k: v for k, v in e.items() if k in PARTS}, **({"where": at[g]} if g in at else {})}
                for g, e in notes.items()}, source.name
    old = [p for p in set_aside(source) if name is None or p.name == name]
    if not old:
        raise NotesError(f"no annotations, comments or stars in {source}" if not same else
                         "no annotations were set aside in this folder; choose the earlier results folder")
    for p in old:
        notes = _read(p)
        if any("where" in e for e in notes.values()):
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))
            return notes, f"the earlier run in this folder ({when})" if same else f"{source.name} (set aside {when})"
    raise NotesError(f"{old[0].name} was set aside by a version up to 1.4.1, which did not save where the features are, and the "
                     "tables it refers to were replaced: these notes cannot be matched")


def match(notes: dict, target) -> pd.DataFrame:
    """one row per noted feature: group_id (old), new_group_id (-1: none), status (matched, not reported: its peaks are
    there but the new run dropped the feature; unclear; not found), n_same of n_files compared (0 of 0: by position)"""
    pos = _positions(target)
    tables = _tables(target)
    at = {g: e.get("where") for g, e in notes.items()}
    need: dict[str, list] = {}
    for g, w in at.items():
        for s, v in ((w or {}).get("files") or {}).items():
            if s in tables:
                need.setdefault(s, []).append((g, *v))
    votes: dict[int, dict[int, int]] = {}
    tested: dict[int, int] = {}
    for s, d in _picks({s: tables[s] for s in need}).items():
        d = d.sort_values("mz", kind="stable")
        mz, rt, fw, gid = (d[c].to_numpy(float) for c in ("mz", "rt", "fwhm", "group_id"))
        fw = np.where(np.isfinite(fw), fw, 0.0)
        for g, m, r, w in need[s]:
            tested[g] = tested.get(g, 0) + 1
            lo, hi = np.searchsorted(mz, m * (1 - PPM * 1e-6)), np.searchsorted(mz, m * (1 + PPM * 1e-6), side="right")
            dt = np.abs(rt[lo:hi] - r)
            ok = np.flatnonzero(dt <= np.clip(0.5 * np.minimum(fw[lo:hi], w), RT_MIN, RT_MAX))
            if len(ok):
                k = int(gid[lo + ok[np.argmin(dt[ok])]])
                v = votes.setdefault(g, {})
                v[k] = v.get(k, 0) + 1
    pm, pr = pos["mz"].to_numpy(float), pos["rt"].to_numpy(float)
    ids = pos.index.to_numpy()
    reported = set(ids.tolist())
    rows = []
    for g in sorted(notes):
        w, new, status, n = at[g], -1, "not found", 0
        t = tested.get(g, 0)
        if t:
            v = votes.get(g, {})
            if v:
                k, n = max(v.items(), key=lambda x: (x[1], x[0] in reported, -x[0]))
                if 2 * n <= sum(v.values()) or n < MIN_SHARE * t:
                    status = "unclear"
                else:
                    new, status = k, "matched" if k in reported else "not reported"
        elif w:
            near = np.flatnonzero((np.abs(pm / w["mz"] - 1) <= PPM * 1e-6) & (np.abs(pr - w["rt"]) <= POSITION_RT))
            if len(near):
                near = near[np.argsort(np.abs(pr[near] - w["rt"]), kind="stable")]
                dt = np.abs(pr[near] - w["rt"])
                if len(near) > 1 and dt[1] < max(2 * dt[0], 0.05):
                    status = "unclear"
                else:
                    new, status = int(ids[near[0]]), "matched"
        rows.append(dict(group_id=g, new_group_id=new, status=status, n_same=n, n_files=t,
                         mz=w["mz"] if w else np.nan, rt_s=60 * w["rt"] if w else np.nan))
    r = pd.DataFrame(rows, columns=["group_id", "new_group_id", "status", "n_same", "n_files", "mz", "rt_s"])
    hit = r["status"].eq("matched")
    for c, k, f in (("new_mz", "mz", 1.0), ("new_rt_s", "rt", 60.0)):
        r[c] = np.nan
        r.loc[hit, c] = pos[k].reindex(r.loc[hit, "new_group_id"]).to_numpy() * f
    return r


def _label(e: dict) -> str:
    a = e.get("annotation") or {}
    return "unknown" if a.get("status") == "unknown" else str(a.get("name") or "")


def import_notes(target, source, name: str | None = None, replace: bool = False, apply: bool = True) -> dict:
    """bring the notes of source (load_source) to the target's features. A part (annotation, comment, stars) the target's
    feature already has stays, unless replace. apply=False: only say what would happen. Returns {"n" notes, "n_matched",
    "n_imported" old features that gave something, "n_kept" matched features with a note of their own that stays,
    "n_merged" (two old features are one now and both had this part: the better-supported one's is taken),
    "n_not_reported", "n_unclear", "n_not_found", "text", "source", "rows": one per old feature}; an applied import writes the rows to
    annotation_import.tsv. NotesError when there is nothing to import"""
    target = Path(target)
    if not (target / TABLE).exists():
        raise NotesError(f"not a results folder: {target}")
    notes, origin = load_source(source, target, name)
    notes = {g: e for g, e in notes.items() if any(e.get(k) for k in PARTS)}
    if not notes:
        raise NotesError(f"no annotations, comments or stars in {origin}")
    r = match(notes, target)
    here = load_user(target)
    stamp_ = time.strftime("%Y-%m-%d %H:%M:%S")
    result = {}
    given: dict[int, set] = {}          # parts a new feature got from this import: two old features can meet in one
    # the best-supported old feature first: when two were merged into one, it decides, the other fills in what is missing
    order = r[r["status"] == "matched"].sort_values(["n_same", "group_id"], ascending=[False, True])
    for x in order.itertuples():
        e, g = notes[x.group_id], int(x.new_group_id)
        cur = dict(here.get(g) or {})
        got = given.setdefault(g, set())
        took, kept, merged = [], [], []
        for k in PARTS:
            if not e.get(k) or (k == "stars" and not [s for s in STARS if s in e[k]]):
                continue
            if cur.get(k) and cur[k] == e[k]:
                continue
            if cur.get(k) and (k in got or not replace):
                (merged if k in got else kept).append(k)
                continue
            cur[k] = [s for s in STARS if s in e[k]] if k == "stars" else e[k]
            took.append(k)
            got.add(k)
        if took:
            cur["imported"] = {"from": origin, "group_id": int(x.group_id), "set": stamp_}
            here[g] = cur
        result[x.group_id] = (took, kept, merged)
    r["annotation"] = [_label(notes[g]) for g in r["group_id"]]
    for i, c in enumerate(("imported", "kept_here", "merged")):      # merged: another old feature gave this part already
        r[c] = ["; ".join(result.get(g, ([], [], []))[i]) for g in r["group_id"]]
    n = {s: int((r["status"] == s).sum()) for s in ("matched", "not reported", "unclear", "not found")}
    out = {"source": origin, "n": len(r), "n_matched": n["matched"], "n_imported": int((r["imported"] != "").sum()),
           "n_kept": int((r["kept_here"] != "").sum()), "n_merged": int((r["merged"] != "").sum()),
           "n_not_reported": n["not reported"], "n_unclear": n["unclear"],
           "n_not_found": n["not found"]}
    text = f"{out['n_imported']} of {out['n']} annotated features {'imported' if apply else 'can be imported'} from {origin}"
    more = [f"{v} {t}" for v, t in ((out["n_kept"], "with a note of yours here that stays"),
                                    (out["n_merged"], "merged with another annotated feature"),
                                    (int((r["status"].eq("matched") & (r[["imported", "kept_here", "merged"]] == "").all(axis=1)).sum()),
                                     "the same here already"),
                                    (out["n_not_reported"], "no longer reported"), (out["n_unclear"], "unclear"),
                                    (out["n_not_found"], "not found")) if v]
    out["text"] = text + (f" ({', '.join(more)})" if more else "")
    if apply:
        if out["n_imported"]:
            _save_user(target, here)
            write_table(target)
        r.to_csv(target / LOG_FILE, sep="\t", index=False, float_format="%.6f")
    out["rows"] = json.loads(r.to_json(orient="records"))
    return out

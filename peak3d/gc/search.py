"""Library search of a GC-MS output's deconvolved spectra, and the spectra that hold one aligned ion.

An EI run has no MS2: what is searched is the deconvolution's spectra (library.search, unit- or accurate-mass EI
libraries, within the retention-index window when the runs have a ladder).

  annotate       each compound's reference spectrum (the one the Compounds tab shows): its hits, the best one at
                 min_similarity the compound's annotation. `peak3d gc` runs it as its last stage; search_output
                 runs it again on a finished output with other libraries or settings (the app's Identity search)
  ion_spectra    for one aligned ion (a row of the ion table), in every file where it was picked: the deconvolved
                 spectra that hold it (its own component first, then any co-eluting component its m/z was shared
                 with), each searched with the libraries and settings of the output's last search
  ion_links      for every aligned ion, the compound its own components belong to in most files (the ion table's
                 link to the Compounds tab)

Libraries are kept in memory once read (keyed on path, size and time), as are their prepared (sorted, weighted,
indexed) forms, so searching again after a change of settings does not read them again."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import library as L
from . import ri as RI

HIT_SPECTRA = 3            # library spectra kept per compound, best hits first (the viewer's head-to-tail plot)
ION_TOL, ION_PPM = 0.003, 10.0     # an accurate-mass ion is in a spectrum within max(3 mDa, 10 ppm)
_LIBS: dict = {}           # (path, size, mtime_ns, ri_type) -> EiLibrary
_PREPS: dict = {}          # (library key, intensity power, mass power, unit) -> Prepared
_LINKS: dict = {}          # output -> (stamp, per-file ion index)
_LOCK = threading.Lock()


def log(msg):
    print(f"[peak3d gc] {msg}", flush=True)


def _lib_key(path: Path, ri_type: str) -> tuple:
    st = path.stat()
    return (str(path.resolve()), st.st_size, st.st_mtime_ns, ri_type)


def load_library(path, ri_type: str = "semi", cache_dir=None) -> tuple[L.EiLibrary, tuple]:
    """an EI library (library.load, its parsed copy in cache_dir), kept in memory for later searches; and its key"""
    path = Path(path).expanduser()
    key = _lib_key(path, ri_type)
    with _LOCK:
        lib = _LIBS.get(key)
    if lib is None:
        lib = L.load(path, cache_dir, ri_type)
        with _LOCK:
            for k in [k for k in _LIBS if k[0] == key[0]]:          # an older copy of the same file
                _LIBS.pop(k, None)
                for p in [p for p in _PREPS if p[0] == k]:
                    _PREPS.pop(p, None)
            _LIBS[key] = lib
    return lib, key


def prepared(lib: L.EiLibrary, key: tuple, P: L.SearchParams) -> L.Prepared:
    pk = (key, P.intensity_power, P.mass_power, bool(P.unit_mass or lib.nominal))
    with _LOCK:
        prep = _PREPS.get(pk)
    if prep is None:
        prep = L.prepare(lib, P)
        with _LOCK:
            _PREPS[pk] = prep
    return prep


# ------------------------------------------------------------------ settings ---
def run_settings(gc_dir: Path) -> dict:
    """what the GC stage recorded that a search needs: unit_mass, mz_range (the m/z the runs acquired), the ladder
    (kind, members found), the last search's libraries / min_similarity / ri_tol / ri_type"""
    p = json.loads((gc_dir / "params.json").read_text()) if (gc_dir / "params.json").exists() else {}
    files = p.get("files") or []
    lo = [f.get("mz_lo") for f in files if f.get("mz_lo")]
    hi = [f.get("mz_hi") for f in files if f.get("mz_hi")]
    return dict(unit_mass=bool(p.get("unit_mass")), mz_range=(min(lo), max(hi)) if lo and hi else None,
                ladder=p.get("ladder"), n_ladder=int(p.get("n_ladder") or 0), libraries=list(p.get("libraries") or []),
                min_similarity=float(p.get("min_similarity") if p.get("min_similarity") is not None else 0.7),
                ri_tol=p.get("ri_tol"), ri_type=p.get("ri_type") or "semi", search=p.get("search") or {}, params=p)


def search_params(unit: bool, has_ri: bool, kind, ri_tol, base: L.SearchParams | None = None) -> L.SearchParams:
    """the search's settings: nominal-mass comparison for unit-resolution runs; the retention-index window when the
    compounds have an index (ri_tol, default per ladder kind; none without a ladder)"""
    SP = L.SearchParams(**vars(base)) if base is not None else L.SearchParams()
    SP.unit_mass = bool(unit)
    if has_ri and ri_tol is not None and np.isfinite(float(ri_tol)):
        SP.ri_tol = float(ri_tol)
    elif has_ri and not np.isfinite(SP.ri_tol):
        SP.ri_tol = RI.RI_TOL.get(kind or "", float("nan"))
    if not has_ri:
        SP.ri_tol = float("nan")
    return SP


# ------------------------------------------------------------------ compounds ---
def _hit_spectra(path: Path, hits: pd.DataFrame, libraries) -> None:
    """the library spectra of these hits (their records in libraries[hit _lib]) as one file: compound_id and rank
    per spectrum, then off / mz / inten"""
    mzs, its, counts = [], [], []
    for k, i in zip(hits["_lib"].to_numpy(np.int64), hits["library_index"].to_numpy(np.int64)):
        lib = libraries[k]
        a, b = int(lib.off[i]), int(lib.off[i + 1])
        mzs.append(np.asarray(lib.mz[a:b], np.float64))
        its.append(np.asarray(lib.inten[a:b], np.float32))
        counts.append(b - a)
    np.savez(path, compound_id=hits["compound_id"].to_numpy(np.int64), rank=hits["rank"].to_numpy(np.int64),
             off=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
             mz=np.concatenate(mzs) if mzs else np.zeros(0), inten=np.concatenate(its) if its else np.zeros(0, np.float32))


ANNOTATION = ("name", "formula", "inchikey", "match", "reverse", "library_ri", "delta_ri")


def annotate(compounds: pd.DataFrame, c_off, c_mz, c_ab, libraries, gc_dir: Path, unit: bool, mz_range, kind,
             min_similarity: float = 0.7, ri_tol=None, ri_type: str = "semi", search: L.SearchParams | None = None,
             cache_dir=None) -> tuple[pd.DataFrame, dict]:
    """Search every compound's reference spectrum (CSR c_off / c_mz / c_ab, compounds' rows) in the libraries;
    the best hit at min_similarity becomes the compound's annotation (columns ANNOTATION of compounds, set in
    place). Writes gc_dir/hit_spectra.npz (the best HIT_SPECTRA library spectra per compound) and returns (hits
    with compound_id, HIT_COLUMNS[1:]; what was done: libraries [{path, name, n}], ri_tol, search_s, n_annotated)."""
    hits = pd.DataFrame(columns=["compound_id"] + L.HIT_COLUMNS[1:])
    for c in ("name", "formula", "inchikey"):
        compounds[c] = ""
    for c in ("match", "reverse", "library_ri", "delta_ri"):
        compounds[c] = np.nan
    libs = [Path(p).expanduser() for p in ([libraries] if isinstance(libraries, (str, Path)) else (libraries or []))]
    (gc_dir / "hit_spectra.npz").unlink(missing_ok=True)          # an earlier search's
    has_ri = bool("ri" in compounds and compounds["ri"].notna().any())
    SP = search_params(unit, has_ri, kind, ri_tol, search)
    done = dict(libraries=[], ri_tol=SP.ri_tol if np.isfinite(SP.ri_tol) else None, search_s=0.0, n_annotated=0,
                min_matched=SP.min_matched)
    if not libs or not len(compounds):
        return hits, done
    tic = time.perf_counter()
    parts, loaded = [], []
    for p in libs:
        lib, key = load_library(p, ri_type, cache_dir if cache_dir is not None else gc_dir / ".library_cache")
        h = L.search(c_off, c_mz, c_ab, prepared(lib, key, SP), compounds["ri"].values if has_ri else None, SP, mz_range,
                     p.name)
        h["_lib"] = len(loaded)
        loaded.append(lib)
        parts.append(h)
        done["libraries"].append(dict(path=str(p), name=p.name, n=len(lib), nominal=bool(lib.nominal),
                                      n_ri=int(np.isfinite(lib.ri).sum())))
        log(f"library {p.name}: {len(lib)} spectra ({'unit' if lib.nominal else 'accurate'} mass, "
            f"{int(np.isfinite(lib.ri).sum())} with a retention index), {h['query'].nunique()} compounds with a hit")
    hits = pd.concat(parts, ignore_index=True).sort_values(["query", "match"], ascending=[True, False], kind="stable")
    hits["rank"] = hits.groupby("query").cumcount() + 1
    hits = hits.rename(columns={"query": "compound_id"})
    hits["compound_id"] = compounds["compound_id"].to_numpy(np.int64)[hits["compound_id"].to_numpy(np.int64)]
    _hit_spectra(gc_dir / "hit_spectra.npz", hits[hits["rank"] <= HIT_SPECTRA], loaded)
    hits = hits.drop(columns="_lib").reset_index(drop=True)
    top = hits[(hits["rank"] == 1) & (hits["match"] >= min_similarity)].set_index("compound_id")
    row = pd.Series(np.arange(len(compounds)), index=compounds["compound_id"].to_numpy(np.int64))
    at = row.loc[top.index].to_numpy()
    for c in ANNOTATION:
        compounds.loc[compounds.index[at], c] = top[c].values
    done["search_s"] = round(time.perf_counter() - tic, 3)
    done["n_annotated"] = int(len(top))
    log(f"{len(top)} of {len(compounds)} compounds annotated at match >= {min_similarity:g} ({done['search_s']} s)")
    return hits, done


def reference_spectra(gc_dir: Path, compounds: pd.DataFrame):
    """the compounds' reference spectra (their reference file's component) as CSR: off, mz, abundance"""
    n = len(compounds)
    mzs, abs_ = [np.zeros(0)] * n, [np.zeros(0)] * n
    ref = compounds["reference_file"].astype(str).to_numpy()
    refc = pd.to_numeric(compounds["reference_component"], errors="coerce").fillna(-1).to_numpy(np.int64)
    for stem in np.unique(ref):
        f = gc_dir / "components" / f"{stem}.npz"
        if not f.exists():
            continue
        with np.load(f) as z:
            off, mz, ab = z["off"], z["mz"], z["abundance"]
        for k in np.flatnonzero(ref == stem):
            c = int(refc[k])
            if 0 <= c < len(off) - 1:
                mzs[k], abs_[k] = mz[off[c]:off[c + 1]], ab[off[c]:off[c + 1]]
    counts = np.array([len(m) for m in mzs], np.int64)
    return (np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
            np.concatenate(mzs).astype(np.float64) if n else np.zeros(0),
            np.concatenate(abs_).astype(np.float64) if n else np.zeros(0))


def _text(path: Path, text=()) -> pd.DataFrame:
    t = pd.read_csv(path, sep="\t", keep_default_na=False, na_values=[""], dtype={c: str for c in text})
    for c in text:
        if c in t:
            t[c] = t[c].fillna("").astype(str)
    return t


def search_output(output, libraries, min_similarity: float | None = None, ri_tol=None, ri_type: str | None = None,
                  search: L.SearchParams | None = None) -> dict:
    """Search a finished GC-MS output's compounds again (no deconvolution): libraries replace the last search's.
    Rewrites gc/identifications.tsv, gc/hit_spectra.npz, the annotation columns of gc/compounds.tsv, the name
    column of gc/compound_table.tsv, the names in gc/spectra.msp and the search's part of gc/params.json; returns
    gc/params.json's search summary. min_similarity / ri_tol / ri_type: None keeps the last search's (ri_tol None
    and no earlier value: the ladder kind's default)."""
    from .pipeline import _write
    output = Path(output)
    gc_dir = output / "gc"
    if not (gc_dir / "compounds.tsv").exists():
        raise FileNotFoundError(f"no GC results in {output} (peak3d gc, or peak3d process --mode gc, writes gc/)")
    S = run_settings(gc_dir)
    min_similarity = S["min_similarity"] if min_similarity is None else float(min_similarity)
    ri_type = S["ri_type"] if ri_type is None else ri_type
    comp = _text(gc_dir / "compounds.tsv", ("name", "formula", "inchikey", "reference_file"))
    c_off, c_mz, c_ab = reference_spectra(gc_dir, comp)
    hits, done = annotate(comp, c_off, c_mz, c_ab, libraries, gc_dir, S["unit_mass"], S["mz_range"], S["ladder"],
                          min_similarity, ri_tol, ri_type, search)
    _write(comp, gc_dir / "compounds.tsv")
    ct = gc_dir / "compound_table.tsv"
    if ct.exists():
        with open(ct, encoding="utf-8") as fh:
            cols = fh.readline().rstrip("\r\n").split("\t")
        t = pd.read_csv(ct, sep="\t", dtype={cols[4]: str}, keep_default_na=False, na_values=[""])
        name = pd.Series(comp["name"].to_numpy(), index=comp["compound_id"].to_numpy(np.int64))
        t[cols[4]] = name.reindex(t[cols[0]].to_numpy(np.int64)).fillna("").to_numpy()
        _write(t, ct)
    hits.to_csv(gc_dir / "identifications.tsv", sep="\t", index=False, float_format="%.6g")
    L.write_msp(gc_dir / "spectra.msp",
                [f"compound {k}" + (f" | {n}" if n else "") for k, n in zip(comp["compound_id"], comp["name"])],
                c_off, c_mz, c_ab, comp["ri"].values if "ri" in comp else None, comp["rt"].values)
    p = S["params"]
    p.update(libraries=[d["path"] for d in done["libraries"]], min_similarity=min_similarity, ri_tol=done["ri_tol"],
             ri_type=ri_type, search=dict(done, searched=time.strftime("%Y-%m-%d %H:%M:%S")))
    p.setdefault("stage_times_s", {})["search_s"] = done["search_s"]
    (gc_dir / "params.json").write_text(json.dumps(p, indent=1, default=str))
    return p["search"]


# ------------------------------------------------------------------ ions ---
def _stamp(output: Path) -> tuple:
    names = [output / "aligned_feature_table.tsv", output / "gc" / "compounds.tsv"]
    return tuple(f.stat().st_mtime_ns if f.exists() else 0 for f in names)


def ion_index(output) -> dict:
    """per file (stem): its picked ions with their aligned row and deconvolution component: arrays feature_id,
    group_id, mz (nominal for unit-resolution runs), scan_apex, rt (minutes), component; and the file's components
    (component_id, compound_id, scan_min, scan_max, rt, ri) and mass scale. Kept in memory until the ion table or
    the compounds change."""
    output = Path(output)
    key = _stamp(output)
    with _LOCK:
        hit = _LINKS.get(str(output))
    if hit and hit[0] == key:
        return hit[1]
    gc_dir = output / "gc"
    stems = sorted(p.name[:-len(".features.tsv")] for p in (gc_dir / "components").glob("*.features.tsv"))
    # the GC stage copies the columns needed into its own per-ion table; an output made before that (or aligned
    # again after the GC stage) is read from the feature tables
    cols = ["feature_id", "group_id", "mz", "rt", "scan_apex"]
    fresh = key[0] <= key[1]
    idx = {}
    for s in stems:
        fct = gc_dir / "components" / f"{s}.features.tsv"
        with open(fct, encoding="utf-8") as fh:
            own = set(fh.readline().rstrip("\r\n").split("\t"))
        if fresh and own >= set(cols):
            fc = pd.read_csv(fct, sep="\t", usecols=cols + ["component_id"])
            f = fc
        else:
            ft = output / "features" / f"{s}.tsv"
            if not ft.exists():
                continue
            with open(ft, encoding="utf-8") as fh:
                head = fh.readline().rstrip("\r\n").split("\t")
            if "group_id" not in head:
                continue
            f = pd.read_csv(ft, sep="\t", usecols=cols)
            fc = pd.read_csv(fct, sep="\t", usecols=["feature_id", "component_id"])
        comp = pd.read_csv(gc_dir / "components" / f"{s}.tsv", sep="\t")
        pj = output / "features" / f"{s}.params.json"
        scale = float((json.loads(pj.read_text()).get("mass_scale") if pj.exists() else None) or 1.0)
        cmap = pd.Series(fc["component_id"].to_numpy(np.int64), index=fc["feature_id"].to_numpy(np.int64))
        g = pd.to_numeric(f["group_id"], errors="coerce").fillna(-1).to_numpy(np.int64)
        mz = f["mz"].to_numpy(np.float64)
        idx[s] = dict(feature_id=f["feature_id"].to_numpy(np.int64), group_id=g,
                      mz=np.rint(mz / scale) if scale != 1.0 else mz, scan_apex=f["scan_apex"].to_numpy(np.int64),
                      rt=f["rt"].to_numpy(np.float64),
                      component=cmap.reindex(f["feature_id"].to_numpy(np.int64)).fillna(-1).to_numpy(np.int64),
                      comp_id=comp["component_id"].to_numpy(np.int64),
                      compound=(comp["compound_id"] if "compound_id" in comp else pd.Series(-1, index=comp.index))
                      .fillna(-1).to_numpy(np.int64),
                      scan_min=comp["scan_min"].to_numpy(np.int64), scan_max=comp["scan_max"].to_numpy(np.int64),
                      c_rt=comp["rt"].to_numpy(np.float64),
                      c_ri=(comp["ri"] if "ri" in comp else pd.Series(np.nan, index=comp.index)).to_numpy(np.float64),
                      scale=scale)
    with _LOCK:
        if len(_LINKS) > 4:
            _LINKS.clear()
        _LINKS[str(output)] = (key, idx)
    return idx


def ion_links(output) -> pd.DataFrame:
    """per aligned ion (group_id) whose own component is part of a compound in at least one file: the compound
    (compound_id) it belongs to in most files (ties: the lower id), n_files there, n_picked (files where it was
    picked in any component of a compound)"""
    idx = ion_index(output)
    parts = []
    for s, d in idx.items():
        comp_of = pd.Series(d["compound"], index=d["comp_id"])
        c = comp_of.reindex(d["component"]).fillna(-1).to_numpy(np.int64)
        ok = (d["group_id"] >= 0) & (c >= 0)
        if ok.any():
            parts.append(pd.DataFrame({"group_id": d["group_id"][ok], "compound_id": c[ok]}).drop_duplicates())
    if not parts:
        return pd.DataFrame(columns=["group_id", "compound_id", "n_files", "n_picked"])
    t = pd.concat(parts, ignore_index=True)
    n = t.groupby(["group_id", "compound_id"]).size().rename("n_files").reset_index()
    picked = n.groupby("group_id")["n_files"].sum().rename("n_picked")
    best = n.sort_values(["group_id", "n_files", "compound_id"], ascending=[True, False, True], kind="stable") \
        .drop_duplicates("group_id")
    return best.join(picked, on="group_id").reset_index(drop=True)


def ion_spectra(output, group_id: int, max_hits: int = 10) -> dict:
    """One aligned ion in every file where it was picked: the deconvolved spectra that hold it at its apex (its own
    component first, then the others whose spectrum holds its m/z and whose bounds hold its apex, by the ion's
    abundance in them), each with its hits in the libraries of the output's last search (its settings: minimum
    similarity, retention-index window). Answer: {group_id, unit, searched, libraries, min_similarity, ri_tol,
    files: [{file, feature_id, rt_s, spectra: [{component, compound_id, own, rt_s, ri, ion_mz, ion_abundance,
    ion_rel, mz, ab, shared, hits: [{rank, match, reverse, n_matched, name, formula, inchikey, library, library_ri,
    delta_ri, spec}]}]}], library_spectra: [{mz, inten}] (spec indexes them)}"""
    output = Path(output)
    gc_dir = output / "gc"
    g = int(group_id)
    S = run_settings(gc_dir)
    idx = ion_index(output)
    files, queries = [], []          # queries: (file entry, spectrum entry, mz, ab, ri)
    for s, d in idx.items():
        rows = np.flatnonzero(d["group_id"] == g)
        if not len(rows):
            continue
        with np.load(gc_dir / "components" / f"{s}.npz") as z:
            off, mz, ab, sh = z["off"], z["mz"], z["abundance"], z["shared"]
        entry = {"file": s, "feature_id": int(d["feature_id"][rows[0]]), "rt_s": round(60.0 * float(d["rt"][rows[0]]), 3),
                 "spectra": []}
        seen = set()
        for r in rows:
            own, scan, imz = int(d["component"][r]), int(d["scan_apex"][r]), float(d["mz"][r])
            tol = 0.25 if S["unit_mass"] or d["scale"] != 1.0 else max(ION_TOL, ION_PPM * 1e-6 * imz)
            found = []
            for c in np.flatnonzero((d["scan_min"] <= scan) & (d["scan_max"] >= scan)):
                k = int(d["comp_id"][c])
                if k in seen or not 0 <= k < len(off) - 1:
                    continue
                m = mz[off[k]:off[k + 1]]
                a0, a1 = np.searchsorted(m, imz - tol), np.searchsorted(m, imz + tol, side="right")
                if a1 > a0 or k == own:
                    v = float(ab[off[k]:off[k + 1]][a0:a1].max()) if a1 > a0 else 0.0
                    found.append((k != own, -v, k, c, v))
            for _, _, k, c, v in sorted(found):
                seen.add(k)
                a, b = int(off[k]), int(off[k + 1])
                top = float(ab[a:b].max()) if b > a else 0.0
                sp = {"component": k, "compound_id": int(d["compound"][c]), "own": k == own,
                      "rt_s": round(60.0 * float(d["c_rt"][c]), 3),
                      "ri": float(d["c_ri"][c]) if np.isfinite(d["c_ri"][c]) else None,
                      "ion_mz": imz, "ion_abundance": v, "ion_rel": round(100.0 * v / top, 2) if top > 0 else 0.0,
                      "mz": mz[a:b].tolist(), "ab": [float(f"{x:.5g}") for x in ab[a:b].tolist()],
                      "shared": sh[a:b].astype(int).tolist(), "hits": []}
                entry["spectra"].append(sp)
                queries.append((sp, mz[a:b], ab[a:b], d["c_ri"][c]))
        if entry["spectra"]:
            files.append(entry)
    out = {"group_id": g, "unit": bool(S["unit_mass"]), "searched": bool(S["libraries"]),
           "libraries": [Path(p).name for p in S["libraries"]], "min_similarity": S["min_similarity"],
           "ri_tol": S["ri_tol"], "files": files, "library_spectra": []}
    libs = [Path(p) for p in S["libraries"] if Path(p).expanduser().is_file()]
    if not queries or not libs:
        return out
    q_off = np.concatenate([[0], np.cumsum([len(q[1]) for q in queries])]).astype(np.int64)
    q_mz = np.concatenate([q[1] for q in queries]).astype(np.float64)
    q_ab = np.concatenate([q[2] for q in queries]).astype(np.float64)
    q_ri = np.array([q[3] for q in queries], np.float64)
    has_ri = bool(np.isfinite(q_ri).any())
    SP = search_params(S["unit_mass"], has_ri, S["ladder"], S["ri_tol"])
    SP.top_k = int(max_hits)
    spec_at = {}
    parts = []
    for li, p in enumerate(libs):
        lib, key = load_library(p, S["ri_type"], gc_dir / ".library_cache")
        h = L.search(q_off, q_mz, q_ab, prepared(lib, key, SP), q_ri if has_ri else None, SP, S["mz_range"], p.name)
        h["lib_k"] = li
        parts.append((h, lib))
    allh = pd.concat([h for h, _ in parts], ignore_index=True).sort_values(["query", "match"], ascending=[True, False],
                                                                          kind="stable")
    allh["rank"] = allh.groupby("query").cumcount() + 1
    allh = allh[allh["rank"] <= max_hits]
    for r in allh.itertuples(index=False):
        lib = parts[int(r.lib_k)][1]
        k = (int(r.lib_k), int(r.library_index))
        if k not in spec_at:
            a, b = int(lib.off[r.library_index]), int(lib.off[r.library_index + 1])
            spec_at[k] = len(out["library_spectra"])
            out["library_spectra"].append({"mz": lib.mz[a:b].tolist(), "inten": lib.inten[a:b].astype(float).tolist()})
        queries[int(r.query)][0]["hits"].append({
            "rank": int(r.rank), "match": float(r.match), "reverse": float(r.reverse), "n_matched": int(r.n_matched),
            "name": str(r.name), "formula": str(r.formula), "inchikey": str(r.inchikey), "library": str(r.library),
            "library_ri": float(r.library_ri) if np.isfinite(r.library_ri) else None,
            "delta_ri": float(r.delta_ri) if np.isfinite(r.delta_ri) else None, "spec": spec_at[k]})
    return out

"""``peak3d gui``: a local web app on the Python standard library. The browser is only the window; runs
execute here as ``python -m peak3d process ...`` subprocesses, so the GUI computes exactly what the CLI
computes and a run survives a closed browser tab.

Security: the server reads folders and starts processes, so every request needs the session token
(printed in the start-up link, then kept in a SameSite cookie), the Host header must be an IP literal or
localhost (blocks DNS rebinding), and ``--root`` confines browsing, inputs and outputs to one folder."""
from __future__ import annotations

import argparse
import collections
import gzip
import html
import ipaddress
import json
import math
import mimetypes
import os
import platform
import re
import secrets
import signal
import string
import subprocess
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

from .. import __version__
from ..estimate import VARIANT, VARIANT_SETS
from ..library import LIBRARY_SUFFIXES
from . import bundle, report, subset

STATIC = report.STATIC
APP_SCRIPTS = (*report.SCRIPTS, "app.js")
COOKIE = "peak3d_token"
# how to start `peak3d ...`: inside the standalone app the program itself is the command line
PEAK3D_CMD = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "peak3d"]
# set: picker overrides stay on the command line, so a GUI run is always the variant the bar shows
SKIP_OPTIONS = {"help", "input", "output", "cache_dir", "set", "kernel", "mzml_dir"}
KERNELS = ("peak3d", "asari", "masscube")      # peak3d runs `process`; the others `external --kernel NAME`
VARIANT_NOTE = " ".join(f"{k}={str(v).lower() if isinstance(v, bool) else v}" for k, v in VARIANT_SETS.items())
# output files the viewer may download (by name, from a peak3d output folder)
RESULT_FILES = ("aligned_feature_table.tsv", "aligned_feature_area.tsv", "aligned_feature_height.tsv", "filled_mask.tsv",
                "saturated_mask.tsv",
                "presence_mask.tsv", "params.json", "ms2_spectra.msp", "ms2_consensus.msp", "ms2_spectra_denoised.msp",
                "ms2_consensus_denoised.msp", "ms2_map.tsv", "identifications.tsv", "feature_annotations.tsv", "annotation_import.tsv",
                "background_groups.tsv", "network_rows.tsv", "joined_rows.tsv")
CACHED_OUTPUTS = 3      # results folders whose bundles the server keeps in memory
REFRESH_DELAY = 3.0     # s after the last annotation before report.html is rewritten (clicks come in bursts)
RT_COLS = ("rt", "rt_min", "rt_max", "rt_sd")    # minutes in the tables; the GUI shows and exports seconds

# stage markers in the pipeline log -> (stage, progress fraction when reached)
STAGES = [("Thermo .raw file(s) to mzML", "convert", 0.01), ("raw files converted:", "compile", 0.02),
          ("JIT warm-up", "pick", 0.05), ("picked ", "align", 0.80), ("alignment:", "group", 0.84),
          ("grouped ", "fill", 0.88), ("gap-filled", "write", 0.93), ("presence rule", "write", 0.95),
          ("report", "report", 0.97),
          # external kernels (peak3d external): the tool's own run, then conversion, chromatograms and MS2
          ("kernel: running", "pick", 0.05), ("kernel: converting", "group", 0.70),
          ("for chromatograms and MS2", "fill", 0.75), ("ms2:", "fill", 0.90), ("identify:", "fill", 0.93)]


# ------------------------------------------------------------------ options ----
def _probe(conv, text):
    try:
        return conv(text)
    except Exception:
        return None


def option_schema(command: str = "process"):
    """the options of ``peak3d <command>`` (process, or external for the other kernels) as form fields, read from
    the CLI parser so the two cannot drift apart"""
    from ..__main__ import build_parser
    ap = build_parser()
    sub = next(a for a in ap._actions if a.__class__.__name__ == "_SubParsersAction")
    if command not in sub.choices:
        return []
    fields = []
    for a in sub.choices[command]._actions:
        if a.dest in SKIP_OPTIONS or not a.option_strings or a.help == "==SUPPRESS==":    # hidden: old command lines
            continue
        f = {"dest": a.dest, "flag": max(a.option_strings, key=len), "help": a.help or "",
             "default": a.default if not isinstance(a.default, Path) else str(a.default)}
        kind = a.__class__.__name__
        if kind == "_StoreTrueAction":
            f["kind"] = "flag"
        elif isinstance(a, argparse._AppendAction):           # append, and extend (--library A.msp B.pkl)
            f["kind"], f["default"] = "list", []
        elif a.choices:
            f["kind"], f["choices"] = "choice", list(a.choices)
        elif a.type is Path:
            f["kind"] = "path"
        elif a.type is not None:
            one = _probe(a.type, "1")
            f["kind"] = "int" if isinstance(one, int) and _probe(a.type, "0.5") is None else "float"
            if _probe(a.type, "0") is None:
                f["min_exclusive"] = 0
            elif _probe(a.type, "-1") is None:
                f["min"] = 0
            # a fraction in [0, 1] (_unit) refuses 1.5; an int type refuses it too, for not being whole -> no cap
            if f["kind"] == "float" and one is not None and _probe(a.type, "1.5") is None:
                f["max"] = 1
        else:
            f["kind"] = "text"
        fields.append(f)
    return fields


def options_to_argv(options: dict, schema) -> list[str]:
    """form values -> CLI arguments (only values that differ from the defaults)"""
    argv = []
    for f in schema:
        if f["dest"] not in options:
            continue
        v = options[f["dest"]]
        if f["kind"] == "flag":
            if v:
                argv.append(f["flag"])
        elif f["kind"] == "list":
            for item in ([v] if isinstance(v, str) else v or []):     # one path as text (API clients, 1.2.0 settings)
                if str(item).strip():
                    argv += [f["flag"], str(item).strip()]
        elif v is not None and str(v).strip() != "" and str(v) != str(f["default"]):
            argv += [f["flag"], str(v).strip()]
    return argv


def validate_argv(argv: list[str]) -> str | None:
    """None if the CLI accepts these arguments, else argparse's message"""
    import contextlib
    import io

    from ..__main__ import build_parser
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            build_parser().parse_args(argv)
    except SystemExit:
        lines = [ln for ln in err.getvalue().splitlines() if ln.strip()]
        return lines[-1].split("error: ", 1)[-1] if lines else "invalid options"
    return None


# ------------------------------------------------------------------ runs ----
def _raw_converter() -> str | None:
    """where the Thermo .raw converter comes from ("add-on", "PATH", "PEAK3D_TRFP"), None when there is none"""
    try:
        from ..rawfiles import converter
        c = converter()
    except Exception:
        return None
    return c["source"] if c else None


def _input_files(folder: Path) -> list[Path]:
    """the run's inputs in a folder: .mzML and Thermo .raw files (rawfiles.input_files)"""
    from ..rawfiles import input_files
    return input_files(folder)


def command_args(kernel: str) -> list[str]:
    """the peak3d subcommand (and kernel flag) that runs this kernel"""
    return ["process"] if kernel == "peak3d" else ["external", "--kernel", kernel]


class Run:
    def __init__(self, rid: str, input_dir: Path, output: Path, argv: list[str], n_files: int, kernel: str = "peak3d",
                 n_convert: int = 0):
        self.id, self.input, self.output, self.argv, self.n_files = rid, input_dir, output, argv, n_files
        self.kernel = kernel
        self.n_convert, self.converted = n_convert, 0        # Thermo .raw files to convert first, and done so far
        self.cmd = [*PEAK3D_CMD, *command_args(kernel), "--input", str(input_dir), "--output", str(output), *argv]
        self.lines: list[str] = []
        self.state, self.stage, self.base = "running", "convert" if n_convert else "compile", 0.0
        self.t0, self.t1, self.returncode, self.proc = time.time(), None, None, None
        self.cancelled = False

    def start(self):
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")      # read below as UTF-8
        kw = {"start_new_session": True} if os.name == "posix" else \
            {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)}
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     encoding="utf-8", errors="replace", bufsize=1, env=env, **kw)
        threading.Thread(target=self._follow, daemon=True).start()

    def _take(self, line: str) -> None:
        """one line of the run's output: kept for the log, and the stage it marks"""
        self.lines.append(line)
        if line.startswith("[peak3d] converted "):
            self.converted += 1
        for marker, stage, frac in STAGES:
            if marker in line and line.startswith("[peak3d]") and frac > self.base:
                self.stage, self.base = stage, frac

    def _follow(self):
        for line in self.proc.stdout:
            self._take(line.rstrip("\n"))
        self.returncode = self.proc.wait()
        self.t1 = time.time()
        try:
            (self.output / "peak3d_gui.log").write_text("$ " + " ".join(self.cmd) + "\n" + "\n".join(self.lines) + "\n",
                                                       encoding="utf-8")
        except OSError:
            pass
        self.state = "cancelled" if self.cancelled else ("done" if self.returncode == 0 else "failed")
        self.stage = self.state

    def cancel(self):
        if self.proc is None or self.proc.poll() is not None:
            return
        self.cancelled = True
        if os.name == "posix":
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        else:  # the spawned pool workers are children: end the whole tree
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.proc.pid)], capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def progress(self) -> float:
        if self.state == "done":
            return 1.0
        # with .raw files to convert, conversion takes the first quarter of the bar and picking starts after it
        lo = 0.25 if self.n_convert else 0.05
        if self.stage == "convert" and self.n_convert:
            return 0.01 + 0.24 * min(self.converted, self.n_convert) / self.n_convert
        if self.stage == "pick" and self.n_files and self.kernel == "peak3d":
            fd = self.output / "features"
            try:
                k = sum(1 for p in fd.glob("*.tsv") if p.name != "manifest.tsv" and not p.name.endswith(".rejected.tsv")
                        and p.stat().st_mtime >= self.t0 - 1)
            except OSError:
                k = 0
            self.picked = min(k, self.n_files)
            return lo + (0.80 - lo) * self.picked / self.n_files
        return max(self.base, lo) if self.n_convert and self.stage in ("compile", "pick") else self.base

    def status(self, since: int = 0) -> dict:
        p = self.progress()
        return {"id": self.id, "kernel": self.kernel, "input": str(self.input), "output": str(self.output), "argv": self.argv,
                "command": " ".join(["peak3d", *command_args(self.kernel), "--input", _q(self.input), "--output",
                                     _q(self.output), *map(_q, self.argv)]),
                "state": self.state, "stage": self.stage, "progress": round(p, 4), "n_files": self.n_files,
                "n_convert": self.n_convert, "converted": self.converted,
                "picked": getattr(self, "picked", None), "started": self.t0,
                "elapsed": (self.t1 or time.time()) - self.t0, "returncode": self.returncode,
                "log": self.lines[since:], "log_len": len(self.lines)}


def _q(s) -> str:
    s = str(s)
    return s if re.fullmatch(r"[\w./:=+@%,\\-]+", s) else '"' + s.replace('"', '\\"') + '"'


def _seconds(v: str) -> str:
    """a retention time cell in minutes -> seconds (empty and nan stay as they are)"""
    try:
        x = float(v)
    except ValueError:
        return v
    return f"{x * 60:.6g}" if x == x else v


EXPORT_ID_COLS = ("n_ms2", "n_consensus", "annotation", "annotation_source", "reviewed", "annotation_status",
                  "annotation_score", "spectral_entropy", "annotation_adduct", "annotation_formula",
                  "annotation_inchikey", "annotation_smiles", "best_hit", "best_score", "stars", "comment")
# the Download menu's feature tables, right before the file columns: the two columns every results folder gets, then the
# annotation ones
PROB_COL, MONO_COL = "peak_probability", "monoisotopic"
MENU_ID_COLS = ("annotation", "annotation_smiles", "similarity", "spectral_entropy", "annotation_status")


def _one_line(t) -> str:
    return re.sub(r"[\t\r\n]+", " ", str(t))


def _score(v) -> str:
    return f"{v:.4f}" if v == v else ""


def _annotation_status(r) -> str:
    """"confirmed" when the user chose the compound (confirmed the library's hit or picked another), "not confirmed"
    for a library result nobody reviewed, "" without a compound (no annotation, or marked unknown)"""
    if not r.source or (r.source == "user" and r.annotation == "unknown" and not r.spectrum):
        return ""
    return "confirmed" if r.source == "user" else "not confirmed"


def _entropies(out: Path, eff) -> dict:
    """{group id: spectral entropy} of the MS2 spectrum each feature's annotation in force (eff, annotations.effective)
    was found on: its raw copy (ms2.spectral_entropy); without an annotation that of its best hit, else the
    consensus. As the viewer's entropyOf"""
    from ..annotations import _search_info, default_copies, default_hits, read_hits
    from ..library import FRAGMENT_TOL
    from ..ms2 import RAW, SPECTRA, spectral_entropy
    tol = float(_search_info(out).get("fragment_tol") or FRAGMENT_TOL)
    ent = {c: bundle._memo(f"entropy:{c}", out, (tol, bundle._stat(out / SPECTRA[c])),
                           lambda c=c: spectral_entropy(out, c, tol)) for c in RAW}
    raw = lambda s: str(s).removesuffix("_denoised")
    copies = default_copies(out)
    hits = read_hits(out)
    best = {}
    if hits is not None and len(hits):
        top = default_hits(hits, copies)
        best = {int(g): raw(s) for g, s in zip(top["group_id"], top["spectrum"])}
    res = {}
    for g, s in zip(eff["group_id"], eff["spectrum"]):
        g = int(g)
        c = raw(s) if s else best.get(g, raw(copies[0]))
        v = ent.get(c, {}).get(g)
        if v is None:                             # a feature without that copy: the other one
            v = ent["consensus" if c == "single" else "single"].get(g)
        if v is not None:
            res[g] = v
    return res


def _annotation_columns(out: Path) -> dict | None:
    """what the Download menu's feature tables say about each feature's annotation in force: MENU_ID_COLS values per
    group id; None when the output has neither a library search nor notes by the user"""
    from ..annotations import USER_FILE, effective
    if not (out / "identifications.tsv").exists() and not (out / USER_FILE).exists():
        return None
    eff = effective(out)
    ent = _entropies(out, eff)
    text = ["annotation", "source", "spectrum", "smiles"]
    return {int(r.group_id): [_one_line(r.annotation), _one_line(r.smiles), _score(r.score),
                              _score(ent.get(int(r.group_id), float("nan"))), _annotation_status(r)]
            for r in eff.fillna({c: "" for c in text}).itertuples()}


def _insert_columns(raw: bytes, stems, mono: dict, ann: dict | None) -> bytes:
    """an aligned table (file text) with what a feature is right before its first file column (at the end without any):
    peak_probability, moved there from its place in the file (empty where the run gave none: fewer than ten files, or
    before 1.6.0), monoisotopic (mono, bundle.monoisotopic) and, with ann (_annotation_columns), the MENU_ID_COLS
    columns. Every other byte as it was"""
    lines = raw.decode("utf-8").split("\n")
    cols = lines[0].rstrip("\r").split("\t")
    at = min((cols.index(s) for s in stems if s in cols), default=len(cols))
    prob = cols.index(PROB_COL) if PROB_COL in cols[:at] else None
    empty = [""] * len(MENU_ID_COLS)
    for i, line in enumerate(lines):
        body = line.rstrip("\r")
        if body:
            v = body.split("\t", at)
            rest = v[at:]
            del v[at:]
            p = "" if prob is None else v.pop(prob)
            if i == 0:
                v += [PROB_COL, MONO_COL, *(MENU_ID_COLS if ann is not None else ())]
            else:
                g = int(v[0])
                v += [p, mono.get(g, "")]
                if ann is not None:
                    v += ann.get(g, empty)
            lines[i] = "\t".join(v + rest) + line[len(body):]
    return "\n".join(lines).encode("utf-8")


def _identity_columns(out: Path) -> dict:
    """MS2 counts, the annotation in force, the review flag, stars and comment (annotations.effective) per group id,
    as extra export columns (none when the output has neither MS2 nor user notes)"""
    from ..annotations import USER_FILE, effective
    map_path = out / "ms2_map.tsv"
    has_ms2 = map_path.exists() and (out / "ms2_spectra.msp").exists()
    if not has_ms2 and not (out / USER_FILE).exists():
        return {"header": (), "rows": {}, "empty": []}
    import pandas as pd
    m = pd.read_csv(map_path, sep="\t") if has_ms2 else pd.DataFrame(columns=["group_id"])
    n = m["group_id"].value_counts()
    nc = m.loc[m["in_consensus"] == 1, "group_id"].value_counts() if "in_consensus" in m else n * 0
    rows = {}
    eff = effective(out)
    ent = _entropies(out, eff)
    text = [c for c in eff.columns if c not in ("group_id", "score", "best_score")]
    for r in eff.fillna({c: "" for c in text}).itertuples():
        g = int(r.group_id)
        rows[g] = [str(int(n.get(g, 0))), str(int(nc.get(g, 0))), r.annotation, r.source, r.reviewed,
                   _annotation_status(r), _score(r.score), _score(ent.get(g, float("nan"))), r.adduct, r.formula,
                   r.inchikey, _one_line(r.smiles), r.best_hit, _score(r.best_score), r.stars, _one_line(r.comment)]
    return {"header": EXPORT_ID_COLS, "rows": rows, "empty": ["0", "0", "", "", "no"] + [""] * 11}


FILLED_COL = "gap_filled_files"     # export column after n_filled: the files whose value was gap-filled, ";"-separated
SAT_COL = "saturated_files"         # ... and after it: the files in which the feature's peak is saturated


def _mask_files(out: Path, table: Path, cols, mask_name: str) -> dict:
    """{group_id as written: "stem;stem"} for the groups of this aligned table with files a group x file mask of the
    output marks (above 0) where the table holds a value above 0; groups without any are left out"""
    import numpy as np
    import pandas as pd
    mask_path = out / mask_name
    with open(mask_path, encoding="utf-8") as fh:
        in_mask = set(fh.readline().rstrip("\r\n").split("\t"))
    stems = [s for s in bundle.table_stems(out, cols) if s in in_mask]
    if not stems:
        return {}
    use = dict(usecols=["group_id", *stems], dtype={"group_id": str}, sep="\t")    # ids as written: the table's line keys
    t = pd.read_csv(table, **use)
    m = pd.read_csv(mask_path, **use).drop_duplicates("group_id").set_index("group_id").reindex(t["group_id"])
    filled = (m[stems].fillna(0).to_numpy(np.float64) > 0) & (t[stems].to_numpy(np.float64) > 0)
    names = np.array(stems, dtype=object)
    ids = t["group_id"].to_numpy()
    return {ids[i]: ";".join(names[filled[i]]) for i in np.flatnonzero(filled.any(axis=1))}


def _gap_filled_files(out: Path, table: Path, cols) -> dict:
    """the groups with gap-filled values in this aligned table (_mask_files): the files filled_mask.tsv marks as not
    detected where the table holds a value above 0 (a cell gap filling found nothing in stays 0 and is not listed)"""
    return _mask_files(out, table, cols, "filled_mask.tsv")


def _saturated_files(out: Path, table: Path, cols) -> dict:
    """the groups with saturated peaks in this aligned table (_mask_files): the files saturated_mask.tsv marks"""
    return _mask_files(out, table, cols, "saturated_mask.tsv")


def _without(cols, dropset):
    """for a table header without the columns dropset: the kept column indices, the kept names, and (index among the
    kept, position in subset.COUNTS) of each count column"""
    keep_at = [i for i, c in enumerate(cols) if c not in dropset]
    kcols = [cols[i] for i in keep_at]
    return keep_at, kcols, [(kcols.index(c), j) for j, c in enumerate(subset.COUNTS) if c in kcols]


def _insert_filled(raw: bytes, filled: dict, sat: dict | None = None) -> bytes:
    """an aligned table as written with the gap_filled_files column of _gap_filled_files after n_filled (at the end
    without n_filled, as in Download table) and, with sat (_saturated_files), the saturated_files column after it:
    every other byte as in the file, retention times in minutes, the file's own line endings"""
    lines = raw.decode("utf-8").split("\n")       # not splitlines: a line ends at \n only, as pandas reads it
    cols = lines[0].rstrip("\r").split("\t")
    at = cols.index("n_filled") + 1 if "n_filled" in cols else len(cols)
    for i, line in enumerate(lines):
        body = line.rstrip("\r")
        if body:
            v = body.split("\t", at)
            k = v[0]
            v.insert(at, FILLED_COL if i == 0 else filled.get(k, ""))
            if sat is not None:
                v.insert(at + 1, SAT_COL if i == 0 else sat.get(k, ""))
            lines[i] = "\t".join(v) + line[len(body):]
    return "\n".join(lines).encode("utf-8")


def _disposition(kind: str, filename: str) -> str:
    """a Content-Disposition header value for any file name: an ASCII fallback for old browsers and the exact name
    as RFC 5987 UTF-8 (http.server writes headers as Latin-1, so a results folder named in Chinese or with an
    accent made the download fail mid-response)"""
    ascii_name = re.sub(r'[^\x20-\x7e]|["\\]', "_", filename) or "download"
    return f"{kind}; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(filename, safe='')}"


def _remember(cache: dict, key: str, value) -> None:
    """put value in a small most-recent-first cache of CACHED_OUTPUTS entries (bundles are megabytes each)"""
    cache.pop(key, None)
    cache[key] = value
    while len(cache) > CACHED_OUTPUTS:
        cache.pop(next(iter(cache)))


# ------------------------------------------------------------------ app ----
class App:
    def __init__(self, root: Path | None, token: str | None, allowed_hosts=()):
        self.root = Path(root).expanduser().resolve() if root else None
        self.token = token
        self.allowed_hosts = {h.lower() for h in allowed_hosts}
        self.runs: dict[str, Run] = {}
        self.schema = option_schema()
        self.schemas = {"peak3d": self.schema, "external": option_schema("external")}
        self._bundles: dict[str, tuple] = {}
        self._ms2: dict[str, tuple] = {}
        self._searching: dict[str, threading.Lock] = {}     # one identity search per output folder at a time
        self._tables: dict[str, tuple] = {}
        self._filled: dict[str, tuple] = {}                  # per table: the gap-filled files of each group
        self._recounts: dict[str, tuple] = {}                # per table and left-out files: counts and rows kept
        self._subsets: dict[str, tuple] = {}                 # per output and left-out files: the report's bundle
        self._refresh: dict[str, threading.Timer] = {}      # report refreshes waiting for a burst of annotations to end
        self.addon_jobs: dict[str, dict] = {}                # add-on installs: name -> {state, log, error}
        self.lock = threading.Lock()

    def folder_lock(self, output: Path) -> threading.Lock:
        """one search, annotation or report refresh per results folder at a time"""
        with self.lock:
            return self._searching.setdefault(str(output), threading.Lock())

    def refresh_later(self, output: Path, delay: float = REFRESH_DELAY) -> None:
        """rewrite report.html's MS2 and annotation part a moment after the last call for this folder"""
        t = threading.Timer(delay, self.refresh_now, args=(output,))
        t.daemon = True
        with self.lock:
            old = self._refresh.pop(str(output), None)
            self._refresh[str(output)] = t
        if old:
            old.cancel()
        t.start()

    def refresh_now(self, output: Path, pending_only: bool = False) -> None:
        """the refresh, now (a timer firing, the report being opened, a search, or the app closing)"""
        with self.lock:
            t = self._refresh.pop(str(output), None)
        if t:
            t.cancel()
        elif pending_only:
            return
        with self.folder_lock(output):
            try:          # the MS2 blob the viewer gets too: built once per search (ms2_blob caches it)
                report.refresh_ids(output, self.ms2_blob(output))
            except OSError:
                pass                              # a read-only results folder: the GUI still shows the choices

    def flush(self) -> None:
        """every refresh still waiting (on shutdown)"""
        with self.lock:
            pending = list(self._refresh)
        for out in pending:
            self.refresh_now(Path(out), pending_only=True)

    def resolve(self, p: str | None) -> Path:
        base = self.root or Path.home()
        path = (base / Path(p).expanduser()) if p else base
        path = path.resolve()
        if self.root and not (path == self.root or self.root in path.parents):
            raise PermissionError(f"outside the allowed folder {self.root}")
        return path

    def bundle_for(self, output: Path) -> bytes:
        """gzip'd bundle: the one embedded in report.html when it is current, else built now"""
        table = output / "aligned_feature_table.tsv"
        rep = output / "report.html"
        key = (table.stat().st_mtime, rep.stat().st_mtime if rep.exists() else 0)
        hit = self._bundles.get(str(output))
        if hit and hit[0] == key:
            return hit[1]
        blob = report.read_bundle(rep) if rep.exists() and key[1] >= key[0] else None
        if blob is None:
            blob = gzip.compress(bundle.build(output, with_ms2=False), compresslevel=bundle.LIVE_LEVEL, mtime=0)
        _remember(self._bundles, str(output), (key, blob))
        return blob


    def ms2_blob(self, output: Path) -> bytes:
        """gzip'd MS2 + identification parts of the bundle, rebuilt when those files change"""
        key = tuple((output / n).stat().st_mtime_ns if (output / n).exists() else 0
                    for n in ("ms2_spectra.msp", "ms2_consensus.msp", "ms2_spectra_denoised.msp",
                              "ms2_consensus_denoised.msp", "ms2_map.tsv", "identifications.tsv",
                              "identifications.msp", "identifications.json", "identifications_denoise.npz",
                              "user_annotations.json"))
        hit = self._ms2.get(str(output))
        if hit and hit[0] == key:
            return hit[1]
        blob = bundle.ms2_ids_blob(output)
        _remember(self._ms2, str(output), (key, blob))
        return blob

    def table_lines(self, path: Path):
        """header and {group_id: line} of an aligned table, kept as text so values stay exactly as written"""
        mtime = path.stat().st_mtime
        hit = self._tables.get(str(path))
        if hit and hit[0] == mtime:
            return hit[1]
        with open(path, encoding="utf-8", newline="") as fh:
            header = fh.readline()
            rows = {line.split("\t", 1)[0]: line for line in fh}
        if len(self._tables) > 3:
            self._tables.clear()
        self._tables[str(path)] = (mtime, (header, rows))
        return header, rows

    def _mask_files(self, output: Path, path: Path, cols, mask_name: str) -> dict | None:
        """_mask_files of an aligned table for one mask of the output, kept until the table or the mask changes; None
        when the output has no such mask"""
        mask = output / mask_name
        if not mask.exists():
            return None
        key = (path.stat().st_mtime_ns, mask.stat().st_mtime_ns)
        ck = f"{path}|{mask_name}"
        hit = self._filled.get(ck)
        if hit and hit[0] == key:
            return hit[1]
        value = _mask_files(output, path, cols, mask_name)
        _remember(self._filled, ck, (key, value))
        return value

    def gap_filled(self, output: Path, path: Path, cols) -> dict | None:
        """_gap_filled_files of an aligned table, kept until the table or filled_mask.tsv changes"""
        return self._mask_files(output, path, cols, "filled_mask.tsv")

    def saturated(self, output: Path, path: Path, cols) -> dict | None:
        """_saturated_files of an aligned table, kept until the table or saturated_mask.tsv changes"""
        return self._mask_files(output, path, cols, "saturated_mask.tsv")

    def recount(self, output: Path, path: Path, cols, drop) -> dict:
        """subset.recount of an aligned table without the files drop, as {group_id as written: (n_detected, n_confirmed,
        n_filled)} of the rows kept; kept until the table or a mask changes"""
        key = tuple((output / n).stat().st_mtime_ns if (output / n).exists() else 0
                    for n in (path.name, "presence_mask.tsv", "filled_mask.tsv"))
        ck = f"{path}|{';'.join(drop)}"
        hit = self._recounts.get(ck)
        if hit and hit[0] == key:
            return hit[1]
        rc = subset.recount(output, path, bundle.table_stems(output, cols), drop)
        rc = rc[rc["keep"]]
        value = {str(g): (str(a), str(b), str(c)) for g, a, b, c in
                 zip(rc.index, rc["n_detected"], rc["n_confirmed"], rc["n_filled"])}
        _remember(self._recounts, ck, (key, value))
        return value

    def subset_bundle(self, output: Path, drop) -> bytes:
        """gzip'd bundle without the files drop (bundle.build exclude), kept until the table changes"""
        key = tuple((output / n).stat().st_mtime_ns if (output / n).exists() else 0     # report.html: after a search
                    for n in ("aligned_feature_table.tsv", "report.html", "user_annotations.json"))  # or annotation
        ck = f"{output}|{';'.join(drop)}"
        hit = self._subsets.get(ck)
        if hit and hit[0] == key:
            return hit[1]
        blob = gzip.compress(bundle.build(output, exclude=drop), compresslevel=6, mtime=0)
        _remember(self._subsets, ck, (key, blob))
        return blob


class Handler(BaseHTTPRequestHandler):
    server_version = f"peak3d/{__version__}"
    app: App

    def log_message(self, fmt, *args):  # quiet: the terminal shows the start-up link and run logs only
        pass

    # ---- plumbing
    def _send(self, code, body: bytes, ctype: str, headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, default=str).encode(), "application/json")

    def _error(self, code, msg):
        self._json({"error": msg}, code)

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        if host.startswith("["):
            host = host[1:host.find("]")] if "]" in host else host
        elif host.count(":") == 1:
            host = host.split(":")[0]
        if host == "localhost" or host.endswith(".localhost") or host in self.app.allowed_hosts:
            return True
        try:
            ipaddress.ip_address(host)
            return True
        except ValueError:
            return False

    def _authed(self, query) -> bool:
        tok = self.app.token
        if tok is None:
            return True
        cookie = self.headers.get("Cookie") or ""
        got = re.search(rf"(?:^|;\s*){COOKIE}=([\w-]+)", cookie)
        cands = [got.group(1) if got else "", self.headers.get("X-Peak3d-Token") or "", (query.get("token") or [""])[0]]
        return any(secrets.compare_digest(c, tok) for c in cands if c)

    def _guard(self, query) -> bool:
        if not self._host_ok():
            self._send(403, b"Forbidden host", "text/plain")
            return False
        if not self._authed(query):
            self._send(403, ("<!doctype html><meta charset=utf-8><title>Mosa</title><body style='font:16px system-ui;"
                             "padding:40px'><h2>Mosa</h2><p>Open the link printed in the terminal (it carries the "
                             "access token).</p>").encode(), "text/html; charset=utf-8")
            return False
        return True

    # ---- routes
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)
        if not self._guard(q):
            return
        if "token" in q and url.path == "/":
            self._send(302, b"", "text/plain", {"Location": "/", "Set-Cookie":
                       f"{COOKIE}={self.app.token}; Path=/; HttpOnly; SameSite=Strict"})
            return
        try:
            if url.path == "/":
                return self._index()
            if url.path.startswith("/static/"):
                return self._static(url.path[len("/static/"):])
            if url.path == "/api/info":
                return self._json(self._info())
            if url.path == "/api/schema":
                kernel = q.get("kernel", ["peak3d"])[0]
                return self._json(self.app.schemas["peak3d" if kernel == "peak3d" else "external"])
            if url.path == "/api/ls":
                return self._json(self._ls(q.get("path", [""])[0], q.get("ext", [""])[0]))
            if url.path == "/api/runs":
                return self._json([r.status(len(r.lines)) for r in self.app.runs.values()])
            m = re.fullmatch(r"/api/runs/(\w+)", url.path)
            if m:
                r = self.app.runs.get(m.group(1))
                if r is None:
                    return self._error(404, "no such run")
                return self._json(r.status(int(q.get("since", ["0"])[0])))
            if url.path == "/api/results/bundle":
                out = self._output(q)
                return self._send(200, self.app.bundle_for(out), "application/octet-stream")
            if url.path == "/api/results/ms2ids":
                return self._send(200, self.app.ms2_blob(self._output(q)), "application/octet-stream")
            if url.path == "/api/results/file":
                out = self._output(q)
                name = q.get("name", [""])[0]
                if name not in RESULT_FILES or not (out / name).exists():
                    return self._error(404, f"no file {name!r} in {out}")
                ctype = ("application/json" if name.endswith(".json") else "text/plain; charset=utf-8"
                         if name.endswith(".msp") else "text/tab-separated-values; charset=utf-8")
                # skip: kinds of flagged files the user left out of the aligned tables (subset)
                drop = subset.to_drop(out, q.get("skip", [""])[0]) if name.startswith("aligned_feature") else []
                if drop:
                    with open(out / name, encoding="utf-8") as fh:
                        stems = bundle.table_stems(out, fh.readline().rstrip("\r\n").split("\t"))
                    data = _insert_columns(self._table_without(out, name, drop), stems, bundle.monoisotopic(out),
                                           _annotation_columns(out))
                    return self._send(200, data, ctype, {"Content-Disposition":
                                      _disposition("attachment", f"{out.name}_{name[:-4]}_without_{len(drop)}_files.tsv")})
                data = (out / name).read_bytes()
                if name.startswith("aligned_feature"):       # the menu's feature tables name the gap-filled files too
                    cols = data.split(b"\n", 1)[0].decode("utf-8").rstrip("\r").split("\t")
                    filled = self.app.gap_filled(out, out / name, cols)
                    if filled is not None:
                        data = _insert_filled(data, filled, self.app.saturated(out, out / name, cols))
                    # ... and say what each feature is: peak probability, monoisotopic, the annotation in force
                    data = _insert_columns(data, bundle.table_stems(out, cols), bundle.monoisotopic(out),
                                           _annotation_columns(out))
                return self._send(200, data, ctype,
                                  {"Content-Disposition": _disposition("attachment", f"{out.name}_{name}")})
            if url.path == "/api/results/report":
                out = self._output(q)
                self.app.refresh_now(out, pending_only=True)          # recent annotations first
                drop = subset.to_drop(out, q.get("skip", [""])[0])
                rep = out / "report.html"
                if drop:                                               # built now, without the left-out files
                    body = report.render(self.app.subset_bundle(out, drop),
                                         f"Mosa · {out.name} · without {len(drop)} files").encode()
                else:
                    body = rep.read_bytes() if rep.exists() else report.render(
                        gzip.compress(bundle.build(out), mtime=0), f"Mosa · {out.name}").encode()
                disp = "attachment" if q.get("download") else "inline"
                name = f"mosa_report_{out.name}{f'_without_{len(drop)}_files' if drop else ''}.html"
                return self._send(200, body, "text/html; charset=utf-8",
                                  {"Content-Disposition": _disposition(disp, name)})
            self._error(404, "not found")
        except PermissionError as e:
            self._error(403, str(e))
        except FileNotFoundError as e:
            self._error(404, str(e))
        except Exception as e:  # a viewer request never takes the server down
            self._error(500, f"{type(e).__name__}: {e}")

    def do_POST(self):
        url = urlparse(self.path)
        if not self._guard({}):
            return
        if self.headers.get("X-Peak3d-Token") is None and self.app.token is not None:
            return self._error(403, "missing token header")     # forms from other sites cannot set it
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, json.JSONDecodeError):
            return self._error(400, "bad JSON")
        try:
            if url.path == "/api/runs":
                return self._start(body)
            if url.path == "/api/example":
                return self._example()
            if url.path == "/api/results/table":
                return self._table(body)
            if url.path == "/api/results/reveal":
                return self._reveal(body)
            if url.path == "/api/results/annotate":
                return self._annotate(body)
            if url.path == "/api/results/note":
                return self._note(body)
            if url.path == "/api/results/import_notes":
                return self._import_notes(body)
            if url.path == "/api/addons/install":
                return self._addon(body, "install")
            if url.path == "/api/addons/remove":
                return self._addon(body, "remove")
            if url.path == "/api/results/identify":
                return self._identify(body)
            if url.path == "/api/results/ms1":
                return self._ms1(body)
            if url.path == "/api/results/eic":
                return self._eic(body)
            if url.path == "/api/fragments":
                return self._fragments(body)
            m = re.fullmatch(r"/api/runs/(\w+)/cancel", url.path)
            if m and m.group(1) in self.app.runs:
                self.app.runs[m.group(1)].cancel()
                return self._json({"ok": True})
            self._error(404, "not found")
        except PermissionError as e:
            self._error(403, str(e))
        except FileNotFoundError as e:
            self._error(404, str(e))
        except Exception as e:
            self._error(500, f"{type(e).__name__}: {e}")

    # ---- handlers
    def _index(self):
        page = (STATIC / "index.html").read_text(encoding="utf-8")
        tags = "\n".join(f'<script src="/static/{s}?v={__version__}"></script>' for s in APP_SCRIPTS)
        page = page.replace("{{SCRIPTS}}", tags).replace("{{VERSION}}", __version__) \
            .replace("{{VARIANT}}", html.escape(VARIANT)).replace("{{VARIANT_NOTE}}", html.escape(VARIANT_NOTE)) \
            .replace("{{TOKEN}}", self.app.token or "")       # POSTs echo it in a header; the cookie is HttpOnly
        self._send(200, page.encode(), "text/html; charset=utf-8")

    def _static(self, name):
        allowed = {p.name for p in STATIC.iterdir() if p.suffix in (".js", ".css")}
        if name not in allowed:
            return self._error(404, "not found")
        ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or name.endswith(".js"):
            ctype = ("text/javascript" if name.endswith(".js") else ctype) + "; charset=utf-8"
        self._send(200, (STATIC / name).read_bytes(), ctype)

    def _info(self):
        a = self.app
        try:
            from ..external import kernel_status
            kernels = kernel_status()
        except ImportError:
            kernels = {"peak3d": {"available": True, "version": __version__, "variant": VARIANT}}
        try:
            from ..library import METHODS
        except ImportError:
            METHODS = {}
        try:
            from ..addons import ADDONS, status
            addons = {n: {**status(n), "job": self._addon_job(n)} for n in ADDONS}
        except ImportError:
            addons = {}
        return {"version": __version__, "variant": VARIANT, "variant_sets": VARIANT_SETS, "kernels": kernels,
                "methods": METHODS, "addons": addons, "raw_converter": _raw_converter(),
                "platform": platform.system(), "python": platform.python_version(),
                "cpu_count": os.cpu_count() or 1, "root": str(a.root) if a.root else None,
                "start": str(a.root or Path.home()), "sep": os.sep}

    def _addon_job(self, name):
        j = self.app.addon_jobs.get(name)
        return None if j is None else {k: (list(v) if k == "log" else v) for k, v in j.items()}

    def _addon(self, body, action):
        """install (with the licence accepted) or remove an optional feature finder (addons.py); an install runs in
        the background: GET /api/info shows its state and log"""
        from .. import external
        from ..addons import ADDONS, install, remove
        name = body.get("name")
        if name not in ADDONS:
            return self._error(400, f"unknown add-on {name!r}")
        with self.app.lock:
            job = self.app.addon_jobs.get(name)
            if job and job["state"] == "running":
                return self._error(409, f"{ADDONS[name]['label']} is being installed")
            if action == "remove":
                if any(r.state == "running" and (r.kernel == name or (name == "thermo" and r.n_convert))
                       for r in self.app.runs.values()):
                    return self._error(409, f"a {ADDONS[name]['label']} run is in progress")
            elif body.get("accept_licence") is not True:
                return self._error(400, f"{ADDONS[name]['label']} is licensed {ADDONS[name]['licence']}: accept it to install")
            else:
                job = self.app.addon_jobs[name] = {"state": "running", "log": collections.deque(maxlen=400), "error": None,
                                                   "started": time.strftime("%H:%M:%S")}
        if action == "remove":
            st = remove(name)
            external.refresh()
            return self._json(st)

        def work():
            try:
                install(name, log=job["log"].append)
                job["state"] = "done"
            except Exception as e:              # any failure ends here, with the partial install removed
                job["error"] = str(e)
                job["log"].append(f"failed: {e}")
                job["state"] = "failed"
            finally:
                external.refresh()
        threading.Thread(target=work, daemon=True).start()
        self._json({"state": "running"})

    def _ls(self, p, ext=""):
        a = self.app
        if os.name == "nt" and p == "::drives" and a.root is None:
            drives = [f"{d}:\\" for d in string.ascii_uppercase if os.path.exists(f"{d}:\\")]
            return {"path": "", "parent": None, "dirs": drives, "n_mzml": 0, "mzml": [], "n_raw": 0, "n_raw_pending": 0,
                    "n_inputs": 0, "inputs": [], "is_output": False, "files": []}
        path = a.resolve(p)
        if not path.is_dir():
            raise FileNotFoundError(f"not a folder: {path}")
        dirs, files = [], []
        suffix = LIBRARY_SUFFIXES if ext == "msp" else None            # file picking: spectral libraries only
        try:
            for e in os.scandir(path):
                if e.name.startswith("."):
                    continue
                if e.is_dir(follow_symlinks=True):
                    dirs.append(e.name)
                elif suffix and e.name.lower().endswith(suffix) and e.is_file():
                    files.append(e.name)
        except PermissionError:
            pass
        dirs.sort(key=str.lower)
        files.sort(key=str.lower)
        from ..rawfiles import CONVERTED, is_raw, reusable
        inputs = _input_files(path)
        mz = [f for f in inputs if not is_raw(f)]
        raw = [f for f in inputs if is_raw(f)]
        pending = sum(reusable(f, path / CONVERTED) is None for f in raw)       # not yet converted next to them
        if a.root is not None and path == a.root:
            parent = None
        elif path.parent == path:
            parent = "::drives" if os.name == "nt" else None
        else:
            parent = str(path.parent)
        return {"path": str(path), "parent": parent, "dirs": dirs, "n_mzml": len(mz), "mzml": [f.name for f in mz[:8]],
                "n_raw": len(raw), "n_raw_pending": int(pending), "n_inputs": len(inputs),
                "inputs": [f.name for f in inputs[:8]],
                "is_output": (path / "aligned_feature_table.tsv").exists(), "has_report": (path / "report.html").exists(),
                "writable": os.access(path, os.W_OK), "files": files[:2000]}

    def _output(self, q) -> Path:
        out = self.app.resolve(q.get("path", [""])[0])
        if not (out / "aligned_feature_table.tsv").exists():
            raise FileNotFoundError(f"no Mosa results in {out}")
        return out

    def _table(self, body):
        """the rows of an aligned table for the given group ids, in that order, as in the file except retention times
        in seconds (columns renamed rt_s, ...), the files whose value was gap-filled (gap_filled_files, after n_filled,
        when the output has filled_mask.tsv) and those in which the peak is saturated (saturated_files, after it, when
        the output has saturated_mask.tsv), plus the MS2 count, the annotation in force (with its SMILES, similarity,
        spectral entropy and whether the user confirmed it) and best library hit when the output has them. "skip":
        kinds of flagged files left out (subset): their columns go, the counts are over the other files, and a feature
        only the left-out files held is not listed"""
        out = self._output({"path": [body.get("path") or ""]})
        name = body.get("name") or "aligned_feature_table.tsv"
        if name not in RESULT_FILES or not name.startswith("aligned_feature"):
            return self._error(400, f"not a feature table: {name!r}")
        header, rows = self.app.table_lines(out / name)
        cols = header.rstrip("\r\n").split("\t")
        eol = header[len(header.rstrip("\r\n")):] or "\n"
        drop = [s for s in subset.to_drop(out, body.get("skip")) if s in cols]
        dropset = set(drop)
        keep_at, kcols, cnt_at = _without(cols, dropset)
        counts = self.app.recount(out, out / name, cols, drop) if drop else None
        rt_at = [i for i, c in enumerate(kcols) if c in RT_COLS]
        extra = _identity_columns(out)
        filled = self.app.gap_filled(out, out / name, cols)
        sat = self.app.saturated(out, out / name, cols)
        fill_at = kcols.index("n_filled") + 1 if "n_filled" in kcols else len(kcols)
        sat_at = fill_at + (filled is not None)
        head = [f"{c}_s" if c in RT_COLS else c for c in kcols]
        if filled is not None:
            head.insert(fill_at, FILLED_COL)
        if sat is not None:
            head.insert(sat_at, SAT_COL)
        lines = ["\t".join(head + list(extra["header"])) + eol]
        for k in (str(int(i)) for i in body.get("ids") or []):
            if k not in rows or (counts is not None and k not in counts):
                continue
            v = rows[k].rstrip("\r\n").split("\t")
            if counts is not None:
                v = [v[i] for i in keep_at]
                for i, j in cnt_at:
                    v[i] = counts[k][j]
            for i in rt_at:
                v[i] = _seconds(v[i])
            if filled is not None:
                f = filled.get(k, "")
                v.insert(fill_at, ";".join(x for x in f.split(";") if x not in dropset) if dropset and f else f)
            if sat is not None:
                f = sat.get(k, "")
                v.insert(sat_at, ";".join(x for x in f.split(";") if x not in dropset) if dropset and f else f)
            lines.append("\t".join(v + extra["rows"].get(int(k), extra["empty"])) + eol)
        self._send(200, "".join(lines).encode("utf-8"), "text/tab-separated-values; charset=utf-8")

    def _table_without(self, out: Path, name: str, drop) -> bytes:
        """an aligned table file as written (minutes), without the file columns drop: the counts over the other files,
        the features only the left-out files held left out (subset.recount), and gap_filled_files and saturated_files
        after n_filled (as _insert_filled) naming only the files kept"""
        header, rows = self.app.table_lines(out / name)
        cols = header.rstrip("\r\n").split("\t")
        eol = header[len(header.rstrip("\r\n")):] or "\n"
        drop = [s for s in drop if s in cols]
        dropset = set(drop)
        keep_at, kcols, cnt_at = _without(cols, dropset)
        counts = self.app.recount(out, out / name, cols, drop)
        filled = self.app.gap_filled(out, out / name, cols)
        sat = self.app.saturated(out, out / name, cols)
        fill_at = kcols.index("n_filled") + 1 if "n_filled" in kcols else len(kcols)
        sat_at = fill_at + (filled is not None)
        head = list(kcols)
        if filled is not None:
            head.insert(fill_at, FILLED_COL)
        if sat is not None:
            head.insert(sat_at, SAT_COL)
        parts = ["\t".join(head) + eol]
        for k, line in rows.items():
            c = counts.get(k)
            if c is None:
                continue
            v = line.rstrip("\r\n").split("\t")
            v = [v[i] for i in keep_at]
            for i, j in cnt_at:
                v[i] = c[j]
            if filled is not None:
                f = filled.get(k, "")
                v.insert(fill_at, ";".join(x for x in f.split(";") if x not in dropset) if f else "")
            if sat is not None:
                f = sat.get(k, "")
                v.insert(sat_at, ";".join(x for x in f.split(";") if x not in dropset) if f else "")
            parts.append("\t".join(v) + eol)
        return "".join(parts).encode("utf-8")

    def _ms1(self, body):
        """the MS1 isotope pattern of one feature at its apex in one file (the file where it is most intense unless
        "file" names one), with the halogen test: {"path", "group_id", "file"?}"""
        out = self._output({"path": [body.get("path") or ""]})
        header, rows = self.app.table_lines(out / "aligned_feature_table.tsv")
        key = str(int(body.get("group_id")))
        if key not in rows:
            return self._error(404, f"no feature #{key}")
        cols = header.rstrip("\r\n").split("\t")
        row = dict(zip(cols, rows[key].rstrip("\r\n").split("\t")))
        stems = bundle.table_stems(out, cols)
        stem = body.get("file")
        if stem is None or stem == "":
            vals = {s: float(row.get(s) or 0) for s in stems}
            stem = max(vals, key=vals.get) if vals else None
        if stem not in stems:
            return self._error(400, f"not a file of this output: {stem!r}")
        params = json.loads((out / "params.json").read_text()) if (out / "params.json").exists() else {}
        ppm = float((params.get("options") or {}).get("ppm") or 5.0)
        res = bundle.ms1_pattern(out, out / ".cache", stem, float(row["mz"]), float(row["rt"]), float(row["rt_min"]),
                                 float(row["rt_max"]), int(float(row.get("charge") or 1)), ppm,
                                 bundle.file_offsets(out).get(stem, 0.0))
        res.update(group_id=int(key), files=stems, value=float(row.get(stem) or 0))
        return self._json(res)

    def _eic(self, body):
        """the full-run chromatogram of an m/z in one file of this output (bundle.extract_eic): {"path", "file", "mz",
        "ppm", "offset"?, "lo_ppm"?, "hi_ppm"?}; offset (default true) moves the m/z to the file's own scale by its
        alignment offset; lo_ppm and hi_ppm (together) give an asymmetric window, a feature's stored per-file window"""
        out = self._output({"path": [body.get("path") or ""]})
        header, _ = self.app.table_lines(out / "aligned_feature_table.tsv")
        stem = body.get("file")
        if stem not in bundle.table_stems(out, header.rstrip("\r\n").split("\t")):
            return self._error(400, f"not a file of this output: {stem!r}")
        try:
            mz, ppm = float(body.get("mz")), float(10.0 if body.get("ppm") is None else body.get("ppm"))
        except (TypeError, ValueError):
            return self._error(400, "m/z and ppm must be numbers")
        if not (math.isfinite(mz) and 0 < mz < 1e6 and math.isfinite(ppm) and 0 < ppm <= 1000):
            return self._error(400, "m/z must be above 0 and the tolerance between 0 and 1000 ppm")
        lo, hi = body.get("lo_ppm"), body.get("hi_ppm")
        if (lo is None) != (hi is None):
            return self._error(400, "lo_ppm and hi_ppm go together")
        if lo is not None:
            try:
                lo, hi = float(lo), float(hi)
            except (TypeError, ValueError):
                return self._error(400, "lo_ppm and hi_ppm must be numbers")
            if not all(math.isfinite(v) and 0 < v <= 1000 for v in (lo, hi)):
                return self._error(400, "lo_ppm and hi_ppm must lie between 0 and 1000 ppm")
        offset = bundle.file_offsets(out).get(stem, 0.0) if body.get("offset", True) else None
        return self._json(bundle.extract_eic(out, out / ".cache", stem, mz, ppm, offset, lo, hi))

    def _fragments(self, body):
        """which piece of a structure each peak is (peak3d/fragments.py): {"smiles", "adduct", "mz": [...], "tol"?,
        "ppm"?}; answers {"ion", "elements", "peaks"}, or {"reason"} when this structure or ion cannot be annotated"""
        from .. import fragments
        if not fragments.available():
            return self._json({"reason": "Fragment highlighting needs RDKit (pip install rdkit)."})
        mz = body.get("mz")
        try:
            mz = [float(v) for v in mz]
            tol = float(fragments.TOL_DA if body.get("tol") is None else body["tol"])
            ppm = float(fragments.TOL_PPM if body.get("ppm") is None else body["ppm"])
        except (TypeError, ValueError):
            return self._error(400, "mz must be a list of numbers, tol and ppm numbers")
        if len(mz) > fragments.MAX_PEAKS or not all(math.isfinite(v) and v > 0 for v in mz):
            return self._error(400, f"mz must hold at most {fragments.MAX_PEAKS} values above 0")
        if not all(math.isfinite(v) and v >= 0 for v in (tol, ppm)):
            return self._error(400, "tol and ppm must be 0 or more")
        try:
            return self._json(fragments.annotate(str(body.get("smiles") or ""), str(body.get("adduct") or ""), mz, tol, ppm))
        except fragments.Unsupported as e:
            return self._json({"reason": str(e)})

    def _identify(self, body):
        """identity search of this output's MS2 spectra against one or more .msp / .pkl libraries ("libraries": their
        paths, searched as one; peak3d.library.identify, the denoising search: each candidate scored on the spectrum
        denoised with its own formula); rewrites identifications.* and refreshes report.html, then answers with the
        search summary"""
        from ..library import FRAGMENT_PPM, FRAGMENT_TOL, METHODS, LibraryError, identify
        from ..ms2 import default_workers
        out = self._output({"path": [body.get("path") or ""]})
        given = body.get("libraries", [body.get("library") or ""])        # "library": one path (older pages)
        if not (isinstance(given, list) and given and all(isinstance(x, str) for x in given)):
            return self._error(400, "libraries must be a list of .msp or .pkl files")
        libs = [self.app.resolve(x) for x in given]
        for lib in libs:
            if lib.suffix.lower() not in LIBRARY_SUFFIXES or not lib.is_file():
                return self._error(400, f"not a spectral library (.msp or .pkl): {lib}")
        method = body.get("method") or "weighted_entropy"
        if method not in METHODS:
            return self._error(400, f"unknown similarity {method!r}")
        try:
            ppm, tol, tol_ppm, min_score = (float(body.get(k, d)) for k, d in
                                            (("precursor_ppm", 10.0), ("fragment_tol", FRAGMENT_TOL),
                                             ("fragment_ppm", FRAGMENT_PPM), ("min_score", 0.7)))
        except (TypeError, ValueError):
            return self._error(400, "tolerances and minimum score must be numbers")
        if not (ppm > 0 and tol > 0 and tol_ppm >= 0 and 0 <= min_score <= 1):
            return self._error(400, "tolerances must be > 0 (fragment ppm >= 0) and the minimum score within [0, 1]")
        lock = self.app.folder_lock(out)
        if not lock.acquire(blocking=False):
            return self._error(409, "a search is already running for these results")
        try:
            try:
                identify(out, libs, method=method, precursor_ppm=ppm, fragment_tol=tol, fragment_ppm=tol_ppm,
                         min_score=min_score,
                         workers=default_workers())
            except LibraryError as e:                                       # a .pkl that is not a library we can read
                return self._error(400, str(e))
        finally:
            lock.release()
        self.app.refresh_now(out)                 # the report gets the new hits (and any annotations still waiting)
        meta = out / "identifications.json"
        self._json(json.loads(meta.read_text()) if meta.exists() else {})

    def _annotate(self, body):
        """the user's annotation of one feature: {"path", "group_id", "hit": {"spectrum", "rank"} | "unknown" | null}
        (null = back to the library result). Rewrites user_annotations.json and feature_annotations.tsv, answers with
        the feature's notes (null when none are left), and refreshes report.html a few seconds after the last change"""
        from ..annotations import set_user
        out = self._output({"path": [body.get("path") or ""]})
        try:
            g = int(body.get("group_id"))
        except (TypeError, ValueError):
            return self._error(400, "group_id must be a number")
        hit = body.get("hit")
        if not (hit is None or hit == "unknown" or isinstance(hit, dict)):
            return self._error(400, "hit must be {spectrum, rank}, \"unknown\" or null")
        lock = self.app.folder_lock(out)
        if not lock.acquire(timeout=30):
            return self._error(409, "the results are busy (a search is running)")
        try:
            entry = set_user(out, g, hit)
        except KeyError as e:
            return self._error(400, str(e.args[0]) if e.args else "no such hit")
        except (TypeError, ValueError):
            return self._error(400, "hit must be {spectrum, rank} with a whole-number rank")
        finally:
            lock.release()
        self.app.refresh_later(out)
        self._json({"group_id": g, "notes": entry})

    def _note(self, body):
        """the user's comment and stars on one feature: {"path", "group_id", "comment"?, "stars"?: ["red", "blue",
        "yellow"]}; a part left out stays as it is. Answers with the feature's notes; report.html follows a few seconds
        after the last change"""
        from ..annotations import set_note
        out = self._output({"path": [body.get("path") or ""]})
        try:
            g = int(body.get("group_id"))
        except (TypeError, ValueError):
            return self._error(400, "group_id must be a number")
        comment, stars = body.get("comment"), body.get("stars")
        if comment is not None and not isinstance(comment, str):
            return self._error(400, "comment must be text")
        if stars is not None and not (isinstance(stars, list) and all(isinstance(x, str) for x in stars)):
            return self._error(400, "stars must be a list of colours")
        lock = self.app.folder_lock(out)
        if not lock.acquire(timeout=30):
            return self._error(409, "the results are busy (a search is running)")
        try:
            entry = set_note(out, g, comment, stars)
        except ValueError as e:
            return self._error(400, str(e))
        finally:
            lock.release()
        self.app.refresh_later(out)
        self._json({"group_id": g, "notes": entry})

    def _import_notes(self, body):
        """annotations, comments and stars from an earlier run of the same data (carry.import_notes): {"path", "from": results
        folder, "name"?: a notes file set aside there, "replace"?, "apply"?}. Without "from": the notes set aside in this
        folder ({"sources"}); without apply: what would be imported"""
        from ..carry import NotesError, import_notes, sources
        out = self._output({"path": [body.get("path") or ""]})
        if not body.get("from"):
            return self._json({"sources": sources(out)})
        name, apply = body.get("name"), bool(body.get("apply"))
        if name is not None and not isinstance(name, str):
            return self._error(400, "name must be text")
        lock = self.app.folder_lock(out)
        if not lock.acquire(timeout=30):
            return self._error(409, "the results are busy (a search is running)")
        try:
            r = import_notes(out, self.app.resolve(body["from"]), name=name or None, replace=bool(body.get("replace")), apply=apply)
        except NotesError as e:
            return self._error(400, str(e))
        finally:
            lock.release()
        if apply and r["n_imported"]:
            self.app.refresh_later(out)
        self._json(r)

    def _reveal(self, body):
        """open the folder in Finder / File Explorer / the desktop's file manager (the app runs on this computer)"""
        out = self.app.resolve(body.get("path") or "")
        if not out.is_dir():
            raise FileNotFoundError(f"not a folder: {out}")
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", str(out)])
            elif os.name == "nt":
                os.startfile(str(out))
            else:
                subprocess.Popen(["xdg-open", str(out)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:
            return self._error(500, f"could not open the folder: {e}")
        self._json({"ok": True})

    def _example(self):
        """three small synthetic LC-MS/MS runs and a library to search them with (the `peak3d demo` data) in
        <root>/peak3d_example, for a first try"""
        from ..demo import LIBRARY, write_demo
        out = self.app.resolve("peak3d_example")
        try:
            data = write_demo(out)
        except OSError as e:
            return self._error(403, f"cannot write example data in {out.parent}: {e.strerror or e}")
        return self._json({"input": str(data), "output": str(out / "peak3d_out"), "n_mzml": len(_input_files(data)),
                           "library": str(out / LIBRARY)})

    def _start(self, body):
        a = self.app
        kernel = body.get("kernel") or "peak3d"
        if kernel not in KERNELS:
            return self._error(400, f"unknown kernel {kernel!r}")
        if kernel != "peak3d":
            st = self._info()["kernels"].get(kernel) or {}
            if not st.get("available"):
                return self._error(400, f"{kernel} is not available here. {st.get('note') or ''}".strip())
        from ..rawfiles import INSTALL_HINT, converter, no_inputs_message, pending
        inp = a.resolve(body.get("input") or "")
        files = _input_files(inp)
        if not files:
            return self._error(400, no_inputs_message(inp))
        if not body.get("output"):
            return self._error(400, "choose an output folder")
        out = a.resolve(body["output"])
        n_convert = len(pending(files, out))
        if n_convert and converter() is None:
            return self._error(400, f"{n_convert} Thermo .raw file(s) need converting to mzML first: {INSTALL_HINT}")
        if any(r.state == "running" and r.output == out for r in a.runs.values()):
            return self._error(409, "a run is already writing to this folder")
        if (out / "aligned_feature_table.tsv").exists() and not body.get("overwrite"):
            return self._json({"error": "this folder already holds Mosa results", "confirm": "overwrite"}, 409)
        argv = options_to_argv(body.get("options") or {}, a.schemas["peak3d" if kernel == "peak3d" else "external"])
        msg = validate_argv([*command_args(kernel), "--input", str(inp), "--output", str(out), *argv])
        if msg:
            return self._error(400, msg)
        with a.lock:
            rid = f"r{len(a.runs) + 1}"
            run = Run(rid, inp, out, argv, len(files), kernel, n_convert)
            a.runs[rid] = run
        run.start()
        self._json(run.status(), 201)


# ------------------------------------------------------------------ entry ----
def make_server(host="127.0.0.1", port=8765, root=None, token: str | None = "auto", allowed_hosts=()):
    """bound server (not yet serving) and the URL to open; port 0 picks a free port"""
    token = secrets.token_urlsafe(18) if token == "auto" else token
    app = App(root, token, allowed_hosts)
    handler = type("BoundHandler", (Handler,), {"app": app})
    last = None
    for p in ([port] if port == 0 else range(port, port + 20)):
        try:
            httpd = ThreadingHTTPServer((host, p), handler)
            break
        except OSError as e:
            last = e
    else:
        raise last
    httpd.daemon_threads = True
    httpd.app = app
    shown = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    url = f"http://{shown}:{httpd.server_address[1]}/" + (f"?token={token}" if token else "")
    return httpd, url


def serve(host="127.0.0.1", port=8765, root=None, token="auto", open_browser=True, allowed_hosts=()):
    httpd, url = make_server(host, port, root, token, allowed_hosts)
    print(f"[peak3d] Mosa is running; open this link in your browser:\n\n    {url}\n", flush=True)
    if host in ("0.0.0.0", "::"):
        print("[peak3d] listening on all interfaces; the token in the link keeps others out", flush=True)
    if httpd.app.root:
        print(f"[peak3d] folders limited to {httpd.app.root}", flush=True)
    print("[peak3d] press Ctrl+C to stop", flush=True)
    if open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for r in httpd.app.runs.values():
            r.cancel()
        httpd.app.flush()                         # annotations made in the last seconds reach report.html
        httpd.server_close()

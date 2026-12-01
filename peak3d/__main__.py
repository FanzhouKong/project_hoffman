"""Command line: peak3d {process,pick,align,identify,external,gc,demo,report,gui} ...   (or python -m peak3d ...)

process:  pick every mzML in --input, align the runs on their own credible features, group them
          into one table, gap-fill, map MS2 spectra to the features, write QC and report.html -> --output
          (with --library: identity search of the features' MS2 in an .msp or .pkl library; with --mode gc:
          the GC-MS stages of `gc` too, written to OUT/gc/ and shown as the report's Compounds tab)
pick:     per-file feature tables only
align:    re-run alignment/grouping/gap-fill from an existing output (features/ + .cache/)
identify: (re)run the identity search of an existing output against an .msp or .pkl library
external: run asari or MassCube instead of the peak3d picker, into the same output layout
gc:       GC-MS (electron ionisation), on an existing output: deconvolve each run's ions into compounds and their
          spectra, match them across files, retention index from an alkane or FAME ladder, EI library search -> OUT/gc/
demo:     write three small synthetic LC-MS/MS runs and a library, and process them (checks an installation)
report:   (re)write report.html for an existing output
gui:      local web app: choose folders, run, and browse results in the browser
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import __version__


def _positive(kind):
    def conv(v):
        x = kind(v)
        if x <= 0:
            raise argparse.ArgumentTypeError(f"must be > 0, got {v}")
        return x
    return conv


def _nonnegative(v):
    x = float(v)
    if not x >= 0.0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {v}")
    return x


def _unit(v):
    x = float(v)
    if not 0.0 <= x <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {v}")
    return x


MODE_CHOICES = ["lc", "gc"]     # estimate.PROFILES (not imported here: the parser is built without numba)

NO_KEEP_CACHE = ("delete the point-cloud cache (.cache/, about the size of the mzML data) at the end; by default it is "
                 "kept for the viewer's Show MS1 and for `peak3d align`")


def build_parser():
    ap = argparse.ArgumentParser(prog="peak3d", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"peak3d {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--cores", type=_positive(int), default=1, help="worker processes (default 1)")
        p.add_argument("--min-score", type=_unit, default=0.5, help="feature quality threshold (default 0.5)")
        p.add_argument("--polarity", choices=["pos", "neg"], default=None,
                       help="keep only this polarity (required for polarity-switching files)")
        p.add_argument("--model", type=Path, default=None, help="pickled re-scorer (optional)")
        p.add_argument("--keep-rejected", action="store_true", help="also write rejected candidates")
        p.add_argument("--mode", choices=MODE_CHOICES, default="lc",
                       help="acquisition mode: lc (default), or gc for GC-MS with electron ionisation, where a "
                            "fragment ion riding on a continuous background of the same ion is kept as a peak "
                            "(a --set goes on top of the mode's settings)")
        p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                       help="override a fixed picker parameter, e.g. --set merge_test=noise (repeatable)")
        p.add_argument("--masses", choices=("auto", "unit", "accurate"), default="auto",
                       help="what the masses of a GC-MS run are: unit (unit-resolution scans, reduced to nominal "
                            "masses), accurate (high-resolution centroids, read as they are) or auto (default: "
                            "read from each file: unit when its masses sit on a 0.05 Da grid, or when its scans "
                            "hold one centroid per nominal mass that slides over a peak). auto looks at mzML "
                            "files in --mode gc only, at .cdf files always")

        p.add_argument("--no-bridge", action="store_true",
                       help="unit-resolution GC-MS runs: leave the holes in the ion traces as they are. By default a "
                            "stretch where an ion has no centroid although it stands well above the floor on both "
                            "sides, and a much stronger ion fills the scans, is filled with the straight line between "
                            "the two sides; the peaks that hold such points are flagged bridged")

    def align_opts(p):
        p.add_argument("--ppm", type=_positive(float), default=5.0, help="m/z tolerance for anchors/grouping")
        p.add_argument("--rt-tol-max", type=_positive(float), default=0.25, help="cap on the grouping RT tolerance (min)")
        p.add_argument("--no-rt-correction", action="store_true", help="group on native RT (identity warps)")
        p.add_argument("--no-rt-tracking", action="store_true",
                       help="match each file's anchors around one typical shift instead of along its drift tracked over "
                            "the run (the RT correction as up to 1.2.4)")
        p.add_argument("--no-gap-fill", action="store_true")
        p.add_argument("--no-halogen-test", action="store_true",
                       help="skip the MS1 isotope check for chlorine / bromine (the possible_halogen column)")
        p.add_argument("--min-presence", type=_positive(int), default=2,
                       help="a group must be detected, or confirmed by a peak in its gap-filled chromatogram, in at least "
                            "this many files (capped at the number of files; 1 = off; default 2)")
        p.add_argument("--no-isomer-fill", action="store_true",
                       help="gap-fill isomer groups like any other: by default two groups at the same m/z proven to be "
                            "different compounds (picked as separate peaks in the same injections) gap-fill only from "
                            "their own side of the midpoint between them (isomer_pairs.tsv lists the pairs)")
        p.add_argument("--isomer-min-codetected", type=_positive(int), default=3,
                       help="a proven isomer pair is picked apart in at least this many injections (default 3)")
        p.add_argument("--isomer-min-share", type=float, default=0.5,
                       help="... and in at least this share of the injections where the rarer of the two is picked "
                            "(default 0.5)")
        p.add_argument("--holdout", action="store_true", help="held-out anchor check per file")
        p.add_argument("--mz-static", action="store_true",
                       help="one m/z offset per file, no jump handling (the default before 2026-10-31); by default the "
                            "offset is a curve over each file's run time that also follows a calibration jump")
        for old in ("--mz-dynamic", "--mz-relaxed-second-mode", "--mz-step-curve", "--mz-fallback-reference",
                    "--mz-probe-features"):     # on by default since 2026-10-31; accepted so earlier command lines run
            p.add_argument(old, action="store_true", help=argparse.SUPPRESS)
        p.add_argument("--compounds", action="store_true",
                       help="group the features of one compound (adducts, in-source fragments, multimers and their "
                            "isotopes, joined on peak-shape and intensity correlation); off by default since 1.1.1: "
                            "on large studies it takes minutes and much memory (~25 GB for 200 files, 260k groups)")
        p.add_argument("--no-compounds", action="store_true", help=argparse.SUPPRESS)    # the default since 1.1.1
        p.add_argument("--compound-veto", choices=["auto", "off", "ratio"], default="auto",
                       help="intensity veto in compound grouping: auto (default) rejects co-eluting pairs whose "
                            "heights do not correlate across files (12+ files; fewer: whose height ratio is unstable "
                            "across files), off tests every co-eluting pair on peak shape, ratio uses the ratio rule "
                            "for any study size")
        p.add_argument("--compound-shape", choices=["median", "pooled", "weighted"], default="weighted",
                       help="peak-shape score of a pair: weighted (default) averages the per-file chromatogram "
                            "correlations with the weaker ion's log height as weight, median takes the median of "
                            "the per-file correlations, pooled computes one correlation over every scan of every "
                            "shared file")
        p.add_argument("--compound-shape-files", type=int, default=0,
                       help="shared files per pair for the shape score: the strongest N, 0 = all (default)")
        p.add_argument("--compound-cluster", choices=["star", "consistent", "move"], default="star",
                       help="how feature groups form: star (default; a member joins through its pair with the "
                            "group's strongest ion), consistent (every member must agree with the rest of its "
                            "group and may move to the group it agrees with best) or move (a member may move to "
                            "the group it agrees with best, nobody is evicted)")
        p.add_argument("--quant", choices=["height", "area"], default="height",
                       help="value in the main aligned table (default height; the other is written too)")

    def gc_opts(p, library_flag="--library"):
        """the options of the GC-MS stages: of `gc`, and of `process --mode gc` (there the EI library goes by
        --ei-library: --library is its MS2 library)"""
        also = "" if library_flag == "--library" else " (GC-MS mode)"
        p.add_argument("--ri-ladder", choices=["alkane", "fame"], default=None,
                       help="find this retention-index ladder in the runs: n-alkanes (RI = 100 x carbons) or the FiehnLib "
                            "FAME markers" + also)
        p.add_argument("--ri-carbons", default=None, metavar="LIST",
                       help='carbon numbers of the ladder, e.g. "10-40" or "8,9,10,12-30:2" (default: C8-C30 FiehnLib set '
                            "for fame; for alkane, only compounds whose molecular ion names their carbon number)")
        p.add_argument("--ri-table", type=Path, default=None,
                       help="a ladder table instead of finding one: columns rt (minutes) or rt_s, and ri or carbon")
        p.add_argument(library_flag, type=Path, nargs="+", action="extend", default=None,
                       help="EI spectral library, .msp (unit-mass or accurate-mass); several are searched in turn" + also)
        p.add_argument("--ri-tol", type=_positive(float), default=None,
                       help="retention-index window of the search (default 20 for alkane, 3000 for FAME indices)")
        p.add_argument("--ri-type", choices=["semi", "std", "polar"], default="semi",
                       help="which index of a NIST record to use: semi-standard non-polar (default), standard non-polar, polar")

    def identify_opts(p, required=False):
        from .library import FRAGMENT_PPM, FRAGMENT_TOL, METHODS
        p.add_argument("--library", type=Path, nargs="+", action="extend", default=None, required=required,
                       help="spectral library, .msp or a MassCube .pkl: identity search of every feature's MS2 spectrum" +
                            ("" if required else " (optional)") + "; several (--library A.msp B.pkl, or the option "
                            "repeated) are searched as one, each hit naming its library")
        p.add_argument("--similarity", choices=list(METHODS), default="weighted_entropy",
                       help="spectral similarity score (default weighted_entropy)")
        p.add_argument("--min-similarity", type=_unit, default=0.7,
                       help="score at which a feature's default hit (the better of its best hits on the denoised consensus "
                            "and denoised highest-TIC spectra) becomes its annotation (default 0.7); every hit above 0.1 "
                            "on a raw or denoised spectrum is listed")
        p.add_argument("--precursor-ppm", type=_positive(float), default=10.0,
                       help="feature m/z vs library precursor m/z tolerance (ppm, default 10)")
        p.add_argument("--fragment-tol", type=_positive(float), default=FRAGMENT_TOL,
                       help=f"fragment m/z tolerance (Da, default {FRAGMENT_TOL:g}); peaks match within the larger of "
                            "this and --fragment-ppm, the tolerance of the MS2 denoising")
        p.add_argument("--fragment-ppm", type=_nonnegative, default=FRAGMENT_PPM,
                       help=f"fragment m/z tolerance in ppm of the fragment m/z (default {FRAGMENT_PPM:g}; 0 = "
                            "--fragment-tol alone)")
        p.add_argument("--denoise", choices=["search", "t0", "off"], default="search",
                       help="MS2 denoising for the search: search (default) = each candidate scored on the spectrum "
                            "denoised with its own formula and adduct (tier T1); t0 = one copy per spectrum denoised "
                            "from the feature m/z alone; off = raw spectra only")

    p = sub.add_parser("process", help="pick + align + group + gap-fill")
    p.add_argument("--input", type=Path, required=True, help="directory of .mzML or Thermo .raw files")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mzml-dir", type=Path, default=None,
                   help="where Thermo .raw files are converted to mzML (default: mzml_converted/ next to them, or in "
                        "--output when that folder is not writable); a file converted there earlier is reused")
    p.add_argument("--cache-dir", type=Path, default=None, help="where per-file point clouds are cached (default <output>/.cache)")
    p.add_argument("--no-keep-cache", action="store_true", help=NO_KEEP_CACHE)
    p.add_argument("--keep-cache", action="store_true", help=argparse.SUPPRESS)       # the default since 1.1.1
    p.add_argument("--no-report", action="store_true", help="do not write report.html")
    common(p)
    align_opts(p)
    identify_opts(p)
    gc_opts(p, "--ei-library")

    p = sub.add_parser("pick", help="per-file feature tables only")
    p.add_argument("files", nargs="+", type=Path, help=".mzML or Thermo .raw files")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mzml-dir", type=Path, default=None,
                   help="where Thermo .raw files are converted to mzML (default: mzml_converted/ next to them, or in "
                        "--output when that folder is not writable); a file converted there earlier is reused")
    p.add_argument("--cache-dir", type=Path, default=None)
    common(p)

    p = sub.add_parser("align", help="re-run alignment/grouping/gap-fill from an existing output")
    p.add_argument("--output", type=Path, required=True, help="existing output with features/ and .cache/")
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--cores", type=_positive(int), default=1)
    p.add_argument("--no-report", action="store_true", help="do not write report.html")
    align_opts(p)

    p = sub.add_parser("identify", help="identity search of an existing output's MS2 spectra in an .msp or .pkl library")
    p.add_argument("output", type=Path, help="a peak3d output folder (with ms2_spectra.msp)")
    identify_opts(p, required=True)
    p.add_argument("--cores", type=_positive(int), default=1,
                   help="worker processes for denoising the MS2 spectra of an output made before the denoising (default 1)")

    p = sub.add_parser("external", help="run asari or MassCube instead of the peak3d picker (same output layout)")
    p.add_argument("--kernel", choices=["asari", "masscube"], required=True)
    p.add_argument("--input", type=Path, required=True, help="directory of .mzML or Thermo .raw files")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mzml-dir", type=Path, default=None,
                   help="where Thermo .raw files are converted to mzML (default: mzml_converted/ next to them, or in "
                        "--output when that folder is not writable); a file converted there earlier is reused")
    p.add_argument("--cores", type=_positive(int), default=1, help="worker processes (default 1)")
    p.add_argument("--polarity", choices=["pos", "neg"], default=None,
                   help="ion mode (default: read from the first file)")
    p.add_argument("--no-keep-cache", action="store_true", help=NO_KEEP_CACHE)
    p.add_argument("--keep-cache", action="store_true", help=argparse.SUPPRESS)       # the default since 1.1.1
    p.add_argument("--no-report", action="store_true", help="do not write report.html")
    identify_opts(p)

    p = sub.add_parser("convert", help="convert Thermo .raw files to mzML (as process does first) and check that "
                                        "peak3d reads them")
    p.add_argument("inputs", nargs="+", type=Path, help=".raw files, or folders of them")
    p.add_argument("--mzml-dir", type=Path, default=None,
                   help="where the mzML files go (default: mzml_converted/ next to the .raw files, or in the current "
                        "folder when that one is not writable); a file converted there earlier is reused")
    p.add_argument("--cores", type=_positive(int), default=1, help="conversions at a time (default 1)")

    p = sub.add_parser("gc", help="GC-MS (EI) stages on an existing output: deconvolution into compounds, retention "
                                   "index, EI library search (writes <output>/gc/)")
    p.add_argument("output", type=Path, help="a peak3d output folder (features/ and .cache/ of process or pick)")
    p.add_argument("--cores", type=_positive(int), default=1, help="worker processes (default 1)")
    p.add_argument("--cache-dir", type=Path, default=None, help="point-cloud cache (default <output>/.cache)")
    gc_opts(p)
    p.add_argument("--min-similarity", type=_unit, default=0.7,
                   help="match score at which a compound's best hit becomes its annotation (default 0.7)")
    p.add_argument("--min-presence", type=_positive(int), default=2,
                   help="a compound is reported when found in at least this many files (capped at the file count; "
                        "default 2)")
    p.add_argument("--search-only", action="store_true",
                   help="only search the compounds of an earlier gc run again, in --library (no deconvolution; "
                        "the retention index found then is kept, the --ri-* ladder options are not used)")

    p = sub.add_parser("demo", help="process three synthetic LC-MS/MS runs and search a demo library (checks an installation)")
    p.add_argument("--output", type=Path, required=True, help="writes OUT/demo_mzml/, OUT/demo_library.msp and OUT/peak3d_out/")
    p.add_argument("--cores", type=_positive(int), default=1)

    p = sub.add_parser("report", help="(re)write report.html for an existing output")
    p.add_argument("output", type=Path, help="a peak3d output folder")
    p.add_argument("--cache-dir", type=Path, default=None,
                   help="point-cloud cache for chromatograms (default <output>/.cache, if it still exists)")
    p.add_argument("--path", type=Path, default=None, help="write here instead of <output>/report.html")
    p.add_argument("--eic-budget", type=_positive(int), default=None,
                   help="chromatogram values to store (default 3,000,000; more = larger file, more features)")
    p.add_argument("--eic-files", type=_positive(int), default=None, help="files per chromatogram plot (default 16)")

    p = sub.add_parser("addon", help="install or remove an optional tool: MassCube (in a private Python) or the "
                                      "Thermo .raw reader (ThermoRawFileParser)")
    p.add_argument("action", choices=["install", "remove", "status"])
    p.add_argument("name", choices=["masscube", "thermo"])
    p.add_argument("--accept-licence", action="store_true",
                   help="accept the tool's licence (MassCube: CC BY-NC 4.0, non-commercial use only; thermo: Thermo's "
                        "RawFileReader licence, no redistribution); install needs it")

    p = sub.add_parser("gui", help="local web app: run peak3d and browse results in the browser")
    p.add_argument("--host", default="127.0.0.1", help="interface to listen on (default 127.0.0.1: this computer only)")
    p.add_argument("--port", type=int, default=8765, help="port (default 8765; the next free one is used if taken)")
    p.add_argument("--root", type=Path, default=None, help="limit folder browsing, inputs and outputs to this folder")
    p.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    p.add_argument("--token", default=os.environ.get("PEAK3D_TOKEN") or "auto",
                   help="access token (default: random per start; env PEAK3D_TOKEN)")
    p.add_argument("--no-token", action="store_true", help="no access token (only on a machine you alone use)")
    p.add_argument("--allow-host", action="append", default=[], metavar="NAME",
                   help="extra Host name to accept, e.g. a reverse proxy's (repeatable)")
    return ap


def _utf8_when_piped() -> None:
    """runs started by the app write to a pipe that is read as UTF-8; on Windows Python would write the console code
    page (cp1252) there and fail on characters outside it (tools' progress bars, banners)"""
    for name in ("stdout", "stderr"):
        f = getattr(sys, name, None)
        try:
            if f is not None and not f.isatty() and (f.encoding or "").lower().replace("-", "") != "utf8":
                f.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError, ValueError):
            pass


def _converted(files, args):
    """the files with Thermo .raw files converted to mzML (rawfiles.prepare), or exit with its message"""
    from .rawfiles import prepare
    try:
        return prepare(files, args.output, getattr(args, "cores", 1), args.mzml_dir)
    except RuntimeError as e:
        sys.exit(str(e))


def _convert_command(args):
    """`peak3d convert`: the .raw files given (or in the folders given) to mzML, then each mzML read once as a run
    reads it, with a one-line summary per file"""
    from .io import load_cloud
    from .ms2 import Collector
    from .rawfiles import is_raw, prepare
    raws = []
    for p in args.inputs:
        if p.is_dir():
            raws += sorted(f for f in p.iterdir() if is_raw(f) and f.is_file())
        elif is_raw(p) and p.is_file():
            raws.append(p)
        else:
            sys.exit(f"not a Thermo .raw file or a folder: {p}")
    if not raws:
        sys.exit("no Thermo .raw files given")
    args.output = Path.cwd()
    files, _ = _converted(raws, args)
    bad = 0
    for f in files:
        spectra = Collector()
        try:
            try:
                cloud = load_cloud(f, None, spectra)
            except ValueError as e:
                if "both polarities" not in str(e):
                    raise
                spectra = Collector()
                cloud = load_cloud(f, "pos", spectra)
                print(f"[peak3d] {f.name}: both polarities; positive mode shown", flush=True)
            print(f"[peak3d] {f}: {cloud.n_scans} MS1 scans, {cloud.n_points} centroids, {len(spectra)} MS2 spectra"
                  f"{', ' + cloud.polarity if cloud.polarity else ''}", flush=True)
        except Exception as e:
            bad += 1
            print(f"[peak3d] {f}: not readable: {e}", flush=True)
    if bad:
        sys.exit(f"{bad} of {len(files)} converted files could not be read")


def main(argv=None):
    _utf8_when_piped()
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["_asari"]:                      # hidden: asari's own command line (bundled in the app)
        from .external import run_asari_main
        return run_asari_main(argv[1:])
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "gui":
        from .web.server import serve
        serve(args.host, args.port, args.root, None if args.no_token else args.token, not args.no_browser,
              args.allow_host)
        return
    if args.cmd == "report":
        from .web.report import write_report
        limits = {k: v for k, v in (("eic_budget", args.eic_budget), ("eic_files", args.eic_files)) if v}
        path = write_report(args.output, args.cache_dir, args.path, **limits)
        print(f"[peak3d] report: {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)
        return
    os.environ.setdefault("NUMBA_NUM_THREADS", str(max(1, getattr(args, "cores", 1))))
    if args.cmd == "identify":
        from .library import identify
        t0 = time.perf_counter()
        if not (args.output / "aligned_feature_table.tsv").exists():
            sys.exit(f"not a peak3d output folder: {args.output}")
        for lib in args.library:
            if not lib.expanduser().is_file():
                sys.exit(f"--library: no such file: {lib}")
        identify(args.output, args.library, args.similarity, args.precursor_ppm, args.fragment_tol, args.min_similarity,
                 workers=args.cores, denoise=args.denoise, fragment_ppm=args.fragment_ppm)
        from .web.report import refresh_ids
        if refresh_ids(args.output):            # report.html shows the new hits (its chromatograms are kept)
            print("[peak3d] report.html updated", flush=True)
        print(f"[peak3d] done in {time.perf_counter() - t0:.1f} s", flush=True)
        return
    if args.cmd == "convert":
        return _convert_command(args)
    if args.cmd == "gc":
        from .gc import pipeline as gc_pipeline
        t0 = time.perf_counter()
        if not (args.output / "features").is_dir():
            sys.exit(f"not a peak3d output folder: {args.output}")
        for lib in args.library or []:
            if not lib.expanduser().is_file():
                sys.exit(f"--library: no such file: {lib}")
        try:
            picked = json.loads((args.output / "params.json").read_text()).get("mode", "lc")
        except (OSError, ValueError):
            picked = None
        if picked not in (None, "gc"):
            print(f"[peak3d] gc: this output was picked in {picked} mode; `peak3d process --mode gc` also keeps "
                  "fragment peaks that ride on a background of the same ion", flush=True)
        try:
            if args.search_only:
                if not args.library:
                    sys.exit("--search-only needs --library")
                from .gc.search import search_output
                done = search_output(args.output, args.library, args.min_similarity, args.ri_tol, args.ri_type)
                print(f"[peak3d] gc: {done['n_annotated']} compounds annotated ({done['search_s']} s)", flush=True)
            else:
                gc_pipeline.run(args.output, args.cores, args.cache_dir, args.ri_ladder, args.ri_carbons, args.ri_table,
                                args.library, args.min_similarity, args.ri_tol, args.ri_type, args.min_presence)
        except (FileNotFoundError, ValueError) as e:
            sys.exit(str(e))
        from .web.report import refresh_gc
        try:
            if refresh_gc(args.output):          # report.html shows the compounds (everything else is kept)
                print("[peak3d] report.html updated", flush=True)
        except OSError:
            pass                                  # a read-only results folder
        print(f"[peak3d] gc: {args.output / 'gc' / 'compounds.tsv'}; done in {time.perf_counter() - t0:.1f} s", flush=True)
        return
    if args.cmd == "addon":
        from . import addons
        if args.action == "status":
            print(json.dumps(addons.status(args.name), indent=1))
        elif args.action == "remove":
            addons.remove(args.name)
            print(f"[peak3d] {args.name} removed", flush=True)
        else:
            a = addons.ADDONS[args.name]
            if not args.accept_licence:
                sys.exit(f"{a['label']} is licensed {a['licence']} ({a['licence_url']}); add --accept-licence to install it")
            try:
                addons.install(args.name, log=lambda m: print(m, flush=True))
            except RuntimeError as e:
                sys.exit(f"{a['label']} was not installed: {e}")
        return
    from . import pipeline
    t0 = time.perf_counter()
    if args.cmd == "demo":
        from .demo import LIBRARY, write_demo
        data = write_demo(args.output)
        print(f"[peak3d] demo: 3 synthetic LC-MS/MS runs in {data}, library {args.output / LIBRARY}", flush=True)
        args = parser.parse_args(["process", "--input", str(data), "--output", str(args.output / "peak3d_out"),
                                  "--cores", str(args.cores), "--compounds",       # the demo data are made to show them
                                  "--library", str(args.output / LIBRARY)])
    if args.cmd in ("process", "external"):
        from .rawfiles import input_files, no_inputs_message
        if not args.input.is_dir():
            sys.exit(f"--input must be a directory of .mzML or Thermo .raw files: {args.input}")
        files = input_files(args.input)
        if not files:
            sys.exit(no_inputs_message(args.input))
        files, raw = _converted(files, args)
        if args.cmd == "process":
            pipeline.process(files, args, raw_files=raw)
        else:
            from .external import run_external
            run_external(files, args, raw_files=raw)
        print(f"[peak3d] {len(files)} files -> {args.output / 'aligned_feature_table.tsv'}", flush=True)
    elif args.cmd == "pick":
        files, _ = _converted(args.files, args)
        pipeline.pick_files(files, args.output, args)
    elif args.cmd == "align":
        pipeline.align_existing(args)
    print(f"[peak3d] done in {time.perf_counter() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()

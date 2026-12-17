"""Entry points for programs that use peak3d as a library (a service, a notebook, another pipeline).

``peak3d pick`` and ``peak3d process`` pick every file through these same functions (pipeline._pick_one),
so a caller gets exactly the features the command line writes. The names and signatures here are meant to
stay as they are across releases; everything else in the package may move.

    from peak3d.api import pick_file
    r = pick_file("run1.mzML", keep_rejected=True)
    r.features          # the table of features/<stem>.tsv (rt in minutes)
    r.rejected          # the candidates that were not reported, each with a `reason`
    r.cloud.eic(301.1410, ppm=10)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import pandas as pd

from .estimate import Params, apply_scan_gains, estimate, refit_after_gains, scan_gains
from .features import build_features
from .io import Cloud, load_cloud
from .pick import Basins, pick_cloud


@dataclass
class FilePick:
    cloud: Cloud                    # the MS1 point cloud as picked (scan-wide gain and jumped mass axes corrected)
    params: Params                  # the file's estimated parameters
    basins: Basins
    features: pd.DataFrame          # features.COLUMNS; rt, rt_min, rt_max, fwhm in minutes
    rejected: pd.DataFrame | None   # with keep_rejected: every candidate not reported, with its `reason`
    timings: dict = field(default_factory=dict)


def prepare(cloud: Cloud, overrides: dict | None = None) -> tuple[Params, dict]:
    """Estimate a file's parameters and correct the cloud in place (the scans' m/z shifts, then the scan-wide gain,
    with the floor and the noise law refitted on the corrected cloud). Returns (params, timings in seconds)."""
    t = {}
    tic = time.perf_counter()
    P = estimate(cloud, overrides=overrides)     # with scan_mz: the scans' m/z shifts are taken out of the cloud here
    t["estimate"] = time.perf_counter() - tic
    if P.scan_gain:
        # correct the scan-wide gain before anything else, then refit what it changes (floor, noise law) on the
        # corrected cloud; a cache written after this holds the corrected cloud, so gap filling and alignment see the
        # same intensities
        tic = time.perf_counter()
        g, g_sd, g_n = scan_gains(cloud, P)
        apply_scan_gains(cloud, g)
        P = refit_after_gains(cloud, P)
        P.gain_sd, P.n_gain_scans = g_sd, g_n
        t["scan_gain"] = time.perf_counter() - tic
    return P, t


def pick_prepared(cloud: Cloud, params: Params, min_score: float | None = None, keep_rejected: bool = False):
    """Pick a prepared cloud: (basins, features, rejected or None, timings in seconds)."""
    t = {}
    tic = time.perf_counter()
    b = pick_cloud(cloud, params)
    t.update({f"pick_{k}": v for k, v in b.timings.items()})
    t["pick"] = time.perf_counter() - tic
    tic = time.perf_counter()
    feats, rejected = build_features(cloud, b, min_score, keep_rejected)
    t["features"] = time.perf_counter() - tic
    return b, feats, rejected, t


def pick_file(path, polarity: str | None = None, *, min_score: float | None = None, keep_rejected: bool = False,
              overrides: dict | None = None, ms2: list | None = None) -> FilePick:
    """Pick one centroided mzML file.

    polarity: None for a single-polarity file, "pos" / "neg" to keep one polarity of a switching file.
    min_score: the feature quality threshold (None: the default, Params.min_score).
    keep_rejected: also return the candidates that were not reported, with the reason.
    overrides: fixed picker parameters, as estimate.parse_overrides returns them (the command line's --set).
    ms2: a list (ms2.Collector) to collect the file's MS2 spectra into, in the same pass.
    Raises ValueError for a profile-mode file and for a polarity-switching file without ``polarity``.
    """
    tic = time.perf_counter()
    cloud = load_cloud(path, polarity, ms2)
    t = {"parse": time.perf_counter() - tic}
    P, tp = prepare(cloud, overrides)
    b, feats, rejected, tk = pick_prepared(cloud, P, min_score, keep_rejected)
    return FilePick(cloud, b.params, b, feats, rejected, {**t, **tp, **tk})

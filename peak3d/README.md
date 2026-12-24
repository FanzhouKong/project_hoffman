# peak3d: 3D apex peak picking and reference-free RT correction

`peak3d` is the in-house feature detector of this benchmark. It differs from the other tools in two
ways.

**Purely 3D peak picking.** There is no mass-trace / ROI step followed by 1D chromatogram peak
detection. All MS1 centroids of a file form one point cloud in (scan, m/z, intensity). Every
centroid is linked to its most intense neighbour within the m/z tolerance in the adjacent scans
(and to same-scan split centroids: adjacent centroids within the pair tolerance or within 5 ppm,
`Params.same_scan_k` / `same_scan_floor_ppm`, whose intensities are summed into the surface height); following the links assigns each centroid
to exactly one apex, so a feature is a basin of the intensity surface. Where a link tie has to be broken
(two split pieces share one summed height) the piece with the higher raw intensity is the root, and each
scan's representative point for the feature's m/z, m/z sd and m/z range is the basin point with the
highest raw intensity in that scan (`Params.rep_raw`): a weaker ion a few ppm away that was linked in as
a split piece cannot stand for the scan and pull the m/z statistics to its own strand (on the yeast
credentialing files this fusion used to reject hundreds of strong peaks at the m/z-sd gate). Apexes that are not persistent (the valley between two apexes stays above half the lower
apex, or within 3x the local noise of it) are merged into their neighbour (ToMATo persistence
merging with the chromatographic half-valley criterion). Apexes at least two median peak widths
apart are two peaks already when the valley on a lightly smoothed surface (kernel FWHM half the
median peak width, along each centroid's chromatographic links) falls 20 % below the lower apex: a
dip inside one peak (ion suppression, AGC) lies within about one width of its apex and keeps the
half-valley rule, while a second compound eluting a few widths after a bigger one often sits on
its tail with a valley at 55-65 % of its own height. Each surviving basin is described (bounds, area, width, m/z consistency,
S/N, prominence, shape), gated (a maximum on a bound is a fragment only if the adjacent scan
holds a higher centroid of the same ion; a candidate whose chromatogram, 2 to 6 widths away on both sides, keeps a
90th-percentile level above half its apex or a lower-quartile level above a third of it is a
background ion, not a peak), annotated with isotopes and scored. **S/N** is measured against the
feature's own chromatogram: (smoothed apex - median level of the cleaner side window, 2 to 6 widths
out) / max(that side's scan-to-scan noise, cell noise), kept at >= 5. The cell noise is the median
of isolated centroids per m/z band and 1-min block, capped at the band's run-wide median, because
where many compounds elute the short basins of a cell hold fragments of real ions. On an empty
Orbitrap baseline the cell noise sets the scale; on a zig-zagging background ion its own ripple
does; and a narrow spike loses more height to the smoothing than a peak of the expected width.

**RT correction from the data itself.** No internal standards. Each file's most credible features
(monoisotopic, high score and S/N, m/z-isolated, spread across the gradient) are anchors. A medoid
file defines the output RT axis. **Drift tracking:** a file's drift is not one number: a first injection can be
on time for the first minutes and 20 s late afterwards. Matching its anchors around one typical shift (the method
up to 1.2.4) kept only the anchors near that shift, and the rest of the run took their shift as a constant: there
the correction moved compounds that were on time by that much, and one compound came out as two features. So each
file's drift is first tracked along its whole run against the medoid, on every credible feature (monoisotopic,
S/N >= 5, >= 5 scans) paired with the medoid features of its m/z within the coarse window: in bins of equal time
holding >= 30 features, the support of a shift is the share of the bin's features with a partner at that shift,
counted per feature and per group of co-eluting features, the smaller of the two (so neither one compound's many
ions nor many scattered ions whose retention depends on the sample decide); the path is the sequence of shifts with
the largest total support that changes by at most half the time elapsed between bins, a change costing support, so
it stays with the drift of the neighbouring stretches unless a stretch clearly says otherwise. A bin places the path
only with >= 10 features on it and no rival shift half as supported; between such bins it is interpolated. The path is
used only for a file with a stretch of the run farther from the file's one typical shift than the anchor window
(flag `rt_drift_tracked`): its
anchors are matched to the target by mutual-unique m/z matches around the path instead of around one shift, and the
monotone warp (PCHIP through robustly weighted binned medians, straight lines across anchor-free stretches, constant
beyond the anchors) is fitted to them on top of it. Every other file, whose anchors one shift and its window all
reach, is matched and fitted exactly as before (`--no-rt-tracking`: all files that way). Two to three consensus iterations refine the target with the
union of all anchors. **As flexible as the data support:** this curve has one bend per 12 anchors, right for a run that
drifts slowly but too stiff for a shift that lasts one minute of it: the few anchors there agree with each other, yet are
rejected as outliers, and compounds of that minute come out as two features. More bends for every file would follow
scatter instead. So each file is also fitted along its tracked drift (from 1 s off its typical shift), with one bend per 4
anchors, and with both, and the fits are compared on compounds that are not anchors (found in >= 10 % of the files):
the distance to the median of the other files, one vote per group of co-eluting features. A more flexible fit is taken
only when it brings them closer by 3 standard errors, over the run or in one stretch of it, and no stretch gets worse by as
much and by more than one scan (flags `rt_drift_tracked`, `rt_flexible`; `--no-rt-flexible`: off, as up to 1.5.0).
**Do-no-harm check:** the anchors are the strongest, most isolated ions, and
their drift is not always that of the other compounds (compound-specific drift; a constant shift
extrapolated beyond the first or last anchor). Every warp is therefore checked on held-out features:
all non-anchor monoisotopic peaks (S/N >= 3, >= 4 scans) that are unambiguous in m/z and RT and are
found in as many files as the external checks require. Per segment of native RT (the anchor-free head and
tail on their own when they hold >= 25 features, the rest in quantile segments of >= 50), the warp's shift is scaled by the factor
in [0, 1] that minimises the mean absolute deviation of these features from the median of the other
files (the medoid for 2-3 files): 1 keeps the fit, 0 leaves the file on its native axis. Factors are
interpolated between segments; the scaled warp stays monotone. On the held-out features the applied
correction is therefore never worse, segment by segment, than none. Each file's m/z scale is recalibrated against the
others (batch-wise calibration drifts of a few ppm are common): before anchors are matched, a coarse offset is the mode of
the m/z differences of anchor pairs within 50 ppm and the coarse RT window (kept when it stands out from chance pairs, and
centred so that the median file defines the scale); it is removed from every step that matches anchors (medoid choice,
matching, consensus, do-no-harm check), and the median offset of the matched inlier anchors against the consensus refines
it. Without the coarse step, matching within the narrow tolerance would see only offsets well inside it. The offset is a
curve over each file's run time, so a calibration that drifts or jumps mid-run is followed: a file whose pairs fall into
two modes (a jump, as in 25 PR002464 injections at 1.3-4.5 min) gets a step where its pairs switch, when a step fits
them as well as a running median does (a drift keeps the running median); the jump is also looked for with the file's
strongest features over the whole run, since anchors leave out the run's ends and can have gaps; and a file with no
mode against the reference (a U-13C-only sample against a 12C one) is measured against the file it shares most pairs
with. `--mz-static` keeps one offset per file instead. Gap-filling extracts each file at the group m/z on that file's
own scale (at the group's time). Features are then grouped across files
on the corrected axes: m/z within each pair's own intensity-dependent tolerance, RT within the
larger of 3x the anchor residual MAD and half the narrower peak's width (apexes of one compound
overlap), one member per file; a second pass merges same-ion groups with overlapping RT ranges
and no file in common (fragments of one wandering apex; isomers share files and stay separate).
A peak whose intensity drops for a scan or two in a few files is picked there as two, and the second piece founds a row
that gap filling then fills with the whole peak of every other file. Such a side row is joined to its compound's row
(`splits.py`, always on, nothing to set) when it lies inside the main row's peak in most files and, in the files where
both were picked, (1) the valley is lower than two peaks of the compound's own width could leave at that distance, and
(2) one compound is more likely than two, given how often peaks are split in this study and whether the main row's usual
RT is that of its own piece (an isomer) or of both pieces together (one split peak). The study's split rate is estimated
together with the decisions. In a split file the row takes the higher piece's height and the area of both;
`joined_rows.tsv` lists every joined row. Needs at least three files.
On the benchmark (all rules on the same picks) known compounds with a second row went from 2,467 to 2,235, known compounds
found from 47,798 to 47,774, and 16 of 2,845 pairs of real isomers ended in one row; a rule with fixed limits joined 26 of
these pairs, the valley test alone 229. The step takes 2 to 3 s on 220 to 270 files.
Missing cells are gap-filled from the raw centroids on each file's native axis.

**Intensity-dependent noise model.** The cell noise surface is the detection floor. On top of it every
file gets a variance law for the scan-to-scan noise of an ion current at level I,
sigma(I)^2 = floor^2 + c I + r^2 I^2 (a shot-noise-like and a proportional term; on a Q-TOF the
ripple on a 20,000-count peak is several times the floor). c and r are fitted per file from the residuals
of the strongest ions' traces (contiguous scans >= 10 % of the apex), binned by level, robust sd per bin,
non-negative least squares weighted by 1 / variance. The model scales the shape descriptors of every
candidate: `n_valleys` (local minima inside the bounds at least 3 sd of the level difference below the
maxima on both sides: 0 for a peak, several for a lumpy hump), `tv_excess` (total variation beyond one
rise and fall, in summed noise sd) and `noise_i` (sigma at the apex). `n_valleys` can gate
(`Params.max_valleys`, off by default); it is reported as the `lumpy` flag at >= 2. c and r come from
the residuals of each strong trace against the 5-point local quadratic through its neighbours (apex scan
excluded), which follows tailing and shoulders, so the residual is noise and not shape.

**Chromatographic localisation and unimodality.** The ridge / background side windows (2 to 6 widths
out) use the feature's own width floored at the file's median width and capped at twice it
(`Params.ridge_w_cap`): a ridge segment ten widths long is judged beside itself, not 20-60 widths away,
where the gate used to find nothing. The same windows give `far_level`, the ion's typical level where it
is present on the cleaner side, relative to the apex. The rule score is the geometric mean of seven
terms: S/N, Gaussian r2, m/z consistency, relative prominence, scans per width, localisation
(1 - far_level) and unimodality (1 / total-variation ratio, which is 1 for one rise and one fall), plus
the isotope bonus, cut at `--min-score 0.5` (coverage first; the chromatogram check and the presence
rule below remove what the score lets through). On the IDSL003 labels the window cap removes 84 curated
negatives for 8 positives.

**Chromatogram check (1D, per file).** Every candidate that passes the basin gates is also judged on the
plain extracted ion chromatogram of its m/z, 10 widths to each side, smoothed with a kernel of half the
median peak width: the smoothed trace must have a local maximum inside the candidate's bounds (otherwise
the basin is a slice of a tail, ramp, step or a neighbour's flank), that maximum's prominence must be at
least 3x the larger of the trace's own residual noise outside the bounds and the cell noise, and a
weaker same-ion candidate on the same smoothed maximum (within a quarter width) is a duplicate of the
stronger one. The 3D picking finds the candidates with full sensitivity; the 1D view removes what does
not look like a peak in the chromatogram. `eic_snr` is reported; `Params.eic_check` turns the test off.
A candidate whose ion still stands at more than 50 % of the apex 2 to 6 widths out on its cleaner side
(`far_level > Params.far_level_max`) is a bump on a tail or ridge and is rejected as well (a 30 %
ceiling also removed resolved peaks on a same-ion pedestal and small peaks beside a bigger peak of the
same ion: on the validated IDSL003 peaks it cost 33 true peaks for 27 false ones).
The ridge and background gates judge only sides that the run edge leaves at least 3 scans long, so a
feature at the run start or end is judged on the side it has.

**Scans whose mass axis jumped (`scan_mz`, per file, before the estimation).** On a time-of-flight
instrument the measured m/z of every ion of a scan can move together, by a + b / sqrt(m/z) ppm, whatever
the ion's intensity: a few ppm from scan to scan, and tens of ppm for one or two scans while a compound
saturates the detector (on Agilent Q-TOF plasma files -40 ppm at m/z 65, -27 at m/z 130, -18 at m/z 250
and about 0 at m/z 900 in the scan after a saturated apex). Every trace that crosses such a scan is cut
there. Each scan's (a, b) is measured on the file's long-lived ions (`scan_mz`): m/z seen
in at least a quarter of the scans (up to 500, none with a second one within 120 ppm), each followed
through the run and compared with its own median over the ~100 scans around; a centroid within a decade
of the file's strongest is not used. The fit is robust (started from the medians of five slices of the
m/z range, refitted on the ions within 3 sd) and weights each ion by the scatter of its own residuals
over the run. A file is corrected when at least 3 scans jumped: a shift, significant at p < 0.01 / the
number of scans and read off at least 12 ions, larger than the widest step the picker follows between
scans (`tol_max_ppm`). Then every centroid of every measured scan is moved back, and the move is kept
only if the file's strong eluting ions sit closer to their own trace in the jumped scans than before
(`mz_scan_gain` < 1): the shifts are read off background ions, and a file whose eluting ions do not share
them (a recorded background with simulated peaks laid over it) is left as it was. Files without jumped
scans are not touched, and the error model (a, b) is the one fitted before the correction, so no
tolerance gets tighter. The cache holds the corrected cloud, so gap filling and the chromatograms read
the same m/z. Default on since 1.2.9 (variant GLRSZWM; `--set scan_mz=false` gives the 1.2.8 picker). On
six Agilent Q-TOF plasma files (25 to 46 jumped scans each) the features above 1e6 counts left with a
piece cut off went from 20 to 0, those at 1e5 to 1e6 from 130 to 37 (the strongest of the rest are pairs
of different ions the centroider does not resolve), and in the aligned table the area CV over three
injections of the same sample, rows above 1e6, from a median 0.144 to 0.112; none of the 1,035 files of
the 23 benchmark runs has a jumped scan, so their output is unchanged; 0.2 s per file for the
measurement, 0.5 s when the file is corrected.

**Saturated peaks.** Where the file has saturation factors (`sat_f`), a peak with a scan at half its
apex or more in an intensity bin with a factor above 1 takes its m/z from all its scans inside the
bounds, each weighted by 1 / sd^2 (sd = the centroid's m/z error, factor included), instead of the
intensity-weighted mean over the top half: the unsaturated flank scans decide it (the top scans of a
saturated peak read 10 to 20 ppm high). A peak with a scan whose factor is at least 2 carries the flag
`saturated` (`saturated_mask.tsv` in the aligned output).

**The ion followed through an m/z wander (1D, per file).** The checks above read the ion within the
tolerance around the candidate's own m/z (3 sd + 1 ppm, at least 5 ppm). A strong, constant background
ion does not stay inside it: its measured m/z moves by 15 to 20 ppm for tens of seconds while a
saturating compound elutes, and single scans jump by 12 to 16 ppm. Within the narrow tolerance such a
stretch has nothing beside it and looks like an isolated peak with a very high S/N. Every candidate that
passes the basin gates is therefore read once more with the file's linking cap (`tol_max_ppm`) as the
m/z window, most intense centroid per scan, in the same side windows 2 to 6 widths out:
- `wide_background`: the ion stays above a third of the apex (lower-quartile level) on both sides: the
  candidate is a stretch of a continuous ion and is rejected;
- `plateau_edge`: the ion continues at 0.9x the apex or more on one side and the trace never falls below
  0.8x the apex on the way there: the candidate is the last piece of a plateau before it drops, not a
  peak, and is rejected. A peak beside a bigger one of the same ion has a valley in between and is kept.

Neither check applies when a second ion lives in the wide window (a second centroid with at least a
fifth of the candidate's intensity in more than 20 % of its scans): the wide view is then not this ion
alone. Rejected candidates carry the reason `gate:wide_background` or `gate:plateau_edge` with
`--keep-rejected`. Default on since 1.2.7 (variant GLRSZW; `--set wide_background=false --set
plateau_edge=false` gives the 1.2.6 picker). On nine Agilent Q-TOF plasma files the checks remove 503 of
258,396 features, among them background ions at 1e6 counts; on the 22 benchmark runs 0.01 to 0.14 % of
the features, 2 of 3,992 credentialed yeast peaks and 1 IDSL003 peak, at 0.3 s per file. A peak that
sits on its own continuous background at about a third of its apex is at the limit of the first check
and can be rejected in some files (it is then gap-filled).

**Presence across files.** In a study of two or more files a group is reported only if it is present in
at least `--min-presence` files (default 2, capped at the file count). Presence is being detected by
the picker *or* being confirmed in gap filling: a missing cell counts when the smoothed chromatogram at
the group's position holds a local maximum with prominence >= 3x the larger of its residual noise and
the group's reference cell noise, at least 5 % of the group's reference height. Weak peaks near the cut
are picked in some injections only, so counting picker calls alone would lose 10-20 % of credentialed
truth; counting confirmed peaks loses about 3 %. `presence_mask.tsv` holds, for every group before the
rule, 2 (detected), 1 (confirmed) or 0 per file, so any other rule can be applied afterwards;
`n_confirmed` is in the aligned tables and `group_kept` in the per-file tables.

**Fluctuations of ions that are always there.** A background ion or a long tail jumps from scan to scan, and a jump can
look like a peak. Two checks remove such features; both compare a pick with the ion's own behaviour around it, not with
the file's noise.

1. *Within a file* (`persistent_mark`): the ion is present in at least 70 % of the scans on both sides, and either a
   3-scan median takes away more than half of the rise a peak of that width would keep (a one-scan jump), or the ion holds
   at least a tenth of the apex on both sides and the despiked rise is less than 3x the ion's own scan-to-scan scatter
   at the level the peak stands on. The pick is flagged `persistent`, never deleted: unstable spray can tear up a real
   peak in one file. A group is dropped when every one of its picks is flagged.
2. *Across files* (`--chance-p`, default 0.01): a real compound returns at its RT, jumps fall anywhere. A group is
   dropped when its unflagged picks meet no more often than the ion's other scattered picks within +/-20 windows predict
   (Poisson probability above `--chance-p`). Needs at least four other sparse groups of the same ion, so it does nothing
   in small studies.

`background_groups.tsv` lists every dropped group with its reason. On by default (variant GLRSZWMP; `--set
persistent_mark=false --chance-p 0` gives the 1.4.1 result). A cocoa HILIC study of 108 files went from 54,311 to 35,959
features; on the benchmark runs 0.1 to 13 % of the features go and 353 of 49,218 known peaks (0.7 %), nearly all of
them in the three large PR002464 studies (plasma recall there falls by 0.7 to 2.0 points).

All parameters are estimated per file (scan spacing, peak width, intensity-dependent m/z error
model, noise floor, intensity-dependent noise law); nothing is tuned per dataset.

## Usage

Install with `pip install -e .` from the repository root (see the Quick start in the top-level README), then:

```
peak3d process --input DIR --output OUT --cores 8
peak3d pick FILE.mzML ... --output OUT
peak3d align --output OUT [--no-rt-correction] [--no-gap-fill]
peak3d demo --output OUT      # three synthetic LC-MS/MS runs and a demo library, to check an installation
```

Without installing, `PYTHONPATH=<repo> python -m peak3d ...` does the same.

Options: `--ppm 5`, `--rt-tol-max 0.25`, `--min-score 0.5`, `--min-presence 2`, `--polarity pos|neg`,
`--no-rt-correction`, `--no-gap-fill`, `--holdout`, `--quant height|area`, `--compounds`, `--no-keep-cache`,
`--keep-rejected`, `--model PKL` (optional re-scorer with `feature_columns` and `predict_proba`).

## Outputs (`OUT/`)

| file | content |
|---|---|
| `aligned_feature_table.tsv` | groups passing the presence rule: group_id, mz, rt (min, consensus axis), rt_min, rt_max, n_detected, n_confirmed, n_filled, mz_ppm_spread, rt_sd, iso_offset (majority isotopologue label of the members, 0 = monoisotopic), charge, compound_id (compound group: adducts, in-source fragments, multimers and isotopes of one compound), role (adduct name, `<adduct> M+k` for isotopes, else the m/z difference to the base ion, `base` for an unexplained base), neutral_mass (NaN unless >= 2 members agree), is_base, n_members, one height column per file stem |
| `compounds.tsv` | one row per compound group: compound_id, base_group_id, mz_base, rt, n_members, n_kept, neutral_mass, members, roles, mz_members |
| `compound_pairs.tsv` | every co-eluting pair tested: gid_a, gid_b, r_shape (EIC Pearson r over the shared files, height-weighted mean; median or pooled with `--compound-shape`), n_files_shape, r_int (log-height Pearson r across present files), n_files_int, relation (known adduct/13C difference), edge, mz_a, mz_b |
| `presence_mask.tsv` | every group before the presence rule: 2 detected, 1 confirmed peak in the gap-filled chromatogram, 0 absent, per file |
| `joined_rows.tsv` | side rows joined to the row whose split peak they were pieces of: group_id (the row they went to), mz, rt, rt_side (min), n_detected and n_side (files picked before joining), n_split (files with both pieces), log_odds (two compounds against one, < 0) |
| `background_groups.tsv` | groups dropped as fluctuations of an ion that is always there: group_id, mz, rt, n_detected, n_unflagged, p_chance, reason (persistent, chance) |
| `aligned_feature_area.tsv` | same layout with areas |
| `filled_mask.tsv` | 1 where a value was gap-filled rather than detected |
| `saturated_mask.tsv` | 1 where the peak detected in that file carries the flag `saturated` (a scan of it lies where the file's m/z error at least doubles through detector saturation, `sat_f` >= 2): height and area are too low |
| `features/<stem>.tsv` | per-file features: mz, rt, rt_apex, height, area, area_bsub, rt_min, rt_max, scans, n_scans, n_gaps, fwhm, asym, mz_sd_ppm, baseline (where the bounds walk stopped), baseline_lo, noise (cell floor, used in the S/N), snr, prominence_rel, persistence, gauss_r2, ridge_ratio, background_ratio, far_level, tv_ratio, n_valleys, tv_excess, noise_i (sigma at the apex under the file's noise law), iso_offset, charge, iso_parent, iso_ratio, score_rule, score_model, score, flags, rt_corr, rt_min_corr, rt_max_corr, is_anchor, group_id, group_kept, compound_id, role |
| `features/<stem>.params.json` | every per-file estimated parameter, counts and stage timings |
| `rt_correction/<stem>.tsv` | the warp: scan, rt_native, rt_corr |
| `rt_correction/summary.tsv` | per file: role, anchor tier, counts, knots, coarse shift, max shift, MAD before/after (s), anchors matched relative to the median file (flag few_anchors_matched below 0.8, shown first), m/z offset and its coarse part (ppm), do-no-harm check (validation features, smallest / median factor, their mean deviation native / anchor fit / applied, s), drift tracking (features paired with the medoid, bins that placed the path, range of the tracked drift along the run and its largest distance from the file's one shift, s), flag (rt_drift_tracked: that distance exceeds the anchor window; rt_residual_high, shown first: the applied deviation stays >= 4 x the study's median and >= 2 scans, with >= 8 files checked; the file's retention changed in a way the correction could not follow) |
| `rt_correction/anchors.tsv` | every matched anchor with residuals before/after the anchor fit (before the do-no-harm scaling) |
| `qc/` | drift curves, residual histograms, anchor fits, presence histogram, `holdout.tsv` |
| `params.json` | resolved parameters, versions, medoid, tolerances, stage times |

RT is in minutes everywhere; residuals in the QC files are in seconds.

## Layout

`io.py` (CSR point cloud), `estimate.py` (per-file parameters), `kernels.py` (numba watershed),
`pick.py` (orchestration), `features.py` / `isotopes.py` (descriptors, gates, score),
`warp.py` / `anchors.py` / `align.py` (RT correction), `grouping.py`, `gapfill.py`, `qc.py`,
`pipeline.py`, `__main__.py`, `synth.py` (synthetic data = test oracle), `tests/`.

Tests: `pytest peak3d/tests -m "not perf"` after `pip install -e ".[test]"` (`-m perf` for the speed budget
test, which needs a quiet machine).

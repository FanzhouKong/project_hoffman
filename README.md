# peak3d: LC-MS feature detection, and a peak-picking benchmark

This repository holds two things:

- **`peak3d/`**, a feature detector for untargeted LC-MS. It finds peaks directly on the 3D
  (RT, m/z, intensity) cloud of MS1 centroids, corrects retention time across runs without internal
  standards, groups the runs into one feature table and gap-fills it. The method is described in
  [`peak3d/README.md`](peak3d/README.md).
- **`bench/` + `scripts/`**, the benchmark ("peakbench") that compares peak3d with asari, MassCube and
  IDSL.IPA on public datasets with ground truth. See [Benchmark](#benchmark-peakbench) below.

## Run the Mosa app (download, double-click)

Mosa is the app for `peak3d`: the same program, with a window and a browser interface.

Download the file for your computer from the current release,
[Mosa v1.6.2](https://github.com/FanzhouKong/project_hoffman/releases/tag/v1.6.2) (all releases:
[releases page](https://github.com/FanzhouKong/project_hoffman/releases)). Nothing else to install.

| Computer | File | Start |
|---|---|---|
| Windows 10/11, 64-bit | `peak3d-windows-x64.zip` | right-click > **Extract All**, open the `peak3d` folder, double-click `peak3d.exe` |
| Mac with Apple silicon (M1 or later), macOS 14+ | `peak3d-macos-arm64.zip` | unzip, move `peak3d.app` to Applications, double-click it |
| Mac with an Intel processor, macOS 14+ | `peak3d-macos-x64.zip` | the same |
| Linux, x86-64 (glibc 2.35+, e.g. Ubuntu 22.04) | `peak3d-linux-x64.tar.gz` | `tar xzf peak3d-linux-x64.tar.gz` then `./peak3d/peak3d` |

Mosa opens in your web browser, with a small window to reopen or quit it. Three feature finders are on offer, and
whichever you pick, the rest (chromatograms, MS2, library search, annotation, report) is the same:

- **Mosa** (the default).
- **asari** 1.18.5, included in the app on macOS and Linux (not yet on Windows, where it does not run inside the app).
- **MassCube** 1.2.22, not included: its licence (CC BY-NC 4.0) allows non-commercial use only. The MassCube tab has
  a **Download and install MassCube** button: after you accept the licence, Mosa installs it with a private Python
  (about 950 MB, a few minutes) and can remove it again. From the command line:
  `peak3d addon install masscube --accept-licence`. Choose a folder of mzML files, or
press **Create example data** to try it with three small synthetic runs, then **Run Mosa** and **Open
results**. The first run compiles Mosa (about a minute); later runs start at once. Your data stay on your
computer.

**Thermo .raw files** work as they are: choose their folder and Mosa first converts them to centroided mzML with
ThermoRawFileParser, into `mzml_converted/` in that folder, where later runs find and reuse them. ThermoRawFileParser
is not part of the app download, because Thermo's licence for the RawFileReader libraries it uses does not let us
redistribute them: when the folder has .raw files, the Data card offers **Download and install the Thermo .raw
reader** (the self-contained build for your computer from the ThermoRawFileParser release, about 110 MB, nothing
installed system-wide; you accept Thermo's licence). From the command line:
`peak3d addon install thermo --accept-licence`. Waters .raw folders, Agilent .d and SCIEX .wiff data still need
converting to mzML with ProteoWizard msconvert.

The app is not yet signed with an Apple or Microsoft certificate, so the first start asks you to confirm:

- **macOS**: double-click peak3d; when macOS says it cannot verify it, click **Done**, open **System Settings >
  Privacy & Security**, scroll down and click **Open Anyway** next to peak3d. Or, in Terminal:
  `xattr -dr com.apple.quarantine /Applications/peak3d.app`
- **Windows**: on "Windows protected your PC", click **More info**, then **Run anyway**. Extract the ZIP first:
  started from inside the ZIP, `peak3d.exe` cannot find its `_internal` folder.

If the app does not start, its log says why: `%LOCALAPPDATA%\peak3d\cache\peak3d.log` (Windows),
`~/Library/Caches/peak3d/peak3d.log` (macOS).

The program is also the full command line, e.g. `peak3d.exe process --input mzml --output out --cores 8` on
Windows, `/Applications/peak3d.app/Contents/MacOS/peak3d process ...` on macOS, `./peak3d/peak3d process ...` on
Linux.

## Quick start: peak3d on your own mzML files

### 1. Install

```bash
git clone https://github.com/FanzhouKong/project_hoffman.git
cd project_hoffman

# conda (recommended)
conda env create -f environment.yml
conda activate peak3d
pip install -e .

# or plain pip, Python >= 3.10
python -m venv .venv && source .venv/bin/activate
pip install -e .            # or pip install -e ".[asari]" to run asari as well (peak3d external --kernel asari)
```

This installs the `peak3d` command. Check the installation with the built-in demo, which writes three
small synthetic LC-MS/MS runs (60 compounds with RT drift between runs, DDA MS2 spectra) and a small spectral
library, processes the runs and searches their MS2 spectra in the library:

```bash
peak3d --version
peak3d demo --output peak3d_demo        # -> peak3d_demo/peak3d_out/aligned_feature_table.tsv
```

### 2. Prepare your files

peak3d reads **centroided MS1 mzML** (`.mzML` or `.mzml`) and **Thermo .raw** files. Put all runs of one study
(samples, QCs, blanks) in one folder: they are processed together, aligned to each other and reported in one table.

Thermo .raw files are converted to centroided, indexed mzML on the way (ThermoRawFileParser with Thermo's peak
picking, every MS level), into `mzml_converted/` next to them (`--output`/mzml_converted when that folder is not
writable; `--mzml-dir DIR` to choose). A conversion is reused while its .raw file is unchanged, and an mzML file
next to a .raw file of the same name is used instead of converting it. The converter, in this order:
`PEAK3D_TRFP` (a command, e.g. `apptainer exec trfp.sif ThermoRawFileParser`), the add-on
(`peak3d addon install thermo --accept-licence`: ThermoRawFileParser 2.0.0-dev, self-contained, no Mono or .NET
needed), or `ThermoRawFileParser` on the PATH. `peak3d convert FOLDER` only converts (and reads each file back once
as a check).

Other vendor files are converted first, with centroiding on:

```bash
# ProteoWizard msconvert (all vendors)
msconvert data/raw/*.raw --mzML --filter "peakPicking vendor msLevel=1" -o data/mzml
# ThermoRawFileParser (Thermo .raw; centroids by default)
ThermoRawFileParser -d data/raw -o data/mzml -f 2
```

- Profile-mode files are refused with a message saying how to convert them.
- DDA files work as they are: MS1 is used for the features, the MS2 spectra are mapped to them (step 5).
- Polarity-switching files: run once per polarity with `--polarity pos` and `--polarity neg`.

### 3. Run

```bash
peak3d process --input data/mzml --output peak3d_out --cores 8
```

`--cores` sets how many files are processed at once. Each worker holds one file in memory, so lower it
if you run out of memory. The first run pauses briefly while numba compiles the kernels; later runs
reuse the compiled code.

### 4. Results (`peak3d_out/`)

| file | content |
|---|---|
| `aligned_feature_table.tsv` | one row per feature: `mz`, `rt` (min), RT range, detection counts, isotope label (`iso_offset`, 0 = monoisotopic), `charge`, its compound group with `--compounds` (`compound_id`, `role`, `neutral_mass`, `is_base`, `n_members`; see below), the halogen check (`possible_halogen` yes / maybe / no, `halogen_pattern` the best hypothesis, e.g. Cl2; see the GUI section) and one **height** column per file |
| `compounds.tsv` | with `--compounds`: one row per compound group: base ion, members (group ids, m/z, roles), neutral mass |
| `compound_pairs.tsv` | with `--compounds`: every co-eluting pair that was tested: shape correlation, intensity correlation, mass relation, joined or not |
| `aligned_feature_area.tsv` | the same table with peak areas |
| `filled_mask.tsv` | 1 where a value was gap-filled rather than detected |
| `saturated_mask.tsv` | 1 where the peak detected in that file is saturated: some of its scans are at the detector's ceiling, so its height and area are too low and not proportional to the amount (the feature also carries the flag `saturated` in `features/<file>.tsv`) |
| `background_groups.tsv` | features removed because they are only fluctuations of a background ion or of a long tail (m/z, RT, files, reason) |
| `joined_rows.tsv` | one line per second row that was only a piece of another feature's peak: in a few files the signal dropped inside the peak and it was picked as two. The feature it was joined to (`group_id`), m/z, both RTs (min) and in how many files the peak was split |
| `isomer_pairs.tsv` | features at the same m/z proven to be different compounds (isomers): both picked as separate peaks in the same files, in a consistent order; each gap-fills only from its own side of `boundary` (min), so a missing isomer is not filled with its neighbour's peak |
| `features/<file>.tsv` | every feature of each file, with shape, S/N and quality descriptors |
| `rt_correction/` | per-file RT warps and a summary of the correction |
| `qc/` | RT drift curves, residual histograms, presence histogram |
| `params.json` | every estimated parameter and the software versions |
| `report.html` | interactive report (feature map, feature table with chromatograms, RT alignment, run details); one self-contained file that opens in any browser, offline, and can be emailed |
| `ms2_map.tsv` | every MS2 spectrum mapped to a feature (file, scan, time, precursor intensity and purity, whether it went into the consensus) |
| `ms2_consensus.msp`, `ms2_spectra.msp` | two MS2 spectra per feature: the consensus of all its spectra, and the single highest-TIC spectrum |
| `identifications.tsv`, `feature_annotations.tsv` | with `--library`: every library hit above 0.1 on the two spectra, raw and denoised against that hit's formula, and each feature's annotation (step 5) |
| `identifications_denoise.npz` | which peaks the denoising kept for each (spectrum, candidate formula) a listed hit used |

The full list of columns is in [`peak3d/README.md`](peak3d/README.md#outputs-out).

**Compound groups** (`--compounds`; off by default since 1.1.1, as it takes minutes and up to ~25 GB of memory on
studies of 200 files). Features of one compound (adducts, in-source fragments, multimers, charge states and
their isotopes) share a `compound_id`. Co-eluting features are joined when their peak shapes correlate
(EIC Pearson r in every file where both are detected, averaged with the weaker ion's height as weight) and,
where the study makes it informative,
their intensities correlate across files; the cutoffs are calibrated on the study itself (unrelated pairs
shifted onto one apex as the null, M/M+1 pairs as positive controls). `role` names the ion when a mass
relation to the group's neutral mass fits (`[M+H]+`, `[M+Na]+`, `[M-H-H2O]-`, `[2M+H]+`, ...), `[M+H]+ M+1`
for isotopes, and otherwise the m/z difference to the base ion (`is_base` = 1, the strongest monoisotopic
member), e.g. `-44.0262`. Nothing is removed: every feature keeps its own row.

### 5. MS2 and library search (DDA files)

Each MS2 spectrum is assigned to the feature whose m/z and RT window hold its precursor and time. Each
feature then gets two spectra:

- **consensus**: all its spectra, from every file, merged. A peak is kept only when at least
  two spectra hold it, so noise ions do not add up. Intensities are weighted by how abundant the precursor was
  in the MS1 scan before each spectrum.
- **highest TIC**: the single spectrum with the highest total ion current.

With `--library` (an `.msp` file, or a MassCube `.pkl`; several, `--library A.msp B.pkl`, are searched as one,
each hit's `library` column naming its file), both are searched (`--similarity`, default weighted
entropy) as a **denoising search** (`specdenoise`, tier T1, after Kong et al., Nat Methods 2025): every library
spectrum within the precursor tolerance is scored on the spectrum as measured and on the spectrum denoised with
that candidate's own formula and adduct, keeping only the ions whose neutral loss is a plausible sub-formula of
the candidate's precursor ion. Candidates share few formulas (one compound has many library spectra; isomers),
so each spectrum is denoised once per formula, not per candidate. A record without a formula is read from its
SMILES (a small SMILES reader; the result must fit the record's precursor m/z), and a record with neither keeps
its raw score. `--denoise t0` instead denoises each spectrum once from the feature m/z alone (tier T0 top-5:
the precursor's possible formulas ranked by the fragment intensity they explain; written as
`ms2_*_denoised.msp`), `--denoise off` searches the raw spectra only. A library spectrum scoring above 0.1 on
either version is listed in `identifications.tsv` for both (the `spectrum` column: `consensus`, `single`,
`consensus_denoised`, `single_denoised`; `denoise_ion` the precursor ion formula it was denoised with), so
every hit has a raw and a denoised score. Fragment ions match within the larger of 3 mDa and 10 ppm
(`--fragment-tol`, `--fragment-ppm`), the tolerance the denoising judges ions with, on m/z corrected for each
file's m/z offset; before 1.2.6 the window was 0.02 Da, wide enough for wrong ions to pair up and lift raw scores
above denoised ones. A feature's annotation in `feature_annotations.tsv` is the better of its best hits on the
denoised consensus and the denoised highest-TIC spectrum (the consensus on a tie; before 1.2.6 the consensus
alone), when it scores at least `--min-similarity` (default 0.7). The app shows both scores, orders the candidates
by either one (click the **Denoised** or **Raw** column), and switches the head-to-tail plot between the selected
candidate's denoised spectrum and the raw one. In the app you can confirm
it, pick another candidate or mark the feature unknown (the table's `reviewed` column says whether you did), write
a comment, and give features red, blue or yellow stars to filter by. All of it is saved in `user_annotations.json`,
kept apart from the search results, and used in the report and the exported tables (`reviewed`, `stars`,
`comment` columns).

**Processing the same data again** (a newer Mosa, other settings) gives the features new numbers. *Import annotations* (the
clock button in Results) brings your annotations, comments and stars over: choose the earlier results folder, or, when you
processed into the same folder again, the notes Mosa set aside there. Each annotated feature is found by its own peaks in
the raw files (same file, m/z and uncorrected retention time), so isomers keep their own notes and a different RT
correction does not matter. You see what matches before anything is written; notes you already made in the new results stay
unless you tick Replace. Features whose files disagree, or that the new run no longer reports, are listed and left out
(`annotation_import.tsv`); the earlier folder is never changed. On the command line: `peak3d import-notes NEW --from OLD`
(`--dry-run`, `--replace`). Notes from any earlier version can be imported from their own results folder; only notes set
aside by a version up to 1.4.1 when a folder was overwritten cannot, as nothing recorded which features they were for.

`peak3d identify OUT --library LIB [LIB ...]` searches again without re-processing; your notes are
kept. In the app, the Identity search panel takes one library or several (Browse picks several at once); add
another later and the search runs again, keeping the libraries already read in memory. Since 1.2.8 searching again
with other settings takes about a third of the time: the search lists and writes its hits about twice as fast and
keeps the cleaned spectra of a large library between searches (before, a library with more than 400,000 candidate
spectra was cleaned again on every search), the hits are prepared once for the viewer and the report, and
report.html keeps them in a block of their own, so only that block is rewritten. On 201 Q-TOF files against NIST23
(1.05 million listed hits) a change of the minimum score, similarity or fragment tolerance took 19 to 24 s instead
of 55 to 65 s, with the same files written, byte for byte.

### In the browser: `peak3d gui`

```bash
peak3d gui                      # opens http://127.0.0.1:8765/?token=... in your browser
```

The GUI picks the data folder (mzML or Thermo .raw) and output folder, sets the options (the same as the command line, with the
equivalent command shown), runs peak3d with live progress, and opens the results in the same viewer as
`report.html`. It runs on your computer: data never leave it, and the browser is only the window. Runs are
ordinary `peak3d process` subprocesses, so results are identical to the command line. `peak3d report OUT`
rebuilds `report.html` for an existing output.

**Peak probability** (since 1.6.0, studies of ten or more files). A small neural network looks at the traces of all files
of every feature and says how sure it is that there is a real peak, from 0 to 1. Clear noise is left out of the table;
for the rest the value stands in the list, on the chromatogram and in the tables (`peak_probability`). The Features tab
opens with the features of 0.90 and above: the button **Peak probability ≥ 0.90** beside the filters shows the others
too, and the two fields above it take any other limits. **Download table** and **Download candidates** save what the list
shows; the **Download** menu's tables hold every feature. Smaller studies have no such value and list everything.

The Features tab shows what each feature is within its compound group: `M+1` a confirmed isotope, `M+1?` a
possible one (m/z and RT fit a 13C step from a stronger feature, but the peak shapes did not confirm it), a named
ion such as `[M+Na]+`, or `Δ -57.0215`, the m/z difference to the group's base ion when no relation names it. The
Feature group column's button lists only that group's features (the adducts, fragments, multimers and isotopes of
one compound, `compound_id` in the tables); the same button sits in the feature's header. **Clear filters**, next
to the filter chips, removes every filter at once (the m/z or #id search, the m/z, RT and peak-probability
windows, the chips, the stars and the feature group).

**Fragment structures.** With a library match selected, point at a peak in the head-to-tail plot (measured or
library): the piece of the candidate's structure it corresponds to lights up in the drawing, with its ion formula and
mass error. The assignment is [Asteroid](https://github.com/FanzhouKong/asteroid)'s: all connected pieces within its
bond-cut limit, ranked by the energy of the bonds broken. It is the best guess for that structure, not proof of it, and
the line under the drawing says when another piece fits equally well. Peaks are assigned within the search's fragment
tolerance, at most 3 mDa or 10 ppm. It covers protonated and deprotonated molecules (also as [M+NH4]+, water losses,
[M+Cl]- and formate or acetate adducts) and permanent cations ([M]+ or [Cat]+) with C H N O P S F Cl Br I and up to 63 heavy atoms; sodium adducts are left
out. It is computed when asked for, so it works in the app and not in `report.html`.

The standalone app above is the same GUI without a Python installation.

**Halogen check.** Every run tests the MS1 isotope pattern of each monoisotopic feature, in the file where it is
strongest, for chlorine and bromine (`--no-halogen-test` skips it): the ratios M+1..M+4 / M, summed over the top
half of the peak (scans at the top where M's centroid is missing or far too low for its own M+1 and M+2 while
those imply an M in the file's top intensity decade, a saturated M pushed out of its window, are left out), are fitted under elemental hypotheses (no halogen, S, S2, Si4-12 for siloxanes, Cl1-4, Br1-3,
BrCl, Br2Cl, BrCl2; the carbon count from M+1, N, O, P and H then filling the ion's mass), and where the mass
accuracy allows, the spacing of M+2 adds evidence (37Cl and 81Br sit 0.010 and 0.009 Da below 13C2). A halogen is
called when its best hypothesis beats the best halogen-free one by 9 chi-square units and fits the pattern itself,
with its M+2 where its isotope puts it; "possible" above 4 or when one of those fails. A window that does not
co-elute with M, or whose position is outside any isotopologue (the +2.016 Da homologue of a co-eluting lipid is
the common case), is left out; a saturated M and a weak signal are flagged. A feature its strongest file does not
call is still called when most of its five strongest files with a readable pattern (at least three) call it: one
file's pattern can be spoiled by an interference or a flat background trace. The table gets `possible_halogen` (yes / maybe /
no, empty for isotopes and features without signal) and `halogen_pattern` (the best hypothesis, e.g. Cl2); the
feature list shows them as a **Halogen** column with a **Possible halogen** filter, and a called feature carries a
chip in its header. The compositions shown are pattern models, not identifications.

**Show MS1** (beside a feature's chromatograms) reads the MS1 spectrum at the feature's apex from the point-cloud
cache (the strongest file by default, any file on request) and draws it head-to-tail against the best hypothesis's
pattern, with the ratios, spacings, flags and the ranking of the hypotheses; a co-eluting peak one or two units
below warns that the feature may not be the monoisotopic peak. The report has no button: it needs the server and
the cache (kept by default; `--no-keep-cache` deletes it at the end of a run).

A feature's **chromatograms** zoom the same way: drag across (a box zooms the intensity too), scroll, shift-drag to
pan, double-click or **Peak** to return to the window around the peak. The results store that window only (48
points per trace); in the app, **Whole run** reads every MS1 scan of the whole run for the same files from the
point-cloud cache, so zooming out shows the full chromatogram and zooming in shows each scan.
Each file's trace covers the m/z span of the centroids the picker took for the feature in that file, at least
±`--ppm` (files without the feature: the median span of those with it); hovering a trace names its window. Since
1.1.4: on QTOF data a weak feature's centroids spread well past 5 ppm (median ±15 ppm on an Agilent Q-TOF), and the
earlier fixed ±`--ppm` window cut such peaks short in the plot (the feature itself was not affected). Since 1.2.3
the window ends just outside that span (0.00001 m/z further): ending exactly on it, rounding left out the scan of
the feature's lowest or highest centroid about every second time, and the plot showed a drop to zero inside the peak.

**Download table** (Features tab) saves the listed features (search, filters and sort applied) with retention
times in seconds and, after `n_filled`, a `gap_filled_files` column: the files whose value was gap-filled rather
than detected, separated by `;` (from `filled_mask.tsv`; a file gap filling found nothing in keeps 0 and is not
listed). Results of external kernels have no such column. Since 1.2.1 the **Download** menu's **Feature table
(heights)** and **(areas)** carry the same column after `n_filled`, each from its own values; otherwise they are the
files as written (all features, retention times in minutes). Since 1.2.9 a `saturated_files` column follows it in
all of these: the files in which the feature's peak is saturated (from `saturated_mask.tsv`), whose value is too
low to quantify with. Since 1.6.1, once a library search has run (or you annotated a feature), the **Feature table
(heights)** and **(areas)** also say what each feature is, in five columns before the sample columns: `annotation`
(the compound's name), `annotation_smiles`, `similarity` (the search's score), `spectral_entropy` (of the MS2 spectrum
the annotation was found on, as measured, cleaned as for scoring; given for every feature with MS2) and
`annotation_status`: `confirmed` when you confirmed the library's hit or picked another one, `not confirmed` for a
library result nobody reviewed. All but the entropy are empty for a feature without annotation; one you marked unknown
reads `unknown`, with no status. **Download table** has the same values among its annotation columns, the similarity
as `annotation_score`. Since 1.6.2 two more columns stand before these, with or without a library search:
`peak_probability` (moved there from the middle of the table; empty when the run gave none, that is fewer than ten files
or processed before 1.6.0) and `monoisotopic`: `no` for an isotope whose peak shape confirms it (`M+1` in the Features
tab), `maybe` for a possible one (`M+1?`: m/z and RT fit, the peak shape did not confirm it), `yes` for every other
feature. Only 13C steps count, so the 37Cl or 81Br peak of a compound can read `yes`; the column is empty for an external
kernel that marks no isotopes. The tables in the output folder themselves stay unchanged.

**Download candidates** (Features tab, beside Download table; the report has it too) saves the identity-search
candidates of the listed features that have MS2 as a JSON array of MassWiki search records, the `data` of each row of a
MassWiki job database: the same keys in the same order and the same value types, so code that reads MassWiki results
reads it. Per feature: `wiki_id` (`<results folder>/<feature id>`), `spectrum` (the query: the consensus or
highest-TIC spectrum the annotations come from as measured in `peaks`, cleaned as for scoring in `peaks_clean`
(precursor region removed, peaks within 0.05 Da merged, under 1 % dropped, summing to 1), its spectral `entropy`,
`precursor_mz` of the MS2, `rt` the feature's RT in seconds; an annotated feature carries its annotation as name,
formula, InChIKey and SMILES) and `analysis.reference_library.identity_search`: every library spectrum the last search
listed on that spectrum, best first, at most 100, with `entropy_similarity` the search's score there (weighted
entropy unless another similarity was chosen; above 0.1, the near misses below `--min-similarity` included). Mosa
has no value for MassWiki's predicted RTs, SPLASH, library wiki ids and RT confidences (written as `""` or `null`,
as MassWiki does when it lacks them); `id` and `index` are the record's position in the library file and `db` the
file's name. The open, neutral-loss and hybrid searches and the annotation, experimental and internal libraries
are empty lists: Mosa does not run them.

**Extract EIC** (Features tab, beside Download table) opens the whole-run chromatogram of any m/z (the selected
feature's, or one typed in) in the files you tick: per MS1 scan the most intense centroid within ±ppm (preset to the
selected feature's widest chromatogram window), each file at
its own measured m/z offset unless you turn that off, on the aligned or the raw RT axis. One colour per file for
the first eight, grey after that, named on hover. Drag across the chart to zoom into an RT range (a box zooms the
intensity too), scroll to zoom around the pointer, shift-drag to pan, double-click or the toolbar to zoom out. It
reads the point-cloud cache, or the mzML files when the cache was deleted and they are still where the run read
them; the report has no button.

On a cluster, start the GUI inside a job with `--host 0.0.0.0` and reach it through an SSH tunnel to that
node; the access token in the link keeps other users out.

### Options

All parameters (peak width, noise, m/z error) are estimated from each file, so the defaults are meant
to be used as they are. Since 1.2.4 the m/z error includes detector saturation: where a file's strongest ions show
centroids that scatter more than the rest (within one decade of its strongest centroid), the m/z tolerance grows by
the factor measured there, so the top of a saturated peak stays with its flanks instead of being cut off as a
separate piece (`sat_f` in each file's `features/*.params.json`; `--set sigma_sat=false` gives the earlier
behaviour). Since 1.2.7 two checks remove pieces of a constant background ion that were reported as peaks: a
stretch whose measured m/z shifts by 10 to 20 ppm for some seconds (as happens while a saturating compound elutes),
and the last piece of the ion's plateau before it drops (for example when the sample front arrives). Both follow the
ion through its m/z shift and reject the candidate when the ion is continuous beside it
(`--set wide_background=false --set plateau_edge=false` gives the earlier behaviour). Since 1.2.9 scans whose
whole mass axis jumped are corrected: on Q-TOF data every ion of a scan can read tens of ppm off for one or two
scans while a compound saturates the detector, which cut every peak that crossed such a scan into pieces. The shift
of each scan is measured on the file's background ions and taken out before picking; a file is corrected only when
at least three scans jumped further than the picker follows an ion from scan to scan, and only if its strong peaks
then sit closer to their own m/z in those scans (`mz_scan_n`, `mz_scan_jumps`, `mz_scan_gain` in each file's
`features/*.params.json`; `--set scan_mz=false` gives the earlier behaviour). A saturated peak now reports the m/z
of its unsaturated flank scans (its top scans read 10 to 20 ppm high) and is marked: the flag `saturated` in the
file's features table, `saturated_mask.tsv`, and `saturated_files` in the downloaded tables. Features that are only
jumps of a background ion or pieces of a jagged tail are removed: a pick is judged against the scatter of its own ion,
and, in larger studies, by whether it returns at the same RT more often than chance (`background_groups.tsv` lists them;
`--set persistent_mark=false --chance-p 0` gives the 1.4.1 result). The options you are most likely to need:

| option | default | meaning |
|---|---|---|
| `--cores N` | 1 | files processed in parallel |
| `--polarity pos\|neg` | none | keep one polarity (required for polarity-switching files) |
| `--min-presence N` | 2 | keep a feature only if it is found in at least N files (1 = keep all) |
| `--chance-p X` | 0.01 | drop a feature whose peaks meet at its RT no more often than the scattered peaks of the same ion do by chance (0 = off) |
| `--quant height\|area` | height | value in `aligned_feature_table.tsv` (the other is written too) |
| `--ppm X` | 5 | m/z tolerance for aligning runs |
| `--no-rt-correction` | off | group runs on their native RT |
| `--no-gap-fill` | off | leave undetected cells empty (0) |
| `--no-isomer-fill` | off | gap-fill isomer features like any other (by default each gap-fills only from its own side of the midpoint to its proven isomer; see `isomer_pairs.tsv`) |
| `--isomer-min-codetected N` | 3 | an isomer pair is proven only if both are picked as separate peaks in at least N files ... |
| `--isomer-min-share X` | 0.5 | ... and in at least this share of the files where the rarer of the two is picked; lower values also treat a compound the picker split into two peaks in a few files as two isomers, which cost dilution-series values on the PR002464 truth |
| `--compounds` | off | group the features of one compound (adducts, fragments, isotopes; see Compound groups) |
| `--no-keep-cache` | off | delete the point-cloud cache (`.cache/`, about the size of the mzML files) at the end; it is kept by default for Show MS1, Extract EIC and `peak3d align` |
| `--compound-veto` | auto | intensity veto in compound grouping: `auto` rejects co-eluting pairs whose heights do not correlate across files (12+ files) or whose height ratio is unstable across files (3 to 11 files), `off` tests every co-eluting pair on peak shape, `ratio` uses the ratio rule at any study size; on the PR002464 spike truth `off` gains recall in one study but triples the unlabelled members per compound in all three |
| `--compound-shape weighted\|median\|pooled` | weighted | peak-shape score of a co-eluting pair: per-file EIC correlations averaged with the weaker ion's log height as weight, their median, or one correlation pooled over every scan of every shared file |
| `--compound-shape-files N` | 0 | shared files per pair for the shape score (0 = all; N = the strongest N); the median over the 5 strongest was the earlier default and scores 0 to 2 points lower on the spike truth |

Other commands: `peak3d pick FILE.mzML ... --output OUT` (per-file tables only),
`peak3d align --output OUT` (re-run alignment on an existing output with other options) and
`peak3d convert FOLDER` (Thermo .raw files to mzML only).
`peak3d <command> --help` lists everything.

### On a Slurm cluster

```bash
#!/bin/bash
#SBATCH --job-name=peak3d
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=peak3d-%j.out

eval "$(conda shell.bash hook)" && conda activate peak3d   # or: source /path/to/.venv/bin/activate
peak3d process --input data/mzml --output peak3d_out --cores "$SLURM_CPUS_PER_TASK"
```

### Tests

```bash
pip install -e ".[test]"
pytest peak3d/tests -m "not perf"
```

### Troubleshooting

- `no .mzML or Thermo .raw files in ...`: `--input` must be the folder that directly contains the files.
- `ThermoRawFileParser is not available`: install the Thermo .raw reader (`peak3d addon install thermo
  --accept-licence`, or the button in the app's Data card), or set `PEAK3D_TRFP`.
- `both polarities present`: add `--polarity pos` or `--polarity neg`.
- `MS1 spectra are profile mode`: reconvert with centroiding (step 2).
- numba `cannot cache function` errors when peak3d is installed in a read-only location: set
  `NUMBA_CACHE_DIR` to a writable folder.

<a id="benchmark-peakbench"></a>
## Benchmark (peakbench)

Benchmark of LC-MS feature detection for **coverage** (are real peaks found?) and
**false discoveries** (are noise/non-peaks rejected?).

Tools: **asari**, **MassCube**, **IDSL.IPA** and the in-house **peak3d** (3D apex picker + reference-free
RT correction, see `peak3d/README.md`). All run at
**default / recommended settings** (no per-dataset tuning). XCMS and MZmine 3 are planned but not
wired in yet.

The benchmark scripts were written for the UC Davis HPC cluster (Slurm account, partitions and paths in `scripts/*.sbatch`); the raw data, tool environments and results are not in the repository and are rebuilt with the pipeline below.

### Datasets (`bench/datasets.py`)

| id | accession | instrument | ground truth |
|---|---|---|---|
| BM21 | MWB ST002454 | Orbitrap, HILIC+/RP | plasma x juice mixing ratios |
| HZV029 | MWB ST002233 | Orbitrap ID-X, HILIC+ | repeat injections + 402 certified features |
| ASARI_DATA | github shuzhao-li-lab/data | various | MT02, SZ22, NIST SRM1950 verified features |
| NETID_YEAST | MassIVE MSV000087434 | Q Exactive Plus | 12C/13C/15N yeast credentialing, solvent blanks |
| SLAW_ECOLI | MassIVE MSV000086486 | Q Exactive HF | ~2000 E. coli runs (scale) |
| IDSL_IPA | Zenodo 6302236 | LC/HRMS | 20,000 labeled TP/TN m/z-RT pairs; scored on the 17,004 confirmed ones (see below) |
| MTBLS1684 | MetaboLights | Agilent Q-TOF | full study behind IDSL_IPA |
| LI2018_QE | MetaboLights MTBLS733 | Q Exactive HF | ~1100 standards at defined ratios |
| LI2018_TTOF | MetaboLights MTBLS736 | TripleTOF 6600 | same design; **.wiff.scan files appear missing** |
| PR002464 | MWB PR002464 (ST004500/01/02/04 used) | Orbitrap ID-X, RP/HILIC, pos/neg | 96 spiked standards at designed A/B ratios -> spiked-standard truth (below) |
| MASSCUBE_SI | Zenodo 14159704 | Orbitrap + QTOF | secondary check only (low priority) |

### Benchmark tiers

| tier | data | measures |
|---|---|---|
| T1 injected | real backgrounds (HZV029, BM21, yeast, LI2018_QE) + synthetic EMG peaks with isotopes, S/N ladder, noise axes | recall by S/N, width, crowding; boundary/area error |
| T2 decoy | scan-order-shuffled copies of the same files | false positives per file (no real peaks survive) |
| T3 labeled | IDSL_IPA TP/TN labels, HZV029/NIST certified features | precision/recall on human labels |
| T4 real truth | yeast 12C/13C credentialing, BM21 ratios, LI2018 spike ratios | real vs artifact; ratio fidelity |

### Pipeline

1. `python3 scripts/01_build_manifest.py` - list files via repository APIs -> `manifest/`
2. `sbatch scripts/02_download.sbatch` - aria2c into `data/raw/` (resumable; resubmit to continue)
3. `python3 scripts/03_verify_downloads.py` - size check -> `manifest/download_status.tsv`
4. `sbatch scripts/10_pull_containers.sbatch` once, then `scripts/13_submit_conversions.sh` -
   centroided indexed mzML in `data/mzml/<dataset>/` (Thermo: ThermoRawFileParser 1.4.5, vendor
   centroiding; Agilent: msconvert 26.1 under Wine, `peakPicking vendor msLevel=1-`). Per-file status
   in `manifest/convert_status/`; rerunning skips finished files. `scripts/check_mzml.py` reports
   centroid/profile per MS level.
5. `sbatch scripts/20_build_envs.sbatch`, `21_build_idslipa.sbatch`, `22_build_peak3d_env.sbatch` - tool envs
6. `python3 scripts/30_make_jobs.py [--tools T1,T2] [RUN ...] && sbatch --array=1-N scripts/31_run_tool.sbatch` - one
   array task per (tool, run) from `bench/runs.py`; results in `results/<tool>/<run>/` (`DONE`, `time.txt`, `tool.log`)
7. `envs/peak3d/bin/python bench/score.py` - match features to truth (ppm x RT grid) -> `results/scores/*.tsv`
8. (next) injection / noise / decoy generator -> `data/bench/` + truth tables

### Spiked-standard truth (PR002464)

The Broeckling/Du/Patti benchmark (Metabolomics Workbench PR002464) spikes
96 standards into two mixes: standard k sits in spike A and B at amounts a_k, b_k with log2(a/b) = +-1..4. The vials
include matrix-free A:B series (1:0, 0:1, 1:3, 3:1, 1:1; vials 18-22) and a 1:1 dilution series (vials 9-12), each injected
once per batch (4x). `bench/spiketruth.py` turns this into a tool-independent list of every peak the standards produce:

- discovery: EICs of 9-12 adducts per standard in vials 9/18/19 -> local maxima (height >= 10x floor, >= 3x running
  20th percentile, >= 30 % prominence)
- spike-derived (on matrix-free vials only): apex (local max of +-3 scans, >= 4 contiguous scans) in >= 3/4 injections,
  blank median <= 10 % of it, E series fits alpha A + beta B (residual <= 0.3), A and B differ (|log2 h18/h19| >= 0.4),
  C series falls with dilution
- tier A: also matches the labelled standard's own log2(A/B) within 0.75 (one-sided when the weak vial is at noise),
  and the standard's peak group holds a primary ion; tier B: spike-derived, label uncertain (co-eluting isomers,
  compressed ratios, ions of another mixture at this mass)
- co-elution sweep: every other m/z at a standard's main apex with the same profile (r >= 0.8) that passes the same
  tests -> isotopes, adducts, in-source fragments, impurities
- flags (kept, for the scorer to decide): `ft_artifact?` (within 0.05 Da of a >= 20x stronger co-eluting ion: Orbitrap
  sidebands), `broad` (FWHM > 3x the study median: overload smears, bands)

Run: `sbatch scripts/05_download_pr002464.sbatch` (centroid mzML + design, ~20 GB for the four Orbitrap studies;
`bench/pr2464_design.py` exports the design spreadsheet), then `sbatch scripts/44_spiketruth.sbatch ST0045xx` (2-4 min,
~3.5 GB; writes `data/truth/PR002464/<study>/`: `spiked_truth.tsv`, `per_file.tsv.gz` (height / area / apex per truth
peak and file), `standards_summary.tsv`, `all_tested_candidates.tsv`, `decoy_qc.tsv`, `files.tsv` (incl. RT offsets),
`params.json`, `gallery/`). Synthetic end-to-end test: `bench/tests/test_spiketruth.py`.

| study | mode | truth peaks | tier A (on standards) | tier B | flagged |
|---|---|---|---|---|---|
| ST004500 | RP neg | 2,650 | 1,933 (48) | 717 | 148 ft, 54 broad |
| ST004501 | HILIC pos | 473 | 357 (37) | 116 | 40 ft, 2 broad |
| ST004502 | HILIC neg | 976 | 692 (35) | 284 | 125 ft, 16 broad |
| ST004504 | RP pos | not usable | | | |

67 of the 96 standards are found in at least one study (19 in all three); the rest are volatile or do not ionise.
Tier-A formula ions: median |m/z error| 0.4-0.8 ppm, median |observed - designed log2(A/B)| 0.25-0.30.

Known gaps:
- **ST004504 (RP pos) is not usable as deposited**: the file contents do not match the sample metadata (spike
  standards at full height in files labelled solvent blank / plasma-only / yeast-only, absent from files labelled A+B
  spike and from 2 of the test.QC injections, while the fixed-position QCs agree). Every candidate fails the blank test.
- Peaks whose RT moves with load (acesulfame in RP neg: 2.70 min at 1/8 load, 3.04 min at full load) fail the
  fixed-RT design test and are missing.
- Ratio reads take the maximum within +-3 s of the apex, so isomers closer than that (2'- and 5-methoxyflavone in
  HILIC pos, 2.4 s apart) contaminate each other's ratio and land in tier B.
- `decoy_qc.tsv` (formula masses +-0.02 Da) is not a false-truth rate here: about half the decoy passes are peaks
  already in the truth (spike ions of other standards at that mass) and the rest pass the same spike-derived tests.

### Yeast and plasma truth (PR002464)

The same studies also hold CIL yeast extract (12C and U-13C) and two NIST plasmas, which give truth for biological
peaks. `sbatch scripts/45_biotruth.sbatch ST0045xx` (after the spike truth, whose RT offsets it uses) runs:

- **Yeast credentialing**: `bench/credtruth.py PR2464_<study>`, the SZ22 / NetID pipeline on vial 23 (12C) vs
  vial 24 (U-13C), 4 injections each (3 of 4 required), seeds >= 10x floor -> `yeast_cred/` (credentialed.tsv,
  decoys, gallery). `bench/biotruth.py yeast` then adds what this design offers on top -> `yeast_truth.tsv`:
  both partners in vial 25 (12C : 13C 1:1, same injection), blank read, dilution slope over vials 5-8;
  `confirmed` = present on both sides in vial 25 and absent from the blanks.
- **Plasma truth**: `bench/biotruth.py plasma` -> `plasma_truth.tsv`. Seeds from the 1000 uL plasma vials
  (13, 14, 17); a peak is truth when present in >= 3/4 injections of vial 17, absent from the blanks, proportional
  to the plasma dilution (vials 1-4, 1000 / 500 / 200 / 100 uL: tier A slope 1 +- 0.25, R^2 >= 0.95; tier B
  1 +- 0.5, R^2 >= 0.8) and consistent with the SRM 1950 : SRM 8231 mixing series (vials 13-17). Null: the same
  tests with the dilution amounts permuted (`plasma_null_qc.tsv`). Columns flag peaks also seen in yeast-only or
  spike-only vials and peaks that are spike-truth peaks.

| study | yeast credentialed (tier A) | confirmed in vial 25 | decoy rate A / B | plasma truth (tier A) | permuted-dilution passes |
|---|---|---|---|---|---|
| ST004500 RP neg | 8,160 (2,742) | 4,452 | 4.1 % / 9.2 % | 13,549 (7,054) | 1-45 |
| ST004501 HILIC pos | 1,241 (204) | 804 | 2.0 % / 1.4 % | 1,410 (820) | 0-25 |
| ST004502 HILIC neg | 2,185 (249) | 736 | 2.8 % / 2.2 % | 3,456 (1,782) | 1-25 |

Checks: known metabolites in the plasma truth (amino acids, carnitines, hypoxanthine, xanthine, uridine,
pantothenate: 20-24 of the list per study); credentialed carbon count = formula carbon count for every tier-A
known-metabolite match. RP-negative yeast is dominated by lipids (median 28 carbons, 10-16 min), where co-eluting
labelled species make wrong spacings pass more often (higher decoy rate): prefer tier A there.
`bench/diag/pr2464_label_audit.py` estimates each injection's spike A / B, plasma and yeast 12C / 13C content from
marker peaks and flags injections that disagree with their metadata (`results/pr2464_label_audit/`).

### PR002464 runs and scores

Each Orbitrap study is one run, `PR2464_ST004500` / `01` / `02` in `bench/runs.py`: all 224 MS1 injections (samples,
QCs, blanks) processed together, because the design mixes 12C and 13C yeast in the same vials. peak3d runs here as the
GLR variant (`narrow_rule=local_median`, `scripts/42_peak3d_variant.sbatch` -> `results/peak3d_GLR/`):

```bash
envs/peak3d/bin/python scripts/30_make_jobs.py --tools asari,masscube,idslipa PR2464_ST004500 PR2464_ST004501 PR2464_ST004502
sbatch --array=1-9 scripts/31_run_tool.sbatch
envs/peak3d/bin/python scripts/41_variant_jobs.py --out manifest/variant_jobs_pr2464.tsv \
    --runs PR2464_ST004500,PR2464_ST004501,PR2464_ST004502 GLR
sbatch --array=1-3 --export=ALL,VARIANT_JOBS=manifest/variant_jobs_pr2464.tsv scripts/42_peak3d_variant.sbatch
envs/peak3d/bin/python bench/score.py pr2464_spike pr2464_yeast pr2464_plasma runtime
```

Scorers, each over
the ppm x RT grid, a truth peak matched to the feature closest in RT; quantities are each vial's median over its 4
injections, missing = 0:

- `pr2464_spike`: recall (all, tier A / B, tier A without flags, formula ions); A/B ratio of tier-A peaks whose weak
  side is above noise, tool log2(vial 18 / vial 19) vs the designed log2(a/b) (median |error|, within 2-fold, right
  direction); dilution slope over vials 9-12 vs the raw-data slope of the truth builder.
- `pr2464_yeast`: recall of the 12C peaks (all, tier A / B, primary, confirmed in vial 25), of their 13C partners and
  of both; 12C dilution slope over vials 5-8 vs the raw-data slope.
- `pr2464_plasma`: recall (all, tier A / B, tier A without flags); dilution slope over vials 1-4 vs the raw-data
  slope; SRM 1950 / 8231 ratio (vial 13 / 14) vs the raw-data ratio.

A tool's full-study table also holds features of every other sample type, so no precision is computed here.
Synthetic check of the scorers: `bench/tests/test_score_pr2464.py`.

### Scoring decisions

- **Isotope peaks count as features** (decided 2026-10-02). Natural isotope peaks (e.g. 13C M+1) in
  a truth list are real chromatographic peaks that a picker is expected to report, as asari,
  MassCube and peak3d do. Tools that fold isotopes into their parent (IDSL.IPA reports only the
  12C peak of each 12C/13C pair) are scored on the same lists and lose those matches.
  Affects HZV029_cert, YEAST_NEG (64/314 truth peaks are isotopes) and the credentialed sets.
- Default settings only; matching at 10 ppm and +/-0.1 min unless stated (full grid in results/scores/).
- **IDSL003 is scored on a cleaned label list** (decided 2026-10-05): `data/truth/IDSL003/labels_clean.csv`,
  1,676 TP + 15,328 TN of the original 20,000. A blind two-pass visual EIC check of every label
  (`results/diag_idsl/visual_check/SUMMARY.md`) found the curated calls conditioned on the four published tools and
  often contradicted by the raw data; every label the check contradicted, questioned or could not settle was removed,
  plus the TN member of 5 TP-TN pairs within the matching tolerance (`bench/diag/idsl_clean_truth.py`). The published
  tool columns are scored on the same subset. Scores on the original 20,000: `results/scores/idsl_original_labels.tsv`.

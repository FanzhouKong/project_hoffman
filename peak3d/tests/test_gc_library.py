import numpy as np

from peak3d.gc import library as L

MSP = """Name: Decane
Formula: C10H22
MW: 142
Retention_index: SemiStdNP=1000/2/55 StdNP=1000/1/20 StdPolar=1012/3/9
Num Peaks: 6
41 300; 43 800; 57 999; 71 400;
85 250; 142 30

NAME: Twin of decane
RI: 1400
Num Peaks: 6
41 300; 43 800; 57 999; 71 400; 85 250; 142 30

Name: Lactic acid, 2TMS
InChIKey: KKEYFWRCBNTPAC-UHFFFAOYSA-N
Spectrum_type: MS1
Comments: "retention index=1066.5" "derivative=TMS"
Num Peaks: 5
73\t999
117\t650
147\t700
191\t120
219\t60
Name: No index
Num Peaks: 3
50 10
60 999
70 500

Name: Empty
Num Peaks: 0
"""


def _lib(tmp_path, text=MSP, name="lib.msp"):
    f = tmp_path / name
    f.write_text(text)
    return f


def test_read_msp_dialects(tmp_path):
    lib = L.read_msp(_lib(tmp_path))
    assert list(lib.name) == ["Decane", "Twin of decane", "Lactic acid, 2TMS", "No index"]
    assert lib.n_skipped == 1 and lib.nominal
    assert np.allclose(lib.ri[:3], [1000.0, 1400.0, 1066.5]) and np.isnan(lib.ri[3])
    assert lib.formula[0] == "C10H22" and lib.mw[0] == 142 and lib.inchikey[2].startswith("KKEY")
    m, i = lib.spectrum(0)
    assert m.tolist() == [41, 43, 57, 71, 85, 142] and i.tolist() == [300, 800, 999, 400, 250, 30]
    assert lib.spectrum(2)[0].tolist() == [73, 117, 147, 191, 219]            # an MS1-marked record is an EI spectrum
    assert L.read_msp(_lib(tmp_path), ri_type="polar").ri[0] == 1012.0


def test_nominal_mass_rule():
    # hydrogen-rich fragments are mass-sufficient by a few tenths; silicon and halogens pull below the integer
    assert L.nominal_mass([57.0699, 562.642, 72.97, 73.0468, 206.69, 206.71]).tolist() == [57, 562, 73, 73, 206, 207]


def test_accurate_spectrum_finds_its_unit_mass_record(tmp_path):
    lib = L.read_msp(_lib(tmp_path))
    q_mz = np.array([41.0386, 43.0542, 57.0699, 71.0855, 85.1012, 142.1716])
    q_int = np.array([300.0, 800, 999, 400, 250, 30])
    h = L.search(np.array([0, 6]), q_mz, q_int, lib)
    assert h["name"].iloc[0] == "Decane" and h["match"].iloc[0] > 0.999 and h["n_matched"].iloc[0] == 6
    assert set(h["name"]) >= {"Decane", "Twin of decane"}


def test_retention_index_window_removes_the_wrong_twin(tmp_path):
    lib = L.read_msp(_lib(tmp_path))
    q_mz = np.array([41.0386, 43.0542, 57.0699, 71.0855, 85.1012, 142.1716])
    q_int = np.array([300.0, 800, 999, 400, 250, 30])
    off = np.array([0, 6])
    h = L.search(off, q_mz, q_int, lib, q_ri=[1004.0], P=L.SearchParams(ri_tol=20.0))
    assert h["name"].tolist() == ["Decane"] and abs(h["delta_ri"].iloc[0] - 4.0) < 1e-9
    h = L.search(off, q_mz, q_int, lib, q_ri=[1395.0], P=L.SearchParams(ri_tol=20.0))
    assert h["name"].tolist() == ["Twin of decane"]
    h = L.search(off, q_mz, q_int, lib, q_ri=[np.nan], P=L.SearchParams(ri_tol=20.0))      # no index: no window
    assert set(h["name"]) == {"Decane", "Twin of decane"}
    # a record without an index stays a candidate unless told otherwise
    q2 = (np.array([0, 3]), np.array([50.01, 60.02, 70.03]), np.array([10.0, 999, 500]))
    assert L.search(*q2, lib, q_ri=[1000.0], P=L.SearchParams(ri_tol=20.0))["name"].tolist() == ["No index"]
    assert len(L.search(*q2, lib, q_ri=[1000.0], P=L.SearchParams(ri_tol=20.0, keep_no_ri=False))) == 0
    # ... while a query without an index has no window at all
    assert L.search(*q2, lib, q_ri=[np.nan], P=L.SearchParams(ri_tol=20.0, keep_no_ri=False))["name"].tolist() == ["No index"]


def test_reverse_score_ignores_a_coeluting_compounds_ions(tmp_path):
    lib = L.read_msp(_lib(tmp_path))
    q_mz = np.array([73.0468, 117.0730, 147.0655, 160.1, 191.0920, 205.1, 219.1050])
    q_int = np.array([999.0, 650, 700, 500, 120, 300, 60])                     # two foreign ions (160.1, 205.1)
    h = L.search(np.array([0, 7]), q_mz, q_int, lib)
    top = h.iloc[0]
    assert top["name"] == "Lactic acid, 2TMS" and top["reverse"] > 0.999 and 0.3 < top["match"] < 0.9


def test_library_peaks_outside_the_acquired_range_do_not_count(tmp_path):
    lib = L.read_msp(_lib(tmp_path))
    q_mz = np.array([57.0699, 71.0855, 85.1012, 142.1716])                    # the run started at m/z 50
    q_int = np.array([999.0, 400, 250, 30])
    off = np.array([0, 4])
    assert L.search(off, q_mz, q_int, lib, mz_range=(50.0, 500.0))["match"].iloc[0] > 0.999
    assert L.search(off, q_mz, q_int, lib, mz_range=(35.0, 500.0))["match"].iloc[0] < 0.999


def test_accurate_mass_library_matches_within_tolerance(tmp_path):
    text = """Name: A
RetentionIndex: 1500
Num Peaks: 3
73.0468 999
147.0655 700
217.1070 300

Name: B same nominal masses
RetentionIndex: 1500
Num Peaks: 3
73.0100 999
147.1200 700
217.0200 300
"""
    lib = L.read_msp(_lib(tmp_path, text, "hr.msp"))
    assert not lib.nominal
    h = L.search(np.array([0, 3]), np.array([73.0469, 147.0653, 217.1073]), np.array([999.0, 700, 300]), lib)
    assert h["name"].tolist() == ["A"] and h["match"].iloc[0] > 0.999


def test_cache_gives_the_same_library(tmp_path):
    f = _lib(tmp_path)
    a = L.load(f, tmp_path / "cache")
    b = L.load(f, tmp_path / "cache")
    assert len(list((tmp_path / "cache").glob("ei_library_*.npz"))) == 1
    assert list(a.name) == list(b.name) and np.array_equal(a.mz, b.mz) and np.array_equal(a.ri, b.ri, equal_nan=True)
    assert a.nominal == b.nominal


def test_write_msp_round_trip(tmp_path):
    off = np.array([0, 2, 5])
    mz = np.array([57.0699, 71.0855, 73.0468, 147.0655, 217.107])
    ab = np.array([500.0, 250, 100, 70, 30])
    L.write_msp(tmp_path / "out.msp", ["one", "two"], off, mz, ab, ri=np.array([1000.0, np.nan]), rt=np.array([1.5, 2.5]))
    lib = L.read_msp(tmp_path / "out.msp")
    assert list(lib.name) == ["one", "two"] and lib.ri[0] == 1000.0 and np.isnan(lib.ri[1])
    assert np.allclose(lib.mz, mz, atol=1e-5) and np.allclose(lib.spectrum(0)[1], [999.0, 499.5])


def test_an_index_of_zero_or_below_is_no_index(tmp_path):
    # MS-DIAL's FiehnRI export writes RETENTIONINDEX: -1 for records without one
    text = """NAME: alanine
RETENTIONINDEX: 244189
Num Peaks: 3
116\t999
147\t200
190\t150

NAME: no index
RETENTIONINDEX: -1
Num Peaks: 3
116\t999
147\t200
190\t150
"""
    lib = L.read_msp(_lib(tmp_path, text, "fiehn.msp"))
    assert lib.ri[0] == 244189.0 and np.isnan(lib.ri[1])
    q = (np.array([0, 3]), np.array([116.08, 147.07, 190.1]), np.array([999.0, 200, 150]))
    # a FAME-scale window around alanine: the record without an index stays a candidate (it was a -1 before)
    h = L.search(*q, lib, q_ri=[245000.0], P=L.SearchParams(ri_tol=3000.0))
    assert set(h["name"]) == {"alanine", "no index"}


def test_peaks_of_one_nominal_mass_add_up_in_a_library_record(tmp_path):
    # a record with two peaks on one integer (128 and 128.5 -> 128) counted that mass twice: the score passed 1
    text = """Name: twin peaks
Num Peaks: 4
128 500
128.5 500
256 999
257 300
"""
    lib = L.read_msp(_lib(tmp_path, text, "twin.msp"))
    q = (np.array([0, 4]), np.array([128.1, 200.1, 256.2, 257.2]), np.array([800.0, 400, 999, 300]))
    h = L.search(*q, lib, P=L.SearchParams(min_matched=1, unit_mass=True))         # compared by nominal mass
    ref = _brute(q, lib, (127.0, 258.2), min_matched=1)[0]
    assert len(h) == 1 and abs(h["match"].iloc[0] - ref[0][1]) < 1e-3 and h["match"].iloc[0] < 0.99


def test_a_hit_needs_three_shared_peaks(tmp_path):
    text = """Name: one ion
Num Peaks: 2
168 999
139 50

Name: three ions
Num Peaks: 3
168 999
139 300
84 100
"""
    lib = L.read_msp(_lib(tmp_path, text, "few.msp"))
    q = (np.array([0, 4]), np.array([84.05, 139.05, 168.06, 300.1]), np.array([100.0, 300, 999, 5]))
    assert L.search(*q, lib)["name"].tolist() == ["three ions"]
    assert set(L.search(*q, lib, P=L.SearchParams(min_matched=2))["name"]) == {"one ion", "three ions"}


def _brute(q, lib, mz_range, ri=None, ri_tol=np.nan, min_matched=3, keep_no_ri=True, P=None):
    """the scores by their definition, record by record (nominal masses, both sides summed per mass): per query the
    sorted [(record, match, reverse, n_matched)] of the candidates with >= min_matched shared masses"""
    P = P or L.SearchParams()
    off, mz, it = q
    out = []
    for k in range(len(off) - 1):
        m, i = mz[off[k]:off[k + 1]], it[off[k]:off[k + 1]]
        keep = i >= P.min_rel * i.max()
        lo, hi = (mz_range if mz_range is not None else (m[0] - 1, m[-1] + 1))
        blo, bhi = int(L.nominal_mass(lo + L.LOW + 1e-9)), int(L.nominal_mass(hi))
        qd = {}
        for x, y in zip(L.nominal_mass(m[keep]), i[keep]):
            qd[x] = qd.get(x, 0.0) + y
        qw = {b: v ** P.intensity_power * (b / 100.0) ** P.mass_power for b, v in qd.items() if blo <= b <= bhi}
        qn = sum(v * v for v in qw.values())
        rows = []
        for r in range(len(lib)):
            lri = lib.ri[r]
            if np.isfinite(ri_tol) and ri is not None and np.isfinite(ri[k]):
                if np.isfinite(lri):
                    if abs(lri - ri[k]) > ri_tol:
                        continue
                elif not keep_no_ri:
                    continue
            lm, li = lib.spectrum(r)
            ld = {}
            for x, y in zip(L.nominal_mass(lm), li):
                ld[x] = ld.get(x, 0.0) + float(y)
            lw = {b: v ** P.intensity_power * (b / 100.0) ** P.mass_power for b, v in ld.items() if blo <= b <= bhi}
            common = [b for b in lw if b in qw]
            ln = sum(v * v for v in lw.values())
            if len(common) < min_matched or ln <= 0 or qn <= 0:
                continue
            num = sum(lw[b] * qw[b] for b in common)
            qm = sum(qw[b] ** 2 for b in common)
            rows.append((r, min(num / np.sqrt(qn * ln), 1.0), min(num / np.sqrt(qm * ln), 1.0), len(common)))
        out.append(sorted(rows, key=lambda t: -t[1]))
    return out


def test_inverted_index_search_equals_the_scores_by_definition(tmp_path):
    rng = np.random.default_rng(3)
    lines = []
    n_lib = 300
    for r in range(n_lib):
        n = int(rng.integers(3, 40))
        ms = np.sort(rng.choice(np.arange(40, 320), n, replace=False)).astype(float)
        ms[rng.random(n) < 0.01] += 0.5                       # a few half-integer peaks (shared nominal masses)
        ri = "" if r % 7 == 0 else f"RI: {rng.uniform(1000, 3000):.1f}\n"
        if r % 11 == 0:
            ri = "RI: -1\n"
        lines.append(f"Name: r{r}\n{ri}Num Peaks: {n}\n" + "".join(f"{a} {rng.uniform(1, 999):.1f}\n" for a, b in zip(ms, ms)) + "\n")
    lib = L.read_msp(_lib(tmp_path, "".join(lines), "rand.msp"))
    assert lib.nominal
    # queries: noisy copies of library records plus random spectra, accurate masses
    offs, mzs, its, ris = [0], [], [], []
    for k in range(60):
        if k % 3 == 0:
            n = int(rng.integers(2, 30))
            m = np.sort(rng.uniform(35, 330, n))
            v = rng.uniform(1, 1000, n)
            ris.append(rng.uniform(900, 3100))
        else:
            r = int(rng.integers(0, n_lib))
            lm, li = lib.spectrum(r)
            m = lm + rng.uniform(-0.2, 0.4, len(lm))
            v = li * rng.uniform(0.5, 1.5, len(li))
            o = np.argsort(m)
            m, v = m[o], v[o]
            ris.append(lib.ri[r] + rng.normal(0, 10) if np.isfinite(lib.ri[r]) else np.nan)
        mzs.append(m); its.append(v); offs.append(offs[-1] + len(m))
    q = (np.array(offs), np.concatenate(mzs), np.concatenate(its))
    for mz_range, ri, ri_tol, keep_no_ri in [((50.0, 300.0), None, np.nan, True), (None, None, np.nan, True),
                                             ((40.0, 330.0), np.array(ris), 50.0, True),
                                             ((40.0, 330.0), np.array(ris), 50.0, False)]:
        P = L.SearchParams(ri_tol=ri_tol, keep_no_ri=keep_no_ri, top_k=8, min_match=0.0)
        h = L.search(*q, lib, q_ri=ri, P=P, mz_range=mz_range)
        ref = _brute(q, lib, mz_range, ri, ri_tol, P.min_matched, keep_no_ri, P)
        for k in range(len(offs) - 1):
            got = h[h["query"] == k]
            want = ref[k][:8]
            assert len(got) == len(want), (k, mz_range, ri_tol)
            assert np.allclose(got["match"].to_numpy(), [round(w[1], 4) for w in want], atol=2e-4)
            assert np.allclose(got["reverse"].to_numpy(), [round(w[2], 4) for w in want], atol=2e-4)
            # ties aside, the same records in the same order
            for (_, g), w in zip(got.iterrows(), want):
                if sum(abs(x[1] - w[1]) < 1e-9 for x in ref[k]) == 1:
                    assert g["library_index"] == w[0] and g["n_matched"] == w[3]

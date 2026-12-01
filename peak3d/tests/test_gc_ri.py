import numpy as np
import pytest

from peak3d.gc import ri as RI
from peak3d.gc.synth import Compound, alkane, fame, random_spectrum


def _csr(compounds):
    """spectra of the compounds as find_ladder takes them (components in elution order)"""
    compounds = sorted(compounds, key=lambda c: c.rt)
    off, mz, ab = [0], [], []
    for c in compounds:
        o = np.argsort(c.mz)
        mz.append(np.asarray(c.mz)[o])
        ab.append(np.asarray(c.rel)[o] * c.height)
        off.append(off[-1] + len(c.mz))
    return np.array([c.rt for c in compounds]), np.array(off), np.concatenate(mz), np.concatenate(ab), compounds


def test_map_interpolates_linearly_and_marks_extrapolation():
    m = RI.RIMap([2.0, 1.0, 4.0], [1100.0, 1000.0, 1200.0])            # sorted on construction
    r, ex = m.ri_at([1.0, 1.5, 3.0, 0.5, 5.0])
    assert np.allclose(r, [1000, 1050, 1150, 950, 1250])
    assert ex.tolist() == [False, False, False, True, True]
    with pytest.raises(ValueError):
        RI.RIMap([1.0], [1000.0])
    with pytest.raises(ValueError):
        RI.RIMap([1.0, 2.0], [1100.0, 1000.0])


def test_parse_carbons():
    assert RI.parse_carbons("10-13") == [10, 11, 12, 13]
    assert RI.parse_carbons("8,9,10,12-18:2") == [8, 9, 10, 12, 14, 16, 18]
    with pytest.raises(ValueError):
        RI.parse_carbons("")


def test_alkane_ladder_named_by_molecular_ions():
    rng = np.random.default_rng(0)
    lad = [alkane(n, 1.0 + 0.5 * (n - 10), 1e5) for n in range(10, 17)]
    decoys = [Compound(f"X{k}", 0.8 + 0.37 * k, 3e5, *random_spectrum(rng, 20)) for k in range(8)]
    rt, off, mz, ab, comps = _csr(lad + decoys)
    table, note = RI.find_ladder(rt, off, mz, ab, "alkane")
    assert table["carbon"].tolist() == list(range(10, 17))
    assert np.allclose(table["ri"], 100.0 * table["carbon"])
    assert np.allclose(table["rt"], [1.0 + 0.5 * (n - 10) for n in range(10, 17)])
    assert table["molecular_ion"].all() and "7 alkane" in note
    assert [comps[k].name for k in table["component"]] == [f"C{n} alkane" for n in range(10, 17)]


def test_alkane_ladder_in_unit_mass_spectra():
    """nominal masses, every ion with its 13C peak one mass above: the isotope peak of C(n)H(2n+1) sits on the
    molecular mass of the alkane with n carbons, and must not name the compound"""
    lad = [alkane(n, 1.0 + 0.5 * (n - 10), 1e5) for n in range(10, 17)]
    unit = []
    for c in lad:
        nm = np.floor(c.mz + 0.3)
        unit.append(Compound(c.name, c.rt, c.height, np.concatenate([nm, nm + 1.0]), np.concatenate([c.rel, 0.12 * c.rel])))
    rt, off, mz, ab, comps = _csr(unit)
    table, note = RI.find_ladder(rt, off, mz, ab, "alkane", unit=True)
    assert table["carbon"].tolist() == list(range(10, 17)) and table["molecular_ion"].all()
    assert RI.find_ladder(rt, off, mz, ab, "alkane")[0].empty          # accurate-mass lookup finds none of them
    assert RI._unit(57.0699) == 57.0 and RI._unit(562.64) == 562.0     # n - 0.3 <= m < n + 0.7


def test_alkane_without_molecular_ion_takes_its_place_in_the_given_ladder():
    lad = [alkane(n, 1.0 + 0.5 * (n - 10), 1e5) for n in range(10, 15)]
    c12 = lad[2]
    c12.mz, c12.rel = c12.mz[:-1], c12.rel[:-1]                      # no molecular ion for C12
    rt, off, mz, ab, _ = _csr(lad)
    table, _ = RI.find_ladder(rt, off, mz, ab, "alkane", carbons=[10, 11, 12, 13, 14])
    assert table["carbon"].tolist() == [10, 11, 12, 13, 14]
    assert table["molecular_ion"].tolist() == [True, True, False, True, True]
    only_named, _ = RI.find_ladder(rt, off, mz, ab, "alkane")       # no list given: the unnamed one is left out
    assert only_named["carbon"].tolist() == [10, 11, 13, 14]


def test_missing_member_without_labels_is_reported_uncertain():
    lad = [alkane(n, 1.0 + 0.5 * (n - 10), 1e5) for n in (10, 11, 13, 14)]
    for c in lad:
        c.mz, c.rel = c.mz[:-1], c.rel[:-1]
    rt, off, mz, ab, _ = _csr(lad)
    table, note = RI.find_ladder(rt, off, mz, ab, "alkane", carbons=[10, 11, 12, 13, 14])
    assert len(table) == 4 and "not certain" in note


def test_fame_ladder_uses_the_fiehn_index_values():
    carbons = [8, 9, 10, 12, 14, 16]
    lad = [fame(n, 2.0 + 0.4 * k, 2e5) for k, n in enumerate(carbons)]
    rng = np.random.default_rng(3)
    rt, off, mz, ab, _ = _csr(lad + [Compound("X", 2.9, 5e5, *random_spectrum(rng, 20))])
    table, _ = RI.find_ladder(rt, off, mz, ab, "fame")
    assert table["carbon"].tolist() == carbons
    assert table["ri"].tolist() == [262320, 323120, 381020, 487220, 582620, 668720]


def test_too_few_ladder_compounds_give_no_ladder():
    rt, off, mz, ab, _ = _csr([alkane(10, 1.0, 1e5), alkane(11, 1.5, 1e5)])
    table, note = RI.find_ladder(rt, off, mz, ab, "alkane")
    assert len(table) == 0 and "only 2" in note


def test_read_ladder_table(tmp_path):
    f = tmp_path / "ladder.tsv"
    f.write_text("carbon\trt_s\n10\t60\n11\t90\n12\t120\n")
    t = RI.read_ladder(f, "alkane")
    assert t["ri"].tolist() == [1000.0, 1100.0, 1200.0] and np.allclose(t["rt"], [1.0, 1.5, 2.0])
    g = tmp_path / "ladder.csv"
    g.write_text("RT,RI\n1.0,1000\n2.0,1100\n")
    assert RI.read_ladder(g)["ri"].tolist() == [1000, 1100]
    with pytest.raises(ValueError):
        RI.read_ladder(f)                                            # carbon numbers need the ladder kind


def _fame_from_85(n_c, rt, height, loss=True, molecular=True, unit=False):
    """a FAME as a run that starts at m/z 85 sees it: m/z 87 its base peak (74 not acquired), [M-31]+, M+"""
    M = RI.molecular_mz("fame", n_c)
    mz = [87.04406, 101.05971, 143.10666] + ([M - (12.0 + 3 * RI.H + RI.O16)] if loss else []) + ([M] if molecular else [])
    rel = [1.0, 0.1, 0.2] + ([0.05] if loss else []) + ([0.04] if molecular else [])
    mz = np.array(mz)
    return Compound(f"C{n_c} FAME", rt, height, np.floor(mz + 0.3) if unit else mz, np.array(rel))


@pytest.mark.parametrize("unit", [False, True])
def test_fame_ladder_of_a_run_that_starts_above_mz_74(unit):
    carbons = [8, 9, 10, 12, 14, 16]
    lad = [_fame_from_85(n, 2.0 + 0.4 * k, 2e5, unit=unit) for k, n in enumerate(carbons)]
    rng = np.random.default_rng(4)
    m, r = random_spectrum(rng, 20)
    decoys = [
        Compound("87 base, no molecular ion", 2.1, 3e5, np.array([87.04, 101.06, 129.09, 157.12]), np.array([1.0, 0.3, 0.2, 0.1])),
        _fame_from_85(18, 4.4, 2e5, loss=False, unit=unit),              # a molecular ion without [M-31]+
        Compound("87 not the base", 4.8, 3e5, np.array([87.04406, 147.07, RI.molecular_mz("fame", 20) - 31.0184,
                                                        RI.molecular_mz("fame", 20)]), np.array([0.5, 1.0, 0.05, 0.05])),
        Compound("X", 2.9, 5e5, np.floor(m + 0.3) if unit else m, r)]
    rt, off, mz, ab, comps = _csr(lad + decoys)
    table, note = RI.find_ladder(rt, off, mz, ab, "fame", unit=unit, mz_lo=85.0)
    assert table["carbon"].tolist() == carbons and table["molecular_ion"].all()
    assert [comps[k].name for k in table["component"]] == [f"C{n} FAME" for n in carbons]
    assert "(m/z 87" in note and "only: the run starts at m/z 85" in note
    # without m/z 74 the full series is not there: a run said to start lower finds nothing
    assert RI.find_ladder(rt, off, mz, ab, "fame", unit=unit)[0].empty
    # a run that starts above 87 cannot show a FAME ladder at all
    t, note = RI.find_ladder(rt, off, mz, ab, "fame", unit=unit, mz_lo=90.0)
    assert t.empty and "above every fame series ion" in note


def test_full_series_rule_unchanged_when_the_run_acquired_mz_74():
    carbons = [8, 9, 10, 12, 14, 16]
    lad = [fame(n, 2.0 + 0.4 * k, 2e5) for k, n in enumerate(carbons)]
    rt, off, mz, ab, _ = _csr(lad)
    a, _ = RI.find_ladder(rt, off, mz, ab, "fame")
    b, _ = RI.find_ladder(rt, off, mz, ab, "fame", mz_lo=40.0)
    assert a.equals(b) and a["carbon"].tolist() == carbons

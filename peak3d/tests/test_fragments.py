"""Fragment annotation for the viewer's highlighting (peak3d/fragments.py over Asteroid)."""
import re
from collections import Counter

import pytest

pytest.importorskip("rdkit")
from peak3d import fragments as fr  # noqa: E402
from peak3d.demo import COMPOUNDS  # noqa: E402


def _count(formula):
    return Counter({e: int(n or 1) for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula)})


NO_PIECE = {("Glutathione", "C6H8NO3S")}         # no connected piece of the molecule has this formula
OUTRANKED = {("Reserpine", "C22H25N2O2")}        # at 10 ppm a cheaper piece 7.8 ppm away ranks first; at 5 ppm it is right


@pytest.mark.parametrize("c", COMPOUNDS, ids=lambda c: c.name)
def test_demo_compounds(c):
    """the demo's fragments have known ion formulas: each comes back, on atoms of that composition (but for the two
    known limits of the method above); the precursor is the whole molecule"""
    r = fr.annotate(c.smiles, "[M+H]+", [c.ion(f) for f, _ in c.fragments] + [c.mz])
    assert r["ion"] == "[M+H]+"
    for (want, _), p in zip(c.fragments, r["peaks"]):
        if (c.name, want) in NO_PIECE:
            assert p is None
            continue
        if (c.name, want) in OUTRANKED:
            assert p["ppm"] > 5 and p["n"] > 1
            p = fr.annotate(c.smiles, "[M+H]+", [c.ion(want)], tol=0.0, ppm=5.0)["peaks"][0]
        assert p is not None, want
        assert _count(p["formula"]) == _count(want)
        heavy = Counter(r["elements"][i] for i in p["atoms"])
        assert heavy == Counter({e: n for e, n in _count(want).items() if e != "H"})
        assert p["ppm"] < 0.5 and p["n"] >= 1
    assert r["peaks"][-1]["atoms"] == list(range(len(r["elements"])))


def test_atoms_follow_the_smiles_order():
    # tyrosine, m/z 91 / 107: the ring side, not the amino acid side
    p = fr.annotate("N[C@@H](Cc1ccc(O)cc1)C(=O)O", "[M+H]+", [107.04914, 74.0237])["peaks"]
    assert p[0]["atoms"] == [2, 3, 4, 5, 6, 7, 8, 9]
    assert set(p[1]["atoms"]) == {0, 1, 10, 11, 12}
    # a counter-ion before it: numbers count on from it
    r = fr.annotate("Cl.CC(=O)Oc1ccccc1C(=O)O", "[M-H]-", [137.0244])
    assert r["elements"][0] == "Cl" and 0 not in r["peaks"][0]["atoms"] and r["peaks"][0]["formula"] == "C7H5O3"


def test_tolerance_is_the_searchs_but_never_wider():
    smi, mz = "Cn1cnc2c1c(=O)n(C)c(=O)n2C", 138.0662
    one = lambda d, **k: fr.annotate(smi, "[M+H]+", [mz + d], **k)["peaks"][0]
    assert one(0.0025) and one(0.0045, tol=0.02, ppm=50) is None
    assert one(0.0025, tol=0.0, ppm=5) is None and one(0.0, tol=0.0, ppm=0.0) is None
    assert fr.annotate(smi, "[M+H]+", [777.7])["peaks"] == [None]


def test_adducts():
    for a in ("[M+H]+", "M+H", "[M+H]1+", "[M+NH4]+", "[M+H-H2O]+", "[M-H2O+H]+"):
        assert fr.base_ion(a) == "[M+H]+", a
    for a in ("[M-H]-", "[M+Cl]-", "[M+FA-H]-", "[M+CH3COO]-", "[M-H]1-"):
        assert fr.base_ion(a) == "[M-H]-", a
    assert fr.base_ion("[M]+", 1) == fr.base_ion("[Cat]+", 1) == "[M+H]+"           # a permanent cation
    for a in ("[M+Na]+", "[M+K]+", "[M+2H]2+", "[2M+H]+", "[M]+", "[Cat]+", "[Cat]2+", "[M+H]-", ""):
        with pytest.raises(fr.Unsupported):
            fr.base_ion(a)
    for a in ("[M]+", "[Cat]+"):
        p = fr.annotate("C[N+](C)(C)CCO", a, [104.1070, 60.0808])["peaks"]       # choline
        assert p[0]["formula"] == "C5H14NO" and p[1]["formula"] == "C3H10N"


@pytest.mark.parametrize("smi, why", [("not a smiles", "read"), ("", "too large|read"), ("C[Si](C)(C)O", "Si"), ("[2H]C(=O)O", "H|isotope"),
                                      ("[13CH3]CO", "isotope"), ("C" * 64, "too large")])
def test_structures_it_cannot_take(smi, why):
    with pytest.raises(fr.Unsupported, match=why):
        fr.annotate(smi, "[M+H]+", [60.0])


def test_memory_holds_few_molecules():
    for n in range(3, 8):
        fr.annotate("C" * n + "O", "[M+H]+", [57.07])
    assert len(fr._tables) <= fr.KEEP

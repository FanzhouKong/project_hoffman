"""Which piece of a candidate's structure each MS/MS peak is, for the viewer's fragment highlighting.

The annotation is Asteroid's (asteroid_ms, https://github.com/FanzhouKong/asteroid, carried along unchanged): every
connected piece of the molecule within its bond-cut limit, plus ions where SO2 or a bridging S left, ranked by the energy of
the bonds broken. This module fits it to Mosa's spectra: which adducts and structures it can take, the search's
fragment tolerance, and atom numbers in the order of the SMILES, which the viewer's drawing uses as well.
Needs RDKit; without it available() is False and the viewer says why nothing is highlighted."""
from __future__ import annotations

import collections
import importlib.util
import threading

MAX_ATOMS = 63            # Asteroid keeps atom sets as 64-bit masks
FULL_ATOMS = 50           # its stated scope; above it one bond cut fewer (a caged 52-atom molecule took 16 s and 5M ions)
MAX_PEAKS = 2000
# fragments are assigned within the search's window, but never a wider one: with a looser window the cheapest piece
# of a wrong formula would win over the right one (the ranking does not weigh the mass error)
TOL_DA, TOL_PPM = 0.003, 10.0
KEEP = 2                  # molecules whose fragment tables stay in memory (up to some 100 MB each for the largest)

# the ion whose fragments an adduct gives: the neutral partner leaves first, the (de)protonated molecule breaks
_POS = {"M+H", "M+NH4", "M+H-H2O", "M-H2O+H", "M+H-2H2O", "M-2H2O+H"}
_NEG = {"M-H", "M-H-H2O", "M-H2O-H", "M+Cl", "M+FA-H", "M-H+FA", "M+HCOO", "M+CHO2", "M+CH3COO", "M+C2H3O2", "M+Hac-H", "M+HAc-H",
        "M-H+HAc"}


class Unsupported(ValueError):
    """the structure or the ion cannot be annotated; the message is shown to the user"""


def available() -> bool:
    return importlib.util.find_spec("rdkit") is not None and importlib.util.find_spec("asteroid_ms") is not None


def base_ion(adduct: str, charge: int = 0) -> str:
    """"[M+H]+" or "[M-H]-": the ion whose fragments an adduct's spectrum shows. charge: the structure's own (a
    permanent cation measured as it is: [M]+, or [Cat]+ in some libraries)"""
    a = "".join((adduct or "").split())
    core, sign = a, ""
    if a.startswith("[") and "]" in a:
        core, sign = a[1:].split("]", 1)
    sign = {"1+": "+", "+1": "+", "1-": "-", "-1": "-"}.get(sign, sign)
    if core in _POS and sign in ("+", "") or core in ("M", "Cat") and sign == "+" and charge == 1:
        return "[M+H]+"
    if core in _NEG and sign in ("-", ""):
        return "[M-H]-"
    raise Unsupported(f"Fragments are worked out for protonated and deprotonated ions, not {adduct}." if a else
                      "The library record names no adduct.")


def _molecule(smiles: str):
    """(SMILES of the largest component, its first atom's number in the whole, element of every atom, its charge, its atoms)"""
    from rdkit import Chem, RDLogger
    from asteroid_ms.core import EL
    parts = []
    RDLogger.DisableLog("rdApp.*")
    try:
        for s in smiles.split("."):
            m = Chem.MolFromSmiles(s)
            if m is None:
                raise Unsupported("This SMILES could not be read.")
            parts.append((s, m))
    finally:
        RDLogger.EnableLog("rdApp.*")
    k = max(range(len(parts)), key=lambda i: parts[i][1].GetNumHeavyAtoms())
    mol = parts[k][1]
    odd = sorted({a.GetSymbol() for a in mol.GetAtoms()} - set(EL))
    if odd:
        raise Unsupported(f"Fragments are not worked out for structures with {', '.join(odd)}.")
    if any(a.GetIsotope() for a in mol.GetAtoms()):
        raise Unsupported("Fragments are not worked out for isotope-labelled structures.")
    if not 0 < mol.GetNumAtoms() <= MAX_ATOMS:
        raise Unsupported(f"This structure is too large ({mol.GetNumAtoms()} heavy atoms; the limit is {MAX_ATOMS}).")
    return (parts[k][0], sum(m.GetNumAtoms() for _, m in parts[:k]), [a.GetSymbol() for _, m in parts for a in m.GetAtoms()],
            Chem.GetFormalCharge(mol), mol.GetNumAtoms())


_lock = threading.Lock()              # one molecule at a time: the work is pure Python, and the tables are large
_tables: collections.OrderedDict = collections.OrderedDict()


def _asteroid(smiles: str, ion: str, n: int):
    from asteroid_ms import Asteroid
    key = (smiles, ion)
    if key in _tables:
        _tables.move_to_end(key)
    else:
        while len(_tables) >= KEEP:   # before the new one is built, so they are never KEEP + 1
            _tables.popitem(last=False)
        _tables[key] = Asteroid(smiles, ion, kmax=5 if n <= FULL_ATOMS else 4)
    return _tables[key]


def annotate(smiles: str, adduct: str, mzs, tol: float = TOL_DA, ppm: float = TOL_PPM) -> dict:
    """{"ion", "elements", "peaks"}: elements of the SMILES's heavy atoms in order; per m/z None (no piece of the
    structure fits) or {"formula" (of the ion), "atoms" (numbers into elements), "ppm" (mass error), "group" ("cut", or
    the "SO2" / "S" that left), "n" (pieces that fit), "tied" (another piece scores the same)}. Raises Unsupported"""
    from asteroid_ms.annotate import _formula
    part, first, elements, charge, n = _molecule(smiles)
    ion = base_ion(adduct, charge)
    tol, ppm = min(float(tol), TOL_DA), min(float(ppm), TOL_PPM)
    peaks = []
    with _lock:
        a = _asteroid(part, ion, n)
        for mz in map(float, mzs):
            w = max(ppm, tol / mz * 1e6)
            r = a.annotate(mz, w) if w > 0 else None
            peaks.append(None if r is None or not r["top_mask"] else
                         {"formula": _formula(r["top_formula"]), "atoms": [first + i for i in range(a.n) if r["top_mask"] >> i & 1],
                          "ppm": round(float(r["top_key"][-1]), 2), "group": r["top_group"], "n": int(r["n_classes"]),
                          "tied": bool(r["tie_unresolved"])})
    return {"ion": ion, "elements": elements, "peaks": peaks}

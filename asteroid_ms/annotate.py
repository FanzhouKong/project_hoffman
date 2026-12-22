"""Annotate the peaks of one MS/MS spectrum with Asteroid (default settings: bond-energy score, rearranged ions on).

Command line (installed with the package)
    asteroid-annotate "CC(=O)Oc1ccccc1C(=O)O" "[M+H]+" 121.0284 139.0390 163.0390
    asteroid-annotate SMILES ADDUCT peaks.txt         # a file with one m/z per line (further columns are ignored)
    options: --ppm 10   --no-rearrangement   --json

In Python
    from asteroid_ms import annotate_spectrum
    rows = annotate_spectrum(smiles, "[M+H]+", [121.0284, 139.0390])

One row per peak: the best fragment (atoms numbered as in Chem.MolFromSmiles(smiles)), its ion formula, hydrogen shift,
`energy_kj_mol` (the score: bond energy needed to cut the fragment out, lower is better; not a mass error),
`ppm_error` (mass error of the peak against the fragment's formula), how many different fragments fit the peak, and whether the
best one is tied with another (then `atoms` is one of the tied answers and should not be trusted on its own).
group is "cut" for a connected piece of the molecule, or "SO2" / "S" when that group left and its two neighbours
joined; the fragment SMILES of such an ion shows its two parts separated by a dot.
Adducts: [M+H]+ and [M-H]-.
"""
import argparse, json
from pathlib import Path
from rdkit import Chem
from . import core as asteroid

HILL = ["C", "H", "Br", "Cl", "F", "I", "N", "O", "P", "S"]


def _formula(key):
    c = dict(zip(asteroid.EL, key[:-1])); c["H"] = key[-1]
    return "".join(f"{e}{c[e] if c[e] > 1 else ''}" for e in HILL if c.get(e))


def annotate_spectrum(smiles, adduct, mzs, ppm=10.0, rearrange=("SO2", "S")):
    a = asteroid.Asteroid(smiles, adduct, rearrange=rearrange)
    carrier = 1 if adduct.endswith("+") else -1
    rows = []
    for mz in mzs:
        r = a.annotate(float(mz), ppm)
        if r is None:
            rows.append(dict(mz=float(mz), annotated=False)); continue
        atoms = [i for i in range(a.n) if r["top_mask"] >> i & 1]
        h = r["top_formula"][-1]
        rows.append(dict(mz=float(mz), annotated=True, formula=_formula(r["top_formula"]), group=r["top_group"],
                         h_shift=int(h - sum(a._ah[i] for i in atoms) - carrier), energy_kj_mol=float(r["top_key"][0]), ppm_error=float(r["top_key"][-1]),
                         n_candidates=int(r["n_classes"]), tied=bool(r["tie_unresolved"]), atoms=atoms,
                         fragment=Chem.MolFragmentToSmiles(a.mol, atomsToUse=atoms) if atoms else ""))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(prog="asteroid-annotate", description="Annotate MS/MS peaks with Asteroid")
    ap.add_argument("smiles"); ap.add_argument("adduct", choices=["[M+H]+", "[M-H]-"]); ap.add_argument("peaks", nargs="+", help="m/z values, or one file of m/z values")
    ap.add_argument("--ppm", type=float, default=10.0); ap.add_argument("--no-rearrangement", action="store_true"); ap.add_argument("--json", action="store_true")
    o = ap.parse_args(argv)
    if len(o.peaks) == 1 and Path(o.peaks[0]).is_file():
        mzs = [float(l.replace(",", " ").split()[0]) for l in open(o.peaks[0]) if l.strip() and l.strip()[0].isdigit()]
    else:
        mzs = [float(x) for x in o.peaks]
    rows = annotate_spectrum(o.smiles, o.adduct, mzs, o.ppm, () if o.no_rearrangement else ("SO2", "S"))
    if o.json:
        print(json.dumps(rows, indent=1))
    else:
        cols = ["mz", "formula", "group", "h_shift", "energy_kj_mol", "ppm_error", "n_candidates", "tied", "fragment", "atoms"]
        print("\t".join(cols))
        for r in rows:
            print("\t".join([f"{r['mz']:.4f}"] + (["not annotated"] if not r["annotated"] else [str(r[c]) if c != "atoms" else ",".join(map(str, r[c])) for c in cols[1:]])))


if __name__ == "__main__":
    main()

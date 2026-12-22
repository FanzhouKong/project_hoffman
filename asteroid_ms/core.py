"""Asteroid (formerly "CHIC"): exact bond-cut fragment annotation of MS/MS peaks.

Model
  fragments   every connected set of heavy atoms with at most `kmax` boundary bonds (default 5; 4 if > 55 bonds),
              plus the intact molecule (0 cuts). Enumerated exactly (include/exclude branching on bitmasks, pruned on boundary size).
  hydrogens   ion H = native H + carrier + d, carrier = +1 ([M+H]+) / -1 ([M-H]-),
              d in [-c - 2*h2_max, +c], c = number of boundary bonds (one H per broken bond, plus up to h2_max H2 losses)
  ranking     Three fixed rules, with no fitted numbers:
              "energy" (default): one score per candidate, its bond energy = average bond enthalpies of the bonds
                        broken minus those of the bonds formed (data/bde_libretexts_T3.json). Lowest wins; equal
                        scores are separated by the smaller hydrogen shift |d|, then the smaller mass error.
              "lex" (the original rule): (bonds broken, |d|, bond energy, |ppm|), compared left to right.
              "magma":  (MAGMa's bond-break score, |d|, |ppm|). The score is MAGMa's own table as used in ms-pred:
                        single 1, double or aromatic 2, triple 3, doubled when both atoms are carbon.
              And one fitted rule:
              "cost": candidates are ranked by a learned cost, a weighted sum of simple terms describing how the piece
              is cut out (pieces lost, cuts, kinds of bond cut), its hydrogen shift and what it keeps (charge site,
              aromatic atoms). Weights are in data/rank_weights.json, fitted on the tree referee's tier-1 labels
              (msn_test/rank_fit2.py).
              Equal atom sets under the molecule's automorphisms are merged; the top candidate is the best guess, the
              full set is kept.
  rearrange   on by default: also propose rearranged ions, where a group (SO2 or a bridging S) leaves and its two
              neighbours bond to each other; rearrange=() turns it off. A rearranged pick is flagged by
              top_group ("SO2" or "S" instead of "cut"). Works with every ranking. The fixed rules price it as what it is, two
              bonds broken and one formed: "lex" counts the two broken bonds as two cuts, "energy" adds their
              enthalpies and subtracts that of the new bond, "magma" adds the break scores of the two broken bonds.
              "cost" uses a fitted price per group.
"""
import json
from pathlib import Path

import numpy as np
from rdkit import Chem

E_MASS = 0.00054858
MASS = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.99491461956, "P": 30.97376163,
        "S": 31.97207100, "F": 18.99840322, "Cl": 34.96885268, "Br": 78.9183371, "I": 126.904473}
EL = ["C", "N", "O", "P", "S", "F", "Cl", "Br", "I"]
DATA = Path(__file__).resolve().parent / "data"
_BDE = json.load(open(DATA / "bde_libretexts_T3.json"))
_AVG, _SPECIAL = _BDE["average_bond_enthalpy"], _BDE["special"]


def _single(a, b):
    k = f"{'-'.join(sorted([a, b]))}|1"
    if k in _AVG:
        return _AVG[k]
    ka, kb = f"{a}-{a}|1", f"{b}-{b}|1"
    return (_AVG.get(ka, 300.0) * _AVG.get(kb, 300.0)) ** 0.5


def bond_energy(bond):
    a, b = bond.GetBeginAtom(), bond.GetEndAtom()
    sa, sb = a.GetSymbol(), b.GetSymbol()
    dbl = _AVG.get(f"{'-'.join(sorted([sa, sb]))}|2", _single(sa, sb) * 1.8)
    if bond.GetIsAromatic():
        return 0.5 * (_single(sa, sb) + dbl)
    bt = bond.GetBondType()
    if bt == Chem.BondType.DOUBLE:
        return dbl
    if bt == Chem.BondType.TRIPLE:
        return _AVG.get(f"{'-'.join(sorted([sa, sb]))}|3", _single(sa, sb) * 2.5)
    for c, x in ((a, b), (b, a)):
        if c.GetSymbol() == "C" and any(q.GetBondType() == Chem.BondType.DOUBLE and q.GetOtherAtom(c).GetSymbol() == "O" for q in c.GetBonds()):
            if x.GetSymbol() == "N":
                return _SPECIAL["amide N-C(=O) single"]
            if x.GetSymbol() == "O":
                return _SPECIAL["ester/acid O-C(=O) single"]
    return _single(sa, sb)


def magma_weight(bond):
    """MAGMa's bond-break score as in ms-pred (TYPEW x HETEROW): higher = harder to break."""
    t = 2 if bond.GetIsAromatic() else {Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3}.get(bond.GetBondType(), 1)
    return t * (1 if (bond.GetBeginAtom().GetSymbol() != "C" or bond.GetEndAtom().GetSymbol() != "C") else 2)


RANKINGS = ("lex", "energy", "magma", "cost")
GROUPS = {"SO2": "[*:1][SX4](=[OX1])(=[OX1])[*:2]", "S": "[*:1][SX2][*:2]"}
_BASIC = Chem.MolFromSmarts("[$([NX3;!$(N-[#6,#16,#15]=[O,S,N]);!$(N-a);!$(N-S(=O)=O)]),$([nX2]),$([NX2]=C),$([NX3]C=[NX2])]")
_ACID = Chem.MolFromSmarts("[$([OX2H1]C=O),$([OX2H1]c),$([OX2H1][S,P]),$([NX3H1,NX3H2]S(=O)=O),$([nH]),$([SX2H1]),$([NX3H1](C=O)C=O)]")
_WEIGHTS = None


def load_weights():
    global _WEIGHTS
    if _WEIGHTS is None:
        _WEIGHTS = json.load(open(DATA / "rank_weights.json"))["weights"]
    return _WEIGHTS


def cost_terms(f, dh, pos, so2=0.0, s=0.0):
    """The terms of the ranking cost. f: raw features (dict of numbers or arrays), dh: hydrogen shift of the ion,
    pos: 1 for [M+H]+, 0 for [M-H]-; so2 / s: 1 if the candidate is a rearranged ion that lost that group."""
    cuts, lost = f["cuts"], f["n_lost"]
    t = {"lost": lost, "ring_extra": cuts - lost}
    for k in (2, 3, 4, 5):
        t[f"cuts>={k}"] = (cuts >= k) * 1.0
    t["h_gain"] = np.maximum(dh, 0); t["h_loss"] = np.maximum(-dh, 0)
    t["h_gain>lost"] = np.maximum(dh - lost, 0); t["h_loss>lost"] = np.maximum(-dh - lost, 0)
    t["h_odd"] = (np.abs(dh) % 2 == 1) * 1.0
    t["energy"] = f["energy"] / 100.0
    t["arom_cut"] = f["arom_cut"]; t["multi_cut"] = f["multi_cut"]; t["het_cut"] = f["het_cut"]
    t["cc_ring_cut"] = np.maximum(f["ring_cut"] - f["arom_cut"], 0)
    t["lost1"] = f["lost1"]; t["het_end"] = f["het_end"]
    t["basic_pos"] = -np.minimum(f["basic"], 2) * pos; t["acid_neg"] = -np.minimum(f["acid"], 2) * (1 - pos)
    t["no_basic_pos"] = (f["basic"] == 0) * pos; t["no_acid_neg"] = (f["acid"] == 0) * (1 - pos)
    t["arom_atoms"] = -f["arom_atoms"] / 6.0
    t["h_gain_pos"] = t["h_gain"] * pos; t["h_loss_pos"] = t["h_loss"] * pos
    t["extr_SO2"] = so2; t["extr_S"] = s
    return t


def _enumerate(nb, n, kmax, skip=0):
    """{atom bitmask: boundary bonds} for all connected subsets with 1..kmax boundary bonds on adjacency nb.
    Atoms in `skip` are never part of a fragment (they must have no bonds in nb)."""
    full = ((1 << n) - 1) & ~skip
    out = {}
    for r in range(n):
        if skip >> r & 1:
            continue
        F = 1 << r
        X = F - 1
        cb = (nb[r] & X).bit_count()
        if cb > kmax:
            continue
        stack = [(F, X, cb, nb[r] & ~X)]
        while stack:
            F, X, cb, fr = stack.pop()
            while fr:
                low = fr & -fr
                nw = nb[low.bit_length() - 1]
                c_ex = cb + (nw & F).bit_count()
                if c_ex <= kmax:
                    stack.append((F, X | low, c_ex, fr ^ low))
                cb += (nw & X).bit_count()
                if cb > kmax:
                    break
                F |= low
                fr = (fr | nw) & ~(F | X)
            else:
                if F != full:
                    out[F] = cb
    return out


def enumerate_fragments(mol, kmax):
    """dict {atom bitmask: number of boundary bonds} for all connected subsets with 1..kmax boundary bonds.

    Include / exclude branching (replaces the original search over all bond subsets, kept in enum_bruteforce.py;
    both give identical output). For each root atom r - the lowest-index atom of the fragment, so all lower atoms
    are excluded up front - the search keeps
        F   atoms in the fragment            X   atoms decided to be outside
        cb  bonds between F and X (boundary bonds for good; cb only grows)
        fr  frontier: neighbours of F not yet decided
    and takes one frontier atom w at a time: w joins F, or w joins X. A branch dies as soon as cb > kmax. When the
    frontier is empty F is a fragment and cb is exactly its number of boundary bonds. Each fragment is produced once.
    """
    n = mol.GetNumAtoms()
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    nb = [0] * n
    for a, b in bonds:
        nb[a] |= 1 << b
        nb[b] |= 1 << a
    full = (1 << n) - 1
    out = {}
    for r in range(n):
        F = 1 << r
        X = F - 1
        cb = (nb[r] & X).bit_count()
        if cb > kmax:
            continue
        stack = [(F, X, cb, nb[r] & ~X)]
        while stack:
            F, X, cb, fr = stack.pop()
            while fr:
                low = fr & -fr
                nw = nb[low.bit_length() - 1]
                c_ex = cb + (nw & F).bit_count()    # w stays outside: its bonds to F become boundary bonds
                if c_ex <= kmax:
                    stack.append((F, X | low, c_ex, fr ^ low))
                cb += (nw & X).bit_count()          # w joins F: its bonds to X become boundary bonds
                if cb > kmax:
                    break
                F |= low
                fr = (fr | nw) & ~(F | X)
            else:
                if F != full:
                    out[F] = cb
    bm = [(1 << a) | (1 << b) for a, b in bonds]
    return out, bm


class Asteroid:
    def __init__(self, smiles, adduct, kmax=5, h2_max=3, max_bonds_full=55, max_automorphisms=2000, ranking="energy", rearrange=("SO2", "S")):
        assert adduct in ("[M+H]+", "[M-H]-")
        assert ranking in RANKINGS
        self.ranking, self.adduct = ranking, adduct
        self.mol = mol = Chem.MolFromSmiles(smiles)
        self.n = n = mol.GetNumAtoms()
        self.sign = 1 if adduct.endswith("+") else -1
        self.kmax = kmax if mol.GetNumBonds() <= max_bonds_full else min(kmax, 4)
        frags, bond_masks = enumerate_fragments(mol, self.kmax)
        energies = [bond_energy(b) for b in mol.GetBonds()]
        sym = [a.GetSymbol() for a in mol.GetAtoms()]
        amass = np.array([MASS[s] for s in sym])
        ah = np.array([a.GetTotalNumHs() for a in mol.GetAtoms()])
        h_total = int(ah.sum())
        perms = mol.GetSubstructMatches(mol, uniquify=False, useChirality=False, maxMatches=max_automorphisms)
        self.perms = np.array(perms, dtype=np.int64) if perms else np.arange(n)[None, :]
        self._pw = np.left_shift(np.int64(1), self.perms)
        self._cls = {}
        mass, mask, cuts, dh, en, hion, comp, edit, enet, broken = [], [], [], [], [], [], [], [], [], []
        self.comps = {}
        # graph 0 is the molecule; further graphs are the molecule with one group removed and its neighbours joined
        self._sym, self._ah = sym, [int(x) for x in ah]
        nb0 = [0] * n
        for b in mol.GetBonds():
            nb0[b.GetBeginAtomIdx()] |= 1 << b.GetEndAtomIdx(); nb0[b.GetEndAtomIdx()] |= 1 << b.GetBeginAtomIdx()
        binfo = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), e, b.IsInRing(), b.GetIsAromatic(), (not b.GetIsAromatic()) and b.GetBondTypeAsDouble() > 1,
                  b.GetBeginAtom().GetSymbol() != "C" or b.GetEndAtom().GetSymbol() != "C", magma_weight(b)) for b, e in zip(mol.GetBonds(), energies)]
        # x_*: what the rearrangement itself costs (bonds broken to free the group, bond formed between its neighbours)
        self.graphs = [dict(name="cut", nb=nb0, bonds=binfo, rm=0, req=0, x_cuts=0, x_e_broken=0.0, x_e_formed=0.0, x_magma=0)]
        seen = set()
        for name in rearrange:
            pat = Chem.MolFromSmarts(GROUPS[name])
            core = [i for i, a in enumerate(pat.GetAtoms()) if a.GetAtomMapNum() == 0]
            ends = [i for i, a in enumerate(pat.GetAtoms()) if a.GetAtomMapNum() in (1, 2)]
            for mt in mol.GetSubstructMatches(pat, uniquify=True, maxMatches=500):
                rm = frozenset(mt[i] for i in core); a, b = sorted((mt[ends[0]], mt[ends[1]]))
                if a == b or a in rm or b in rm or mol.GetBondBetweenAtoms(a, b) is not None or (rm, a, b) in seen:
                    continue
                if any(x.GetIdx() not in rm and x.GetIdx() not in (a, b) for i in rm for x in mol.GetAtomWithIdx(i).GetNeighbors()):
                    continue
                seen.add((rm, a, b))
                rmask = sum(1 << i for i in rm)
                nbe = [0 if (i in rm) else (x & ~rmask) for i, x in enumerate(nb0)]
                # the new bond closes a ring if its ends are still connected without it
                comp_, fr_ = 1 << a, 1 << a
                while fr_:
                    low = fr_ & -fr_; fr_ ^= low
                    new = nbe[low.bit_length() - 1] & ~comp_; comp_ |= new; fr_ |= new
                in_ring = bool(comp_ >> b & 1)
                nbe[a] |= 1 << b; nbe[b] |= 1 << a
                het_ab = sym[a] != "C" or sym[b] != "C"
                be = [x for x in binfo if x[0] not in rm and x[1] not in rm] + [(a, b, _single(sym[a], sym[b]), in_ring, False, False, het_ab, 1 if het_ab else 2)]
                freed = [x for x in binfo if (x[0] in rm) != (x[1] in rm)]      # bonds between the group and its two neighbours
                self.graphs.append(dict(name=name, nb=nbe, bonds=be, rm=rmask, req=(1 << a) | (1 << b), a=a, b=b, x_cuts=len(freed),
                                        x_e_broken=float(sum(x[2] for x in freed)), x_e_formed=float(_single(sym[a], sym[b])), x_magma=int(sum(x[7] for x in freed))))
        todo = [(0, m, c) for m, c in list(frags.items()) + [((1 << n) - 1, 0)]]
        for gi in range(1, len(self.graphs)):
            g = self.graphs[gi]
            fx = _enumerate(g["nb"], n, self.kmax, skip=g["rm"])
            fx[((1 << n) - 1) & ~g["rm"]] = 0
            todo += [(gi, m, c) for m, c in fx.items() if (m & g["req"]) == g["req"]]
        for gi, m, c in todo:
            idx = [i for i in range(n) if m >> i & 1]
            base = amass[idx].sum()
            h0 = int(ah[idx].sum())
            if gi == 0:
                e = sum(x for b, x in zip(bond_masks, energies) if (m & b) and (m & b) != b)
            else:
                e = sum(x[2] for x in self.graphs[gi]["bonds"] if (m >> x[0] & 1) != (m >> x[1] & 1))
            key = tuple(sum(1 for i in idx if sym[i] == el) for el in EL)
            cid = self.comps.setdefault(key, len(self.comps))
            g = self.graphs[gi]
            e_net, n_broken = e + g["x_e_broken"] - g["x_e_formed"], c + g["x_cuts"]    # including the rearrangement itself
            # window relative to the (de)protonated fragment; the extra step on one side is the charge carried by the
            # fragment itself (no proton gained / lost), exactly as in the benchmarked C5d3 model
            d_lo, d_hi = (-c - 1 - 2 * h2_max, c) if self.sign > 0 else (-c - 2 * h2_max, c + 1)
            for d in range(d_lo, d_hi + 1):
                h = h0 + self.sign + d
                if 0 <= h <= h_total + 1:
                    mass.append(base + h * MASS["H"] - self.sign * E_MASS)
                    mask.append(m); cuts.append(c); dh.append(abs(d)); en.append(e); hion.append(h); comp.append(cid); edit.append(gi)
                    enet.append(e_net); broken.append(n_broken)
        o = np.argsort(mass)
        self.mass = np.array(mass)[o]
        self.mask = np.array(mask, dtype=np.uint64)[o]
        self.cuts = np.array(cuts, dtype=np.int16)[o]
        self.dh = np.array(dh, dtype=np.int16)[o]
        self.energy = np.array(en, dtype=np.float32)[o]
        self.hion = np.array(hion, dtype=np.int32)[o]
        self.comp = np.array(comp, dtype=np.int32)[o]
        self.edit = np.array(edit, dtype=np.int16)[o]
        self.e_net = np.array(enet, dtype=np.float32)[o]
        self.broken = np.array(broken, dtype=np.int16)[o]
        self.h_total = h_total
        self._feat, self._xcls = {}, {}
        mk = lambda q: sum(1 << t[0] for t in mol.GetSubstructMatches(q))
        self._basic, self._acid = mk(_BASIC), mk(_ACID)
        self._arom = sum(1 << a.GetIdx() for a in mol.GetAtoms() if a.GetIsAromatic())
        self._het = sum(1 << i for i, x in enumerate(sym) if x != "C")
        self.n_fragments = len(frags) + 1
        self.comp_keys = {v: k for k, v in self.comps.items()}

    def sym_class(self, m):
        m = int(m)
        c = self._cls.get(m)
        if c is None:
            bits = np.array([(m >> i) & 1 for i in range(self.n)], dtype=np.int64)
            c = self._cls[m] = int((self._pw @ bits).min())
        return c

    def formula_key(self, i):
        return self.comp_keys[int(self.comp[i])] + (int(self.hion[i]),)

    def key(self, gi, m):
        """Identity of a candidate under the molecule's symmetry: an int for a connected piece (as sym_class),
        (group, removed atoms, atom set) for a rearranged ion."""
        m = int(m)
        if gi == 0:
            return self.sym_class(m)
        k = self._xcls.get((gi, m))
        if k is None:
            g = self.graphs[gi]
            bits = np.array([(m >> i) & 1 for i in range(self.n)], dtype=np.int64)
            rbits = np.array([(g["rm"] >> i) & 1 for i in range(self.n)], dtype=np.int64)
            img, rimg = self._pw @ bits, self._pw @ rbits
            j = np.lexsort((img, rimg))[0]
            k = self._xcls[(gi, m)] = (g["name"], int(rimg[j]), int(img[j]))
        return k

    def features(self, gi, m):
        """Raw structural features of atom set m on graph gi (0 = the molecule)."""
        m = int(m)
        f = self._feat.get((gi, m))
        if f is not None:
            return f
        g = self.graphs[gi]
        cuts = ring = arom = multi = hetc = cc = mg = 0; en = 0.0; ends = 0
        for i, j, e, r, a, mu, h, w in g["bonds"]:
            x, y = m >> i & 1, m >> j & 1
            if x != y:
                cuts += 1; en += e; ring += r; arom += a; multi += mu; hetc += h; cc += not h; mg += w
                ends |= (1 << i) if x else (1 << j)
        rest = ((1 << self.n) - 1) & ~m & ~g["rm"]; k = one = big = 0
        nb = g["nb"]
        while rest:
            comp = rest & -rest; fr = comp
            while fr:
                low = fr & -fr; fr ^= low
                new = nb[low.bit_length() - 1] & rest & ~comp
                comp |= new; fr |= new
            rest &= ~comp; k += 1; sz = comp.bit_count(); one += sz == 1; big = max(big, sz)
        f = self._feat[(gi, m)] = dict(cuts=cuts, n_lost=k, energy=en, ring_cut=ring, arom_cut=arom, multi_cut=multi, het_cut=hetc, cc_cut=cc, magma=mg, lost1=one, max_lost=big,
                                       natoms=m.bit_count(), basic=(m & self._basic).bit_count(), acid=(m & self._acid).bit_count(),
                                       arom_atoms=(m & self._arom).bit_count(), het_end=(ends & self._het).bit_count(),
                                       h0=sum(self._ah[i] for i in range(self.n) if m >> i & 1))
        return f

    def candidates(self, mz, ppm=10.0):
        """All candidates for a peak: list of dict(key, group, graph, mask, h, dh, ppm, feat), one per symmetry class."""
        tol = mz * ppm * 1e-6
        lo, hi = np.searchsorted(self.mass, mz - tol, "left"), np.searchsorted(self.mass, mz + tol, "right")
        out = {}
        for i in range(lo, hi):
            gi, m = int(self.edit[i]), int(self.mask[i])
            k = self.key(gi, m); err = abs(self.mass[i] - mz) / mz * 1e6
            if k not in out or err < out[k]["ppm"]:
                f = self.features(gi, m); h = int(self.hion[i])
                out[k] = dict(key=k, group=self.graphs[gi]["name"], graph=gi, mask=m, h=h, dh=h - f["h0"] - self.sign, ppm=err, feat=f,
                              lex=(int(self.cuts[i]), int(self.dh[i]), round(float(self.energy[i]), 1), round(err, 2)), formula=self.formula_key(i))
        return list(out.values())

    def cost(self, cand, weights=None):
        w = weights or load_weights()
        t = cost_terms(cand["feat"], cand["dh"], 1.0 if self.sign > 0 else 0.0, so2=float(cand["group"] == "SO2"), s=float(cand["group"] == "S"))
        return float(sum(w.get(k, 0.0) * v for k, v in t.items()))

    def rule_key(self, cand, ranking=None):
        """Sort key of a candidate under one of the fixed rules (lower ranks higher)."""
        ranking = ranking or self.ranking
        f, g = cand["feat"], self.graphs[cand["graph"]]
        d, err = abs(cand["dh"]), round(cand["ppm"], 2)
        if ranking == "magma":
            return (f["magma"] + g["x_magma"], d, err)
        e = round(float(np.float32(f["energy"] + g["x_e_broken"] - g["x_e_formed"])), 1)
        if ranking == "energy":
            return (e, d, err)
        return (f["cuts"] + g["x_cuts"], d, e, err)

    def rank(self, mz, ppm=10.0, weights=None):
        """Candidates for a peak, best first, under self.ranking. Each gets 'score' (cost, or the rule's sort key)."""
        cs = self.candidates(mz, ppm)
        for c in cs:
            c["score"] = round(self.cost(c, weights), 6) if self.ranking == "cost" else self.rule_key(c)
        cs.sort(key=lambda c: (c["score"], str(c["key"])))
        return cs

    def annotate(self, mz, ppm=10.0):
        """One peak. None if unexplained, else dict(top_class, top_group, tie_unresolved, classes, formulas, ...)."""
        if self.ranking in ("cost", "magma"):
            cs = self.rank(mz, ppm)
            if not cs:
                return None
            tied = [c for c in cs if c["score"] == cs[0]["score"]]
            return dict(top_class=cs[0]["key"], top_formula=cs[0]["formula"], top_mask=cs[0]["mask"], top_key=cs[0]["score"], top_group=cs[0]["group"],
                        classes={c["key"] for c in cs}, formulas={c["formula"] for c in cs}, n_classes=len(cs), tie_unresolved=len(tied) > 1,
                        tied_classes={c["key"] for c in tied}, ranked=[c["key"] for c in cs])
        # "energy" and "lex" straight from the fragment table (same keys as rule_key)
        tol = mz * ppm * 1e-6
        lo, hi = np.searchsorted(self.mass, mz - tol, "left"), np.searchsorted(self.mass, mz + tol, "right")
        if hi == lo:
            return None
        lex = self.ranking == "lex"
        best = {}
        forms = set()
        for i in range(lo, hi):
            e, d, err = round(float(self.e_net[i]), 1), int(self.dh[i]), round(abs(self.mass[i] - mz) / mz * 1e6, 2)
            k = (int(self.broken[i]), d, e, err) if lex else (e, d, err)
            gi = int(self.edit[i])
            c = self.key(gi, self.mask[i])
            f = self.formula_key(i)
            forms.add(f)
            if c not in best or k < best[c][0]:
                best[c] = (k, f, int(self.mask[i]), gi)
        ranked = sorted(best.items(), key=lambda kv: (kv[1][0], isinstance(kv[0], tuple), kv[0]))
        top_c, (top_k, top_f, top_m, top_g) = ranked[0]
        tied = [c for c, v in ranked if v[0] == top_k]
        return dict(top_class=top_c, top_formula=top_f, top_mask=top_m, top_key=top_k, top_group=self.graphs[top_g]["name"], classes=set(best), formulas=forms,
                    n_classes=len(best), tie_unresolved=len(tied) > 1, tied_classes=set(tied), ranked=[c for c, _ in ranked])

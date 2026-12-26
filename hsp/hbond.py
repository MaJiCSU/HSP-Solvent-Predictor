"""Hydrogen-bond donor and acceptor strengths (Abraham acidity A and basicity B), and what they do to solubility.

A and B come from data/hbond_strengths.csv for about 130 solvents (see its 'source' column). For anything else
they are summed from the groups below, which is approximate.

HSP's single dH cannot tell a donor from an acceptor. BOND is the missing part: each O-H or N-H hydrogen of the solid
gains from a solvent that accepts hydrogen bonds (B), less if that solvent's acceptors are busy with its own O-H (A).
"""
from functools import lru_cache

import pandas as pd
from rdkit import Chem

from .data import ROOT

TABLE = ROOT / "data" / "hbond_strengths.csv"
# ln(solubility) per O-H/N-H: BOND_B * B - BOND_A * A - BOND_0. Fitted to 660 solids by scripts/solvent_constant.py.
# BOND_0 is the average over those data, so the term moves solvents relative to each other, not the overall level.
BOND_B, BOND_A, BOND_0 = 1.39, 0.77, 0.50
MAX_H = 4                           # hydrogens counted; larger solids do not bond through all of them at once

DON = [
    ('[OX2H]C=O', .57), ('[OX2H]c', .55), ('[OX2H][#7]', .45), ('[OX2H]', .32), ('[N;!H0]S(=O)=O', .40),
    ('[N;!H0]C=[O,S]', .38), ('[nH]', .35), ('[N;!H0]c', .14), ('[N;!H0]', .08), ('[SX2H]', .05),
    ('[CX2H]#C', .12), ('[CX4;H1,H2]([Cl,Br,F])[Cl,Br,F]', .05)]
ACC = [
    ('[OX1]=P', 1.0), ('[OX2]P', .07), ('[OX1]=[SX3]', .85), ('[OX1]=[SX4]', .35), ('[OX1]=C[#7]', .62),
    ('[OX1]=[#6][OX2H]', .40), ('[OX1]=C[OX2]', .42), ('[OX1]=[#6]', .47), ('[O;$(O=[N+]),$([O-][N+])]', .13),
    ('[OX2H]C=O', 0), ('[OX2H]c', .25), ('[OX2H]', .45), ('[OX2](C=O)', .03), ('[OX2]c', .18), ('[o]', .10),
    ('[OX2]', .42), ('[NX1]#C', .33), ('[nX2]', .42), ('[NX2]', .45),
    ('[NX3;!$(N[C,S,P]=[O,S]);!$(Na);!$(Nc);!$([N+]);!$(NC=C)]', .65),
    ('[NX3;$(Nc);!$(NC=O);!$(NS=O);!$([N+])]', .20), ('[SX1]=C=*', .035), ('[SX1]=[#6]', .35),
    ('[SX2;$(SS)]', .14), ('[SX2;!$(S=*)]', .28), ('[s]', .10), ('[CX3]=[CX3]', .035), ('c', .023),
    ('[Cl,Br,I]', .03)]
DON, ACC = [[(Chem.MolFromSmarts(a), b) for a, b in L] for L in (DON, ACC)]


@lru_cache(1)
def _table():
    t = pd.read_csv(TABLE)
    kind = t.source.str.startswith("recalled").map({True: "unchecked", False: "table"})
    return {s: (a, b, k) for s, a, b, k in zip(t.smiles, t.A, t.B, kind)}


def group_strengths(smiles):
    """A and B summed over the groups in a molecule."""
    m, out = Chem.MolFromSmiles(smiles), []
    for table, donor in ((DON, True), (ACC, False)):
        seen = {}
        for q, v in table:                                  # the first matching group counts
            for t in m.GetSubstructMatches(q):
                seen.setdefault(t[0], v)
        out.append(sum(v * (m.GetAtomWithIdx(k).GetTotalNumHs() if donor else 1) for k, v in seen.items()))
    return tuple(out)


@lru_cache(5000)
def strengths(smiles):
    """(A, B, origin). origin: 'table' = published, 'unchecked' = in the table but not verified, 'groups' = estimated."""
    s = Chem.CanonSmiles(smiles)
    return _table()[s] if s in _table() else (*group_strengths(s), "groups")


def donor_hydrogens(smiles):
    return sum(a.GetTotalNumHs() for a in Chem.MolFromSmiles(smiles).GetAtoms() if a.GetSymbol() in "NO")


def bond_term(donor_H, A, B):
    """Change in ln(solubility) at high dilution for a solid with donor_H hydrogens in a solvent with these A and B.
    Fitted at 25 C and used unchanged at other temperatures."""
    return min(donor_H, MAX_H) * (BOND_B * B - BOND_A * A - BOND_0)

"""Trial: does splitting dH into donor (a) and acceptor (b) parts improve solubility estimates?
Run from the project folder:  .venv/bin/python scripts/compare_donor_acceptor.py

Hansen:  (dH1 - dH2)^2                 cannot tell donors from acceptors
Split:   2 (a1 - a2)(b1 - b2)          negative (favourable) when a donor meets an acceptor
a = k A / sqrt(V), b = k B / sqrt(V), with Abraham acidity A and basicity B, and V the molar volume.
k is set so that 2ab reproduces dH^2 of simple alcohols; no solubility data are used to set anything.

NOT part of the tool: it looked good on paracetamol, but failed on 660 solids (see test_split_bigsoldb.py). The A and B values were typed from memory and need checking against a published table.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from hsp.data import DATASET
from hsp.model import TARGETS
from hsp.pairs import ALPHA, R, Solute, measured_solubility, overestimated

SOLVENT = {"CO": (.43, .47), "CCO": (.37, .48), "OCCO": (.58, .78), "CCCO": (.37, .48), "CC(C)O": (.33, .56),
           "CCCCO": (.37, .48), "CCCCCO": (.37, .48), "CCCCCCO": (.37, .48), "CCCCCCCO": (.37, .48),
           "CCCCCCCCO": (.37, .48), "CC(C)=O": (.04, .49), "CCC(C)=O": (0, .51), "CC(=O)CC(C)C": (0, .51),
           "C1CCOC1": (0, .48), "C1COCCO1": (0, .64), "CCOC(C)=O": (0, .45), "CC#N": (.07, .32), "CCNCC": (.08, .69),
           "CN(C)C=O": (0, .74), "CS(C)=O": (0, .88), "CC(=O)O": (.61, .44), "ClCCl": (.10, .05), "ClC(Cl)Cl": (.15, .02),
           "ClC(Cl)(Cl)Cl": (0, 0), "Cc1ccccc1": (0, .14), "CCOCC": (0, .45), "c1ccccc1": (0, .14)}
SOLUTE = {"Paracetamol": (1.04, .86), "Pyrene": (0, .28), "Caffeine": (.05, 1.28)}
# Caffeine: Merck Index, "1 g dissolves in ... mL", room temperature
CAFFEINE = {"CCO": 1000 / 66, "CC(C)=O": 1000 / 50, "ClC(Cl)Cl": 1000 / 5.5, "CCOCC": 1000 / 530, "c1ccccc1": 1000 / 100}

d = pd.read_csv(DATASET).set_index("smiles")
alcohols = ["CO", "CCO", "CCCO", "CCCCO", "CCCCCO", "CCCCCCCCO"]
K2 = np.median([d.dH[s] ** 2 * d.Vm[s] / (2 * SOLVENT[s][0] * SOLVENT[s][1]) for s in alcohols])


def estimate(solute, x, split):
    V, h = x.Vm.values, x[TARGETS].values.astype(float)
    a1, b1 = np.array([SOLVENT[s] for s in x.smiles]).T * np.sqrt(K2 / V)
    a2, b2 = np.array(SOLUTE[solute.name]) * np.sqrt(K2 / solute.V)
    hb = 2 * (a1 - a2) * (b1 - b2) if split else (h[:, 2] - solute.HSP[2]) ** 2
    T = x.T_C.mean() + 273.15
    chi = ALPHA * solute.V / 4 / R / T * (4 * (h[:, 0] - solute.HSP[0]) ** 2 + (h[:, 1] - solute.HSP[1]) ** 2 + hb)
    ln = np.linspace(-25, np.log(.95), 6000)[None]
    p = np.exp(ln)
    over = ln + (1 - solute.V / V)[:, None] * (1 - p) + chi[:, None] * (1 - p) ** 2 >= solute.ln_crystal(T)
    p = np.exp(ln[0, np.where(over.any(1), over.argmax(1), -1)])
    return p / (1 - p) * solute.M / solute.V * 1000


if __name__ == "__main__":
    m = measured_solubility().rename(columns={"solvent_smiles": "smiles"})
    c = pd.DataFrame({"smiles": list(CAFFEINE), "g_per_L": list(CAFFEINE.values()), "solute": "Caffeine", "T_C": 25.0})
    q = d.loc[c.smiles].reset_index()
    c["solvent"], c["Vm"] = q.name, q.Vm.fillna(89.0)
    c[TARGETS] = q[TARGETS]
    data = pd.concat([m, c], ignore_index=True)
    for s in (Solute("Paracetamol", "CC(=O)Nc1ccc(O)cc1", 170.4, 27.1, 99.8),
              Solute("Pyrene", "c1cc2ccc3cccc4ccc(c1)c2c34", 150.7, 17.36),
              Solute("Caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", 235.2, 21.9)):
        x = data[data.solute == s.name].reset_index(drop=True)
        t = x[["solvent", "g_per_L"]].assign(Hansen=estimate(s, x, False), split=estimate(s, x, True))
        flag = overestimated(s, x)
        for label, keep in (("all solvents", ~flag | flag), ("not flagged by the tool", ~flag)):
            if label != "all solvents" and not flag.any():
                continue
            for how in ("Hansen", "split"):
                e = np.log10(t[how] / t.g_per_L)[keep]
                print(f"{s.name:12s}{label:25s}{how:8s} n={keep.sum():2d}  typical error x{10 ** e.abs().mean():.1f}  "
                      f"worst x{10 ** e.abs().max():.0f}  rank correlation {spearmanr(t[how][keep], t.g_per_L[keep])[0]:.2f}")
        print(t.round(1).to_string(index=False), "\n")

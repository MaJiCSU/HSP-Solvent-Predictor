"""Test solubility estimates on BigSolDB: plain Hansen against dH split into donor and acceptor parts.
Run from the project folder:  .venv/bin/python scripts/test_split_bigsoldb.py      (first run: about 7 minutes)

Needs data/bigsoldb/BigSolDBv2.1.csv (see SOURCE.txt there). Uses solids measured near 25 C in at least 6 of the
solvents below. Few have melting data, so each solid gets one free constant for its crystal: this tests the
DIFFERENCES between solvents, not absolute solubility. "Fitted" versions are scored on solids left out of the fit.

Result (December 2026): the split is worse than plain Hansen, so the tool does not use it.
"""
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import joblib, numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import MolWt
from scipy.optimize import nnls
from sklearn.model_selection import GroupKFold
from hsp.data import DATASET, ROOT
from hsp.hbond import group_strengths, strengths
from hsp.model import DESCRIPTORS, TARGETS, _describe, physical_model
from hsp.pairs import ACCEPTOR, ALPHA, R

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.error")
FOLDER = ROOT / "data" / "bigsoldb"
CACHE = FOLDER / "descriptors.joblib"
# Solvents compared, with their Abraham (acidity A, basicity B)
SOLVENTS = """
CO CCO CCCO CCCCO CCCCCO CCCCCCO CCCCCCCO CCCCCCCCO CC(C)O CCC(C)O CC(C)CO CC(C)CCO CC(C)(C)O OCCO CC(O)CO
CC(C)=O CCC(C)=O CCCC(C)=O CC(=O)CC(C)C O=C1CCCCC1 O=C1CCCC1 COC(C)=O CCOC(C)=O CCCOC(C)=O CC(=O)OC(C)C
CCCCOC(C)=O CC(=O)OCC(C)C CCCCCOC(C)=O CCOC=O COC(=O)OC C1CCOC1 C1COCCO1 CCOCC COC(C)(C)C CC(C)OC(C)C CC#N
CN(C)C=O CC(=O)N(C)C CN1CCCC1=O CS(C)=O CC(=O)O O=CO CCC(=O)O COCCO CCOCCO CCCOCCO CCCCOCCO CCOCCOCCO ClCCl
ClC(Cl)Cl ClC(Cl)(Cl)Cl ClCCCl Clc1ccccc1 c1ccccc1 Cc1ccccc1 CCc1ccccc1 Cc1ccccc1C C1CCCCC1 CCCCCC CCCCCCC
CCCCCCCC
""".split()
AB = {s: strengths(s)[:2] for s in SOLVENTS}
has = lambda s, q: Chem.MolFromSmiles(s).HasSubstructMatch(q)


def usable(s):
    m = Chem.MolFromSmiles(s)
    return ("." not in s and Chem.GetFormalCharge(m) == 0 and MolWt(m) <= 500 and m.GetNumHeavyAtoms() >= 6
            and all(a.GetSymbol() in ("C", "N", "O", "S", "F", "Cl", "Br", "I") for a in m.GetAtoms()))


def load():
    """One solubility (median over sources, nearest 25 C) per solid and solvent."""
    b = pd.read_csv(FOLDER / "BigSolDBv2.1.csv", low_memory=False).rename(
        columns={"Solubility(mole_fraction)": "x", "Temperature_K": "T"})
    b = b[b["T"].between(293, 303) & (b.x > 1e-7) & (b.x < 0.5)]
    can = {s: Chem.MolToSmiles(m) for s in {*b.SMILES_Solute, *b.SMILES_Solvent} if (m := Chem.MolFromSmiles(s))}
    b["solute"], b["solvent"] = b.SMILES_Solute.map(can), b.SMILES_Solvent.map(can)
    listed = pd.read_csv(DATASET).set_index("smiles")
    b = b[b.solvent.isin(listed.index) & b.solute.notna() & (b.solvent != "O")]
    b = b[b.solute.map({s: usable(s) for s in b.solute.unique()})]
    b["dT"] = (b["T"] - 298.15).abs()
    b = b[b.dT <= b.groupby(["solute", "solvent", "Source"]).dT.transform("min") + 1e-6]
    b["lx"] = np.log(b.x)
    g = b.groupby(["solute", "solvent"]).agg(lx=("lx", "median")).reset_index()
    g = g[g.groupby("solute").solvent.transform("size") >= 7]
    d = joblib.load(CACHE) if CACHE.exists() else {}
    todo = sorted((s for s in g.solute.unique() if s not in d), key=len)
    for k in range(0, len(todo), 90):                       # saved in batches, so it can resume
        d.update(zip(todo[k:k + 90], joblib.Parallel(3)(joblib.delayed(_describe)(s) for s in todo[k:k + 90])))
        joblib.dump(d, CACHE)
        print(f"  descriptors {min(k + 90, len(todo))} of {len(todo)}", flush=True)
    g = g[g.solvent.isin(AB) & g.solute.map(lambda s: "error" not in d[s])]
    return g[g.groupby("solute").solvent.transform("size") >= 6].reset_index(drop=True), d, listed


if __name__ == "__main__":
    g, desc, listed = load()
    solids = list(g.solute.unique())
    model = physical_model()
    hsp, _, V2 = model.predict_raw(pd.DataFrame([desc[s] for s in solids]))
    hsp, V2 = pd.DataFrame(hsp, solids, TARGETS), pd.Series(V2, solids)
    for s in listed.index.intersection(solids):
        hsp.loc[s] = listed.loc[s, TARGETS].values.astype(float)
    cache = pd.read_csv(DESCRIPTORS).set_index("smiles")
    V1 = listed.Vm.fillna(pd.Series(model.volume.predict(cache.reindex(listed.index).fillna(0)), listed.index))
    v1, v2, x = V1[g.solvent].values, V2[g.solute].values, np.exp(g.lx.values)
    h1, h2 = listed.loc[g.solvent, TARGETS].values.astype(float), hsp.loc[g.solute].values
    phi = x * v2 / (x * v2 + (1 - x) * v1)
    alcohols = ["CO", "CCO", "CCCO", "CCCCO", "CCCCCO", "CCCCCCCCO"]
    K2 = np.median([listed.dH[s] ** 2 * listed.Vm[s] / 2 / np.prod(AB[s]) for s in alcohols])
    strength = {s: group_strengths(s) for s in solids}
    a1, b1 = (np.array([AB[s] for s in g.solvent]) * np.sqrt(K2 / v1)[:, None]).T
    a2, b2 = (np.array([strength[s] for s in g.solute]) * np.sqrt(K2 / v2)[:, None]).T

    # Flory-Huggins rearranged so that it is linear: y = crystal - chi (1 - phi)^2
    grp = g.groupby("solute").ngroup().values
    n = np.bincount(grp)
    centre = lambda v: v - (np.bincount(grp, v) / n)[grp]
    Y = centre(np.log(phi) + (1 - v2 / v1) * (1 - phi))
    f = -v2 / 4 / R / 298.15 * (1 - phi) ** 2
    X = {k: centre(f * v) for k, v in {
        "dD": 4 * (h1[:, 0] - h2[:, 0]) ** 2, "dP": (h1[:, 1] - h2[:, 1]) ** 2, "dH": (h1[:, 2] - h2[:, 2]) ** 2,
        "split dH": 2 * (a1 - a2) * (b1 - b2)}.items()}
    folds = list(GroupKFold(10, shuffle=True, random_state=0).split(Y, groups=grp))
    P = {"no difference between solvents": 0 * Y, "Hansen (the tool)": ALPHA * (X["dD"] + X["dP"] + X["dH"]),
         "split": ALPHA * (X["dD"] + X["dP"] + X["split dH"])}
    for name, cols in (("Hansen, weights fitted", ["dD", "dP", "dH"]), ("split, weights fitted", ["dD", "dP", "split dH"])):
        A, p = np.column_stack([X[c] for c in cols]), np.zeros_like(Y)
        for tr, te in folds:
            p[te] = A[te] @ nnls(A[tr], Y[tr])[0]
        P[name] = p
    for name, start in (("same order for every solid", 0), ("Hansen + a constant per solvent", 1)):
        p, base = np.zeros_like(Y), start * P["Hansen, weights fitted"]
        for tr, te in folds:
            p[te] = base[te] + g.solvent[te].map(pd.Series((Y - base)[tr]).groupby(g.solvent.values[tr]).mean()).fillna(0)
        P[name] = centre(p)

    per = lambda p: np.bincount(grp, abs(p - Y)) / n
    tool, rng, rows = per(P["Hansen (the tool)"]), np.random.default_rng(0), []
    print(f"{len(Y)} solubilities, {n.size} solids, {g.solvent.nunique()} solvents")
    for name, p in P.items():
        rank = pd.DataFrame({"p": p, "y": Y, "g": grp}).groupby("g").apply(lambda t: t.p.corr(t.y, method="spearman"))
        diff = per(p) - tool
        boot = [np.exp(diff[rng.integers(0, n.size, n.size)].mean()) for _ in range(1000)]
        rows.append({"method": name, "typical error x": np.exp(per(p).mean()), "within x3 %": 100 * (abs(p - Y) < np.log(3)).mean(),
                     "median rank corr": rank.median(), "error vs tool": np.exp(diff.mean()),
                     "95% CI": "{:.2f}-{:.2f}".format(*np.quantile(boot, [.025, .975])), "better than tool, % of solids": 100 * (diff < 0).mean()})
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    kinds = {"alcohols": g.solvent.map(lambda s: has(s, Chem.MolFromSmarts("[CX4][OX2H]"))).values,
             "chlorinated": g.solvent.str.contains("Cl").values,
             "DMSO, DMF, DMAc, NMP": g.solvent.isin(["CS(C)=O", "CN(C)C=O", "CC(=O)N(C)C", "CN1CCCC1=O"]).values,
             "hydrocarbons": g.solvent.map(lambda s: set(s) <= set("Cc1()")).values}
    print("\nTypical error by solvent type (median over- or underestimate in brackets)")
    print(pd.DataFrame({m: {k: f"x{np.exp(abs(P[m] - Y)[i].mean()):.1f} ({np.exp(np.median((P[m] - Y)[i])):.1f})" for k, i in kinds.items()}
                        for m in ("Hansen (the tool)", "split", "Hansen + a constant per solvent")}).to_string())
    print("\nThe tool's rule: solvents with no N or O, by number of O-H/N-H hydrogens in the solid")
    none = g.solvent.map(lambda s: not has(s, ACCEPTOR)).values
    donors = np.array([desc[s]["hbd"] for s in g.solute])
    e = P["Hansen (the tool)"] - Y
    for lo, hi in ((0, 0), (1, 1), (2, 99)):
        i = none & (donors >= lo) & (donors <= hi)
        print(f"  {lo if lo == hi else '2+'}: {np.unique(grp[i]).size} solids, median estimate x{np.exp(np.median(e[i])):.1f} the measured value, "
              f"more than x10 too high in {100 * (e[i] > np.log(10)).mean():.0f}%")

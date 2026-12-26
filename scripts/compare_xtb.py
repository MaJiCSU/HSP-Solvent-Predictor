"""Do quantum (GFN2-xTB) dipoles beat the RDKit/MMFF ones for dP?  Needs: pip install tblite
Run from the project folder:  python scripts/compare_xtb.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import joblib, numpy as np, pandas as pd
from hsp.data import ROOT
from hsp.descriptors import conformers, parse
from hsp.evaluate import cross_validate
from hsp.model import load_training
from sklearn.metrics import mean_absolute_error, r2_score

CACHE = ROOT / "data" / "xtb_moments.csv"
BOHR, AU_DEBYE = 0.529177, 2.541746


def moments(smiles):
    from tblite.interface import Calculator
    mol, ids, w = conformers(parse(smiles), n=5)
    x = mol.GetConformer(ids[int(np.argmax(w))]).GetPositions()
    m = np.array([a.GetMass() for a in mol.GetAtoms()])
    x = x - m @ x / m.sum()
    calc = Calculator("GFN2-xTB", np.array([a.GetAtomicNum() for a in mol.GetAtoms()]), x / BOHR)
    calc.set("verbosity", 0)
    r = calc.singlepoint()
    xx, xy, yy, xz, yz, zz = r.get("quadrupole")
    q2 = xx**2 + yy**2 + zz**2 + 2 * (xy**2 + xz**2 + yz**2)
    return dict(smiles=smiles, dipole=np.linalg.norm(r.get("dipole")) * AU_DEBYE,
                quadrupole=np.sqrt(q2 * 2 / 3) * AU_DEBYE * BOHR)


if __name__ == "__main__":
    df, raw = load_training()
    if not CACHE.exists():
        pd.DataFrame(joblib.Parallel(3)(joblib.delayed(moments)(s) for s in df.smiles)).to_csv(CACHE, index=False)
    x = pd.read_csv(CACHE).set_index("smiles").loc[df.smiles].reset_index()
    print("MMFF vs xTB dipole correlation: %.2f" % np.corrcoef(raw.dipole, x.dipole)[0, 1])
    y = df.dP
    for label, r in (("MMFF", raw), ("xTB", raw.assign(dipole=x.dipole, quadrupole=x.quadrupole))):
        P = cross_validate(df, r)
        for m in ("one descriptor", "ensemble"):
            print(label, m, *(f"{s}: R2 {r2_score(y, P[s, m, 1]):.2f} MAE {mean_absolute_error(y, P[s, m, 1]):.2f}"
                              for s in ("random", "cluster")), sep="  ")

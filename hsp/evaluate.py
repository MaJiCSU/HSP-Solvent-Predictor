"""The physical equations against machine learning, cross-validated.  Run with:  python -m hsp.evaluate

"random"  : a molecule is predicted from all others (stereoisomers kept together)
"cluster" : whole families of similar molecules are held out; closer to a genuinely
            new structure. The molar volume is also predicted, never looked up.
"""
import warnings

import joblib
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from .descriptors import features
from .ml import gp, svr, trees
from .model import load_training
from .physics import TARGETS, PhysicalModel, VolumeModel

SIMPLE = [["refractivity/V"], ["dipole/V"], ["hbd", "hba"]]


def fingerprints(smiles):
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    return [g.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]


def families(fps, cutoff=0.6):
    dist = [1 - s for i in range(1, len(fps)) for s in DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])]
    groups = np.zeros(len(fps), int)
    for n, members in enumerate(Butina.ClusterData(dist, len(fps), cutoff, isDistData=True)):
        groups[list(members)] = n
    return groups


def splits(df, fps, folds=6):
    skeleton = df.inchikey.str[:14].astype("category").cat.codes.values
    for name, groups in (("random", skeleton), ("cluster", families(fps))):
        for tr, te in GroupKFold(folds, shuffle=True, random_state=1).split(groups, groups=groups):
            yield name, tr, te


def _fold(name, tr, te, raw, V, Y, bits):
    warnings.filterwarnings("ignore")
    v = VolumeModel().fit(raw.iloc[tr], V[tr]).predict(raw)
    F = features(raw, v)
    X = F.values
    out = {("volume", 0): v[te]}
    physics = PhysicalModel().fit(raw.iloc[tr], V[tr], Y[tr]).predict_raw(raw.iloc[te])[0]
    for t in range(3):
        y = Y[tr, t]
        out["physics", t] = physics[:, t]
        fit = lambda m, X: m.fit(X[tr], y).predict(X[te])
        out["mean", t] = np.full(len(te), y.mean())
        out["one descriptor", t] = fit(LinearRegression(), F[SIMPLE[t]].values)
        out["fingerprint svr", t] = fit(SVR(C=10, epsilon=0.3), bits)
        out["ridge", t] = fit(make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 15))), X)
        parts = [fit(m(), X) for m in (svr, gp, trees)]
        out["svr", t], out["gp", t], out["trees", t] = parts
        out["ensemble", t] = np.mean(parts, axis=0)
    return name, te, out


def cross_validate(df, raw, jobs=3):
    fps = fingerprints(df.smiles)
    bits = np.array([list(f) for f in fps], float)
    Y, V = df[TARGETS].values, df.Vm.values
    P = {}
    for name, te, out in joblib.Parallel(jobs)(
            joblib.delayed(_fold)(*s, raw, V, Y, bits) for s in splits(df, fps)):
        for k, p in out.items():
            P.setdefault((name, *k), np.full(len(df), np.nan))[te] = p
    return P


def report(df, P):
    Y, V = df[TARGETS].values, df.Vm.values
    ok = np.isfinite(V)
    for name in ("random", "cluster"):
        v = P[name, "volume", 0]
        print(f"\n{name} hold-out    molar volume: R2 {r2_score(V[ok], v[ok]):.3f}, "
              f"mean error {mean_absolute_error(V[ok], v[ok]):.1f} cm3/mol")
        print(f"{'':18s}" + "".join(f"{t + ' R2':>8s}{'MAE':>6s}" for t in TARGETS))
        for m in ["mean", "physics", "one descriptor", "fingerprint svr", "ridge", "svr", "gp", "trees", "ensemble"]:
            print(f"{m:18s}" + "".join(
                f"{r2_score(Y[:, t], P[name, m, t]):8.2f}{mean_absolute_error(Y[:, t], P[name, m, t]):6.2f}"
                for t in range(3)))


if __name__ == "__main__":
    df, raw = load_training()
    P = cross_validate(df, raw)
    report(df, P)
    print("\nLargest errors of the physical equations (cluster hold-out)")
    for t, name in enumerate(TARGETS):
        e = P["cluster", "physics", t] - df[name]
        for i in e.abs().sort_values(ascending=False).index[:8]:
            print(f"  {name} {df.name[i][:34]:34s} {df.smiles[i][:36]:36s} listed {df[name][i]:5.1f}  error {e[i]:+.1f}")

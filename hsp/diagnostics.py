"""Calculations behind HSP_model_tests.ipynb: repeated cross-validation, SD calibration,
learning curve, y-scrambling and descriptor importance. Everything is out-of-sample."""
import warnings

import joblib
import numpy as np
import pandas as pd
from rdkit import DataStructs
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

from .descriptors import features
from .evaluate import families, fingerprints
from .ml import HSPModel
from .physics import TARGETS

DESCRIPTOR_GROUPS = {
    "refractivity per volume": ["refractivity/V", "refractivity/ASA"],
    "rings and aromaticity": ["rings/V", "aromatic_frac"],
    "halogens and sulfur": ["fluorine/V", "heavy_hal_S/V"],
    "size, shape, packing": ["logV", "packing", "ch3/V", "silicon/V"],
    "dipole": ["dipole/V", "dipole/sqrtV"],
    "quadrupole, bond dipoles": ["quadrupole/V", "local_dipole/sqrtV"],
    "push-pull": ["push_pull"],
    "polar area and groups": ["tpsa/V", "nitrile", "nitro", "amide"],
    "H-bond donors": ["hbd", "oh_alcohol", "oh_phenol", "oh_acid", "nh_amine", "nh_amide", "sh"],
    "H-bond acceptors": ["hba", "o_carbonyl", "o_ether", "o_ester", "o_strong", "n_basic", "n_aromatic"],
    "donor-acceptor pairing": ["hb_pairing"],
}


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def score(y, p):
    return {"R2": r2_score(y, p), "RMSE": rmse(y, p), "MAE": mean_absolute_error(y, p)}


def _groups(df, fps):
    return {"random": df.inchikey.str[:14].astype("category").cat.codes.values, "cluster": families(fps)}


def _folds(groups, seed, k=6):
    return list(GroupKFold(k, shuffle=True, random_state=seed).split(groups, groups=groups))


def _fit(df, raw, tr):
    return HSPModel().fit(df.iloc[tr].reset_index(drop=True), raw.iloc[tr].reset_index(drop=True))


def _cv_fold(df, raw, split, seed, fold, tr, te):
    warnings.filterwarnings("ignore")
    m = _fit(df, raw, tr)
    mean, sd, _ = m.predict_raw(raw.iloc[te])
    fitted = m.predict_raw(raw.iloc[tr])[0]
    Y = df[TARGETS].values
    rows = [dict(split=split, repeat=seed, fold=fold, i=i, target=t, listed=Y[i, k], predicted=mean[n, k], raw_sd=sd[n, k])
            for n, i in enumerate(te) for k, t in enumerate(TARGETS)]
    train = [dict(split=split, repeat=seed, fold=fold, target=t, **score(Y[tr, k], fitted[:, k])) for k, t in enumerate(TARGETS)]
    return rows, train


def repeated_cv(df, raw, repeats=4, jobs=3):
    """-> (every held-out prediction, training-set scores), one row per molecule/repeat/target."""
    groups = _groups(df, fingerprints(df.smiles))
    out = joblib.Parallel(jobs)(joblib.delayed(_cv_fold)(df, raw, s, seed, f, tr, te)
                                for s, g in groups.items() for seed in range(repeats)
                                for f, (tr, te) in enumerate(_folds(g, seed)))
    p = pd.DataFrame([r for rows, _ in out for r in rows])
    # Error-bar scale for each fold comes from the *other* folds, so coverage is a fair test.
    p["sd"] = 0.0
    p["z"] = (p.predicted - p.listed) / p.raw_sd
    for _, g in p.groupby(["split", "repeat", "target"]):
        for f in g.fold.unique():
            scale = np.quantile(g.z[g.fold != f].abs(), 0.68)
            p.loc[g.index[g.fold == f], "sd"] = g.raw_sd[g.fold == f] * scale
    p["z"] = (p.predicted - p.listed) / p.sd
    return p, pd.DataFrame([r for _, t in out for r in t])


def _curve_fold(df, raw, frac, tr, te, seed):
    warnings.filterwarnings("ignore")
    sub = np.random.default_rng(seed).permutation(tr)[: int(frac * len(tr))]
    m = _fit(df, raw, sub)
    a, b = m.predict_raw(raw.iloc[sub])[0], m.predict_raw(raw.iloc[te])[0]
    Y = df[TARGETS].values
    return [dict(n=len(sub), fraction=frac, target=t, train=rmse(Y[sub, k], a[:, k]), test=rmse(Y[te, k], b[:, k]))
            for k, t in enumerate(TARGETS)]


def learning_curve(df, raw, fractions=(0.15, 0.3, 0.5, 0.75, 1.0), jobs=3):
    folds = _folds(_groups(df, fingerprints(df.smiles))["cluster"], 0)
    out = joblib.Parallel(jobs)(joblib.delayed(_curve_fold)(df, raw, f, tr, te, s)
                                for f in fractions for s, (tr, te) in enumerate(folds))
    return pd.DataFrame([r for rows in out for r in rows])


def _scramble(df, raw, seed, folds):
    warnings.filterwarnings("ignore")
    d = df.copy()
    d[TARGETS] = df[TARGETS].values[np.random.default_rng(seed).permutation(len(df))]
    P = np.zeros((len(df), 3))
    for tr, te in folds:
        P[te] = _fit(d, raw, tr).predict_raw(raw.iloc[te])[0]
    return [dict(run=seed, target=t, R2=r2_score(d[t], P[:, k])) for k, t in enumerate(TARGETS)]


def y_scramble(df, raw, runs=6, jobs=3):
    """R2 after shuffling the listed values between molecules. Should be about zero."""
    folds = _folds(_groups(df, fingerprints(df.smiles))["cluster"], 0)
    out = joblib.Parallel(jobs)(joblib.delayed(_scramble)(df, raw, s, folds) for s in range(runs))
    return pd.DataFrame([r for rows in out for r in rows])


def _importance_fold(df, raw, tr, te, seed, repeats=5):
    warnings.filterwarnings("ignore")
    m, rng = _fit(df, raw, tr), np.random.default_rng(seed)
    X = features(raw.iloc[te], m.volume.predict(raw.iloc[te]))
    Y = df[TARGETS].values[te]
    predict = lambda A, k: np.mean([p.predict(A) for p in m.parts[k]], axis=0)
    rows = []
    for k, t in enumerate(TARGETS):
        base = rmse(Y[:, k], predict(X.values, k))
        for name, cols in DESCRIPTOR_GROUPS.items():
            where = [X.columns.get_loc(c) for c in cols]
            for _ in range(repeats):
                A = X.values.copy()
                A[:, where] = A[rng.permutation(len(A))][:, where]
                rows.append(dict(target=t, group=name, fold=seed, increase=rmse(Y[:, k], predict(A, k)) - base))
    return rows


def importance(df, raw, jobs=3):
    """Rise in held-out RMSE when a group of related descriptors is shuffled."""
    folds = _folds(_groups(df, fingerprints(df.smiles))["cluster"], 0)
    out = joblib.Parallel(jobs)(joblib.delayed(_importance_fold)(df, raw, tr, te, s) for s, (tr, te) in enumerate(folds))
    d = pd.DataFrame([r for rows in out for r in rows])
    return d.groupby(["target", "group", "fold"], as_index=False).increase.mean()


def nearest_similarity(df, repeat=0):
    """Tanimoto similarity of each molecule to its closest training molecule (cluster hold-out)."""
    fps = fingerprints(df.smiles)
    s = np.zeros(len(df))
    for tr, te in _folds(families(fps), repeat):
        for i in te:
            s[i] = max(DataStructs.BulkTanimotoSimilarity(fps[i], [fps[j] for j in tr]))
    return s


def push_pull_test(df, raw, jobs=3):
    """Held-out dP errors (listed - predicted) with and without the push-pull descriptor, by kind of molecule."""
    from rdkit import Chem
    acceptor = Chem.MolFromSmarts("c-[$([CX3;!$(C[O,N,S])]=O),$([CX2]#N),$([NX3+](=O)[O-])]")
    has = np.array([Chem.MolFromSmiles(s).HasSubstructMatch(acceptor) for s in df.smiles])
    pp = raw.push_pull.values > 0
    kind = np.where(pp, "push-pull", np.where(has, "aryl acceptor, no push-pull", "all others"))
    folds = _folds(_groups(df, fingerprints(df.smiles))["cluster"], 1)
    out = []
    for label, r in (("without descriptor", raw.assign(push_pull=0)), ("with descriptor", raw)):
        res = joblib.Parallel(jobs)(joblib.delayed(_cv_fold)(df, r, "cluster", 1, f, tr, te) for f, (tr, te) in enumerate(folds))
        d = pd.DataFrame([x for rows, _ in res for x in rows])
        d = d[d.target == "dP"].assign(model=label)
        out.append(d.assign(kind=kind[d.i], compound=df.name.values[d.i], error=d.listed - d.predicted))
    return pd.concat(out, ignore_index=True)[["model", "kind", "compound", "listed", "predicted", "error"]]

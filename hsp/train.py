"""Fit the constants of the physical equations:  python -m hsp.train
Always uses the published table (data/hsp_dataset.csv), so anyone can reproduce data/hsp_constants.json."""
import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

from .evaluate import families, fingerprints
from .model import CONSTANTS, load_training
from .physics import TARGETS, TERMS, PhysicalModel, fit_constants

# On 862 compounds from another list, never used in the fit, errors were 1.3-1.5 times the held-out ones.
# The error bars allow for that, so that about 68% of genuinely new compounds fall inside.
OUTSIDE = 1.4


def held_out(raw, V, Y, groups, folds=6):
    """Predictions for whole molecule families left out of the fit (volumes included)."""
    P = np.zeros_like(Y)
    for tr, te in GroupKFold(folds, shuffle=True, random_state=1).split(Y, groups=groups):
        P[te] = PhysicalModel().fit(raw.iloc[tr], V[tr], Y[tr]).predict_raw(raw.iloc[te])[0]
    return P


def train(repeats=100):
    df, raw = load_training(public=True)
    V, Y = df.Vm.values.astype(float), df[TARGETS].values.astype(float)
    groups = families(fingerprints(df.smiles))
    P = held_out(raw, V, Y, groups)
    model = PhysicalModel().fit(raw, V, Y)
    model.error = OUTSIDE * np.quantile(np.abs(P - Y), 0.68, axis=0)
    model.accuracy = {t: {"R2": round(r2_score(Y[:, i], P[:, i]), 2), "mean_error": round(float(np.abs(P - Y)[:, i].mean()), 2)}
                      for i, t in enumerate(TARGETS)}
    # SD of the constants: refit with whole molecule families resampled
    v, rng, members = model.volume.predict(raw), np.random.default_rng(0), [np.flatnonzero(groups == g) for g in np.unique(groups)]
    draws = [np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))]) for _ in range(repeats)]
    for i, t in enumerate(TARGETS):
        model.sd[t] = np.std([fit_constants(t, raw.iloc[d], v[d], Y[d, i]) for d in draws], axis=0)
    model.save(CONSTANTS, f"Fitted to {len(df)} compounds in data/hsp_dataset.csv by python -m hsp.train; accuracy is on held-out molecule families")
    print(f"Constants fitted to {len(df)} compounds -> {CONSTANTS.name}")
    for t in TARGETS:
        print(f"{t}: held-out R2 {model.accuracy[t]['R2']}, mean error {model.accuracy[t]['mean_error']}")
        for (k, _, m, u, _), c, s in zip(TERMS[t], model.constants[t], model.sd[t]):
            print(f"    {k:11s} {c:8.3g} +- {s:<7.2g} {u:24s} {m}")
    return model


if __name__ == "__main__":
    train()

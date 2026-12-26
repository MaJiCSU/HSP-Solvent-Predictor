"""Predict HSP with the physical equations in physics.py.  Refit their constants with:  python -m hsp.train"""

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from .data import ACTIVE, DATASET, PUBLIC, suspects
from .descriptors import parse, raw_descriptors
from .hbond import donor_hydrogens, strengths
from .physics import TARGETS, PhysicalModel, VolumeModel

DESCRIPTORS = ACTIVE / "descriptors.csv"
CONSTANTS = PUBLIC / "hsp_constants.json"
# Water's HSP describe bulk water's network and not one molecule: it distorts the fit.
EXCLUDE = {"O"}


def _describe(smiles):
    try:
        return raw_descriptors(smiles)
    except ValueError as e:
        return {"error": str(e)}


def load_training(jobs=3, public=False):
    """Clean dataset and its raw descriptors (cached; only new molecules are computed).
    public: the published table, even if a larger one is present in data/local."""
    folder = PUBLIC if public else ACTIVE
    DESCRIPTORS = folder / "descriptors.csv"
    df = pd.read_csv(folder / "hsp_dataset.csv")
    df = df[~df.smiles.isin(EXCLUDE)].reset_index(drop=True)
    cache = pd.read_csv(DESCRIPTORS) if DESCRIPTORS.exists() else pd.DataFrame({"smiles": []})
    todo = [s for s in df.smiles if s not in set(cache.smiles)]
    if todo:
        for k in range(0, len(todo), 150):           # saved in batches, so it can resume
            part = todo[k:k + 150]
            new = pd.DataFrame(joblib.Parallel(jobs)(joblib.delayed(_describe)(s) for s in part))
            new.insert(0, "smiles", part)
            cache = pd.concat([cache, new], ignore_index=True) if len(cache) else new
            cache.to_csv(DESCRIPTORS, index=False)
            print(f"  descriptors: {k + len(part)} of {len(todo)} new molecules", flush=True)
    if "error" in cache:
        failed = cache.smiles[cache.error.notna()]
        df = df[~df.smiles.isin(failed)].reset_index(drop=True)
        cache = cache.drop(columns="error")
    if "xh_other" not in cache:
        raise RuntimeError(f"{DESCRIPTORS.name} is out of date: delete it and run again")
    raw = cache.set_index("smiles").loc[df.smiles].reset_index()
    return df, raw


@lru_cache(1)
def physical_model():
    return PhysicalModel.load(CONSTANTS)


@lru_cache(1)
def _known():
    return pd.read_csv(DATASET).drop_duplicates("inchikey").set_index("inchikey")


def predict_hsp(smiles, compare_ml=False):
    """Predict HSP for one SMILES or a list of SMILES.  Returns a DataFrame.

    dD, dP, dH and Vm are always *predictions*, from the equations in hsp/physics.py; *_err is their typical error.
    compare_ml adds the machine-learning values (dD_ml...), to flag where physics may be missing. If the compound is in the dataset its
    listed values are given too (listed_*); prefer those. `note` flags problems.

    dH cannot tell donors from acceptors, so hydrogen bonding is also given separately:
    donor_H = number of O-H and N-H hydrogens, A = donor strength, B = acceptor strength (Abraham scales),
    AB_from = 'table' (published), 'unchecked' or 'groups' (estimated from the groups present). See hsp/hbond.py.
    """
    from rdkit import Chem
    model = physical_model()
    smiles = [smiles] if isinstance(smiles, str) else list(smiles)
    rows = []
    for s in smiles:
        row, notes = {"smiles": s}, []
        try:
            s = Chem.MolToSmiles(parse(s))     # same result however the SMILES is written
            d = raw_descriptors(s)
        except ValueError as e:
            rows.append({**row, "note": str(e)})
            continue
        mean, sd, V = model.predict_raw(pd.DataFrame([d]))
        for i, t in enumerate(TARGETS):
            row[t], row[t + "_err"] = round(mean[0, i], 1), round(sd[0, i], 1)
        row["Vm"] = round(V[0], 1)
        a, b, origin = strengths(s)
        row.update(donor_H=donor_hydrogens(s), A=round(a, 2), B=round(b, 2), AB_from=origin)
        if compare_ml:
            from .ml import load_ml
            other = load_ml().predict_raw(pd.DataFrame([d]))[0][0]
            row.update({t + "_ml": round(v, 1) for t, v in zip(TARGETS, other)})
            gap = [t for t, v, e, p in zip(TARGETS, other, model.error, mean[0]) if abs(v - p) > 2 * e]
            if gap:
                notes.append("physics and machine learning disagree on " + ", ".join(gap))
        key = Chem.MolToInchiKey(Chem.MolFromSmiles(s))
        if key in _known().index:
            k = _known().loc[key]
            row.update(listed_name=k["name"], **{"listed_" + t: k[t] for t in TARGETS})
        new = [c[2:] for c in d if c.startswith("n_") and (c[2:3].isupper() or c == "n_other")
               and d[c] and c not in model.elements]
        if key[:14] in set(suspects().inchikey.str[:14]):
            notes.append("listed values set aside as doubtful, see data/suspect_compounds.csv")
        if new:
            notes.append("element(s) absent from training data: " + ", ".join(new))
        if V[0] > model.max_volume:
            notes.append("larger than any training compound")
        if s in EXCLUDE:
            notes.append("water is not described by this model; use the listed values")
        row["note"] = "; ".join(notes)
        rows.append(row)
    return pd.DataFrame(rows)


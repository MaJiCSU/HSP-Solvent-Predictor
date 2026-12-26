"""Rank solvents and solvent blends for a molecule by Hansen distance.

    Ra^2 = 4(dD1-dD2)^2 + (dP1-dP2)^2 + (dH1-dH2)^2

Small Ra = like dissolves like. If the solute's interaction radius R0 is known,
RED = Ra/R0 < 1 predicts dissolution. Without R0, Ra only ranks the candidates.
A blend's HSP is the volume-fraction average of its components.
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from .data import DATASET, ROOT
from .model import TARGETS, predict_hsp

COMMON = ROOT / "data" / "common_solvents.csv"
RT = 2479.0                         # J/mol at 298 K
SCALE = np.array([2.0, 1.0, 1.0])   # Hansen's factor 4 on dD^2
CHI_LIMIT = 2.0                     # critical chi for two small molecules of equal size
# solids at room temperature, gases, or too reactive to use as a solvent
UNSUITABLE = {Chem.CanonSmiles(s) for s in (
    "OC(=O)c1ccccc1 c1ccc(-c2ccccc2)cc1 c1ccc2ccccc2c1 Oc1cccc(O)c1 Oc1ccccc1 CS(C)(=O)=O "
    "CCCCCCCCCCCCCCCCCC(=O)O O=C1CCC(=O)O1 FC(F)(F)Br FC(F)Cl CCl FC(F)(Cl)Cl FC(Cl)Cl CC=O "
    "CC(=O)Cl CCOC(=O)Cl CCOS(=O)(=O)OCC CC(=O)OC(C)=O CN(C)N ClCC1CO1").split()}


def _solid(comment):
    c = str(comment).lower()
    return "solid" in c or c.startswith("melt")


def load_solvents(source="common"):
    """'common' (about 60 everyday solvents), 'all' (every listed solvent), or a CSV of your own.

    Your CSV needs a 'smiles', 'cas' or 'name' column. Known compounds take their listed
    values, others are predicted from SMILES. Columns dD, dP, dH, bp_C override if present.
    """
    data = pd.read_csv(DATASET)
    if source == "all":
        # Compounds known only from the Abbott table have no volume, boiling point or physical state,
        # and many are solids or gases, so they are not offered as solvents.
        s = data[data.Vm.notna() & ~data.smiles.isin(UNSUITABLE | {"O"}) & ~data.comment.map(_solid)]
        return s.assign(predicted=False).reset_index(drop=True)
    path = COMMON if source == "common" else Path(source)
    mine = pd.read_csv(path)
    mine.columns = [{"dd": "dD", "dp": "dP", "dh": "dH", "bp_c": "bp_C"}.get(c.strip().lower(), c.strip().lower())
                    for c in mine.columns]
    if not {"smiles", "cas", "name"} & set(mine):
        raise ValueError(f"{path} needs a 'smiles', 'cas' or 'name' column")
    keys = {"inchikey": data.inchikey, "cas": data.cas, "name": data.name.str.lower()}
    rows, unknown = [], []
    for r in mine.to_dict("records"):
        r = {k: v for k, v in r.items() if not pd.isna(v)}
        look = {"cas": str(r.get("cas", "")).strip(), "name": str(r.get("name", "")).strip().lower()}
        if "smiles" in r:
            mol = Chem.MolFromSmiles(str(r["smiles"]))
            look = {"inchikey": Chem.MolToInchiKey(mol) if mol else ""}
        hit = next((data[keys[k] == v] for k, v in look.items() if v and (keys[k] == v).any()), None)
        if hit is not None:
            rows.append({**hit.iloc[0].to_dict(), "predicted": False, **{k: v for k, v in r.items() if k != "smiles"}})
        elif all(t in r for t in TARGETS):
            rows.append({"name": r.get("smiles"), "predicted": False, **r})
        elif "smiles" in r and pd.notna((p := predict_hsp(r["smiles"]).iloc[0]).get("dD")):
            rows.append({"name": r["smiles"], **{t: p[t] for t in TARGETS}, "Vm": p.Vm, "predicted": True, **r})
        else:
            unknown.append(str(r.get("name") or r.get("smiles") or r.get("cas")))
    if unknown:
        print("Not recognised, left out: " + ", ".join(unknown))
    if not rows:
        raise ValueError(f"No usable solvents in {path}")
    out = pd.DataFrame(rows).reindex(columns=[*data.columns, "predicted"])
    out["Vm"] = out.Vm.fillna(100.0)
    return out.drop_duplicates("name").reset_index(drop=True)


def filter_solvents(s, bp_min=None, bp_max=None, max_cost=None, no_halogens=False,
                    low_hazard=False, exclude=()):
    """Compounds with no value for a property you filter on are removed."""
    keep = pd.Series(True, index=s.index)
    if bp_min is not None:
        keep &= s.bp_C >= bp_min
    if bp_max is not None:
        keep &= s.bp_C <= bp_max
    if max_cost is not None:
        keep &= s.cost_eur_ml <= max_cost
    if no_halogens:
        halogen = Chem.MolFromSmarts("[F,Cl,Br,I]")
        keep &= ~s.smiles.map(lambda x: isinstance(x, str) and Chem.MolFromSmiles(x).HasSubstructMatch(halogen))
    if low_hazard:
        keep &= s.hazard_factor == 0
    keep &= ~s.name.str.lower().isin([e.strip().lower() for e in exclude])
    return s[keep].reset_index(drop=True)


def target(solute):
    """HSP and error bars of the solute: a SMILES, or explicit (dD, dP, dH)."""
    if not isinstance(solute, str):
        hsp = np.asarray(solute, float)
        if hsp.shape != (3,):
            raise ValueError("Give a SMILES, or three numbers dD, dP, dH")
        return hsp, np.zeros(3), "values you supplied"
    p = predict_hsp(solute).iloc[0]
    if pd.isna(p.get("dD")):
        raise ValueError(p.note)
    if isinstance(p.get("listed_name"), str):
        return p[["listed_" + t for t in TARGETS]].values.astype(float), np.zeros(3), f"listed values, {p.listed_name}"
    return p[TARGETS].values.astype(float), p[[t + "_err" for t in TARGETS]].values.astype(float), "predicted"


def distance(a, b):
    return np.sqrt((((np.asarray(a) - np.asarray(b)) * SCALE) ** 2).sum(-1))


def mixing_chi(hsp1, v1, hsp2, v2):
    """Estimated interaction parameter of two solvents; above 2 they are likely to separate."""
    return (v1 + v2) / 2 * distance(hsp1, hsp2) ** 2 / 4 / RT


def _draws(hsp, err, n=400):
    return np.maximum(hsp + np.random.default_rng(0).normal(size=(n, 3)) * err, 0)


def rank_solvents(solute, solvents="common", r0=None, top=10, sort="Ra", **filters):
    """Best single solvents. `chance_%`: how often the solvent has RED < 1 (R0 given) or is
    in the top 10 (no R0) when the solute's HSP vary within their error bars.
    `chi` = Vm*Ra^2/(4RT) also counts solvent size (small molecules dissolve things better
    at equal Ra); use sort="chi" to rank by it."""
    hsp, err, _ = target(solute)
    s = filter_solvents(load_solvents(solvents) if isinstance(solvents, str) else solvents, **filters)
    if s.empty:
        return s
    X = s[TARGETS].values.astype(float)
    s = s.assign(Ra=distance(X, hsp))
    s["chi"] = s.Vm * s.Ra ** 2 / 4 / RT
    Ra = distance(X[None], _draws(hsp, err)[:, None])
    if r0:
        s["RED"] = s.Ra / r0
    if r0 and err.any():
        s["chance_%"] = (Ra < r0).mean(0) * 100
    elif err.any():
        s["chance_%"] = (Ra.argsort(1).argsort(1) < 10).mean(0) * 100
    cols = ["name", "smiles", "Ra", "chi", *[c for c in ("RED", "chance_%") if c in s], *TARGETS, "bp_C", "hazard_factor",
            "cost_eur_ml", "predicted"]
    return s.sort_values(sort)[cols].head(top).round(2).reset_index(drop=True)


def rank_blends(solute, solvents="common", components=2, r0=None, top=10, step=10,
                chi_limit=CHI_LIMIT, max_repeats=3, **filters):
    """Best blends of 2 (or 2 and 3) solvents, composition in volume %.

    Pairs whose estimated chi exceeds `chi_limit` are left out as likely to separate.
    Blends within 0.5 in Ra are treated as equal (the data are no better than that) and
    ordered by fewer components, then hazard, then cost. `max_repeats` limits how often one
    solvent appears. A solvent is only added if it brings the blend at least 0.5 closer.
    """
    if components not in (2, 3):
        raise ValueError("components must be 2 or 3")
    hsp, err, _ = target(solute)
    s = filter_solvents(load_solvents(solvents) if isinstance(solvents, str) else solvents, **filters)
    X, V = s[TARGETS].values.astype(float), s.Vm.values.astype(float)
    n = len(s)
    if n < 2:
        return pd.DataFrame()
    miscible = mixing_chi(X[:, None], V[:, None], X[None], V[None]) <= chi_limit
    grid = np.arange(step, 100, step) / 100
    I, J = np.triu_indices(n, 1)
    ok = miscible[I, J]
    found = _best_fractions(X, hsp, np.stack([I[ok], J[ok]], 1), np.stack([grid, 1 - grid], 1))
    if components == 3 and n > 2:
        pool = range(n)
        if n > 60:      # keep the solvents that matter: the nearest ones and the best pair partners
            order = [i for ids, *_ in sorted(found, key=lambda f: f[2]) for i in ids]
            pool = sorted(set(np.argsort(distance(X, hsp))[:20]) | set(list(dict.fromkeys(order))[:40]))
        trios = np.array([t for t in combinations(pool, 3)
                          if miscible[t[0], t[1]] and miscible[t[0], t[2]] and miscible[t[1], t[2]]])
        g = np.array([(a, b, 1 - a - b) for a in grid for b in grid if a + b < 1 - 1e-9])
        if len(trios):
            found += _best_fractions(X, hsp, trios, g)
    # Every added solvent must earn its place: at least 0.5 closer than any simpler version.
    alone = distance(X, hsp)
    pair = {tuple(ids): Ra for ids, _, Ra in found if len(ids) == 2}
    simpler = lambda ids: min([*alone[ids], *(pair.get(c, np.inf) for c in combinations(ids, 2) if len(ids) == 3)])
    found = [f for f in found if f[2] <= simpler(f[0]) - 0.5]
    hazard = s.hazard_factor.fillna(9).values
    cost = s.cost_eur_ml.fillna(s.cost_eur_ml.max()).fillna(0).values
    found.sort(key=lambda f: (int(f[2] / 0.5), len(f[0]), hazard[f[0]].max(), f[1] @ cost[f[0]]))
    used, rows, draws = np.zeros(n, int), [], _draws(hsp, err)
    for ids, frac, Ra in found:
        if (used[ids] >= max_repeats).any():
            continue
        used[ids] += 1
        o = np.argsort(-frac, kind="stable")
        ids, frac = ids[o], frac[o]
        mix = frac @ X[ids]
        row = {"blend": " + ".join(f"{f * 100:.0f}% {s.name[i]}" for i, f in zip(ids, frac)), "Ra": Ra}
        if r0:
            row["RED"] = Ra / r0
        if r0 and err.any():
            row["chance_%"] = (distance(mix, draws) < r0).mean() * 100
        row.update(best_component_Ra=distance(X[ids], hsp).min(), **dict(zip(TARGETS, mix)),
                   bp_C=" / ".join("?" if np.isnan(b) else f"{b:.0f}" for b in s.bp_C.values[ids].astype(float)),
                   hazard_factor=np.nan if s.hazard_factor.isna()[ids].any() else hazard[ids].max())
        rows.append(row)
        if len(rows) == top:
            break
    return pd.DataFrame(rows).round(2)


def _best_fractions(X, hsp, members, grid):
    """Best composition for each set of members -> list of (indices, fractions, Ra)."""
    if not len(members):
        return []
    best, where = np.full(len(members), np.inf), np.zeros(len(members), int)
    for k, g in enumerate(grid):
        Ra = distance(np.einsum("c,mcd->md", g, X[members]), hsp)
        better = Ra < best - 1e-9
        best[better], where[better] = Ra[better], k
    return [(m, grid[w], r) for m, w, r in zip(members, where, best)]

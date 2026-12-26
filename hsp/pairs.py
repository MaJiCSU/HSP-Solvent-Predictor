"""Estimated solubility of solids, and solvents for handling two solids together.

    from hsp.pairs import Solute, good_solvents, shared_solvents, shared_blends, selective_solvents, fractional_blends
    a = Solute("Paracetamol", "CC(=O)Nc1ccc(O)cc1", melts_C=170, dHfus=27.1, dCp=99.8)

Solubility comes from the crystal, the Hansen distance and donor-acceptor bonds (Flory-Huggins form):

    ln(phi) + (1 - V2/V1)(1 - phi) + chi (1 - phi)^2 - bond (1 - phi) = ln(a_crystal)
    chi = 0.6 V2 Ra^2 / (4RT)          0.6 is the value Lindvig et al. (2002) fitted to polymers
    bond = n (1.39 B - 0.77 A - 0.50)  n: O-H/N-H hydrogens of the solid; A, B: donor and acceptor strength
                                       of the solvent (hsp/hbond.py)

Expect a factor of about 3-5 either way against measurement, so use it to shortlist, not to dose.
Each solute is treated as if the other were absent. Water is not covered.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Descriptors import MolWt

from .data import DATASET, ROOT
from .hbond import TABLE, bond_term, donor_hydrogens, strengths
from .model import TARGETS, predict_hsp
from .solvents import CHI_LIMIT, distance, filter_solvents, load_solvents, mixing_chi, target

R = 8.314
ALPHA = 0.6
MODEL_SD = 0.5                      # typical error of log10(solubility), used for chance_%
ACCEPTOR = Chem.MolFromSmarts("[#7,#8]")
DONOR = Chem.MolFromSmarts("[#7,#8;!H0]")


@dataclass
class Solute:
    """melts_C in Celsius (None: treated as a liquid), dHfus in kJ/mol (estimated from the melting
    point if missing), dCp in J/mol/K, hsp = (dD, dP, dH) to override the listed or predicted values."""
    name: str
    smiles: str
    melts_C: Optional[float] = None
    dHfus: Optional[float] = None
    dCp: float = 0.0
    hsp: Optional[tuple] = None

    def __post_init__(self):
        self.HSP, self.err, self.origin = target(self.hsp or self.smiles)
        self.V = float(predict_hsp(self.smiles).Vm[0])
        self.M = MolWt(Chem.MolFromSmiles(self.smiles))
        self.donor_H = donor_hydrogens(self.smiles)

    def ln_crystal(self, T):
        """ln of the ideal solubility: the cost of taking the crystal apart."""
        if self.melts_C is None or self.melts_C + 273.15 <= T:
            return 0.0
        Tm = self.melts_C + 273.15
        H = 1000 * self.dHfus if self.dHfus else 56.5 * Tm      # Walden's rule, rigid molecules
        return -H / R * (1 / T - 1 / Tm) + self.dCp / R * (Tm / T - 1 - np.log(Tm / T))


def hbond_AB(s):
    """Donor and acceptor strength (n x 2) of the solvents in a table with a 'smiles' column."""
    return np.array([strengths(x)[:2] for x in s.smiles], float).reshape(-1, 2)


def solubility(solute, hsp, V1, T_C=25.0, AB=None):
    """Grams per litre of solvent, for solvents or blends with these HSP (n x 3) and molar volumes.
    AB (n x 2, from hbond_AB) adds the donor-acceptor bonds; without it they are left out."""
    T = T_C + 273.15
    chi = ALPHA * solute.V * distance(hsp, solute.HSP) ** 2 / 4 / R / T
    rhs, size = solute.ln_crystal(T), 1 - solute.V / np.asarray(V1, float)
    if AB is not None:
        size = size - bond_term(solute.donor_H, AB[..., 0], AB[..., 1])
    lo, hi = np.full(np.shape(chi), -60.0), np.full(np.shape(chi), np.log(0.95))
    for _ in range(50):                                          # bisection: lowest root = saturation
        mid = (lo + hi) / 2
        p = np.exp(mid)
        low = mid + size * (1 - p) + chi * (1 - p) ** 2 < rhs
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    p = np.exp(lo)
    return p / (1 - p) * solute.M / solute.V * 1000


def measured_solubility():
    """data/measured_solubility.csv with g per litre of solvent added; columns ready to compare."""
    m = pd.read_csv(ROOT / "data" / "measured_solubility.csv")
    d = pd.read_csv(DATASET).set_index("smiles").reindex(m.solvent_smiles).reset_index(names="smiles")
    p = predict_hsp(list(d.smiles))                              # for solvents that are not listed
    names = pd.read_csv(TABLE).set_index("smiles").name
    d["name"], V = d.name.fillna(d.smiles.map(names)), d.Vm.fillna(p.Vm)
    d[TARGETS] = d[TARGETS].fillna(p[TARGETS])
    m["solvent"], m["Vm"] = d.name.str.replace(r" \(.*", "", regex=True), V
    m[TARGETS] = d[TARGETS]
    m["g_per_L"] = m.g_per_kg_solvent * d.smiles.map(lambda x: MolWt(Chem.MolFromSmiles(x))) / V
    return m


def _solvents(solvents, filters):
    s = load_solvents(solvents) if isinstance(solvents, str) else solvents
    return filter_solvents(s, **filters)


def overestimated(solute, s):
    """Solutes with several O-H/N-H groups need an acceptor in the solvent, and the bond term covers only part of it.
    Paracetamol is 4-200 times less soluble than estimated in CH2Cl2, CHCl3, CCl4 and toluene. Across 125 such
    solids in BigSolDB, 18% of estimates in these solvents are more than 10 times too high (8% without donors)."""
    no_acceptor = s.smiles.map(lambda x: not Chem.MolFromSmiles(x).HasSubstructMatch(ACCEPTOR))
    return (no_acceptor & (solute.donor_H >= 2)).values


def _table(solutes, s, T_C):
    out = s[["name", "smiles", "bp_C"]].copy()
    for x in solutes:
        out[x.name] = solubility(x, s[TARGETS].values.astype(float), s.Vm.values, T_C, hbond_AB(s))
        out["_" + x.name] = overestimated(x, s)
    return out


def _finish(t, top, sort="bp_C"):
    t = t.head(top).sort_values(sort)
    return t.drop(columns=[c for c in t if c.startswith("_")]).round(1).reset_index(drop=True)


def good_solvents(solute, min_g_L=10.0, solvents="common", T_C=25.0, top=20, **filters):
    """The best solvents (estimated g per litre of solvent), listed in order of boiling point."""
    s = _solvents(solvents, filters)
    t = _table([solute], s, T_C)
    t.insert(3, "Ra", distance(s[TARGETS].values.astype(float), solute.HSP))
    t = t[(t[solute.name] >= min_g_L) & ~t["_" + solute.name]].sort_values(solute.name, ascending=False)
    return _finish(t, top).rename(columns={solute.name: "g_per_L"})


def shared_solvents(a, b, min_g_L=10.0, solvents="common", T_C=25.0, top=15, **filters):
    """Single solvents that dissolve both, best first: ranked by the less soluble of the two."""
    t = _table([a, b], _solvents(solvents, filters), T_C)
    t["both"] = t[[a.name, b.name]].min(axis=1)
    t = t[(t.both >= min_g_L) & ~t["_" + a.name] & ~t["_" + b.name]].sort_values("both", ascending=False)
    return t.head(top).pipe(lambda x: x.drop(columns=[c for c in x if c.startswith("_")])).round(1).reset_index(drop=True)


def selective_solvents(dissolve, leave, min_g_L=10.0, ratio=10.0, solvents="common", T_C=25.0, top=15, **filters):
    """Solvents for `dissolve` that leave `leave` behind, best ratio first."""
    t = _table([dissolve, leave], _solvents(solvents, filters), T_C)
    flag = t["_" + leave.name]
    t["ratio"] = t[dissolve.name] / t[leave.name]
    t["note"] = np.where(flag, f"{leave.name} probably lower still", "")
    t = t[(t[dissolve.name] >= min_g_L) & ((t.ratio >= ratio) | (flag & (t.ratio >= 1))) & ~t["_" + dissolve.name]]
    t = t.sort_values("ratio", ascending=False).head(top)
    return t.drop(columns=[c for c in t if c.startswith("_")]).round(2).reset_index(drop=True)


def _pairs(s, chi_limit):
    """Miscible pairs as index arrays (low boiler, high boiler)."""
    X, V = s[TARGETS].values.astype(float), s.Vm.values.astype(float)
    i, j = np.triu_indices(len(s), 1)
    bp = s.bp_C.values.astype(float)
    ok = (mixing_chi(X[i], V[i], X[j], V[j]) <= chi_limit) & np.isfinite(bp[i] + bp[j])
    i, j = i[ok], j[ok]
    swap = bp[i] > bp[j]
    return np.where(swap, j, i), np.where(swap, i, j)


def _blend_curve(solute, s, lo, hi, f, T_C):
    """Solubility for volume fractions f (last axis) of the low boiler."""
    X, V = np.hstack([s[TARGETS].values.astype(float), hbond_AB(s)]), s.Vm.values.astype(float)
    f = np.broadcast_to(f, (len(lo), np.shape(f)[-1]))
    mix = f[..., None] * X[lo][:, None] + (1 - f)[..., None] * X[hi][:, None]
    return solubility(solute, mix[..., :3], 1 / (f / V[lo][:, None] + (1 - f) / V[hi][:, None]), T_C, mix[..., 3:])


def _names(s, lo, hi, f):
    return [f"{100 * x:.0f}% {s.name[i]} + {100 * (1 - x):.0f}% {s.name[j]}" for i, j, x in zip(lo, hi, f)]


def _limit(t, lo, hi, repeats, top):
    used, keep = {}, []
    for k, (i, j) in enumerate(zip(lo, hi)):
        if max(used.get(i, 0), used.get(j, 0)) < repeats:
            used[i], used[j] = used.get(i, 0) + 1, used.get(j, 0) + 1
            keep.append(k)
        if len(keep) == top:
            break
    return t.iloc[keep].reset_index(drop=True)


def shared_blends(a, b, solvents="common", T_C=25.0, top=10, chi_limit=CHI_LIMIT, max_repeats=3, **filters):
    """Two-solvent blends that dissolve both solids better than either component does alone.
    `gain`: limiting solubility in the blend / in its better component."""
    s = _solvents(solvents, filters)
    lo, hi = _pairs(s, chi_limit)
    bad = overestimated(a, s) | overestimated(b, s)
    f = np.arange(0, 1.01, 0.1)
    A, B = (_blend_curve(x, s, lo, hi, f, T_C) for x in (a, b))
    both = np.minimum(A, B)
    k = both[:, 1:-1].argmax(1) + 1
    n = np.arange(len(lo))
    single = np.maximum(both[:, 0], both[:, -1])
    t = pd.DataFrame({"blend": _names(s, lo, hi, f[k]), "bp_C": [f"{x:.0f} / {y:.0f}" for x, y in zip(s.bp_C[lo], s.bp_C[hi])],
                      a.name: A[n, k], b.name: B[n, k], "both": both[n, k], "gain": both[n, k] / single})
    ok = (t.gain > 1.1).values & ~(bad[lo] & bad[hi])
    order = np.flatnonzero(ok)[np.argsort(-t.both.values[ok])]
    return _limit(t.iloc[order], lo[order], hi[order], max_repeats, top).round(1)


def vapour_pressure(s):
    """hPa near room temperature: listed, otherwise fitted to the listed solvents of the same kind
    (with or without O-H/N-H) from the boiling point."""
    ref = load_solvents("common")
    kind = lambda d: d.smiles.map(lambda x: Chem.MolFromSmiles(x).HasSubstructMatch(DONOR)).values
    p, bp = s.vapor_hPa.values.astype(float).copy(), s.bp_C.values.astype(float)
    for k in (True, False):
        r = ref[(kind(ref) == k) & (ref.vapor_hPa > 0.05) & ref.bp_C.notna()]
        c = np.polyfit(r.bp_C, np.log(r.vapor_hPa), 2)
        gap = (kind(s) == k) & ~(p > 0)
        p[gap] = np.exp(np.polyval(c, bp[gap]))
    return p


def _evaporate(s, lo, hi, f0, steps=450):
    """Open-dish drying: volume left and fraction of low boiler, (pairs, steps), starting from 1 litre."""
    X, V, P = s[TARGETS].values.astype(float), s.Vm.values.astype(float), vapour_pressure(s)
    w = ALPHA * distance(X[lo], X[hi]) ** 2 / 4 / R / 298.15
    v = np.stack([f0, 1 - f0]).astype(float)
    vol, frac = [], []
    for _ in range(steps):
        tot = v.sum(0)
        f = v[0] / tot
        vol.append(tot), frac.append(f)
        k = np.stack([P[lo] * np.exp(V[lo] * w * (1 - f) ** 2), P[hi] * np.exp(V[hi] * w * f ** 2)])
        v = v * np.exp(-k * 0.01 / (f * k[0] + (1 - f) * k[1]))
    return np.array(vol).T, np.array(frac).T


def _solid(curve, grid, vol, frac, load, shift=None):
    """Fraction of a solute out of solution along the drying path."""
    pos = frac * (len(grid) - 1)
    i = np.clip(pos.astype(int), 0, len(grid) - 2)
    y = np.log(curve)
    y = np.take_along_axis(y, i, 1) * (1 - pos + i) + np.take_along_axis(y, i + 1, 1) * (pos - i)
    if shift is not None:
        y = y + shift[0] * frac + shift[1] * (1 - frac)
    return np.clip(1 - np.exp(y) * vol / load, 0, 1)


def _onset(solid):
    out = solid > 0
    return np.where(out.any(1), out.argmax(1), solid.shape[1] - 1)


def fractional_blends(first, second, load=(20.0, 20.0), solvents="common", T_C=25.0, bp_gap=20.0, margin=1.5, top=10,
                      chi_limit=CHI_LIMIT, max_repeats=2, **filters):
    """Blends that dissolve both solids, then on drying drop `first` while `second` stays dissolved.

    load       g of (first, second) per litre of starting blend
    margin     the starting blend must be able to hold this many times the load
    start_mL   solvent left (of 1000 mL) when `first` starts to crystallise
    stop_mL    solvent left when `second` starts: filter before this point
    yield_%    how much of `first` is out by then
    chance_%   how often everything dissolves, the order holds and the yield is above 50% when each
               solubility is varied by the typical error of the method
    """
    s = _solvents(solvents, filters)
    lo, hi = _pairs(s, chi_limit)
    bp = s.bp_C.values.astype(float)
    bad = [overestimated(x, s) for x in (first, second)]
    ok = (bp[hi] - bp[lo] >= bp_gap) & ~(bad[0][lo] & bad[0][hi]) & ~(bad[1][lo] & bad[1][hi])
    lo, hi = lo[ok], hi[ok]
    grid = np.linspace(0, 1, 41)
    CA, CB = (_blend_curve(x, s, lo, hi, grid, T_C) for x in (first, second))
    rows = []
    for f0 in (0.3, 0.5, 0.7, 0.8, 0.9):
        k = np.flatnonzero((CA[:, round(f0 * 40)] >= margin * load[0]) & (CB[:, round(f0 * 40)] >= margin * load[1]))
        if not len(k):
            continue
        vol, frac = _evaporate(s, lo[k], hi[k], np.full(len(k), f0))
        A, B = _solid(CA[k], grid, vol, frac, load[0]), _solid(CB[k], grid, vol, frac, load[1])
        a, b, n = _onset(A), _onset(B), np.arange(len(k))
        rows.append(pd.DataFrame({"k": k, "f0": f0, "start_mL": vol[n, a] * 1000, "stop_mL": vol[n, b] * 1000,
                                  "yield_%": 100 * A[n, b]})[a < b])
    if not rows or not sum(map(len, rows)):
        return pd.DataFrame()
    t = pd.concat(rows).sort_values("yield_%", ascending=False).drop_duplicates("k").head(150).reset_index(drop=True)
    k, f0 = t.k.values, t.f0.values
    vol, frac = _evaporate(s, lo[k], hi[k], f0)
    rng, hits, n, draws = np.random.default_rng(0), np.zeros(len(t)), np.arange(len(t)), 100
    for _ in range(draws):                                       # errors differ by solute and solvent
        e = rng.normal(0, MODEL_SD * np.log(10), (2, len(s)))
        A = _solid(CA[k], grid, vol, frac, load[0], (e[0][lo[k]][:, None], e[0][hi[k]][:, None]))
        B = _solid(CB[k], grid, vol, frac, load[1], (e[1][lo[k]][:, None], e[1][hi[k]][:, None]))
        b = _onset(B)
        hits += (A[:, 0] == 0) & (B[:, 0] == 0) & (A[n, b] > 0.5)
    t["chance_%"] = 100 * hits / draws
    t.insert(0, "blend", _names(s, lo[k], hi[k], f0))
    t.insert(1, "bp_C", [f"{x:.0f} / {y:.0f}" for x, y in zip(bp[lo[k]], bp[hi[k]])])
    t["low"], t["high"] = s.name.values[lo[k]], s.name.values[hi[k]]
    t = t.sort_values(["chance_%", "yield_%"], ascending=False)
    k = t.k.values
    return _limit(t.drop(columns="k"), lo[k], hi[k], max_repeats, top).round(
        {"start_mL": 0, "stop_mL": 0, "yield_%": 0})


def drying_curve(solutes, low, high, f0, load=(20.0, 20.0), solvents="common", T_C=25.0, measured=None):
    """Path of one blend as it dries: mL left, fraction of low boiler, % of each solid out of solution.

    measured: {solute name: (g/L in low, g/L in high)} uses these instead of the estimates, with
    log(solubility) taken as linear in volume fraction between the two pure solvents."""
    s = load_solvents(solvents) if isinstance(solvents, str) else solvents
    i, j = (np.array([s.index[s.name == n][0]]) for n in (low, high))
    vol, frac = _evaporate(s, i, j, np.array([f0]))
    grid = np.linspace(0, 1, 41)
    t = pd.DataFrame({"mL_left": 1000 * vol[0], "low_boiler_%": 100 * frac[0]})
    for x, g in zip(solutes, load):
        if measured:
            a, b = np.log(measured[x.name])
            curve = np.exp(b + (a - b) * grid)[None]
        else:
            curve = _blend_curve(x, s, i, j, grid, T_C)
        t[x.name] = 100 * _solid(curve, grid, vol, frac, g)[0]
    return t

"""Physical sanity check on the listed HSP values. This does not use the fitted model."""
import numpy as np
import pandas as pd

from .data import DATASET, suspects
from .descriptors import parse

R = 8.314


def vaporisation_energy(bp_C):
    """Cohesive energy at 25 C (kJ/mol) estimated from the boiling point alone.

    Kistiakowsky's entropy of vaporisation at the boiling point, Watson's correction to 25 C
    with Tc = Tb/0.66, minus RT. Runs low for liquids with strong hydrogen bonds.
    """
    Tb = np.asarray(bp_C, float) + 273.15
    H = Tb * (36.6 + R * np.log(Tb)) / 1000
    return H * (np.clip(1 - 298.15 * 0.66 / Tb, 0, None) / (1 - 0.66)) ** 0.38 - R * 298.15 / 1000


def cohesive_energy_check():
    """Energy implied by the listed HSP, (dD^2+dP^2+dH^2)*V, against the boiling-point estimate.

    `deviation` is in robust SDs of the ratio among similar compounds (with / without H-bond donors).
    Compounds already set aside in data/suspect_compounds.csv are included. Beyond about 4, the HSP, boiling point, density or structure probably has an error.
    """
    d = pd.concat([pd.read_csv(DATASET), suspects()], ignore_index=True)
    d = d[d.bp_C.notna() & d.Vm.notna() & (d.smiles != "O")].reset_index(drop=True)
    d = d[["name", "smiles", "dD", "dP", "dH", "Vm", "bp_C", "source"]]
    d["E_from_HSP"] = (d.dD**2 + d.dP**2 + d.dH**2) * d.Vm / 1000
    d["E_from_bp"] = vaporisation_energy(d.bp_C)
    d["ratio"] = d.E_from_HSP / d.E_from_bp
    donor = np.array([any(a.GetSymbol() in "NO" and a.GetTotalNumHs() for a in parse(s).GetAtoms()) for s in d.smiles])
    for g in (donor, ~donor):
        x = d.ratio[g]
        d.loc[g, "deviation"] = (x - x.median()) / (1.4826 * (x - x.median()).abs().median())
    d = d.dropna(subset=["ratio"])
    return d.reindex(d.deviation.abs().sort_values(ascending=False).index).round(2).reset_index(drop=True)

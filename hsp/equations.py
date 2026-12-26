"""Show the equations that predict_hsp uses, and how they add up for a molecule.

    from hsp.equations import show_equations, equation, explain
    show_equations()               # all three, with constants, SDs and accuracy (typeset in Jupyter)
    equation("dP")                 # the constants as a table
    explain("CC(C)=O")             # each term's contribution for one molecule

or  python -m hsp.equations ["SMILES"].   The physics is described in hsp/physics.py.
"""
import numpy as np
import pandas as pd

from .descriptors import parse, raw_descriptors
from .model import physical_model
from .physics import TARGETS, TERMS, energies

SYMBOLS = {"R": "molar refractivity, cm3/mol", "V": "molar volume, cm3/mol", "mu": "dipole moment", "Q": "quadrupole moment",
           "r": "distance between neighbours, r^3 = V / N_A", "N": "number per molecule"}


def equation(target):
    """Fitted constants for 'dD', 'dP' or 'dH'. SD: spread when whole molecule families are resampled."""
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}")
    m = physical_model()
    return pd.DataFrame([{"term": k, "meaning": text, "constant": c, "SD": s, "unit": unit}
                         for (k, _, text, unit, _), c, s in zip(TERMS[target], m.constants[target], m.sd[target])])


def latex(target, per_line=3):
    factor = 1000 if target == "dH" else 1                 # kJ/mol over cm3/mol -> MPa
    terms = [tex.replace("{c}", f"{c:.3g}") for (_, tex, *_), c in zip(TERMS[target], physical_model().constants[target])]
    lines = [" + ".join(terms[i:i + per_line]) for i in range(0, len(terms), per_line)]
    lead = r"1000\,\Big[" if factor > 1 else ""
    return (rf"\begin{{aligned}}\delta_{{{target[1]}}}^2 ={{}}& {lead}" + r" \\[4pt] & + ".join(lines)
            + (r"\Big]" if lead else "") + r"\end{aligned}")


def show_equations(targets=TARGETS):
    """Display the equations and their constants: typeset in Jupyter, plain text elsewhere."""
    try:
        from IPython import get_ipython
        from IPython.display import Math, display
        rich = get_ipython() is not None and "IPKernelApp" in get_ipython().config
    except ImportError:
        rich = False
    for t in [targets] if isinstance(targets, str) else targets:
        a, table = physical_model().accuracy[t], equation(t)
        accuracy = f"{t}: held-out R2 {a['R2']:.2f}, mean error {a['mean_error']:.2f} MPa^0.5"
        if rich:
            display(Math(latex(t)))
            print(accuracy)
            display(table.style.format({"constant": "{:.3g}", "SD": "{:.2g}"}).hide(axis="index"))
        else:
            print(f"{t}^2 = sum of these terms (MPa)      {accuracy}")
            print(table.assign(constant=table.constant.map("{:.3g}".format), SD=table.SD.map("{:.2g}".format)).to_string(index=False) + "\n")


def explain(smiles):
    """How the energy terms add up for one molecule. 'energy' is in MPa (J/cm3); delta is the square root of the total."""
    from rdkit import Chem
    m = physical_model()
    raw = pd.DataFrame([raw_descriptors(Chem.MolToSmiles(parse(smiles)))])
    V, rows = m.volume.predict(raw), []
    for t in TARGETS:
        e = energies(t, raw, V)[0] * m.constants[t]
        rows += [(t, k, text, x, 100 * x / e.sum()) for (k, _, text, *_), x in zip(TERMS[t], e) if x > 1e-9]
        rows.append((t, "TOTAL", f"{t} = {np.sqrt(e.sum()):.1f} MPa^0.5", e.sum(), 100.0))
    return pd.DataFrame(rows, columns=["target", "term", "meaning", "energy", "share_%"]).round({"energy": 1, "share_%": 0})


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        print(explain(sys.argv[1]).to_string(index=False))
    else:
        show_equations()

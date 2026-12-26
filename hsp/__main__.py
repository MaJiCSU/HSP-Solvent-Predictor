"""python -m hsp "CC(C)=O" "CCO"      or      python -m hsp --file molecules.csv --out result.csv"""
import argparse

import pandas as pd

from .model import predict_hsp

p = argparse.ArgumentParser(prog="python -m hsp", description="Predict Hansen solubility parameters (MPa^0.5).")
p.add_argument("smiles", nargs="*", help="one or more SMILES, in quotes")
p.add_argument("--file", help="CSV file with a 'smiles' column")
p.add_argument("--out", help="write the full table to this CSV file")
a = p.parse_args()
smiles = list(a.smiles)
if a.file:
    table = pd.read_csv(a.file)
    col = next((c for c in table if c.lower() == "smiles"), None)
    if col is None:
        p.error(f"{a.file} has no 'smiles' column")
    smiles += table[col].dropna().tolist()
if not smiles:
    p.error("give at least one SMILES, or --file")
r = predict_hsp(smiles)
if a.out:
    r.to_csv(a.out, index=False)
    print(f"{len(r)} predictions written to {a.out}")
else:
    for x in r.to_dict("records"):
        print(x["smiles"])
        if "dD" in x and x["dD"] == x["dD"]:
            print("  predicted  " + "   ".join(f"{t} {x[t]:5.1f} ±{x[t + '_err']:.1f}" for t in ("dD", "dP", "dH"))
                  + f"   Vm {x['Vm']:.0f} cm3/mol")
            origin = {"table": "published", "unchecked": "not verified", "groups": "estimated from groups"}[x["AB_from"]]
            print(f"  H-bonding  donor strength A {x['A']:.2f}   acceptor strength B {x['B']:.2f}   ({origin})   "
                  f"O-H/N-H hydrogens {x['donor_H']:.0f}")
        if isinstance(x.get("listed_name"), str):
            print("  listed     " + "        ".join(f"{t} {x['listed_' + t]:5.1f}" for t in ("dD", "dP", "dH"))
                  + f"   ({x['listed_name']})")
        if x["note"]:
            print("  note: " + x["note"])

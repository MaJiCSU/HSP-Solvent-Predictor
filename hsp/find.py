"""Find solvents and blends for a molecule.

  python -m hsp.find "CC(=O)Nc1ccc(O)cc1"
  python -m hsp.find --hsp 18.5 4.5 2.9 --r0 5.3 --no-halogens --bp-max 120
  python -m hsp.find "SMILES" --solvents my_solvents.csv --components 3
"""
import argparse

import pandas as pd

from .solvents import CHI_LIMIT, filter_solvents, load_solvents, rank_blends, rank_solvents, target


def main():
    p = argparse.ArgumentParser(prog="python -m hsp.find", formatter_class=argparse.RawDescriptionHelpFormatter,
                                description=__doc__)
    p.add_argument("smiles", nargs="?", help="SMILES of the molecule to dissolve")
    p.add_argument("--hsp", nargs=3, type=float, metavar=("dD", "dP", "dH"), help="use these instead of a SMILES")
    p.add_argument("--r0", type=float, help="interaction radius of the solute, if known")
    p.add_argument("--solvents", default="common", help="common (default), all, or a CSV file")
    p.add_argument("--components", type=int, choices=(2, 3), default=2, help="most solvents per blend")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--sort", choices=("Ra", "chi"), default="Ra", help="chi also favours small solvent molecules")
    p.add_argument("--bp-min", type=float)
    p.add_argument("--bp-max", type=float)
    p.add_argument("--max-cost", type=float, help="EUR per mL")
    p.add_argument("--no-halogens", action="store_true")
    p.add_argument("--low-hazard", action="store_true", help="only hazard factor 0 in the solvent list")
    p.add_argument("--exclude", nargs="+", default=[], metavar="NAME", help="put after the SMILES")
    p.add_argument("--chi-limit", type=float, default=CHI_LIMIT, help="raise to allow less certain mixtures")
    p.add_argument("--out", help="also save as <out>_solvents.csv and <out>_blends.csv")
    a = p.parse_args()
    if bool(a.smiles) == bool(a.hsp):
        p.error("give either a SMILES or --hsp")
    solute = a.smiles or a.hsp
    try:
        hsp, err, origin = target(solute)
        every = load_solvents(a.solvents)
    except (ValueError, OSError) as e:
        p.error(str(e))
    s = filter_solvents(every, a.bp_min, a.bp_max, a.max_cost, a.no_halogens, a.low_hazard, a.exclude)
    print("Solute  " + "  ".join(f"{t} {v:.1f}" + (f" ±{e:.1f}" if e else "") for t, v, e in zip(("dD", "dP", "dH"), hsp, err))
          + f"   ({origin})")
    print(f"{len(s)} of {len(every)} solvents considered")
    if s.empty:
        return
    singles = rank_solvents(solute, s, a.r0, a.top, a.sort)
    blends = rank_blends(solute, s, a.components, a.r0, a.top, chi_limit=a.chi_limit)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 90):
        print("\nSingle solvents\n" + singles.drop(columns=["smiles", "predicted"]).to_string(index=False, na_rep="?"))
        print("\nBlends (volume %)\n" + (blends.to_string(index=False, na_rep="?") if len(blends) else "none found"))
    if err.max() > 3:
        print("\nThe solute's predicted values are very uncertain: treat this as a shortlist to test.")
    if a.out:
        singles.to_csv(a.out + "_solvents.csv", index=False)
        blends.to_csv(a.out + "_blends.csv", index=False)


if __name__ == "__main__":
    main()

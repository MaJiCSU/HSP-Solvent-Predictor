"""Turn the downloaded files into one clean table: data/hsp_dataset.csv.

Steven Abbott's table is optional and is not published with this project. If stevenabbottdata.tsv is present, a larger
table that includes it is written to data/local/ (ignored by Git), and the tool uses the files there instead of those in
data/. Set the environment variable HSP_PUBLIC=1 to ignore data/local/.

Run with:  python -m hsp.data      (needs openpyxl; internet only for structures
                                    not yet in data/pubchem_smiles.csv)
Every correction made to the source data is listed explicitly below.
"""
import csv, json, os, re, time, urllib.request
from pathlib import Path

import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parent.parent
XLSX = ROOT / "Solvent List for calc.xlsx"
WOLFRAM = ROOT / "JoshuaSchrier_Hansen-Solubility-Parameters(1).csv"
SMILES_CACHE = ROOT / "data" / "pubchem_smiles.csv"
ABBOTT = ROOT / "stevenabbottdata.tsv"        # SMILES added by: python -m hsp.lookup
SUSPECTS = ROOT / "data" / "suspect_compounds.csv"
PUBLIC, LOCAL = ROOT / "data", ROOT / "data" / "local"
REJECTED = LOCAL / "abbott_not_used.csv"
# The dataset, its descriptors and the model trained on it always come from the same folder.
ACTIVE = LOCAL if (LOCAL / "hsp_dataset.csv").exists() and not os.environ.get("HSP_PUBLIC") else PUBLIC
DATASET = ACTIVE / "hsp_dataset.csv"

# Wolfram rows (name, molar volume) whose InChIKey belongs to a different compound
# than the numbers do. The volume and HSP identify the real compound.
WOLFRAM_RELABEL = {
    ("NMethylpyrrolidine", 96.5): ("N-Methyl-2-pyrrolidone", "CN1CCCC1=O"),
    ("Ethanolamine", 58.5): ("Ethanol", "CCO"),
    ("N,NDimethylformamide", 92.5): ("N,N-Dimethylacetamide", "CC(=O)N(C)C"),
    ("Dichlorofluoromethane", 92.3): ("Dichlorodifluoromethane", "FC(F)(Cl)Cl"),
    ("Bis2ChloroisopropylEther", 146.0): ("Bis(2-chloroisopropyl) ether", "CC(CCl)OC(C)CCl"),
    # PubChem returns a three-isomer mixture; use the para isomer
    ("TricresylPhosphate", 613.0): ("Tri-p-cresyl phosphate",
                                    "Cc1ccc(OP(=O)(Oc2ccc(C)cc2)Oc2ccc(C)cc2)cc1"),
}
# Structures in the solvent list that disagree with their own molecular weight.
XLSX_SMILES_FIX = {"[H]C(I)I[H]": "ICI"}

WOLFRAM_DROP = {
    # second entry under the same key, volume is that of a larger perfluorocarbon
    ("TrifluoromethylUndecafluorocyclohexane", 217.4),
}

# Volumes that are impossible for the structure (compared with all other compounds).
# The HSP values are kept; the volume is left blank and estimated by the model.
BAD_VOLUME = {
    "Di-Isobutyl Ketone",       # density listed as 0.989, far too high for this ketone
    "DiNOctylPhthalate",        # 277 cm3/mol, about 30% too small
    "TributylPhosphate",        # 345 cm3/mol, about 27% too large
    "Tri-p-cresyl phosphate",   # 613 cm3/mol, about twice the possible value
}


# Rows of the Abbott table that are a second, special-purpose fit of a compound listed elsewhere in it.
ABBOTT_VARIANTS = {
    "1,4-Dioxane (High P)", "Bromotrichloro Methane #2-Gc", "Bromotrichloro Methane #3",
    "Carbon Disulfide (P By Group Cont.)", "Carbon Tetrachloride (P By Group Cont.)",
    "Diphenyl Acetylene (P By Group Cont.)", "Ethane (Liq. B.P.)", "Methanol Cluster",
    "Thiourea From Urea Min Sphere", "Trinitrotoluene (TNT) (G.C.)", "Urea For Ro Equal 19.4",
    "Water 1% Soluble In - Ro=18.1", "Water Complete Misc. (R=13.0)",
}


def _quantity(s):
    return float(re.match(r"Quantity\[(-?[\d.]+)", s)[1])


def _canonical(smiles):
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        raise ValueError(f"Cannot read SMILES {smiles!r}")
    return Chem.MolToSmiles(mol), Chem.MolToInchiKey(mol)


def read_xlsx():
    import openpyxl
    sheet = openpyxl.load_workbook(XLSX, data_only=True).active
    out = []
    for r in sheet.iter_rows(min_row=2, values_only=True):
        if not r[16]:                     # blank lines and footnotes
            continue
        smiles, key = _canonical(XLSX_SMILES_FIX.get(r[16].strip(), r[16]))
        out.append(dict(name=r[1].strip(), smiles=smiles, inchikey=key, dD=r[6], dP=r[7], dH=r[8],
                        Vm=round(r[13], 2), bp_C=r[9], vapor_hPa=r[10], density=r[11],
                        cost_eur_ml=r[14], cas=r[15], ghs=" ".join(str(r[3] or "").split()),
                        h_codes=r[4], wgk=r[5], hazard_factor=r[17], comment=r[18],
                        source="solvent_list"))
    return pd.DataFrame(out)


def _pubchem_smiles(keys):
    cache = {}
    if SMILES_CACHE.exists():
        cache = dict(pd.read_csv(SMILES_CACHE).values)
    for key in [k for k in keys if k not in cache]:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{key}/property/SMILES/JSON"
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=20) as f:
                    cache[key] = json.load(f)["PropertyTable"]["Properties"][0]["SMILES"]
                break
            except Exception as e:
                if attempt == 4:
                    print(f"  no structure for {key}: {e}")
                time.sleep(1 + attempt)
        time.sleep(0.25)                  # PubChem allows at most 5 requests/s
    pd.DataFrame(sorted(cache.items()), columns=["inchikey", "smiles"]).to_csv(SMILES_CACHE, index=False)
    return cache


def read_wolfram(known_keys):
    rows = []
    with open(WOLFRAM, encoding="utf8") as f:
        for r in list(csv.reader(f))[1:]:
            m = re.search(r'"([^"]+)"\]$', r[0])
            name = m[1] if m else r[0]
            vm, dD, dP, dH, _ = map(_quantity, r[2:])
            if (name, vm) in WOLFRAM_DROP:
                continue
            smiles = None
            if (name, vm) in WOLFRAM_RELABEL:
                name, smiles = WOLFRAM_RELABEL[(name, vm)]
            rows.append(dict(name=name, smiles=smiles, inchikey=r[1], dD=dD, dP=dP, dH=dH, Vm=vm))
    known = {k[:14] for k in known_keys}
    cache = _pubchem_smiles([r["inchikey"] for r in rows
                             if r["smiles"] is None and r["inchikey"][:14] not in known])
    out = []
    for r in rows:
        smiles = r["smiles"] or cache.get(r["inchikey"])
        if smiles:
            r["smiles"], key = _canonical(smiles)
            if r["inchikey"] in cache and smiles == cache[r["inchikey"]] and key != r["inchikey"]:
                raise ValueError(f"PubChem structure does not match key for {r['name']}")
            r["inchikey"] = key
        out.append({**r, "source": "wolfram"})
    return pd.DataFrame(out)


def read_abbott():
    """-> (usable rows, rejected rows with the reason)."""
    t = pd.read_csv(ABBOTT, sep="\t", dtype=str, keep_default_na=False)
    if "SMILES" not in t:
        raise SystemExit(f"{ABBOTT.name} has no SMILES yet. Run: python -m hsp.lookup {ABBOTT.name}")
    good, bad = [], []
    for r in t.to_dict("records"):
        reason, name = "", r["Chemical"].strip()
        mol = Chem.MolFromSmiles(r["SMILES"]) if r["SMILES"] else None
        if name in ABBOTT_VARIANTS:
            reason = "special-purpose duplicate"
        elif mol is None:
            reason = "no structure found"
        elif r["SMILES check"] == "conflict":
            reason = "name and CAS give different structures"
        elif len(Chem.GetMolFrags(mol)) > 1:
            reason = "salt or mixture"
        elif not any(a.GetSymbol() == "C" for a in mol.GetAtoms()):
            reason = "inorganic"
        if reason:
            bad.append({**r, "reason": reason})
            continue
        smiles, key = _canonical(r["SMILES"])
        good.append(dict(name=name, smiles=smiles, inchikey=key, dD=float(r["δD"]), dP=float(r["δP"]),
                         dH=float(r["δH"]), cas=r["CAS"].strip(), source="abbott"))
    return pd.DataFrame(good), pd.DataFrame(bad)


def suspects():
    """Compounds set aside as doubtful. Delete a row from the file and rebuild to use it again."""
    return pd.read_csv(SUSPECTS) if SUSPECTS.exists() else pd.DataFrame({"inchikey": []})


def _merge(a, b, c=None):
    """HSP: the solvent list first (fuller records), then Abbott if given (current values), then Wolfram (older)."""
    skeleton = lambda d: d.inchikey.str[:14]
    new_b = b[b.smiles.notna()].drop_duplicates("inchikey")
    new_b = new_b[~skeleton(new_b).isin(skeleton(a))]
    parts = [a, new_b]
    if c is not None:
        c = c.drop_duplicates("inchikey")
        both = skeleton(new_b).isin(skeleton(c))
        # Where Abbott replaces a Wolfram row, keep Wolfram's measured volume.
        volume = dict(zip(skeleton(new_b)[both], new_b.Vm[both].where(~new_b.name[both].isin(BAD_VOLUME))))
        c = c[~skeleton(c).isin(skeleton(a))]
        parts = [a, new_b[~both], c.assign(Vm=skeleton(c).map(volume).astype(float))]
    df = pd.concat(parts, ignore_index=True)
    df.loc[df.name.isin(BAD_VOLUME), ["Vm", "density"]] = float("nan")
    held = skeleton(df).isin(suspects().inchikey.str[:14])
    return df[~held].reset_index(drop=True), held.sum()


def _save(df, held, path):
    df.to_csv(path, index=False)
    print(f"{len(df)} compounds -> {path.relative_to(ROOT)}: "
          + ", ".join(f"{n} {k}" for k, n in df.source.value_counts().items())
          + f"; {held} suspect compounds set aside ({SUSPECTS.name})")


def build():
    a = read_xlsx().drop_duplicates("inchikey")
    b = read_wolfram(a.inchikey)
    df, held = _merge(a, b)
    _save(df, held, PUBLIC / "hsp_dataset.csv")
    if ABBOTT.exists():
        c, rejected = read_abbott()
        LOCAL.mkdir(exist_ok=True)
        df, held = _merge(a, b, c)
        _save(df, held, LOCAL / "hsp_dataset.csv")
        rejected.to_csv(REJECTED, index=False)
        print(f"{len(rejected)} Abbott rows not used ({REJECTED.name})")
    return df


if __name__ == "__main__":
    build()

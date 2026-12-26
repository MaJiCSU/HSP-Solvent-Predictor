"""Add SMILES to a table of compounds by looking them up on PubChem.

    python -m hsp.lookup stevenabbottdata.tsv

Each compound is looked up by CAS number and, separately, by name. A 'SMILES' column is added,
and a 'SMILES check' column says how far to trust it:
    cas+name   both searches give the same structure
    cas        found by CAS only (the name was not recognised)
    name       found by name only (the CAS was not recognised)
    conflict   the searches disagree; the CAS structure is written
    not found  left blank
    corrected  replaced by hand, see data/smiles_corrections.csv
    unclear    left blank: name and CAS are different compounds (same file)
Answers are kept in data/pubchem_lookup.csv, so an interrupted run carries on where it stopped.
"""
import json
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from rdkit import Chem

from .data import ROOT

CACHE = ROOT / "data" / "pubchem_lookup.csv"
CORRECTIONS = ROOT / "data" / "smiles_corrections.csv"
_lock, _next = threading.Lock(), [0.0]


def _wait(per_second=4):                      # PubChem allows 5 requests a second
    with _lock:
        now = time.monotonic()
        start = max(now, _next[0])
        _next[0] = start + 1 / per_second
    time.sleep(start - now)


def _query(term):
    """SMILES for a CAS number or name; '' if PubChem does not know it; None if the request failed."""
    url = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
           + urllib.parse.quote(term, safe="") + "/property/SMILES/JSON")
    for attempt in range(5):
        _wait()
        try:
            with urllib.request.urlopen(url, timeout=20) as f:
                return json.load(f)["PropertyTable"]["Properties"][0]["SMILES"]
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return ""
        except Exception:
            pass
        time.sleep(2 * (attempt + 1))
    return None


def lookup(terms):
    """{term: SMILES or ''} for a list of CAS numbers and names."""
    cache = {}
    if CACHE.exists():
        cache = dict(pd.read_csv(CACHE, dtype=str, keep_default_na=False).values)
    todo = [t for t in dict.fromkeys(terms) if t and t not in cache]

    def save():
        pd.DataFrame(sorted(cache.items()), columns=["term", "smiles"]).to_csv(CACHE, index=False)

    with ThreadPoolExecutor(3) as pool:
        for n, (term, smiles) in enumerate(zip(todo, pool.map(_query, todo)), 1):
            if smiles is not None:
                cache[term] = smiles
            if n % 50 == 0:
                save()
                print(f"  {n} of {len(todo)} looked up", flush=True)
    save()
    return {t: cache.get(t, "") for t in terms}


def _skeleton(smiles):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return Chem.MolToInchiKey(mol)[:14] if mol else ""


def clean_name(name):
    """'Methyl Ethyl Ketone (MEK)' -> 'Methyl Ethyl Ketone'."""
    return re.sub(r"\s+\([^()]*\)\s*$", "", name).strip()


def add_smiles(path, name="Chemical", cas="CAS"):
    path = Path(path)
    sep = "\t" if path.suffix.lower() in (".tsv", ".tab") else ","
    table = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)
    # Only well-formed CAS numbers: PubChem answers "NA" with sodium.
    c = table[cas].str.strip().where(lambda s: s.str.fullmatch(r"\d{2,7}-\d\d-\d"), "")
    n = table[name].map(clean_name)
    fixes = {}
    if CORRECTIONS.exists():
        fixes = pd.read_csv(CORRECTIONS, keep_default_na=False).set_index("name").smiles.to_dict()
    found = lookup([*c, *n])
    smiles, check = [], []
    for label, a, b in zip(table[name], c.map(found).fillna(""), n.map(found)):
        if label in fixes:
            smiles.append(fixes[label])
            check.append("corrected" if fixes[label] else "unclear")
            continue
        smiles.append(a or b)
        check.append("not found" if not (a or b) else "name" if not a else "cas" if not b
                     else "cas+name" if _skeleton(a) == _skeleton(b) else "conflict")
    table["SMILES"], table["SMILES check"] = smiles, check
    backup = path.with_name(path.stem + ".original" + path.suffix)
    if not backup.exists():
        shutil.copy2(path, backup)
    table.to_csv(path, sep=sep, index=False)
    print(table["SMILES check"].value_counts().to_string())
    return table


if __name__ == "__main__":
    add_smiles(sys.argv[1])

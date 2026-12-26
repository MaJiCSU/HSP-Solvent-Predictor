import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from hsp import predict_hsp
from hsp.hbond import TABLE, bond_term, donor_hydrogens, group_strengths, strengths
from hsp.pairs import Solute, hbond_AB, solubility


def test_table_is_clean():
    t = pd.read_csv(TABLE)
    assert t.smiles.is_unique and t[["A", "B", "source"]].notna().all().all()
    assert all(Chem.CanonSmiles(s) == s for s in t.smiles)


def test_published_values_and_group_estimates():
    assert strengths("CS(C)=O") == (0.0, 0.88, "table")
    assert strengths("OCC") == (0.37, 0.48, "table")                            # any SMILES spelling
    assert strengths("CC(=O)Nc1ccc(O)cc1")[2] == "groups"
    t = pd.read_csv(TABLE)
    t = t[t.source.str.startswith("Minnesota")]
    e = np.abs(np.array([group_strengths(s) for s in t.smiles]) - t[["A", "B"]].values).mean(0)
    assert e[0] < 0.03 and e[1] < 0.07


def test_predict_hsp_returns_strengths():
    r = predict_hsp(["CC(=O)Nc1ccc(O)cc1", "CS(C)=O", "not a smiles"])
    assert r.donor_H[0] == 2 and r.A[0] > 0.5 and r.B[1] == 0.88 and r.AB_from[1] == "table"
    assert np.isnan(r.A[2])


def test_bond_moves_solubility_the_right_way():
    assert donor_hydrogens("CC(=O)Nc1ccc(O)cc1") == 2 and bond_term(0, 0, 0.9) == 0
    solvent = pd.DataFrame({"smiles": ["CS(C)=O", "ClCCl"]})
    hsp, V = np.array([[18.0, 10.0, 10.0]] * 2), np.array([75.0, 75.0])
    a = Solute("a", "CC(=O)Nc1ccc(O)cc1", 170.4, 27.1, 99.8)
    dmso, dcm = solubility(a, hsp, V, AB=hbond_AB(solvent)) / solubility(a, hsp, V)
    assert dmso > 1.3 and dcm < 0.7
    pyrene = Solute("b", "c1cc2ccc3cccc4ccc(c1)c2c34", 150.7, 17.36)             # nothing to donate: unchanged
    assert solubility(pyrene, hsp, V, AB=hbond_AB(solvent)) == pytest.approx(solubility(pyrene, hsp, V))

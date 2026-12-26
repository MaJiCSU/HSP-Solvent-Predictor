import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from hsp import predict_hsp
from hsp.data import DATASET, PUBLIC
from hsp.descriptors import raw_descriptors


def test_dataset_is_clean():
    d = pd.read_csv(DATASET)
    assert len(d) > 550 and d.inchikey.is_unique
    assert d[["dD", "dP", "dH"]].notna().all().all()
    assert all(Chem.MolToInchiKey(Chem.MolFromSmiles(s)) == k for s, k in zip(d.smiles, d.inchikey))


def test_abbott_values_are_not_in_the_published_files():
    assert set(pd.read_csv(PUBLIC / "hsp_dataset.csv").source) == {"solvent_list", "wolfram"}
    assert not (PUBLIC / "abbott_not_used.csv").exists()
    ignored = (PUBLIC.parent / ".gitignore").read_text().split("\n")
    assert {"hsp_model.joblib", "data/local/", "*.local.ipynb", "stevenabbottdata*.tsv"} <= set(ignored)


def test_mislabelled_rows_are_fixed():
    d = pd.read_csv(DATASET).set_index("smiles")
    assert d.loc["CCO", "dP"] == pytest.approx(8.8)            # was listed as ethanolamine
    assert d.loc["NCCO", "dP"] == pytest.approx(15.5)
    assert d.loc["CN1CCCC1=O", "dP"] == pytest.approx(12.3)    # NMP
    assert "ICI" in d.index


def test_dipoles_follow_symmetry():
    assert raw_descriptors("c1ccccc1")["dipole"] < 0.1
    assert raw_descriptors("S=C=S")["dipole"] < 0.1
    assert raw_descriptors("CC#N")["dipole"] > 3
    dioxane = raw_descriptors("C1COCCO1")
    assert dioxane["dipole"] < 0.3 and dioxane["local_dipole"] > 2


def test_smiles_spelling_does_not_matter():
    a = predict_hsp(["CC(=O)Oc1ccccc1C(=O)O", "O=C(O)c1ccccc1OC(C)=O"])
    assert np.allclose(a.loc[0, ["dD", "dP", "dH"]].astype(float),
                       a.loc[1, ["dD", "dP", "dH"]].astype(float), atol=0)


def test_bad_input_is_reported_not_guessed():
    r = predict_hsp(["not a smiles", "[Na+].[Cl-]", "CCO"])
    assert r.dD.isna().tolist() == [True, True, False]
    assert "Cannot read" in r.note[0] and "salt" in r.note[1]


def test_machine_learning_is_only_a_comparison(tmp_path, monkeypatch):
    from hsp import ml
    monkeypatch.setattr(ml, "MODEL", tmp_path / "m.joblib")
    (tmp_path / "m.joblib").write_text("from an old version")
    monkeypatch.setattr(ml, "calibration", lambda df, raw: np.ones(3))           # slow, and not needed here
    ml.load_ml.cache_clear()
    a, b = predict_hsp("O=Cc1ccco1").iloc[0], predict_hsp("O=Cc1ccco1", compare_ml=True).iloc[0]
    ml.load_ml.cache_clear()
    assert (a[["dD", "dP", "dH"]] == b[["dD", "dP", "dH"]]).all() and b.dP_ml > 0
    assert not {"dD_ml"} & set(a.index)


def test_suspects_are_not_used_for_training():
    from hsp.data import suspects
    from hsp.model import load_training
    s = suspects()
    assert "Thiazole" in set(s.name)
    df, _ = load_training()
    assert not set(s.inchikey.str[:14]) & set(df.inchikey.str[:14])
    assert "doubtful" in predict_hsp("c1cscn1").note[0]


def test_lookup_ignores_bad_cas_and_applies_corrections(tmp_path, monkeypatch):
    from hsp import lookup
    asked = {}
    monkeypatch.setattr(lookup, "lookup", lambda terms: asked.update({t: {"64-17-5": "CCO", "Ethanol": "OCC", "Oddity": "CC"}.get(t, "")
                                                                      for t in terms}) or asked)
    f = tmp_path / "t.tsv"
    f.write_text("Chemical\tCAS\nEthanol\t64-17-5\nOddity (x)\tNA\nNorephedrin\t299-42-3\nNowhere\tNA\n")
    t = lookup.add_smiles(f)
    assert "NA" not in asked
    assert t["SMILES check"].tolist() == ["cas+name", "name", "unclear", "not found"]
    assert (tmp_path / "t.original.tsv").exists() and "SMILES" in f.read_text().splitlines()[0]

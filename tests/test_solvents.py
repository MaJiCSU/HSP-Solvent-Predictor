import numpy as np
import pandas as pd
import pytest

from hsp.model import TARGETS
from hsp.solvents import distance, load_solvents, mixing_chi, rank_blends, rank_solvents

S = load_solvents().set_index("name")


def chi(a, b):
    x = lambda n: (S.loc[n, TARGETS].values.astype(float), S.loc[n, "Vm"])
    return mixing_chi(*x(a), *x(b))


def test_hansen_distance():
    assert distance([18, 5, 5], [17, 5, 5]) == pytest.approx(2)      # factor 4 on dD
    assert distance([18, 5, 5], [18, 8, 9]) == pytest.approx(5)


def test_solvent_is_its_own_best_match():
    r = rank_solvents("CC(C)=O")
    assert r.name[0] == "Acetone" and r.Ra[0] == 0


def test_immiscible_pairs_are_caught():
    for a, b in [("Hexane", "Methanol"), ("Hexane", "DMSO"), ("Heptane", "DMF"), ("Diethyl ether", "DMSO"),
                 ("Cyclohexane", "Acetonitrile"), ("Toluene", "Ethylene glycol")]:
        assert chi(a, b) > 2
    for a, b in [("Hexane", "Ethyl acetate"), ("Dichloromethane", "Methanol"), ("Acetone", "Ethanol")]:
        assert chi(a, b) < 2


def test_blend_recovers_a_known_mixture():
    mix = 0.7 * S.loc["Acetone", TARGETS] + 0.3 * S.loc["Ethanol", TARGETS]
    pair = load_solvents().query("name in ['Acetone', 'Ethanol']")
    b = rank_blends(mix.values.astype(float), pair)
    assert b.blend[0] == "70% Acetone + 30% Ethanol" and b.Ra[0] == pytest.approx(0, abs=0.01)


def test_r0_and_filters():
    r = rank_solvents((18.5, 4.5, 2.9), r0=5.3, no_halogens=True, bp_max=120, exclude=["toluene"])
    assert np.allclose(r.RED, r.Ra / 5.3, atol=0.01)
    assert (r.bp_C <= 120).all() and not r.smiles.str.contains("Cl").any() and "Toluene" not in set(r.name)
    assert "Methanol" not in set(r[r.RED < 1].name)


def test_own_solvent_list(tmp_path, capsys):
    f = tmp_path / "mine.csv"
    pd.DataFrame({"name": ["My acetone", "mystery", "Butyl hexanoate"],
                  "SMILES": ["CC(=O)C", "xx", "CCCCCC(=O)OCCCC"]}).to_csv(f, index=False)
    s = load_solvents(f).set_index("name")
    assert s.loc["My acetone", "dP"] == 10.4 and not s.loc["My acetone", "predicted"]
    assert s.loc["Butyl hexanoate", "dD"] > 14
    assert "mystery" in capsys.readouterr().out
    g = tmp_path / "cas.csv"
    pd.DataFrame({"cas": ["79-20-9"]}).to_csv(g, index=False)
    assert load_solvents(g).name[0] == "Methyl Acetate"


def test_every_blend_component_earns_its_place():
    b = rank_blends((18.3, 11.3, 13.0), components=3)
    assert (b.Ra <= b.best_component_Ra - 0.49).all()
    assert (b.blend.str.count(r"\+") <= 2).all()

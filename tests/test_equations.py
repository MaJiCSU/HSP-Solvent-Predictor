import numpy as np
import pytest

from hsp.checks import cohesive_energy_check
from hsp.descriptors import is_push_pull, parse
from hsp.equations import equation, explain, latex, show_equations
from hsp.model import load_training, physical_model, predict_hsp
from hsp.physics import TARGETS, PhysicalModel


def test_constants_are_physical():
    c = lambda t: equation(t).set_index("term").constant
    assert all((c(t) > 0).all() for t in ("dD", "dP", "dH"))                    # every term is an attraction
    assert c("dP").between(0.5, 2).all()                                        # theory: about 1
    h = c("dH")
    assert 10 < h.OH < 25 and h.OH > h.amide_NH > h.amine_NH > h.SH > 0         # kJ/mol, usual order of strength


def test_explain_adds_up_to_the_prediction():
    e, p = explain("CCO"), predict_hsp("CCO").iloc[0]
    for t in TARGETS:
        g = e[e.target == t].set_index("term").energy
        assert g.drop("TOTAL").sum() == pytest.approx(g.TOTAL, abs=0.3)
        assert np.sqrt(g.TOTAL) == pytest.approx(p[t], abs=0.1)


def test_physics_scales_with_volume_and_symmetry():
    p = predict_hsp(["CO", "CCO", "CCCCO", "CCCCCCCCO", "CCCCCC", "c1ccccc1"])
    assert p.dH[:4].is_monotonic_decreasing                                     # one O-H diluted by volume
    assert p.dH[4] == 0 and p.dP[4] < 1 and p.dD[5] > p.dD[4]                   # hexane; benzene is more polarisable


def test_constants_file_matches_a_refit():
    df, raw = load_training(public=True)
    m = PhysicalModel().fit(raw, df.Vm.values, df[TARGETS].values)
    for t in TARGETS:
        assert np.allclose(m.constants[t], physical_model().constants[t], rtol=0.01)


def test_display(capsys):
    show_equations("dP")
    out = capsys.readouterr().out
    assert "dP^2" in out and "held-out" in out
    assert latex("dH").count("{") == latex("dH").count("}")
    with pytest.raises(ValueError):
        equation("dX")


def test_push_pull_needs_conjugation():
    yes = ["O=Cc1ccco1", "COc1ccc(C=O)cc1", "Nc1ccc([N+](=O)[O-])cc1"]
    no = ["COc1cccc(C=O)c1", "O=Cc1ccccc1", "c1cscn1", "CN(C)C=O"]        # meta, no donor, no acceptor, amide
    assert all(is_push_pull(parse(s)) for s in yes) and not any(is_push_pull(parse(s)) for s in no)


def test_thiazole_is_the_least_consistent_entry():
    assert cohesive_energy_check().name[0] == "Thiazole"

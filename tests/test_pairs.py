import numpy as np
import pytest

from hsp.model import TARGETS
from hsp.pairs import (Solute, drying_curve, fractional_blends, good_solvents, hbond_AB, measured_solubility, overestimated,
                       selective_solvents, shared_blends, shared_solvents, solubility)
from hsp.solvents import load_solvents

P = Solute("Paracetamol", "CC(=O)Nc1ccc(O)cc1", 170.4, 27.1, 99.8)
Y = Solute("Pyrene", "c1cc2ccc3cccc4ccc(c1)c2c34", 150.7, 17.36)


def test_ideal_solubility_matches_published():
    assert np.exp(P.ln_crystal(298.15)) == pytest.approx(0.0818, abs=0.001)     # Granberg & Rasmuson, Table 5
    assert Solute("x", P.smiles).ln_crystal(298.15) == 0


def test_estimates_are_within_the_stated_error():
    m = measured_solubility()
    for s in (P, Y):
        x = m[m.solute == s.name].rename(columns={"solvent_smiles": "smiles"})
        x = x[~overestimated(s, x)]
        e = np.log10(solubility(s, x[TARGETS].values, x.Vm.values, x.T_C.mean(), hbond_AB(x)) / x.g_per_L)
        assert np.sqrt((e ** 2).mean()) < 0.6 and e.abs().max() < 1.5


def test_solubility_rises_with_temperature_and_falls_with_distance():
    f = lambda d, T: solubility(P, P.HSP[None] - [d, 0, 0], np.array([80.0]), T)[0]
    assert f(0, 25) > f(2, 25) > f(4, 25) and f(2, 50) > f(2, 25)


def test_lists():
    g = good_solvents(P)
    assert g.bp_C.is_monotonic_increasing and "Ethanol" in set(g.name)
    assert not {"Dichloromethane", "Toluene"} & set(g.name)                     # measured: below 1 g/kg
    assert "Acetone" in set(shared_solvents(P, Y, top=30).name)
    assert (shared_blends(P, Y).gain > 1).all()
    assert "Methanol" in set(selective_solvents(P, Y).name)
    assert {"Toluene", "Cyclohexane"} <= set(selective_solvents(Y, P).name)


def test_order_reverses_with_the_high_boiler():
    a, b = fractional_blends(P, Y, no_halogens=True), fractional_blends(Y, P, no_halogens=True)
    assert len(a) and len(b) and not set(a.blend) & set(b.blend)
    assert (a.start_mL > a.stop_mL).all() and (b.start_mL > b.stop_mL).all()
    s = load_solvents().set_index("name")
    assert (s.bp_C[a.high].values > s.bp_C[a.low].values).all()


def test_drying_curve():
    t = drying_curve([P, Y], "Acetone", "Toluene", 0.5)
    assert t.mL_left.is_monotonic_decreasing and t.Paracetamol[0] == t.Pyrene[0] == 0
    assert t["low_boiler_%"].iloc[-1] < 1 and t.Paracetamol.iloc[-1] > 95       # acetone leaves first
    assert (t.Paracetamol > 0).idxmax() < (t.Pyrene > 0).idxmax()

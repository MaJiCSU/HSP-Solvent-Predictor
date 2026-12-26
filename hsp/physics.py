"""The physical equations behind predict_hsp.

Hansen's parameters are cohesive energies per volume, split by type of attraction, so each one is written as

    delta^2 = sum of (interaction energy) / V

dD  London dispersion: energy density goes as (polarisability / V)^2, from the molar refractivity R.
    Two terms are empirical: a constant (London's formula alone cannot give the values of saturated liquids)
    and one for rings, which lose less energy to internal motion and pack closely.
dP  Electrostatics of a molecule and a neighbour lined up at distance r, with r^3 = V / N_A:
    dipoles mu^2 / (4 pi e0 r^3) and quadrupoles Q^2 / (4 pi e0 r^5). The constants are plain numbers
    that should be near 1 if this picture is right.
dH  Number of hydrogen bonds of each kind times the energy of one bond. The constants are energies in kJ/mol.

Only the constants are fitted. They are kept, with their SDs, in data/hsp_constants.json (python -m hsp.train).
"""
import json

import numpy as np
from scipy.optimize import least_squares

from .descriptors import VOLUME_COLUMNS

TARGETS = ["dD", "dP", "dH"]
PER_A3 = 0.60221                    # cm3/mol -> A^3 per molecule: divide by this
DEBYE2 = 60.221                     # 1 D^2 / A^3 in kJ/mol


def _bonds(*columns):
    """Number per volume of the things in these raw-descriptor columns; a leading '-' subtracts."""
    return lambda r, V: 1000 * sum(-r[c[1:]].values if c[0] == "-" else r[c].values for c in columns) / V


# target -> [(key, LaTeX, meaning of the constant, unit, energy density in MPa per unit of the constant)]
TERMS = {
    "dD": [
        ("base", r"{c}", "cohesion not described by London's formula (empirical)", "MPa", lambda r, V: np.ones(len(V))),
        ("london", r"{c}\left(\frac{R}{V}\right)^{2}", "dispersion: strength per (polarisability density)^2", "MPa",
         lambda r, V: (r.refractivity.values / V) ** 2),
        ("rings", r"{c}\,\frac{100\,N_{ring}}{V}", "closer packing of rings (empirical)", "MPa per ring in 100 cm3",
         lambda r, V: 100 * r.rings.values / V)],
    "dP": [
        ("dipole", r"{c}\,\frac{\mu^{2}}{4\pi\varepsilon_0 r^{3}V}", "dipole-dipole, 1 = one aligned pair", "none",
         lambda r, V: 1000 * DEBYE2 * r.dipole.values ** 2 / (V / PER_A3) / V),
        ("quadrupole", r"{c}\,\frac{Q^{2}}{4\pi\varepsilon_0 r^{5}V}", "quadrupole-quadrupole", "none",
         lambda r, V: 1000 * DEBYE2 * r.quadrupole.values ** 2 / (V / PER_A3) ** (5 / 3) / V)],
    "dH": [(k, rf"{{c}}\,\frac{{N_{{\rm {s}}}}}{{V}}", m, "kJ/mol", _bonds(*c)) for k, s, m, c in (
        ("OH", "OH", "alcohol and phenol O-H", ("oh_alcohol", "oh_phenol")),
        ("acid_OH", "COOH", "carboxylic acid O-H (partly used up inside dimers)", ("oh_acid",)),
        ("amide_NH", "NH(amide)", "amide, pyrrole-type and other N-H or O-H", ("nh_amide", "xh_other")),
        ("amine_NH", "NH(amine)", "amine N-H", ("nh_amine",)),
        ("SH", "SH", "thiol S-H", ("sh",)),
        ("acceptor", "N,O", "each N or O acceptor (weak C-H...N/O contacts); a nitro group is one", ("hba", "-nitro")),
        ("aromatic", "arom", "each aromatic atom (weak C-H...pi contacts)", ("aromatic",)),
        ("halogen", "Cl,Br,I", "each Cl, Br or I (very weak acceptor)", ("n_Cl", "n_Br", "n_I")))],
}


class VolumeModel:
    """Molar volume from atom counts and the van der Waals volume: each adds a fixed amount."""

    def fit(self, raw, V):
        from sklearn.linear_model import HuberRegressor
        ok = np.isfinite(np.asarray(V, float))
        X = raw.loc[ok, VOLUME_COLUMNS].values.astype(float)
        m, s = X.mean(0), np.where(X.std(0) > 0, X.std(0), 1)
        h = HuberRegressor(alpha=1, max_iter=2000).fit((X - m) / s, np.asarray(V, float)[ok])
        self.coef = h.coef_ / s
        self.base = float(h.intercept_ - self.coef @ m)
        return self

    def predict(self, raw):
        return np.maximum(self.base + raw[VOLUME_COLUMNS].values.astype(float) @ self.coef, 15.0)


def energies(target, raw, V):
    """Energy density of each term per unit of its constant: molecules x terms."""
    return np.column_stack([f(raw, V) for *_, f in TERMS[target]]).astype(float)


def fit_constants(target, raw, V, y):
    """Constants >= 0 (every term is an attraction) by robust least squares on delta itself."""
    X, y = energies(target, raw, V), np.asarray(y, float)
    scale = np.maximum(np.quantile(X, .9, axis=0), X.max(0) / 10)
    scale = np.where(scale > 0, scale, 1)
    f = lambda c: np.sqrt(X @ (c / scale) + 1e-6) - y
    start = np.full(X.shape[1], (y ** 2).mean() / X.shape[1])
    return least_squares(f, start, bounds=(0, np.inf), loss="soft_l1").x / scale


class PhysicalModel:
    def fit(self, raw, V, Y):
        self.volume = VolumeModel().fit(raw, V)
        v = self.volume.predict(raw)
        self.constants = {t: fit_constants(t, raw, v, np.asarray(Y)[:, i]) for i, t in enumerate(TARGETS)}
        self.sd = {t: np.full(len(TERMS[t]), np.nan) for t in TARGETS}
        self.error = np.full(3, np.nan)
        self.accuracy, self.max_volume = {}, float(np.nanmax(V))
        self.elements = {c for c in raw if c.startswith("n_") and c[2:3].isupper() and raw[c].any()}
        return self

    def predict_raw(self, raw):
        """dD, dP, dH and their typical errors (molecules x 3), and molar volume."""
        V = self.volume.predict(raw)
        d = np.column_stack([np.sqrt(energies(t, raw, V) @ self.constants[t]) for t in TARGETS])
        return d, np.tile(self.error, (len(d), 1)), V

    def save(self, path, note):
        r = lambda x: float(f"{x:.5g}")
        out = {"note": note, "constants": {t: {k: {"value": r(c), "sd": r(s), "unit": u, "meaning": m}
                                               for (k, _, m, u, _), c, s in zip(TERMS[t], self.constants[t], self.sd[t])}
                                           for t in TARGETS},
               "typical_error": dict(zip(TARGETS, map(r, self.error))), "accuracy": self.accuracy,
               "volume": {"base": r(self.volume.base), **{k: r(c) for k, c in zip(VOLUME_COLUMNS, self.volume.coef)}},
               "largest_volume": self.max_volume, "elements": sorted(e[2:] for e in self.elements)}
        path.write_text(json.dumps(out, indent=1) + "\n")

    @classmethod
    def load(cls, path):
        d, m = json.loads(path.read_text()), cls()
        m.volume = VolumeModel()
        m.volume.base, m.volume.coef = d["volume"]["base"], np.array([d["volume"][k] for k in VOLUME_COLUMNS])
        for name, key in (("constants", "value"), ("sd", "sd")):
            setattr(m, name, {t: np.array([d["constants"][t][k][key] for k, *_ in TERMS[t]]) for t in TARGETS})
        m.error, m.accuracy = np.array([d["typical_error"][t] for t in TARGETS]), d["accuracy"]
        m.max_volume, m.elements = d["largest_volume"], {"n_" + e for e in d["elements"]}
        return m

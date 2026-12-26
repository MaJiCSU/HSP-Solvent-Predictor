"""Optional machine-learning comparison (SVR + Gaussian process + extra trees). It is NOT what predict_hsp returns.

It learns its own formula from the data, so it is more accurate but explains nothing. Its use here is to flag molecules
where the physical equations may be missing something: predict_hsp(smiles, compare_ml=True).
Trained the first time it is needed (under a minute) and kept in hsp_model.joblib next to the dataset. That file holds the
training values, so it is not published.
"""
from functools import lru_cache

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct, WhiteKernel
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from .data import ACTIVE
from .descriptors import features
from .model import load_training
from .physics import TARGETS, VolumeModel

MODEL = ACTIVE / "hsp_model.joblib"


def gp():
    kernel = (ConstantKernel(2.0) * RBF(6.0) + ConstantKernel(0.02) * DotProduct(1.0)
              + WhiteKernel(0.12))
    return make_pipeline(StandardScaler(),
                         GaussianProcessRegressor(kernel, optimizer=None, normalize_y=True))


def svr():
    return make_pipeline(StandardScaler(), SVR(C=10, epsilon=0.3, gamma=0.02))


def trees():
    return ExtraTreesRegressor(200, min_samples_leaf=2, max_features=0.4, random_state=0)


class HSPModel:
    """Raw descriptors -> dD, dP, dH (MPa^0.5) and molar volume (cm3/mol)."""

    def fit(self, df, raw, scale=(1.0, 1.0, 1.0)):
        self.volume = VolumeModel().fit(raw, df.Vm.values)
        X = features(raw, self.volume.predict(raw)).values
        self.parts = [[m().fit(X, df[t].values) for m in (svr, gp, trees)] for t in TARGETS]
        self.scale = np.asarray(scale, float)
        self.max_volume = float(np.nanmax(df.Vm))
        self.elements = {c for c in raw if c.startswith("n_") and c[2:3].isupper() and raw[c].any()}
        return self

    def predict_raw(self, raw):
        """Mean and calibrated standard error, arrays of shape (molecules, 3); and volume."""
        V = self.volume.predict(raw)
        X = features(raw, V).values
        mean, sd = [], []
        for s, g, t in self.parts:
            g_mean, g_sd = g.predict(X, return_std=True)
            mean.append((s.predict(X) + g_mean + t.predict(X)) / 3)
            sd.append(g_sd)
        return np.maximum(np.array(mean).T, 0), np.array(sd).T * self.scale, V


def calibration(df, raw):
    """Scale factors so that about 68% of held-out families fall within +/- 1 error bar."""
    from .evaluate import fingerprints, splits
    z = []
    for name, tr, te in splits(df, fingerprints(df.smiles)):
        if name == "cluster":
            m = HSPModel().fit(df.iloc[tr].reset_index(drop=True), raw.iloc[tr].reset_index(drop=True))
            mean, sd, _ = m.predict_raw(raw.iloc[te])
            z.append(np.abs(mean - df[TARGETS].values[te]) / sd)
    return np.quantile(np.vstack(z), 0.68, axis=0)


def train():
    df, raw = load_training()
    scale = calibration(df, raw)
    model = HSPModel().fit(df, raw, scale)
    joblib.dump(model, MODEL, compress=3)
    print(f"Trained on {len(df)} compounds; error-bar scale {np.round(scale, 2)} -> {MODEL.name}")
    return model


@lru_cache(1)
def load_ml():
    if MODEL.exists():
        try:
            m = joblib.load(MODEL)
            if hasattr(m.volume, "coef"):
                return m
        except Exception:                                   # saved by an older version of the code or of scikit-learn
            pass
    print("Training the machine-learning comparison (first use only)...", flush=True)
    return train()

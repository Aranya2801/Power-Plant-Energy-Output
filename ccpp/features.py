"""Physics-motivated features.

Idea: a gas turbine is roughly a constant-volume-flow machine, so the
mass of air it swallows (and hence the fuel it can burn) scales with
the density of the intake air. Density depends on all three ambient
variables - temperature, pressure and humidity - which the raw features
only give the model separately.

The steam side is driven by the condenser (exhaust vacuum V), which is
already a direct measurement, so I leave it alone.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

R_DRY = 287.058    # J/(kg K)
R_VAPOUR = 461.495  # J/(kg K)


def saturation_vapour_pressure(t_c):
    """Magnus-Tetens approximation, returns hPa (= mbar). Good to ~0.1% for 0-50 C."""
    return 6.1094 * np.exp(17.625 * t_c / (t_c + 243.04))


def humid_air_density(at, ap, rh):
    """Density of moist air in kg/m^3 from T (C), P (mbar), RH (%)."""
    t_k = at + 273.15
    p_v = (np.clip(rh, 0, 100) / 100.0) * saturation_vapour_pressure(at)  # mbar
    p_d = ap - p_v
    # mbar -> Pa is *100
    return (p_d * 100) / (R_DRY * t_k) + (p_v * 100) / (R_VAPOUR * t_k)


def add_physics_features(X):
    X = pd.DataFrame(X).copy()
    X["rho"] = humid_air_density(X["AT"], X["AP"], X["RH"])
    # absolute humidity (water vapour pressure) is more meaningful than RH
    X["p_vap"] = (X["RH"] / 100.0) * saturation_vapour_pressure(X["AT"])
    return X


class PhysicsFeatures(BaseEstimator, TransformerMixin):
    """sklearn wrapper so the features can sit inside a Pipeline / CV loop."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return add_physics_features(X)

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else ["AT", "V", "AP", "RH"]
        return np.array(base + ["rho", "p_vap"])

"""Model zoo used in the benchmark.

Hyperparameters came from a bit of manual trial and error on a single
random 50/50 split, not a proper nested search, so the CV numbers are
very slightly optimistic for the tuned models (see README, limitations).
Everything is wrapped in a Pipeline so scaling / feature engineering is
re-fit inside each CV fold.
"""
import lightgbm as lgb
import xgboost as xgb
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    BaggingRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from .features import PhysicsFeatures

SEED = 42

# Monotone constraints. "naive" follows the sign of the marginal
# correlations. "physics" only constrains AT, which is the one direction
# I'm confident about from Brayton-cycle theory (hotter intake air ->
# less dense -> less mass flow -> less power). The naive version turns
# out to hurt a lot, because V's marginal correlation is mostly AT in
# disguise (see README).
MONOTONE = {
    "naive": {"AT": -1, "V": -1, "AP": 1, "RH": 0},
    "physics": {"AT": -1, "V": 0, "AP": 0, "RH": 0},
}


def _scaled_target(model):
    # SVR / MLP behave much better when y is also standardised
    return TransformedTargetRegressor(regressor=model, transformer=StandardScaler())


def lgbm(**kw):
    params = dict(
        n_estimators=1500, learning_rate=0.03, num_leaves=31, min_child_samples=10,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.9, reg_lambda=1.0,
        random_state=SEED, verbose=-1, n_jobs=1,
    )
    params.update(kw)
    return lgb.LGBMRegressor(**params)


def get_models(physics=False):
    """Return {name: estimator}. physics=True prepends the density features."""
    pre = [PhysicsFeatures()] if physics else []

    models = {
        "Linear": make_pipeline(*pre, StandardScaler(), LinearRegression()),
        "Poly-2 Ridge": make_pipeline(
            *pre, StandardScaler(), PolynomialFeatures(2), RidgeCV(alphas=[0.01, 0.1, 1, 10])
        ),
        "Poly-3 Ridge": make_pipeline(
            *pre, StandardScaler(), PolynomialFeatures(3), RidgeCV(alphas=[0.01, 0.1, 1, 10])
        ),
        "kNN (k=7)": make_pipeline(
            *pre, StandardScaler(), KNeighborsRegressor(n_neighbors=7, weights="distance")
        ),
        "SVR (RBF)": make_pipeline(
            *pre, StandardScaler(), _scaled_target(SVR(C=10, epsilon=0.05, gamma="scale"))
        ),
        "MLP": make_pipeline(
            *pre, StandardScaler(),
            _scaled_target(MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-4,
                                        learning_rate_init=1e-3, max_iter=2000,
                                        early_stopping=True, n_iter_no_change=30,
                                        random_state=SEED)),
        ),
        # rough stand-in for the paper's best model (bagged REPTree)
        "Bagged trees": make_pipeline(
            *pre, BaggingRegressor(DecisionTreeRegressor(min_samples_leaf=3),
                                   n_estimators=10, random_state=SEED)
        ),
        "Random forest": make_pipeline(
            *pre, RandomForestRegressor(n_estimators=400, min_samples_leaf=1,
                                        max_features=0.6, n_jobs=-1, random_state=SEED)
        ),
        "Extra trees": make_pipeline(
            *pre, ExtraTreesRegressor(n_estimators=400, min_samples_leaf=1,
                                      max_features=0.8, n_jobs=-1, random_state=SEED)
        ),
        "HistGB": make_pipeline(
            *pre, HistGradientBoostingRegressor(max_iter=1500, learning_rate=0.05,
                                                max_leaf_nodes=31, min_samples_leaf=10,
                                                l2_regularization=1.0, random_state=SEED)
        ),
        "XGBoost": make_pipeline(
            *pre, xgb.XGBRegressor(n_estimators=1500, learning_rate=0.03, max_depth=6,
                                   min_child_weight=3, subsample=0.8, colsample_bytree=0.9,
                                   reg_lambda=1.0, random_state=SEED, n_jobs=1)
        ),
        "LightGBM": make_pipeline(*pre, lgbm()),
    }
    return models


def monotone_lgbm(kind="physics", feature_order=("AT", "V", "AP", "RH")):
    return lgbm(monotone_constraints=[MONOTONE[kind][f] for f in feature_order])

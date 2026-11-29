import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from ccpp import FEATURES, get_xy, load_ccpp
from ccpp.conformal import SplitConformal, coverage_and_width
from ccpp.evaluation import combined_5x2cv_ftest, five_by_two_splits, regression_metrics
from ccpp.features import add_physics_features, humid_air_density


@pytest.fixture(scope="module")
def df():
    return load_ccpp()


def test_load_shape_and_columns(df):
    assert list(df.columns) == FEATURES + ["PE"]
    assert len(df) == 9568 - 41  # duplicates removed
    assert not df.isna().any().any()


def test_keep_duplicates_option():
    assert len(load_ccpp(drop_duplicates=False)) == 9568


def test_dry_air_density_at_standard_conditions():
    # ~1.225 kg/m3 at 15 C, 1013.25 mbar, dry air
    assert humid_air_density(15.0, 1013.25, 0.0) == pytest.approx(1.225, abs=0.002)


def test_humid_air_is_lighter():
    assert humid_air_density(30.0, 1013.0, 90.0) < humid_air_density(30.0, 1013.0, 10.0)


def test_physics_features_added(df):
    out = add_physics_features(df[FEATURES].head(20))
    assert {"rho", "p_vap"} <= set(out.columns)
    assert out["rho"].between(1.0, 1.4).all()


def test_5x2_splits_partition_data():
    n = 101
    splits = list(five_by_two_splits(n))
    assert len(splits) == 10
    for _, _, tr, te in splits:
        assert len(np.intersect1d(tr, te)) == 0
        assert len(tr) + len(te) == n


def test_ftest_identical_models():
    e = np.random.default_rng(0).normal(4, 0.1, size=(5, 2))
    _, p = combined_5x2cv_ftest(e, e)
    assert p == 1.0


def test_ftest_detects_large_gap():
    rng = np.random.default_rng(0)
    a = rng.normal(4.0, 0.05, size=(5, 2))
    b = a + 1.0 + rng.normal(0, 0.05, size=(5, 2))
    _, p = combined_5x2cv_ftest(a, b)
    assert p < 0.01


def test_metrics_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0])
    m = regression_metrics(y, y)
    assert m["RMSE"] == 0 and m["MAE"] == 0 and m["R2"] == 1


def test_split_conformal_covers(df):
    X, y = get_xy(df)
    rng = np.random.default_rng(1)
    idx = rng.permutation(len(X))
    f, c, t = idx[:4000], idx[4000:6500], idx[6500:]
    sc = SplitConformal(LinearRegression(), alpha=0.1).fit(X.iloc[f], y.iloc[f],
                                                          X.iloc[c], y.iloc[c])
    _, lo, hi = sc.predict(X.iloc[t])
    cov, width = coverage_and_width(y.iloc[t], lo, hi)
    assert 0.87 < cov < 0.93
    assert width > 0

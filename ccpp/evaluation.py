"""Cross-validation and significance testing.

Tufekci (2014) used 5x2 cross-validation, so I use the same protocol to
keep the numbers comparable with the paper. 5x2 CV also has a proper
paired test (Alpaydin's combined F-test), which is the main reason I
didn't just do a single 10-fold run.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold


def regression_metrics(y_true, y_pred):
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def five_by_two_splits(n, seed=0):
    """Yield (rep, fold, train_idx, test_idx) for 5 repetitions of 2-fold CV."""
    for rep in range(5):
        kf = KFold(n_splits=2, shuffle=True, random_state=seed + rep)
        for fold, (tr, te) in enumerate(kf.split(np.arange(n))):
            yield rep, fold, tr, te


def run_5x2cv(models, X, y, seed=0, verbose=True):
    """Evaluate every model on the *same* 10 splits.

    Returns a long DataFrame: one row per (model, rep, fold).
    """
    X = pd.DataFrame(X).reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)
    rows = []
    splits = list(five_by_two_splits(len(X), seed))
    for name, model in models.items():
        for rep, fold, tr, te in splits:
            m = clone(model).fit(X.iloc[tr], y.iloc[tr])
            pred = m.predict(X.iloc[te])
            rows.append({"model": name, "rep": rep, "fold": fold,
                         **regression_metrics(y.iloc[te], pred)})
        if verbose:
            r = pd.DataFrame([r for r in rows if r["model"] == name])
            print(f"  {name:<16} RMSE {r.RMSE.mean():.3f} +/- {r.RMSE.std():.3f}")
    return pd.DataFrame(rows)


def summarise(cv_df):
    agg = cv_df.groupby("model").agg(
        RMSE=("RMSE", "mean"), RMSE_sd=("RMSE", "std"),
        MAE=("MAE", "mean"), MAE_sd=("MAE", "std"),
        R2=("R2", "mean"),
    )
    return agg.sort_values("RMSE")


def combined_5x2cv_ftest(err_a, err_b):
    """Alpaydin (1999) combined 5x2cv F-test.

    err_a, err_b: arrays of shape (5, 2) with the per-fold loss of two
    models on identical splits. Returns (F, p). Under H0 F ~ F(10, 5).
    """
    d = np.asarray(err_a) - np.asarray(err_b)
    if d.shape != (5, 2):
        raise ValueError("expected 5x2 array of fold errors")
    d_bar = d.mean(axis=1, keepdims=True)
    s2 = ((d - d_bar) ** 2).sum(axis=1)
    denom = 2 * s2.sum()
    if denom == 0:
        return 0.0, 1.0
    f = (d ** 2).sum() / denom
    p = 1 - stats.f.cdf(f, 10, 5)
    return float(f), float(p)


def pairwise_tests(cv_df, reference, metric="RMSE"):
    """Compare every model against `reference` with the 5x2cv F-test."""
    def grid(name):
        sub = cv_df[cv_df.model == name].sort_values(["rep", "fold"])
        return sub[metric].to_numpy().reshape(5, 2)

    ref = grid(reference)
    out = []
    for name in cv_df.model.unique():
        if name == reference:
            continue
        f, p = combined_5x2cv_ftest(grid(name), ref)
        out.append({"model": name, "vs": reference,
                    f"delta_{metric}": float(grid(name).mean() - ref.mean()),
                    "F": f, "p_value": p})
    return pd.DataFrame(out).sort_values(f"delta_{metric}")

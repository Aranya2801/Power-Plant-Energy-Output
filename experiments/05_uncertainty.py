"""90% prediction intervals: raw quantile regression vs conformal.

Split: 60% fit / 20% calibration / 20% test, repeated over 10 seeds.
Then the same thing under the temperature shift from 04_extrapolation,
to see whether the coverage guarantee survives (it shouldn't - the
guarantee needs exchangeability).
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from ccpp import get_xy
from ccpp.conformal import CQR, SplitConformal, coverage_and_width
from ccpp.models import lgbm
from ccpp.plotting import RES_DIR, save, setup

setup()
ALPHA = 0.10
X, y = get_xy()

point = lgbm()
q_lo = lgbm(objective="quantile", alpha=ALPHA / 2)
q_hi = lgbm(objective="quantile", alpha=1 - ALPHA / 2)


def evaluate(Xf, yf, Xc, yc, Xt, yt):
    out = {}
    # 1) plain quantile regression, no calibration
    lo = clone(q_lo).fit(Xf, yf).predict(Xt)
    hi = clone(q_hi).fit(Xf, yf).predict(Xt)
    out["Quantile LGBM (uncalibrated)"] = (lo, hi)
    # 2) split conformal around the point model
    _, lo, hi = SplitConformal(point, ALPHA).fit(Xf, yf, Xc, yc).predict(Xt)
    out["Split conformal"] = (lo, hi)
    # 3) CQR
    _, lo, hi = CQR(q_lo, q_hi, ALPHA).fit(Xf, yf, Xc, yc).predict(Xt)
    out["CQR"] = (lo, hi)
    return out


rows = []
bin_rows = []
at_bins = np.quantile(X["AT"], np.linspace(0, 1, 6))
for seed in range(10):
    Xa, Xt, ya, yt = train_test_split(X, y, test_size=0.2, random_state=seed)
    Xf, Xc, yf, yc = train_test_split(Xa, ya, test_size=0.25, random_state=seed)
    for method, (lo, hi) in evaluate(Xf, yf, Xc, yc, Xt, yt).items():
        cov, w = coverage_and_width(yt, lo, hi)
        rows.append({"setting": "random", "method": method, "seed": seed,
                     "coverage": cov, "width": w})
        # conditional coverage by AT quintile
        b = np.clip(np.digitize(Xt["AT"], at_bins[1:-1]), 0, 4)
        for k in range(5):
            m = b == k
            c, wk = coverage_and_width(yt[m], lo[m], hi[m])
            bin_rows.append({"method": method, "seed": seed, "AT_quintile": k + 1,
                             "coverage": c, "width": wk})
    print("seed", seed, "done")

# shift: fit + calibrate on cool hours, test on hot hours
cut = X["AT"].quantile(0.8)
hot = X["AT"] > cut
for seed in range(5):
    Xf, Xc, yf, yc = train_test_split(X[~hot], y[~hot], test_size=0.25, random_state=seed)
    for method, (lo, hi) in evaluate(Xf, yf, Xc, yc, X[hot], y[hot]).items():
        cov, w = coverage_and_width(y[hot], lo, hi)
        rows.append({"setting": "hot (shift)", "method": method, "seed": seed,
                     "coverage": cov, "width": w})

res = pd.DataFrame(rows)
res.to_csv(RES_DIR / "intervals_raw.csv", index=False)
summary = res.groupby(["setting", "method"]).agg(
    coverage=("coverage", "mean"), coverage_sd=("coverage", "std"),
    width=("width", "mean")).round(3)
summary.to_csv(RES_DIR / "intervals_summary.csv")
print(summary)

cond = pd.DataFrame(bin_rows).groupby(["method", "AT_quintile"]).mean(numeric_only=True)
cond = cond.drop(columns="seed").round(3)
cond.to_csv(RES_DIR / "intervals_by_AT.csv")
print(cond)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for method, g in cond.reset_index().groupby("method"):
    axes[0].plot(g.AT_quintile, g.coverage, marker="o", label=method)
    axes[1].plot(g.AT_quintile, g.width, marker="o", label=method)
axes[0].axhline(1 - ALPHA, c="k", ls="--", lw=0.8)
axes[0].set_ylabel("Empirical coverage")
axes[1].set_ylabel("Mean interval width (MW)")
for ax in axes:
    ax.set_xlabel("AT quintile (1 = coolest)")
    ax.set_xticks(range(1, 6))
axes[0].legend(fontsize=8)
fig.suptitle("Target coverage 90%, random 60/20/20 split, 10 seeds", fontsize=10)
save(fig, "interval_coverage_by_AT.png")

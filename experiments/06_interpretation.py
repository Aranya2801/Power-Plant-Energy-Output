"""What has the LightGBM model actually learned?

Permutation importance on held-out data + partial dependence / ICE.
I use permutation importance rather than the built-in split gain,
because gain importance is biased toward features with many unique
values and AT/V are correlated (VIF ~6 and ~4).
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.model_selection import train_test_split

from ccpp import FEATURES, get_xy
from ccpp.models import lgbm
from ccpp.plotting import LABELS, RES_DIR, save, setup

setup()
X, y = get_xy()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=7)
model = lgbm().fit(Xtr, ytr)

pi = permutation_importance(model, Xte, yte, n_repeats=30, random_state=0,
                            scoring="neg_root_mean_squared_error")
imp = pd.DataFrame({"feature": FEATURES, "rmse_increase": pi.importances_mean,
                    "sd": pi.importances_std}).sort_values("rmse_increase", ascending=False)
imp.round(3).to_csv(RES_DIR / "permutation_importance.csv", index=False)
print(imp.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(5, 2.8))
ax.barh(imp.feature[::-1], imp.rmse_increase[::-1], xerr=imp.sd[::-1], color="tab:blue")
ax.set_xlabel("Increase in test RMSE when shuffled (MW)")
save(fig, "permutation_importance.png")

# 1D partial dependence with a sample of ICE curves
fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
PartialDependenceDisplay.from_estimator(
    model, Xte, FEATURES, kind="both", subsample=150, random_state=0, ax=axes,
    ice_lines_kw={"alpha": 0.08, "color": "tab:gray"},
    pd_line_kw={"color": "tab:red", "lw": 2},
)
for ax, f in zip(np.ravel(fig.axes[-4:]), FEATURES):
    ax.set_xlabel(LABELS[f])
save(fig, "partial_dependence.png")

# AT x V interaction
fig, ax = plt.subplots(figsize=(5, 4))
PartialDependenceDisplay.from_estimator(model, Xte, [("AT", "V")], ax=ax, grid_resolution=30,
                                        contour_kw={"cmap": "viridis"})
save(fig, "pdp_AT_V.png")

# slopes from the PD curves (MW per unit), useful as sanity check vs physics
from sklearn.inspection import partial_dependence

slopes = {}
for f in FEATURES:
    pd_res = partial_dependence(model, Xte, [f], grid_resolution=50)
    grid, avg = pd_res["grid_values"][0], pd_res["average"][0]
    slopes[f] = np.polyfit(grid, avg, 1)[0]
s = pd.Series(slopes, name="avg_slope_MW_per_unit").round(3)
s.to_csv(RES_DIR / "pd_slopes.csv")
print(s)

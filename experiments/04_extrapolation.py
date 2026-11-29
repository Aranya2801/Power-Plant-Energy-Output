"""How do the models behave on hotter days than they were trained on?

Random CV says the boosted trees win comfortably. But a plant operator
cares about the next heatwave, which by definition sits at the edge of
the training data. Here I train on the coolest 80% of hours (by AT) and
test on the hottest 20%, and compare against an ordinary random 80/20
split of the same size.

Tree ensembles can't predict outside the range of target values they
saw in training, so I expect them to lose a lot of their advantage.
Two monotone-constrained LightGBMs are included: one that constrains
only AT (the physically justified direction) and a naive one that uses
the sign of every marginal correlation.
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
from ccpp.evaluation import regression_metrics
from ccpp.models import get_models, monotone_lgbm
from ccpp.plotting import LABELS, RES_DIR, save, setup

setup()
X, y = get_xy()

raw = get_models(False)
phy = get_models(True)
models = {
    "Linear": raw["Linear"],
    "Linear + physics": phy["Linear"],
    "Poly-2 Ridge": raw["Poly-2 Ridge"],
    "Poly-3 Ridge": raw["Poly-3 Ridge"],
    "kNN (k=7)": raw["kNN (k=7)"],
    "SVR (RBF)": raw["SVR (RBF)"],
    "MLP": raw["MLP"],
    "Random forest": raw["Random forest"],
    "LightGBM": raw["LightGBM"],
    "LightGBM mono (AT only)": monotone_lgbm("physics"),
    "LightGBM mono (naive)": monotone_lgbm("naive"),
}

cut = X["AT"].quantile(0.8)
hot = X["AT"] > cut
print(f"shift split: train AT <= {cut:.2f} C ({(~hot).sum()} rows), test hotter ({hot.sum()} rows)")

rows, preds = [], {}
for seed in range(5):
    Xtr_r, Xte_r, ytr_r, yte_r = train_test_split(X, y, test_size=hot.mean(), random_state=seed)
    for name, m in models.items():
        r = regression_metrics(yte_r, clone(m).fit(Xtr_r, ytr_r).predict(Xte_r))
        rows.append({"model": name, "setting": "random", "seed": seed, **r})

for name, m in models.items():
    fitted = clone(m).fit(X[~hot], y[~hot])
    p = fitted.predict(X[hot])
    preds[name] = p
    r = regression_metrics(y[hot], p)
    r["bias"] = float(np.mean(p - y[hot]))
    rows.append({"model": name, "setting": "hot (extrapolation)", "seed": 0, **r})
    print(f"  {name:<24} hot-test RMSE {r['RMSE']:.3f}  bias {r['bias']:+.2f}")

res = pd.DataFrame(rows)
res.to_csv(RES_DIR / "extrapolation_raw.csv", index=False)
table = res.pivot_table(index="model", columns="setting", values="RMSE", aggfunc="mean")
table["ratio"] = table["hot (extrapolation)"] / table["random"]
bias = res[res.setting.str.startswith("hot")].set_index("model")["bias"]
table["hot_bias"] = bias
table = table.sort_values("hot (extrapolation)").round(3)
table.to_csv(RES_DIR / "extrapolation_summary.csv")
print(table)

# residuals against AT in the hot band, binned
Xh, yh = X[hot], y[hot].to_numpy()
bins = np.linspace(cut, X["AT"].max(), 9)
mid = (bins[:-1] + bins[1:]) / 2
idx = np.digitize(Xh["AT"], bins[1:-1])
fig, ax = plt.subplots(figsize=(7, 4))
for name in ["Linear + physics", "Poly-3 Ridge", "MLP", "Random forest", "LightGBM",
             "LightGBM mono (AT only)"]:
    err = preds[name] - yh
    ax.plot(mid, [err[idx == i].mean() for i in range(len(mid))], marker="o", ms=3, label=name)
ax.axhline(0, c="k", lw=0.8)
ax.set_xlabel(LABELS["AT"] + "  (test band only)")
ax.set_ylabel("Mean error, predicted - actual (MW)")
ax.set_title(f"Trained on AT ≤ {cut:.1f} °C, tested on hotter hours", fontsize=10)
ax.legend(fontsize=8, ncol=2)
save(fig, "extrapolation_bias.png")

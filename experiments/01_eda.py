"""Quick look at the data: distributions, correlations, PE vs each input."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ccpp import FEATURES, load_ccpp
from ccpp.plotting import LABELS, RES_DIR, save, setup

setup()
raw = load_ccpp(drop_duplicates=False)
df = load_ccpp()
print(f"rows in file: {len(raw)}, exact duplicates: {raw.duplicated().sum()}, kept: {len(df)}")

desc = df.describe().T[["mean", "std", "min", "max"]].round(2)
print(desc)
desc.to_csv(RES_DIR / "summary_stats.csv")

corr = df.corr().round(3)
corr.to_csv(RES_DIR / "correlations.csv")
print(corr)

# PE against each input, coloured by AT so the AT/V coupling is visible
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
for ax, f in zip(axes, FEATURES):
    sc = ax.scatter(df[f], df["PE"], c=df["AT"], s=3, alpha=0.5, cmap="coolwarm")
    ax.set_xlabel(LABELS[f])
    ax.set_title(f"r = {corr.loc[f, 'PE']:+.2f}", fontsize=9)
axes[0].set_ylabel(LABELS["PE"])
fig.colorbar(sc, ax=axes, label="AT (°C)", shrink=0.8)
save(fig, "pe_vs_inputs.png")

# correlation heatmap
fig, ax = plt.subplots(figsize=(4.6, 4))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(5), corr.columns)
ax.set_yticks(range(5), corr.columns)
ax.grid(False)
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(corr.iloc[i, j]) > 0.6 else "black")
fig.colorbar(im, ax=ax, shrink=0.8)
save(fig, "correlation.png")

# Variance inflation factors - AT and V are strongly collinear
Xs = (df[FEATURES] - df[FEATURES].mean()) / df[FEATURES].std()
vif = {}
for f in FEATURES:
    others = Xs.drop(columns=f).to_numpy()
    others = np.column_stack([np.ones(len(others)), others])
    beta, *_ = np.linalg.lstsq(others, Xs[f].to_numpy(), rcond=None)
    r2 = 1 - ((Xs[f] - others @ beta) ** 2).sum() / ((Xs[f] - Xs[f].mean()) ** 2).sum()
    vif[f] = 1 / (1 - r2)
vif = pd.Series(vif, name="VIF").round(2)
print(vif)
vif.to_csv(RES_DIR / "vif.csv")

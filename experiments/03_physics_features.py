"""Ablation: does adding humid-air density help?

Same 10 splits as the benchmark, each model with and without the extra
features, compared with the 5x2cv F-test.
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import pandas as pd

from ccpp import get_xy
from ccpp.evaluation import combined_5x2cv_ftest, run_5x2cv
from ccpp.models import get_models
from ccpp.plotting import RES_DIR, setup

setup()
X, y = get_xy()

keep = ["Linear", "Poly-2 Ridge", "Poly-3 Ridge", "kNN (k=7)", "MLP",
        "Random forest", "LightGBM"]
base = {k: v for k, v in get_models(False).items() if k in keep}
phys = {k: v for k, v in get_models(True).items() if k in keep}

print("raw features")
cv_raw = run_5x2cv(base, X, y)
print("raw + physics features")
cv_phy = run_5x2cv(phys, X, y)

rows = []
for m in keep:
    a = cv_raw[cv_raw.model == m].sort_values(["rep", "fold"]).RMSE.to_numpy()
    b = cv_phy[cv_phy.model == m].sort_values(["rep", "fold"]).RMSE.to_numpy()
    f, p = combined_5x2cv_ftest(b.reshape(5, 2), a.reshape(5, 2))
    rows.append({"model": m, "RMSE_raw": a.mean(), "RMSE_physics": b.mean(),
                 "change_pct": 100 * (b.mean() - a.mean()) / a.mean(), "F": f, "p_value": p})

out = pd.DataFrame(rows).round(4)
out.to_csv(RES_DIR / "physics_ablation.csv", index=False)
print(out.to_string(index=False))

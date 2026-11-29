"""Main benchmark: 12 models, 5x2 CV (same protocol as Tufekci 2014)."""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt

from ccpp import get_xy
from ccpp.evaluation import pairwise_tests, run_5x2cv, summarise
from ccpp.models import get_models
from ccpp.plotting import RES_DIR, save, setup

setup()
X, y = get_xy()
print(f"5x2 CV on {len(X)} rows")

cv = run_5x2cv(get_models(physics=False), X, y)
cv.to_csv(RES_DIR / "benchmark_folds.csv", index=False)

table = summarise(cv).round(4)
table.to_csv(RES_DIR / "benchmark_summary.csv")
print(table)

best = table.index[0]
tests = pairwise_tests(cv, reference=best).round(4)
tests.to_csv(RES_DIR / "benchmark_ftests.csv", index=False)
print(f"\n5x2cv F-test against {best}:")
print(tests.to_string(index=False))

# box plot of fold RMSE, ordered best -> worst
order = list(table.index)[::-1]
fig, ax = plt.subplots(figsize=(7, 5))
ax.boxplot([cv[cv.model == m].RMSE for m in order], vert=False, tick_labels=order, widths=0.6)
ax.axvline(3.787, ls="--", c="tab:red", lw=1)
ax.text(3.80, 0.6, "Tüfekci (2014)\nBREP, 3.787", color="tab:red", fontsize=8)
ax.set_xlabel("Test RMSE (MW), 10 folds of 5x2 CV")
save(fig, "benchmark_rmse.png")

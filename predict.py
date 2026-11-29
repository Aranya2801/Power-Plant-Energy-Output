"""Train the final model and predict output for given ambient conditions.

    python predict.py --at 25 --v 60 --ap 1012 --rh 70
    python predict.py --csv my_conditions.csv      # columns AT,V,AP,RH

Prints the point prediction and a 90% conformal interval. Training takes
a few seconds, so I didn't bother saving a pickle.
"""
import argparse
import warnings

import pandas as pd
from sklearn.model_selection import train_test_split

from ccpp import FEATURES, get_xy
from ccpp.conformal import SplitConformal
from ccpp.models import monotone_lgbm

warnings.filterwarnings("ignore")


def build(alpha=0.1, seed=0):
    X, y = get_xy()
    Xf, Xc, yf, yc = train_test_split(X, y, test_size=0.25, random_state=seed)
    # AT-constrained LightGBM: same accuracy as the unconstrained one on
    # random splits, less biased on hot days (experiments/04)
    point = monotone_lgbm("physics").fit(X, y)
    # plain split conformal - CQR wasn't narrower on this data (experiments/05)
    sc = SplitConformal(monotone_lgbm("physics"), alpha).fit(Xf, yf, Xc, yc)
    return point, sc, X


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--at", type=float, help="ambient temperature, C")
    ap.add_argument("--v", type=float, help="exhaust vacuum, cm Hg")
    ap.add_argument("--ap", type=float, help="ambient pressure, mbar")
    ap.add_argument("--rh", type=float, help="relative humidity, %%")
    ap.add_argument("--csv", help="csv file with columns AT,V,AP,RH")
    args = ap.parse_args()

    if args.csv:
        Xq = pd.read_csv(args.csv)[FEATURES]
    elif None not in (args.at, args.v, args.ap, args.rh):
        Xq = pd.DataFrame([[args.at, args.v, args.ap, args.rh]], columns=FEATURES)
    else:
        ap.error("give either --csv or all four of --at --v --ap --rh")

    point, sc, X = build()
    _, lo, hi = sc.predict(Xq)
    out = Xq.copy()
    out["PE_pred"] = point.predict(Xq).round(2)
    out["lo_90"] = lo.round(2)
    out["hi_90"] = hi.round(2)

    # flag inputs outside the training range - predictions there are less trustworthy
    outside = ((Xq < X.min()) | (Xq > X.max())).any(axis=1)
    out["outside_train_range"] = outside
    print(out.to_string(index=False))
    if outside.any():
        print("\nwarning: some rows are outside the range seen in training; "
              "see figures/extrapolation_bias.png for how badly that can go.")


if __name__ == "__main__":
    main()

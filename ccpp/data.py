"""Loading the UCI Combined Cycle Power Plant data.

The xlsx in data/ is the original UCI file (single sheet, 9568 rows).
Column names in the file are long, so I rename them to the short
symbols used in Tufekci (2014): AT, V, AP, RH -> PE.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Power_Plant_Energy_Output.xlsx"

RENAME = {
    "Ambient Temperature": "AT",       # deg C
    "Exhaust Vacuum": "V",             # cm Hg
    "Ambient Pressure": "AP",          # mbar
    "Relative Humidity": "RH",         # %
    "electrical energy output": "PE",  # MW (net hourly output)
}
FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"


def load_ccpp(path=DATA_PATH, drop_duplicates=True):
    """Return the dataset as a DataFrame with short column names.

    There are 41 exact duplicate rows in the file. They are dropped by
    default, otherwise a duplicate can land in both the train and test
    fold and slightly flatter the CV score.
    """
    df = pd.read_excel(path)
    df = df.rename(columns=RENAME)
    missing = set(RENAME.values()) - set(df.columns)
    if missing:
        raise ValueError(f"unexpected file layout, missing columns: {missing}")

    df = df[FEATURES + [TARGET]].astype(float)
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    return df


def get_xy(df=None):
    if df is None:
        df = load_ccpp()
    return df[FEATURES], df[TARGET]

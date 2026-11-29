from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import ROOT

FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"

LABELS = {
    "AT": "Ambient temperature (°C)",
    "V": "Exhaust vacuum (cm Hg)",
    "AP": "Ambient pressure (mbar)",
    "RH": "Relative humidity (%)",
    "PE": "Net output PE (MW)",
}


def setup():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    FIG_DIR.mkdir(exist_ok=True)
    RES_DIR.mkdir(exist_ok=True)


def save(fig, name):
    path = Path(FIG_DIR) / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", path.relative_to(ROOT))

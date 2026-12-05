from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
OUT = ROOT / "figures"

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
BAND = "#f0efec"

METHOD_COLOR = {"P1": SERIES[0], "P2": SERIES[1], "P3": SERIES[2], "P4": SERIES[3],
                "N2V-self": SERIES[6], "N2N-self": SERIES[4]}
METHOD_LABEL = {"P1": "Gaussian σ=1 px", "P2": "Wiener (sharpen)", "P3": "Bragg-ring mask", "P4": "VST+BM3D",
                "N2V-self": "Noise2Void", "N2N-self": "Noise2Noise"}
METHOD_MARK = {"P1": "o", "P2": "v", "P3": "D", "P4": "s", "N2V-self": "^", "N2N-self": "P"}
EST_COLOR = {"gauss128": SERIES[0], "dtft256": SERIES[1], "gpa08": SERIES[2], "gpa15": SERIES[6], "cent15": SERIES[4]}
EST_LABEL = {"gauss128": "Gauss fit, N=128 (frozen protocol)", "dtft256": "DTFT, N=256", "gpa08": "GPA, σk=0.08|g|",
             "gpa15": "GPA, σk=0.15|g|", "cent15": "centroid, σk=0.15|g|"}

MM = 1 / 25.4
WIDTH_1COL, WIDTH_2COL = 85 * MM, 175 * MM


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5, "lines.markersize": 4,
        "savefig.dpi": 300, "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white",
    })


def threshold_band(ax, thr=0.2):
    ax.axhspan(-thr, thr, color=BAND, zorder=0, lw=0)
    ax.axhline(0, color=MUTED, lw=0.6, zorder=1)


def panel_label(ax, s):
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    return OUT / f"{name}.png"

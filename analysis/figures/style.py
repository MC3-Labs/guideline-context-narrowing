"""Shared figure style for the clinical manuscript (palette validated with the dataviz validator:
blue/orange/aqua pass CVD and normal-vision separation; aqua is below 3:1 on the surface, so every
series is also direct-labelled or carries a distinct marker shape)."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
OUT = ROOT / "outputs"; FIG = ROOT / "paper/npjdm/figures"
BLUE, ORANGE, AQUA, NEUTRAL = "#2a78d6", "#eb6834", "#1baf7a", "#c3c2b7"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]  # one hue, light -> dark
MODELS = ["claude-opus-5", "claude-haiku-4-5", "gemini-3.5-flash", "gemini-3.1-pro-preview", "gemini-3.5-flash-lite"]
LABEL = {"claude-opus-5": "Claude Opus 5", "claude-haiku-4-5": "Claude Haiku 4.5", "gemini-3.5-flash": "Gemini 3.5 Flash",
         "gemini-3.1-pro-preview": "Gemini 3.1 Pro", "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite"}
SHORT = {m: LABEL[m].replace("Claude ", "").replace("Gemini ", "").replace("3.5 ", "").replace("3.1 ", "") for m in MODELS}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 8.5, "axes.labelcolor": INK2, "axes.edgecolor": NEUTRAL, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "legend.fontsize": 8, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": SURFACE,
})

def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png"); fig.savefig(FIG / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None}); plt.close(fig)
    print("wrote", FIG / f"{name}.png")

#!/usr/bin/env python3
"""Fig 1 — change in question-level rubric score vs no context, 5 models x 7 context conditions (v2 judge)."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from style import *
t = pd.read_csv(OUT / "v2/multiplicity_primary.csv")
C = ["rel k=3", "rel k=5", "rel k=10", "irrel k=3", "irrel k=5", "irrel k=10", "full_source"]
m = t.pivot(index="model", columns="condition", values="effect").loc[MODELS, C]
sig = t.pivot(index="model", columns="condition", values="holm_sig").loc[MODELS, C]
base = t.groupby("model").no_ctx_mean.first().loc[MODELS]
cmap = LinearSegmentedColormap.from_list("loss", [SURFACE] + SEQ)       # sequential, one hue: magnitude of loss
fig, ax = plt.subplots(figsize=(7.2, 2.9))
im = ax.imshow(-m.values, cmap=cmap, vmin=0, vmax=0.18, aspect="auto")
for i in range(m.shape[0]):
    for j in range(m.shape[1]):
        v = m.values[i, j]
        ax.text(j, i, f"{v:+.3f}".replace("-", "−") + ("" if sig.values[i, j] else "†"), ha="center", va="center",
                fontsize=8, color="white" if -v > 0.095 else INK)
ax.set_xticks(range(7)); ax.set_xticklabels(["k = 3", "k = 5", "k = 10", "k = 3", "k = 5", "k = 10", "200 chunks"])
ax.set_yticks(range(5)); ax.set_yticklabels([f"{LABEL[x]}  ({base[x]:.2f})" for x in MODELS])
ax.xaxis.tick_top(); ax.spines[:].set_visible(False)
for x0, x1, lab in [(-0.45, 2.45, "Retrieved passages"), (2.55, 5.45, "Retrieval, own guideline excluded"), (5.55, 6.45, "Full guideline")]:
    ax.annotate("", xy=(x0, -1.05), xytext=(x1, -1.05), xycoords="data", annotation_clip=False, arrowprops=dict(arrowstyle="-", color=NEUTRAL, lw=1))
    ax.text((x0 + x1) / 2, -1.2, lab, ha="center", va="bottom", fontsize=8.5, color=INK2)
for x in (2.5, 5.5):
    ax.axvline(x, color=SURFACE, lw=3)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02); cb.outline.set_visible(False)
cb.set_ticks([0, 0.05, 0.10, 0.15]); cb.set_ticklabels(["0", "−0.05", "−0.10", "−0.15"]); cb.set_label("score change vs no context")
fig.text(0.01, -0.02, "Model (no-context score in parentheses). † not statistically significant after Holm correction across the 35 contrasts.", fontsize=7.5, color=MUTED)
save(fig, "fig1_grid")

#!/usr/bin/env python3
"""Fig 4 — clinician review. (a) share of automated labels each reviewer confirmed; (b) blinded paired preference,
pooled over two reviewers, by context arm and by model."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from style import *
w = pd.read_csv(OUT / "review_p1_items.csv"); v = pd.read_csv(OUT / "review_p2_items.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1, 1.35]})
ax = axes[0]
groups = [("Supported", w[w.stratum.str.startswith("B")], "SUPPORTED"), ("Absent", w[w.stratum == "A"], "ABSENT"), ("Contradicted", w[w.stratum == "C"], "CONTRADICTED")]
x = np.arange(3)
for off, rv, col in [(-0.19, "R1", BLUE), (0.19, "R2", ORANGE)]:
    vals = [(d[rv] == t).mean() for _, d, t in groups]
    ax.bar(x + off, vals, width=0.34, color=col, label=f"reviewer {'1' if rv == 'R1' else '2'}")
    for xi, vi in zip(x + off, vals):
        ax.text(xi, vi + 0.02, f"{vi:.0%}", ha="center", fontsize=7.5, color=INK2)
ax.set_xticks(x); ax.set_xticklabels([f"{g}\n(n = {len(d)})" for g, d, _ in groups]); ax.set_ylim(0, 1.12)
ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "50%", "100%"]); ax.yaxis.grid(True); ax.set_axisbelow(True)
ax.set_xlabel("automated label"); ax.set_ylabel("confirmed by clinician"); ax.set_title("a  Label validation"); ax.legend(loc="upper right", fontsize=7.5)
ax = axes[1]
rows = [("All pairs", v)] + [(lab, v[v.arm == a]) for a, lab in [("relevant_k5", "Retrieved passages"), ("full_source_restated", "Full guideline,\nquestion restated"), ("gold_evidence", "Gold evidence")]] \
     + [(SHORT[m], v[v.model == m]) for m in MODELS]
y = np.arange(len(rows))[::-1].astype(float); y[:1] += 0.5; y[1:4] += 0.25
for yi, (lab, d) in zip(y, rows):
    allv = pd.concat([d.R3, d.R4]); n = len(allv)
    a, e, b = (allv == "context better").sum() / n, (allv == "equivalent").sum() / n, (allv == "no-context better").sum() / n
    for left, wd, col, txt in [(0, a, BLUE, a), (a, e, NEUTRAL, e), (a + e, b, ORANGE, b)]:
        ax.barh(yi, wd - 0.006, left=left + 0.003, height=0.62, color=col)
        if wd > 0.09:
            ax.text(left + wd / 2, yi, f"{txt:.0%}", ha="center", va="center", fontsize=7.5, color=INK if col == NEUTRAL else "white")
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=7.8); ax.set_xlim(0, 1); ax.set_xticks([])
ax.spines["bottom"].set_visible(False); ax.spines["left"].set_visible(False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="with-context answer better"), Patch(color=NEUTRAL, label="equivalent"), Patch(color=ORANGE, label="no-context answer better")],
          loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=7.5, handlelength=1, columnspacing=1)
ax.set_title("b  Blinded paired comparison (2 reviewers, 60 pairs)")
fig.tight_layout(w_pad=1.5); save(fig, "fig4_clinicians")

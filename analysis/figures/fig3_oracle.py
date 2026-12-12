#!/usr/bin/env python3
"""Fig 2 — oracle experiment: gold evidence lifts supported criteria and lowers unsupported ones."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from style import *
r = pd.read_csv(OUT / "phase4_hypotheses.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
x = np.arange(5)
for ax, (hs, ha, ttl) in zip(axes, [("H1", "H3", "a  Gold evidence vs no context"), ("H2", "H4", "b  Gold evidence vs length-matched distractor")]):
    for off, h, col, mk, lab in [(-0.13, hs, BLUE, "o", "criteria the evidence supports"), (0.13, ha, ORANGE, "s", "criteria it does not support")]:
        s = r[r.hypothesis == h].set_index("model").loc[MODELS]
        ax.errorbar(x + off, s.effect, yerr=[s.effect - s.ci_lo, s.ci_hi - s.effect], fmt=mk, color=col, ms=5.5, lw=1.3, capsize=0, label=lab,
                    markeredgecolor=SURFACE, markeredgewidth=0.8)
    ax.axhline(0, color=NEUTRAL, lw=0.9); ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.set_xticks(x); ax.set_xticklabels([SHORT[m] for m in MODELS]); ax.set_title(ttl)
axes[0].set_ylabel("change in criterion attainment"); axes[0].legend(loc="lower left", handletextpad=0.3)
axes[0].set_yticks([-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3]); axes[0].set_yticklabels(["−0.3", "−0.2", "−0.1", "0", "+0.1", "+0.2", "+0.3"])
fig.tight_layout(w_pad=1.5); save(fig, "fig3_oracle")

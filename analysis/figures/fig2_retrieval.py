#!/usr/bin/env python3
"""Fig 3 — (a) how often each retrieval pipeline returns the answer-bearing passage; (b) effect of retrieval on
criteria whose passage was vs was not retrieved (k = 3, v2 judge)."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from style import *
rec = pd.read_csv(OUT / "retriever_recall.csv")
cfg = [("bm25", "BM25"), ("medcpt", "MedCPT dense"), ("bge-m3", "BGE-M3 dense\n(used in study)"), ("hybrid", "Hybrid"),
       ("hybrid+rerank100", "Hybrid +\nreranker"), ("rw1+hybrid+rerank100", "Rewritten query\n+ hybrid + reranker"),
       ("rw3+hybrid+rerank100", "3 rewritten queries\n+ hybrid + reranker")]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axes[0]; y = np.arange(len(cfg))[::-1]
for off, k, col in [(0.19, 5, BLUE), (-0.19, 10, AQUA)]:
    v = [rec[(rec.config == c) & (rec.k == k)].criterion_recall.iloc[0] for c, _ in cfg]
    ax.barh(y + off, v, height=0.34, color=col, label=f"top {k}")
    for yi, vi in zip(y + off, v):
        ax.text(vi + 0.006, yi, f"{vi:.0%}", va="center", fontsize=7.5, color=INK2)
ax.set_yticks(y); ax.set_yticklabels([l for _, l in cfg], fontsize=7.8); ax.set_xlim(0, 0.42)
ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4]); ax.set_xticklabels(["0", "10%", "20%", "30%", "40%"]); ax.xaxis.grid(True); ax.set_axisbelow(True)
ax.set_xlabel("supportable criteria whose passage was retrieved"); ax.set_title("a  Passage-level recall"); ax.legend(loc="upper right", ncol=2, handlelength=1, columnspacing=1)
h = pd.read_csv(OUT / "v2/effect_by_hit.csv"); h = h[h.k == 3]
ax = axes[1]; x = np.arange(5)
for off, sub, col, mk, lab in [(-0.13, "hit", AQUA, "o", "passage retrieved (n = 43)"), (0.13, "miss", ORANGE, "s", "passage not retrieved (n = 420)")]:
    s = h[h.subset == sub].set_index("model").loc[MODELS]
    ax.errorbar(x + off, s.effect, yerr=[s.effect - s.ci_lo, s.ci_hi - s.effect], fmt=mk, color=col, ms=5.5, lw=1.3, label=lab, markeredgecolor=SURFACE, markeredgewidth=0.8)
ax.axhline(0, color=NEUTRAL, lw=0.9); ax.yaxis.grid(True); ax.set_axisbelow(True)
ax.set_xticks(x); ax.set_xticklabels([SHORT[m] for m in MODELS], fontsize=7.8)
ax.set_yticks([-0.2, -0.1, 0, 0.1, 0.2]); ax.set_yticklabels(["−0.2", "−0.1", "0", "+0.1", "+0.2"])
ax.set_ylabel("change in criterion attainment"); ax.set_title("b  Effect of retrieval (k = 3)"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, handletextpad=0.3, fontsize=7.5)
fig.tight_layout(w_pad=1.2); save(fig, "fig2_retrieval")

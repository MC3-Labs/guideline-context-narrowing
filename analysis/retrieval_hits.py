#!/usr/bin/env python3
"""Items 1.2 and 1.3 — did the retrieved chunks contain the supporting passage,
and does the `relevant` effect differ on hit vs miss criteria?

Matching rule (1.2). The entailment audit stored, for every SUPPORTED
criterion, a verbatim quote that was mechanically verified inside the full
source-guideline context, and every such quote lies within a single chunk
(inventory §Phase 1 probe: 484/484). A criterion is a HIT for condition
(relevant, k) iff the whitespace-normalised, lower-cased first 160 characters
of its quote occur as a substring of at least one retrieved chunk's normalised
text — the audit's own verification rule, so no threshold is introduced.
A document-level hit (any chunk from the case's own guideline retrieved) is
reported alongside.

Effect conditioned on hit (1.3). Criterion-level relevant − no_retrieval,
SUPPORTED criteria only, split by hit/miss at that k. Case-clustered bootstrap.

Outputs: outputs/retrieval_hits_per_question.csv, outputs/retrieval_hit_rate.csv,
         outputs/fig_retrieval_hits.png, outputs/effect_by_hit.csv, outputs/fig_effect_by_hit.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (MODEL_LABEL, MODEL_ORDER, NO_CTX, OUT, cluster_boot, contexts, grades,  # noqa: E402
                    paired, verdicts)

KS = [3, 5, 10]


def hits_table() -> pd.DataFrame:
    v = verdicts()
    sup = v[v.verdict == "SUPPORTED"]
    ctx = contexts()
    ctx = ctx[ctx.arm == "relevant"].set_index(["question_id", "k"])
    src_of_case = {}  # question -> its own guideline source label, from the oracle context
    orc = contexts()
    orc = orc[orc.arm == "oracle"]
    for r in orc.itertuples():
        src_of_case[r.question_id] = r.sources[0]
    rows = []
    for r in sup.itertuples():
        for k in KS:
            cx = ctx.loc[(r.question_id, k)]
            hit = any(r.quote_norm in t for t in cx.chunk_norm)
            doc_hit = src_of_case[r.question_id] in cx.sources
            rows.append({"question_id": r.question_id, "item_id": r.item_id, "k": k,
                         "hit": int(hit), "doc_hit": int(doc_hit)})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    h = hits_table()
    h.to_csv(OUT / "retrieval_hits_per_criterion.csv", index=False)
    per_q = h.groupby(["question_id", "k"]).agg(n_supported=("hit", "size"), n_hit=("hit", "sum"),
                                                doc_hit=("doc_hit", "max")).reset_index()
    per_q["hit_rate"] = per_q.n_hit / per_q.n_supported
    per_q.to_csv(OUT / "retrieval_hits_per_question.csv", index=False)
    summary = h.groupby("k").agg(n_supported_criteria=("hit", "size"), criterion_hit_rate=("hit", "mean"),
                                 doc_hit_rate=("doc_hit", "mean")).reset_index()
    qlevel = per_q.groupby("k").agg(questions_with_any_hit=("n_hit", lambda s: (s > 0).mean()),
                                    questions_all_hit=("hit_rate", lambda s: (s == 1).mean())).reset_index()
    summary = summary.merge(qlevel, on="k").round(3)
    summary.to_csv(OUT / "retrieval_hit_rate.csv", index=False)
    print("== 1.2 retrieval hit rate (SUPPORTED criteria, relevant arm) ==")
    print(summary.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    for ax, k in zip(axes, KS):
        s = per_q[per_q.k == k].hit_rate
        ax.hist(s, bins=np.linspace(0, 1, 11), color="#4C72B0", edgecolor="white")
        ax.set_title(f"k={k}: per-question share of SUPPORTED criteria retrieved\n"
                     f"(mean {s.mean():.2f}; {int((s == 0).sum())}/{len(s)} questions with none)", fontsize=9)
        ax.set_xlabel("hit rate within question")
    axes[0].set_ylabel("questions")
    fig.tight_layout(); fig.savefig(OUT / "fig_retrieval_hits.png", dpi=200); plt.close(fig)

    # ---- 1.3 effect conditioned on hit vs miss ----
    _, c = grades()
    c = c[c.verdict == "SUPPORTED"]
    rows = []
    for m in MODEL_ORDER:
        sub = c[c.model == m]
        for k in KS:
            pr = paired(sub, ("relevant", k), NO_CTX, ["question_id", "item_id"])
            pr = pr.merge(h[h.k == k][["question_id", "item_id", "hit"]], on=["question_id", "item_id"])
            for lab, sel in [("hit", pr[pr.hit == 1]), ("miss", pr[pr.hit == 0]), ("all", pr)]:
                b = cluster_boot(sel.d.values, sel.case.values)
                rows.append({"model": m, "k": k, "subset": lab, "n_criteria": b["n"], "n_cases": b["n_cases"],
                             "no_ctx_attainment": round(sel.score_b.mean(), 4) if len(sel) else np.nan,
                             "effect": round(b["effect"], 4), "ci_lo": round(b["ci_lo"], 4),
                             "ci_hi": round(b["ci_hi"], 4), "p_boot": b["p"]})
            # hit − miss difference in effect (unpaired across criteria; cluster bootstrap of the gap)
            hd, md = pr[pr.hit == 1], pr[pr.hit == 0]
            rng = np.random.default_rng(1)
            uniq = np.unique(pr.case.values)
            gap = []
            for _ in range(2000):
                pick = rng.choice(uniq, size=len(uniq), replace=True)
                a = np.concatenate([hd.d.values[hd.case.values == cc] for cc in pick])
                bb = np.concatenate([md.d.values[md.case.values == cc] for cc in pick])
                gap.append(a.mean() - bb.mean() if len(a) and len(bb) else np.nan)
            gap = np.array(gap); gap = gap[np.isfinite(gap)]
            rows.append({"model": m, "k": k, "subset": "hit_minus_miss", "n_criteria": len(pr),
                         "n_cases": len(uniq), "no_ctx_attainment": np.nan,
                         "effect": round(hd.d.mean() - md.d.mean(), 4),
                         "ci_lo": round(np.percentile(gap, 2.5), 4), "ci_hi": round(np.percentile(gap, 97.5), 4),
                         "p_boot": float(min(1, 2 * min((gap <= 0).mean(), (gap >= 0).mean())))})
    e = pd.DataFrame(rows)
    e.to_csv(OUT / "effect_by_hit.csv", index=False)
    print("\n== 1.3 relevant − no_retrieval on SUPPORTED criteria, by whether the supporting chunk was retrieved ==")
    print(e[e.subset.isin(["hit", "miss", "hit_minus_miss"])].pivot_table(
        index=["model", "k"], columns="subset", values="effect").loc[MODEL_ORDER].round(3).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, k in zip(axes, KS):
        s = e[(e.k == k) & (e.subset.isin(["hit", "miss"]))]
        x = np.arange(len(MODEL_ORDER))
        for off, lab, col in [(-0.18, "hit", "#2E8B57"), (0.18, "miss", "#B03A2E")]:
            ss = s[s.subset == lab].set_index("model").loc[MODEL_ORDER]
            ax.errorbar(x + off, ss.effect, yerr=[ss.effect - ss.ci_lo, ss.ci_hi - ss.effect],
                        fmt="o", color=col, label=f"{lab} (n≈{int(ss.n_criteria.iloc[0])})", capsize=3)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels([MODEL_LABEL[m].replace(" ", "\n") for m in MODEL_ORDER], fontsize=7)
        ax.set_title(f"relevant k={k} − no context, SUPPORTED criteria", fontsize=9); ax.legend(fontsize=7)
    axes[0].set_ylabel("criterion attainment difference")
    fig.tight_layout(); fig.savefig(OUT / "fig_effect_by_hit.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()

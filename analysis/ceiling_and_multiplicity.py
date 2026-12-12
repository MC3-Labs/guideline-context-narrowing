#!/usr/bin/env python3
"""Items 1.6 and 1.7 — headroom-adjusted effects, capability plot, and Holm
correction across the 35 primary contrasts and within each entailment stratum.

Uses the penalty-corrected scores from item 1.5 as the primary grid (legacy
values are reported alongside; signs are identical). Bootstrap p-values need
finer resolution than 2,000 draws for a 35-way Holm step, so contrasts are
re-drawn here with 10,000 case-cluster draws. "Adjusted interval" = the
Bonferroni-width percentile interval at level 1 − 0.05/35 (the interval that
matches a Holm/Bonferroni family-wise decision at the smallest step).

Outputs: outputs/ceiling_adjusted_effects.csv, outputs/fig_penalty_vs_baseline.png,
         outputs/multiplicity_primary.csv, outputs/multiplicity_by_stratum.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CELLS, CELL_LABEL, MODEL_LABEL, MODEL_ORDER, NO_CTX, OUT, RESULTS, STRATA,  # noqa: E402
                    cluster_boot, grades, holm, paired)

DRAWS = 10_000
from common import V2
CORR = None if V2 else str(RESULTS / "grades_penalty_corrected")   # v2 grades are already penalty-aware


def main() -> None:
    OUT.mkdir(exist_ok=True)
    q, c = grades(CORR)
    q_leg, _ = grades()

    # ---- 1.7 primary: 35 contrasts, 10k draws ----
    rows = []
    for m in MODEL_ORDER:
        base = q[(q.model == m) & (q.arm == "no_retrieval")].score.mean()
        for arm, k in CELLS:
            pr = paired(q[q.model == m], (arm, k), NO_CTX, ["question_id"])
            b = cluster_boot(pr.d.values, pr.case.values, draws=DRAWS)
            lo_b, hi_b = np.percentile(b["_boots"], [100 * (0.05 / 35) / 2, 100 * (1 - (0.05 / 35) / 2)])
            leg = paired(q_leg[q_leg.model == m], (arm, k), NO_CTX, ["question_id"]).d.mean()
            rows.append({"model": m, "condition": CELL_LABEL[(arm, k)], "no_ctx_mean": round(base, 4),
                         "headroom": round(1 - base, 4), "effect": round(b["effect"], 4),
                         "legacy_effect": round(leg, 4),
                         "effect_over_headroom": round(b["effect"] / (1 - base), 4),
                         "ci_lo": round(b["ci_lo"], 4), "ci_hi": round(b["ci_hi"], 4),
                         "adj_ci_lo": round(lo_b, 4), "adj_ci_hi": round(hi_b, 4),
                         "p_boot": b["p"], "n_draws": DRAWS})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p_boot.tolist())
    t["raw_sig"] = (t.ci_hi < 0).astype(int)
    t["holm_sig"] = (t.p_holm < 0.05).astype(int)
    t["adj_ci_below_zero"] = (t.adj_ci_hi < 0).astype(int)
    t.to_csv(OUT / "multiplicity_primary.csv", index=False)
    t[["model", "condition", "no_ctx_mean", "headroom", "effect", "effect_over_headroom", "ci_lo", "ci_hi"]] \
        .to_csv(OUT / "ceiling_adjusted_effects.csv", index=False)

    print("== 1.7 primary contrasts (corrected scores, 10k draws) ==")
    print(f"raw CI<0: {int(t.raw_sig.sum())}/35 | Holm p<.05: {int(t.holm_sig.sum())}/35 | "
          f"Bonferroni-width CI<0: {int(t.adj_ci_below_zero.sum())}/35")
    print("not surviving Holm:", t[t.holm_sig == 0][["model", "condition", "effect", "p_boot", "p_holm"]].to_string(index=False))
    print("\n== 1.6 effect as share of headroom (1 − no-context mean) ==")
    print(t.pivot(index="model", columns="condition", values="effect_over_headroom")
           .loc[MODEL_ORDER, [CELL_LABEL[x] for x in CELLS]].round(2).to_string())

    # ---- 1.7 within strata (criterion-level, 10k draws) ----
    srows = []
    for s in STRATA:
        cs = c[c.verdict == s]
        for m in MODEL_ORDER:
            for arm, k in CELLS:
                pr = paired(cs[cs.model == m], (arm, k), NO_CTX, ["question_id", "item_id"])
                b = cluster_boot(pr.d.values, pr.case.values, draws=DRAWS)
                srows.append({"stratum": s, "model": m, "condition": CELL_LABEL[(arm, k)], "n_criteria": b["n"],
                              "effect": round(b["effect"], 4), "ci_lo": round(b["ci_lo"], 4), "ci_hi": round(b["ci_hi"], 4),
                              "p_boot": b["p"]})
    st = pd.DataFrame(srows)
    st["p_holm_within_stratum"] = np.nan
    for s in STRATA:
        idx = st.stratum == s
        st.loc[idx, "p_holm_within_stratum"] = holm(st.loc[idx, "p_boot"].tolist())
    st["raw_sig"] = ((st.ci_hi < 0) | (st.ci_lo > 0)).astype(int)
    st["holm_sig"] = (st.p_holm_within_stratum < 0.05).astype(int)
    st.to_csv(OUT / "multiplicity_by_stratum.csv", index=False)
    print("\n== 1.7 within stratum (35 contrasts each) ==")
    print(st.groupby("stratum")[["raw_sig", "holm_sig"]].sum().to_string())
    print("SUPPORTED cells surviving Holm:", st[(st.stratum == "SUPPORTED") & (st.holm_sig == 1)]
          [["model", "condition", "effect", "p_holm_within_stratum"]].to_string(index=False))

    # ---- 1.6 figure: penalty vs baseline ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    cols = {"relevant": "#4C72B0", "irrelevant": "#DD8452", "oracle": "#55A868"}
    for ax, key, lab in [(axes[0], "effect", "raw effect (context − no context)"),
                         (axes[1], "effect_over_headroom", "effect / (1 − no-context mean)")]:
        for arm, k in CELLS:
            s = t[t.condition == CELL_LABEL[(arm, k)]].set_index("model").loc[MODEL_ORDER]
            ax.scatter(s.no_ctx_mean, s[key], color=cols[arm], s=28 if arm != "oracle" else 60,
                       marker={"relevant": "o", "irrelevant": "s", "oracle": "D"}[arm],
                       label={"relevant": "relevant (k=3/5/10)", "irrelevant": "excluded (k=3/5/10)", "oracle": "full source"}[arm]
                       if k in (3, 200) else None, alpha=0.85)
        for m in MODEL_ORDER:
            s = t[(t.model == m) & (t.condition == "rel k=5")].iloc[0]
            ax.annotate(MODEL_LABEL[m], (s.no_ctx_mean, s[key]), fontsize=7, xytext=(4, 4), textcoords="offset points")
        ax.axhline(0, color="grey", lw=0.8); ax.set_xlabel("no-context mean score"); ax.set_ylabel(lab)
        ax.legend(fontsize=7)
    axes[0].set_title("Penalty vs baseline capability", fontsize=9)
    axes[1].set_title("Penalty as a share of available headroom", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "fig_penalty_vs_baseline.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Item 1.1 — context-minus-no-context effect by entailment stratum.

Criterion-level attainment (unweighted mean of judge scores in {0, .5, 1}),
paired on (question_id, item_id), separately for SUPPORTED / ABSENT /
CONTRADICTED criteria. Case-clustered bootstrap, 2,000 draws.

Outputs: outputs/fig_effect_by_entailment.{png,csv}, outputs/effect_by_entailment_per_model.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CELLS, CELL_LABEL, MODEL_ORDER, NO_CTX, OUT, STRATA, cluster_boot,  # noqa: E402
                    grades, heatmap, paired)


def main() -> None:
    _, c = grades()
    OUT.mkdir(exist_ok=True)
    rows = []
    for m in MODEL_ORDER:
        sub = c[c.model == m]
        for arm, k in CELLS:
            pr = paired(sub, (arm, k), NO_CTX, ["question_id", "item_id"])
            pr = pr.merge(sub[["question_id", "item_id", "verdict"]].drop_duplicates(),
                          on=["question_id", "item_id"])
            for s in ["ALL"] + STRATA:
                sel = pr if s == "ALL" else pr[pr.verdict == s]
                b = cluster_boot(sel.d.values, sel.case.values)
                base = sel.score_b.mean() if len(sel) else np.nan
                rows.append({"model": m, "condition": CELL_LABEL[(arm, k)], "arm": arm, "k": k,
                             "stratum": s, "n_criteria": b["n"], "n_cases": b["n_cases"],
                             "no_ctx_attainment": round(base, 4),
                             "effect": round(b["effect"], 4), "ci_lo": round(b["ci_lo"], 4),
                             "ci_hi": round(b["ci_hi"], 4), "p_boot": b["p"],
                             "ci_excludes_zero": int(b["ci_hi"] < 0 or b["ci_lo"] > 0)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "fig_effect_by_entailment.csv", index=False)

    # per-model table: SUPPORTED vs ABSENT effect for each condition, side by side
    wide = df[df.stratum.isin(STRATA)].pivot_table(index=["model", "condition"], columns="stratum",
                                                   values=["effect", "ci_lo", "ci_hi", "n_criteria"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide.reset_index().to_csv(OUT / "effect_by_entailment_per_model.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 3.8), sharey=True)
    for ax, s in zip(axes, STRATA):
        mat = df[df.stratum == s].pivot(index="model", columns="condition", values="effect") \
            .loc[MODEL_ORDER, [CELL_LABEL[x] for x in CELLS]]
        n = int(df[(df.stratum == s) & (df.model == MODEL_ORDER[0]) & (df.condition == "rel k=3")].n_criteria.iloc[0])
        im = heatmap(mat, f"{s} criteria (n={n}) — criterion-level effect vs no context", None, ax=ax)
    fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01).set_label("attainment difference")
    fig.savefig(OUT / "fig_effect_by_entailment.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # headline numbers
    print(df[df.stratum.isin(STRATA)].pivot_table(index=["model", "condition"], columns="stratum",
                                                  values="effect").loc[
        [(m, "rel k=5") for m in MODEL_ORDER] + [(m, "full_source") for m in MODEL_ORDER]].round(3))
    print("\nCI excludes zero, by stratum:",
          df[df.stratum.isin(STRATA)].groupby("stratum").ci_excludes_zero.sum().to_dict(), "of 35 each")
    pos = df[(df.stratum == "SUPPORTED") & (df.effect > 0)]
    print(f"SUPPORTED cells with positive point estimate: {len(pos)}/35; CI>0: {int((pos.ci_lo > 0).sum())}")


if __name__ == "__main__":
    main()

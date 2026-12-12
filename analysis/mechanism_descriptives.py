#!/usr/bin/env python3
"""Item 1.4 — what context does to the answers.

Per model × condition: answer length (chars, words, completion tokens —
note Gemini completion_tokens include thinking), criteria attained per
question, and criterion transitions vs no_retrieval (lost = 1 → <1,
gained = <1 → 1).

"Narrowing" test: are losses concentrated in criteria the supplied context
did not cover? For the relevant arm every criterion is classified as
  covered   — SUPPORTED and its supporting chunk was retrieved (1.2 hit)
  uncovered — SUPPORTED but missed, or ABSENT / CONTRADICTED
and the loss rate (share of criteria attained without context that are lost
with it) is compared between the two groups, with a case-clustered bootstrap
of the difference. For the full-source arm "covered" = SUPPORTED (by
construction the quote is in the context) and "uncovered" = ABSENT/CONTRADICTED.

Outputs: outputs/mechanism_descriptives.csv, outputs/mechanism_narrowing.csv,
         outputs/fig_mechanism.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CELLS, CELL_LABEL, MODEL_LABEL, MODEL_ORDER, NO_CTX, OUT, grades, paired  # noqa: E402
from retrieval_hits import hits_table  # noqa: E402


def main() -> None:
    OUT.mkdir(exist_ok=True)
    q, c = grades()
    h = hits_table()

    # ---- descriptives per model × condition ----
    desc = q.groupby(["model", "arm", "k"]).agg(
        n=("score", "size"), mean_score=("score", "mean"),
        answer_chars=("answer_chars", "mean"), answer_words=("answer_words", "mean"),
        completion_tokens=("completion_tokens", "mean"), prompt_tokens=("prompt_tokens", "mean"),
        criteria_attained=("n_attained", "mean")).reset_index()
    trans = []
    for m in MODEL_ORDER:
        sub = c[c.model == m]
        for arm, k in CELLS:
            pr = paired(sub, (arm, k), NO_CTX, ["question_id", "item_id"])
            lost = ((pr.score_b >= 1) & (pr.score_a < 1)).mean()
            gained = ((pr.score_b < 1) & (pr.score_a >= 1)).mean()
            trans.append({"model": m, "arm": arm, "k": k, "share_lost": round(lost, 4),
                          "share_gained": round(gained, 4), "net": round(gained - lost, 4)})
    desc = desc.merge(pd.DataFrame(trans), on=["model", "arm", "k"], how="left").round(3)
    desc.to_csv(OUT / "mechanism_descriptives.csv", index=False)

    # ---- narrowing test ----
    rows = []
    for m in MODEL_ORDER:
        sub = c[c.model == m]
        for arm, k in CELLS:
            if arm == "irrelevant":
                continue  # nothing is covered by construction; reported as reference row below
            pr = paired(sub, (arm, k), NO_CTX, ["question_id", "item_id"])
            pr = pr.merge(sub[["question_id", "item_id", "verdict"]].drop_duplicates(), on=["question_id", "item_id"])
            if arm == "relevant":
                pr = pr.merge(h[h.k == k][["question_id", "item_id", "hit"]], on=["question_id", "item_id"], how="left")
                pr["covered"] = (pr.verdict == "SUPPORTED") & (pr.hit == 1)
            else:
                pr["covered"] = pr.verdict == "SUPPORTED"
            att = pr[pr.score_b >= 1].copy()          # attained without context
            att["lost"] = (att.score_a < 1).astype(float)
            cov, unc = att[att.covered], att[~att.covered]
            rng = np.random.default_rng(2)
            uniq = np.unique(att.case.values)
            gaps = []
            for _ in range(2000):
                pick = rng.choice(uniq, size=len(uniq), replace=True)
                a = np.concatenate([cov.lost.values[cov.case.values == cc] for cc in pick])
                b = np.concatenate([unc.lost.values[unc.case.values == cc] for cc in pick])
                gaps.append(a.mean() - b.mean() if len(a) and len(b) else np.nan)
            gaps = np.array(gaps); gaps = gaps[np.isfinite(gaps)]
            rows.append({"model": m, "condition": CELL_LABEL[(arm, k)], "arm": arm, "k": k,
                         "n_attained_no_ctx": len(att), "n_covered": len(cov), "n_uncovered": len(unc),
                         "loss_rate_covered": round(cov.lost.mean(), 4), "loss_rate_uncovered": round(unc.lost.mean(), 4),
                         "diff_covered_minus_uncovered": round(cov.lost.mean() - unc.lost.mean(), 4),
                         "ci_lo": round(np.percentile(gaps, 2.5), 4), "ci_hi": round(np.percentile(gaps, 97.5), 4),
                         "p_boot": float(min(1, 2 * min((gaps <= 0).mean(), (gaps >= 0).mean())))})
        # reference: irrelevant arm loss rate (no criterion is covered)
        for k in [3, 5, 10]:
            pr = paired(sub, ("irrelevant", k), NO_CTX, ["question_id", "item_id"])
            att = pr[pr.score_b >= 1]
            rows.append({"model": m, "condition": CELL_LABEL[("irrelevant", k)], "arm": "irrelevant", "k": k,
                         "n_attained_no_ctx": len(att), "n_covered": 0, "n_uncovered": len(att),
                         "loss_rate_covered": np.nan, "loss_rate_uncovered": round((att.score_a < 1).mean(), 4),
                         "diff_covered_minus_uncovered": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p_boot": np.nan})
    nar = pd.DataFrame(rows)
    nar.to_csv(OUT / "mechanism_narrowing.csv", index=False)

    print("== 1.4 answer length and attainment (relevant pooled over k vs no context) ==")
    d = desc.copy(); d["cond"] = d.arm.where(d.arm != "oracle", "full_source")
    print(d.groupby(["model", "cond"])[["answer_words", "criteria_attained", "share_lost", "share_gained"]]
          .mean().round(2).loc[MODEL_ORDER].to_string())
    print("\n== narrowing: loss rate among criteria attained without context, covered vs uncovered ==")
    print(nar[nar.arm != "irrelevant"].set_index(["model", "condition"])[
        ["loss_rate_covered", "loss_rate_uncovered", "diff_covered_minus_uncovered", "ci_lo", "ci_hi"]]
        .loc[MODEL_ORDER].round(3).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    ax = axes[0]
    x = np.arange(len(MODEL_ORDER))
    for off, (arm, k), col in [(-0.3, ("no_retrieval", -1), "#777777"), (-0.1, ("relevant", 5), "#4C72B0"),
                               (0.1, ("irrelevant", 5), "#DD8452"), (0.3, ("oracle", 200), "#55A868")]:
        s = desc[(desc.arm == arm) & (desc.k == k)].set_index("model").loc[MODEL_ORDER]
        ax.bar(x + off, s.answer_words, width=0.2, color=col,
               label={"no_retrieval": "no context", "relevant": "relevant k=5", "irrelevant": "excluded k=5",
                      "oracle": "full source"}[arm])
    ax.set_xticks(x); ax.set_xticklabels([MODEL_LABEL[m].replace(" ", "\n") for m in MODEL_ORDER], fontsize=7)
    ax.set_ylabel("mean answer length (words)"); ax.set_title("Answer length by condition", fontsize=9); ax.legend(fontsize=7)
    ax = axes[1]
    for off, cond, col in [(-0.15, "rel k=5", "#4C72B0"), (0.15, "full_source", "#55A868")]:
        s = nar[nar.condition == cond].set_index("model").loc[MODEL_ORDER]
        ax.errorbar(x + off, s.diff_covered_minus_uncovered,
                    yerr=[s.diff_covered_minus_uncovered - s.ci_lo, s.ci_hi - s.diff_covered_minus_uncovered],
                    fmt="o", color=col, capsize=3, label=cond)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([MODEL_LABEL[m].replace(" ", "\n") for m in MODEL_ORDER], fontsize=7)
    ax.set_ylabel("loss rate: covered − uncovered criteria")
    ax.set_title("Narrowing test (negative = losses concentrate in criteria the context did not cover)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig_mechanism.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()

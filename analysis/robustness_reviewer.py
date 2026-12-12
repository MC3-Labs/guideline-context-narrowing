#!/usr/bin/env python3
"""Robustness analyses prompted by the GenAI4Health reviews (no API spend).

All on the v2-judge grades (regraded archive + Phase 4 arms).

A. Source-answerable score. Question score recomputed on SUPPORTED criteria only
   (and, separately, on ABSENT criteria only): sum(w*s)/sum(w) over positive-weight
   criteria in that stratum. Answers "AMEGA was not built to test retrieval": does
   context help on the part of the rubric the source can answer?
B. What is lost. Criterion-level context effect by rubric weight bin
   (<=0.5, 0.5-1, >1) and by section type (diagnosis / other).
C. Partial-credit sensitivity. Question scores recomputed with criterion scores
   binarised leniently (s >= 0.5 -> 1) and strictly (s == 1 -> 1, else 0).

Outputs: outputs/robust_source_answerable.csv, outputs/robust_by_weight.csv,
         outputs/robust_partial_credit.csv
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODEL_ORDER, OUT, cluster_boot
from phase4_analysis import PRIMARY_ARCHIVE, load_all

DRAWS = 2000
CONDS = [("rel k=3", "relevant", 3, None), ("rel k=5", "relevant", 5, None), ("rel k=10", "relevant", 10, None),
         ("irrel k=3", "irrelevant", 3, None), ("irrel k=5", "irrelevant", 5, None), ("irrel k=10", "irrelevant", 10, None),
         ("full_source", "oracle", 200, None), ("strong_retriever", "strong_retriever", 5, "any"),
         ("ignore_if_irrelevant", "ignore_if_irrelevant", 5, "any"), ("sandwiched_full_source", "sandwiched_full_source", 200, "any")]


def sel(c, arm, k=None, pv="any"):
    s = c[(c.arm == arm) & (c.replicate == 0) & (~c.source.str.startswith("archive/") | c.source.isin(PRIMARY_ARCHIVE))]
    if k is not None: s = s[s.k == k]
    if pv is None: s = s[s.prompt_variant.isna()]
    return s


def qscore(c, transform=lambda s: s):
    """Weighted question score from criterion rows (positive weights in the denominator, penalties subtract)."""
    d = c.assign(ws=c.weight * transform(c.score), wpos=c.weight.clip(lower=0))
    g = d.groupby(["question_id", "case"]).agg(num=("ws", "sum"), den=("wpos", "sum")).reset_index()
    g = g[g.den > 0]; g["score"] = g.num / g.den
    return g[["question_id", "case", "score"]]


def diff(a, b):
    m = a.merge(b, on=["question_id", "case"], suffixes=("_a", "_b"))
    r = cluster_boot((m.score_a - m.score_b).values, m.case.values, draws=DRAWS); r.pop("_boots", None)
    return {"n_q": r["n"], "mean_ctx": m.score_a.mean() if len(m) else np.nan, "mean_ref": m.score_b.mean() if len(m) else np.nan,
            "effect": r["effect"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"]}


def main():
    q, c = load_all()
    c = c[c.weight.notna()]
    rowsA, rowsB, rowsC = [], [], []
    for m in MODEL_ORDER:
        cm = c[c.model == m]
        pairs = [(lab, sel(cm, arm, k, pv), sel(cm, "no_retrieval")) for lab, arm, k, pv in CONDS]
        pairs += [("gold_padded", sel(cm, "gold_padded"), sel(cm, "no_context_v2")),
                  ("distractor_only", sel(cm, "distractor_only"), sel(cm, "no_context_v2"))]
        for lab, a, b in pairs:
            if a.empty or b.empty: continue
            # A: stratum-restricted question scores
            for strat in ["SUPPORTED", "ABSENT"]:
                pos = lambda d: d[(d.verdict == strat) & (d.weight > 0)]
                rowsA.append({"model": m, "condition": lab, "rubric_part": strat, **diff(qscore(pos(a)), qscore(pos(b)))})
            # C: partial-credit sensitivity on the full question score
            for name, f in [("as_graded", lambda s: s), ("lenient (>=0.5 counts)", lambda s: (s >= 0.5).astype(float)),
                            ("strict (only 1.0 counts)", lambda s: (s >= 1.0).astype(float))]:
                rowsC.append({"model": m, "condition": lab, "scoring": name, **diff(qscore(a, f), qscore(b, f))})
            # B: criterion-level effect by weight bin / section
            mm = a.merge(b, on=["question_id", "item_id", "case"], suffixes=("_a", "_b"))
            mm["w"] = mm.weight_a
            mm["bin"] = pd.cut(mm.w, [0, 0.5, 1.0, 100], labels=["<=0.5", "0.5-1", ">1"])
            for bn, s in mm[mm.w > 0].groupby("bin", observed=True):
                r = cluster_boot((s.score_a - s.score_b).values, s.case.values, draws=DRAWS)
                att = s[s.score_b >= 1]
                rowsB.append({"model": m, "condition": lab, "weight_bin": bn, "n_criteria": r["n"], "no_ctx_attainment": s.score_b.mean(),
                              "effect": r["effect"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                              "loss_rate_of_attained": (att.score_a < 1).mean() if len(att) else np.nan,
                              "share_of_lost_points": np.nan})
            # share of total lost weighted points by bin
            lost = mm[mm.w > 0].assign(lp=lambda d: d.w * (d.score_b - d.score_a).clip(lower=0))
            tot = lost.lp.sum()
            for bn, s in lost.groupby("bin", observed=True):
                for r_ in rowsB:
                    if r_["model"] == m and r_["condition"] == lab and r_["weight_bin"] == bn:
                        r_["share_of_lost_points"] = s.lp.sum() / tot if tot else np.nan
    A = pd.DataFrame(rowsA).round(4); B = pd.DataFrame(rowsB).round(4); C = pd.DataFrame(rowsC).round(4)
    A.to_csv(OUT / "robust_source_answerable.csv", index=False); B.to_csv(OUT / "robust_by_weight.csv", index=False); C.to_csv(OUT / "robust_partial_credit.csv", index=False)
    pd.set_option("display.width", 250)
    fmt = lambda d: d.effect.map("{:+.3f}".format) + np.where((d.ci_hi < 0) | (d.ci_lo > 0), "*", " ")
    print("== A. source-answerable score (SUPPORTED criteria only): context − no context; * = CI excludes 0 ==")
    print(A[A.rubric_part == "SUPPORTED"].assign(c=fmt).pivot(index="condition", columns="model", values="c").reindex([x[0] for x in CONDS] + ["gold_padded", "distractor_only"])[MODEL_ORDER].to_string())
    print("\n== A'. ABSENT criteria only ==")
    print(A[A.rubric_part == "ABSENT"].assign(c=fmt).pivot(index="condition", columns="model", values="c").reindex([x[0] for x in CONDS] + ["gold_padded", "distractor_only"])[MODEL_ORDER].to_string())
    print("\n== B. criterion-level effect by rubric weight (rel k=5, full_source, gold_padded) ==")
    for lab in ["rel k=5", "full_source", "gold_padded"]:
        print(lab); print(B[B.condition == lab].assign(c=fmt).pivot(index="weight_bin", columns="model", values="c")[MODEL_ORDER].to_string())
    print("\nshare of lost weighted points by weight bin, rel k=5 / full_source (mean over models):")
    print(B[B.condition.isin(["rel k=5", "full_source"])].groupby(["condition", "weight_bin"], observed=True)[["share_of_lost_points", "n_criteria", "loss_rate_of_attained"]].mean().round(3).to_string())
    print("\n== C. partial-credit sensitivity: 35-cell archive grid, cells with CI<0 / negative point estimate ==")
    grid = C[C.condition.isin([x[0] for x in CONDS[:7]])]
    print(grid.groupby("scoring").apply(lambda d: pd.Series({"cells": len(d), "negative": int((d.effect < 0).sum()), "ci_below_zero": int((d.ci_hi < 0).sum()),
                                                            "mean_effect": d.effect.mean()})).round(4).to_string())
    print("\noracle arm (gold_padded − no_context_v2), question level, by scoring rule:")
    print(C[C.condition == "gold_padded"].assign(c=fmt).pivot(index="scoring", columns="model", values="c")[MODEL_ORDER].to_string())


if __name__ == "__main__":
    main()

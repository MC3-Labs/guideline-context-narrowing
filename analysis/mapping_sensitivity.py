#!/usr/bin/env python3
"""Sensitivity to the case-to-guideline mapping (post hoc, 25 Nov 2026).

AMEGA does not name the guideline each case was written from; its publication lists organisations by specialty.
For seven cases the guideline supplied in this study comes from the organisation named for that specialty
(GINA, GOLD, KDIGO x2, ADA, AHA/ASA, HHS); for the other 13 it does not. This script repeats the main results
within each group. With 7 and 13 clusters the case-clustered intervals are wide; read direction and size, not
significance.

Run with CKBG_JUDGE=v2. Outputs (outputs/v2/): mapping_sensitivity.csv, mapping_sensitivity_labels.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from phase4_analysis import cell, contrast, gold_item_ids, load_all  # noqa: E402

assert C.V2, "run with CKBG_JUDGE=v2"
MATCHED = {11, 12, 14, 15, 16, 18, 19}
GROUPS = {"organisation matches (7 cases)": MATCHED, "organisation differs (13 cases)": set(range(1, 21)) - MATCHED, "all 20 cases": set(range(1, 21))}
K, Q = ["question_id", "item_id"], ["question_id"]


def main() -> None:
    q, c = load_all()
    gold = gold_item_ids(); c["has_gold"] = [(a, b) in gold for a, b in zip(c.question_id, c.item_id)]
    oq = set(cell(c, "gold_padded").question_id); rows = []
    for g, cases in GROUPS.items():
        for m in C.MODEL_ORDER:
            qm, cm = q[(q.model == m) & q.case.isin(cases)], c[(c.model == m) & c.case.isin(cases)]
            sup = cm[(cm.verdict == "SUPPORTED") & cm.has_gold]; absn = cm[(cm.verdict == "ABSENT") & cm.question_id.isin(oq)]; qo = qm[qm.question_id.isin(oq)]
            nc = cell(qm, "no_retrieval")
            spec = [("Retrieved k=3 − no context", cell(qm, "relevant", 3, pv=None), nc, Q), ("Retrieved k=5 − no context", cell(qm, "relevant", 5, pv=None), nc, Q),
                    ("Retrieved k=10 − no context", cell(qm, "relevant", 10, pv=None), nc, Q), ("Full guideline − no context", cell(qm, "oracle", 200, pv=None), nc, Q),
                    ("Retrieved k=5 − own guideline excluded k=5", cell(qm, "relevant", 5, pv=None), cell(qm, "irrelevant", 5, pv=None), Q),
                    ("Strong retriever k=5 − no context", cell(qm, "strong_retriever", 5), nc, Q),
                    ("Retrieved k=5 + supplement note − no context", cell(qm, "retrieved_supplement", 5), nc, Q),
                    ("Gold evidence − no context, question level", cell(qo, "gold_padded"), cell(qo, "no_context_v2"), Q),
                    ("H1 gold − no context, supported criteria", cell(sup, "gold_padded"), cell(sup, "no_context_v2"), K),
                    ("H3 gold − no context, unsupported criteria", cell(absn, "gold_padded"), cell(absn, "no_context_v2"), K),
                    ("H4 gold − distractor, unsupported criteria", cell(absn, "gold_padded"), cell(absn, "distractor_only"), K)]
            for name, a, b, keys in spec:
                r = contrast(a, b, keys)
                rows.append({"group": g, "model": m, "contrast": name, **{k: r[k] for k in ["n", "n_cases", "mean_b", "effect", "ci_lo", "ci_hi"]}})
    res = pd.DataFrame(rows).round(4); res.to_csv(C.OUT / "mapping_sensitivity.csv", index=False)

    # labels and passage-level recall by group
    v = C.verdicts().copy(); v["case"] = v.question_id.map(lambda x: C.case_num(x.rsplit("-q", 1)[0]))
    rv = pd.read_csv(C.OUT / "reaudit_labels.csv")[["question_id", "item_id", "revised"]]; v = v.merge(rv, on=["question_id", "item_id"])
    hits = pd.read_csv(C.OUT / "retrieval_hits_per_criterion.csv"); hits["case"] = hits.question_id.map(lambda x: C.case_num(x.rsplit("-q", 1)[0]))
    lab = []
    for g, cases in GROUPS.items():
        s = v[v.case.isin(cases)]; h = hits[hits.case.isin(cases) & (hits.k == 5)]
        lab.append({"group": g, "criteria": len(s), "questions": s.question_id.nunique(), "oracle_questions": len({x for x in oq if C.case_num(x.rsplit("-q", 1)[0]) in cases}),
                    "supported_original": (s.verdict == "SUPPORTED").mean(), "absent_original": (s.verdict == "ABSENT").mean(),
                    "supported_revised": (s.revised == "SUPPORTED").mean(), "absent_revised": (s.revised == "ABSENT").mean(),
                    "supported_criteria_with_hit_data": len(h), "passage_recall_k5": h.hit.mean(), "document_recall_k5": h.doc_hit.mean()})
    lab = pd.DataFrame(lab).round(4); lab.to_csv(C.OUT / "mapping_sensitivity_labels.csv", index=False)
    pd.set_option("display.width", 250)
    print(lab.to_string(index=False))
    for g in GROUPS:
        s = res[res.group == g].assign(cell=lambda x: x.effect.map("{:+.3f}".format) + " [" + x.ci_lo.map("{:+.3f}".format) + ", " + x.ci_hi.map("{:+.3f}".format) + "]")
        print(f"\n== {g} ==\n" + s.pivot(index="contrast", columns="model", values="cell")[C.MODEL_ORDER].to_string())
    print(res[res.model == C.MODEL_ORDER[0]].pivot(index="contrast", columns="group", values="n").to_string())


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""What kind of content is lost under context? Criterion-level effect and loss rate by rubric section category
(final judge). Categories are assigned from the benchmark's own section titles by keyword; 'other' holds
section titles that name a specific entity (e.g. 'Arrhythmias', 'Partial nephrectomy').
Output: outputs/v2/loss_by_section.csv   (run with CKBG_JUDGE=v2)"""
import re, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODEL_ORDER, NO_CTX, OUT, cases, cluster_boot, grades, paired

def category(s: str) -> str:
    s = s.lower()
    if re.search(r"correct diagnosis|working diagnosis", s): return "Diagnosis"
    if re.search(r"differential", s): return "Differential diagnosis"
    if re.search(r"symptom|risk factor|history|presentation|clinical finding", s): return "History, symptoms, risk factors"
    if re.search(r"imag|lab|test|diagnos|biops|marker|assess|evaluat|examin|screen|staging|monitor", s): return "Work-up and monitoring"
    if re.search(r"complication", s): return "Complications"
    if re.search(r"therap|treat|drug|pharma|surg|manage|interven|medicat|revascular|follow|lifestyle|prevent|care|educat", s): return "Treatment and follow-up"
    return "Other (entity-specific sections)"

_, c = grades()
sec = {(q["id"], r["id"]): (re.match(r"\[\s*(.*?)\]", r["description"]) or [None, ""])[1] for cs in cases() for q in cs["questions"] for r in q["rubric"]}
c["category"] = [category(sec[(a, b)]) for a, b in zip(c.question_id, c.item_id)]
rows = []
for arm, k, lab in [("relevant", 5, "Retrieved k=5"), ("oracle", 200, "Full guideline")]:
    allp = []
    for m in MODEL_ORDER:
        pr = paired(c[c.model == m], (arm, k), NO_CTX, ["question_id", "item_id"]).merge(c[c.model == m][["question_id", "item_id", "category", "weight"]].drop_duplicates(), on=["question_id", "item_id"])
        allp.append(pr.assign(model=m))
    p = pd.concat(allp); p["lost_pts"] = p.weight.clip(lower=0) * (p.score_b - p.score_a).clip(lower=0)
    for cat, d in p.groupby("category"):
        b = cluster_boot(d.groupby(["question_id", "item_id", "case"]).d.mean().reset_index().d.values, d.groupby(["question_id", "item_id", "case"]).d.mean().reset_index().case.values)
        att = d[d.score_b >= 1]
        rows.append({"condition": lab, "category": cat, "n_criteria": d[["question_id", "item_id"]].drop_duplicates().shape[0], "no_ctx_attainment": round(d.score_b.mean(), 3),
                     "effect": round(b["effect"], 3), "ci_lo": round(b["ci_lo"], 3), "ci_hi": round(b["ci_hi"], 3), "loss_rate": round((att.score_a < 1).mean(), 3),
                     "share_of_lost_points": round(d.lost_pts.sum() / p.lost_pts.sum(), 3)})
t = pd.DataFrame(rows); t.to_csv(OUT / "loss_by_section.csv", index=False); print(t.to_string(index=False))

#!/usr/bin/env python3
"""Does context help where parametric knowledge is weakest?

Question-level relevant k=5 (and full source) minus no context, per model,
stratified by question difficulty. Difficulty for model m is the mean
no-context score of the OTHER four models on that question (leave-one-out),
so the stratification is not driven by the model's own sampling noise
(conditioning on a model's own low baseline would show a spurious 'benefit'
by regression to the mean). Tertiles: hard / medium / easy.
Output: outputs/effect_by_difficulty.csv
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODEL_ORDER, NO_CTX, OUT, RESULTS, cluster_boot, grades, paired

from common import V2
q, _ = grades() if V2 else grades(str(RESULTS / "grades_penalty_corrected"))
base = q[q.arm == "no_retrieval"].pivot(index="question_id", columns="model", values="score")
rows = []
for m in MODEL_ORDER:
    others = base.drop(columns=m).mean(axis=1)
    ter = pd.qcut(others, 3, labels=["hard", "medium", "easy"])
    for arm, k in [("relevant", 5), ("oracle", 200)]:
        pr = paired(q[q.model == m], (arm, k), NO_CTX, ["question_id"]).set_index("question_id")
        pr["tertile"] = ter.reindex(pr.index)
        for t in ["hard", "medium", "easy"]:
            s = pr[pr.tertile == t]; b = cluster_boot(s.d.values, s.case.values)
            rows.append({"model": m, "arm": "full_source" if arm == "oracle" else "rel k=5", "difficulty": t,
                         "n_q": len(s), "own_no_ctx_mean": round(s.score_b.mean(), 3),
                         "effect": round(b["effect"], 3), "ci_lo": round(b["ci_lo"], 3), "ci_hi": round(b["ci_hi"], 3)})
df = pd.DataFrame(rows); df.to_csv(OUT / "effect_by_difficulty.csv", index=False)
print(df.pivot_table(index=["arm", "model"], columns="difficulty", values="effect")[["hard", "medium", "easy"]].round(3).to_string())
print("\nown no-context mean by tertile (rel k=5 rows):")
print(df[df.arm == "rel k=5"].pivot(index="model", columns="difficulty", values="own_no_ctx_mean")[["hard", "medium", "easy"]].to_string())
print("\nhard-tertile cells with CI above zero:", int(((df.difficulty == "hard") & (df.ci_lo > 0)).sum()))

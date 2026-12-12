#!/usr/bin/env python3
"""Primary grid under the second judge (claude-sonnet-5, same prompt as the primary judge).
Recomputes the 35 context-minus-no-context contrasts from results_v2/phase4/grades_v2_sonnet/ and compares
them with the primary judge. Outputs: outputs/second_judge_grid.csv, outputs/second_judge_grid_summary.txt"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CELLS, CELL_LABEL, GRADE_DIRS, MODEL_ORDER, NO_CTX, OUT, ROOT, case_num, cluster_boot, holm, paired, rubric_weights
V = "case_question_rubric_penalty_v2"

def load(root, judge):
    w = rubric_weights(); q, c = [], []
    for model, sub in GRADE_DIRS.items():
        d = root / sub.replace("grades", "runs", 1)
        for fp in sorted(d.glob("*.grade.json")):
            g = json.loads(fp.read_text()); r = g["run"]
            if r["model"] != model or g["grader"] != judge or g.get("grader_prompt_variant") != V or case_num(r["case_id"]) > 20: continue
            k = r["context"].get("k"); k = -1 if k is None else int(k)
            b = {"model": model, "arm": r["arm"], "k": k, "case": case_num(r["case_id"]), "question_id": r["question_id"]}
            q.append({**b, "score": g["total_score"], "coverage": g.get("rubric_coverage", 1.0)})
            seen = set()
            for i in g["rubric_grades"]:
                if i["item_id"] in seen or (r["question_id"], i["item_id"]) not in w: continue
                seen.add(i["item_id"]); c.append({**b, "item_id": i["item_id"], "score": float(i["score"])})
    return pd.DataFrame(q), pd.DataFrame(c)

qs, cs = load(ROOT / "results_v2/phase4/grades_v2_sonnet", "claude-sonnet-5")
qg, cg = load(ROOT / "results_v2/phase4/grades_v2", "gemini-3.5-flash")
n = qs.groupby(["model", "arm", "k"]).size(); assert (n == 136).all() and len(n) == 40, n[n != 136]
rows = []
for m in MODEL_ORDER:
    for arm, k in CELLS:
        ps = paired(qs[qs.model == m], (arm, k), NO_CTX, ["question_id"]); pg = paired(qg[qg.model == m], (arm, k), NO_CTX, ["question_id"])
        bs = cluster_boot(ps.d.values, ps.case.values, draws=10000); bg = cluster_boot(pg.d.values, pg.case.values, draws=2000)
        rows.append({"model": m, "condition": CELL_LABEL[(arm, k)], "no_ctx_second": round(ps.score_b.mean(), 3), "effect_second": round(bs["effect"], 4), "ci_lo": round(bs["ci_lo"], 4),
                     "ci_hi": round(bs["ci_hi"], 4), "p": bs["p"], "effect_primary": round(bg["effect"], 4)})
t = pd.DataFrame(rows); t["p_holm"] = holm(t.p.tolist()); t.to_csv(OUT / "second_judge_grid.csv", index=False)
both = cg.merge(cs, on=["model", "arm", "k", "question_id", "item_id"], suffixes=("_g", "_s"))
a = (both.score_g == both.score_s).mean(); pe = sum((both.score_g == v).mean() * (both.score_s == v).mean() for v in [0, .5, 1]); kappa = (a - pe) / (1 - pe)
qq = qg.merge(qs, on=["model", "arm", "k", "question_id"], suffixes=("_g", "_s"))
S = [f"second judge graded {len(qs)} of 5,440 primary-grid answers; incomplete rubric coverage in {int((qs.coverage < 1).sum())}",
     f"criterion-level agreement with primary judge: {a:.3f}, kappa {kappa:.3f}, n = {len(both)}",
     f"question-score correlation between judges: r = {np.corrcoef(qq.score_g, qq.score_s)[0, 1]:.3f}; mean score primary {qq.score_g.mean():.3f}, second {qq.score_s.mean():.3f}",
     f"contrasts negative under second judge: {int((t.effect_second < 0).sum())}/35; CI below zero: {int((t.ci_hi < 0).sum())}; Holm p<.05: {int((t.p_holm < .05).sum())}",
     f"correlation of the 35 effects between judges: r = {np.corrcoef(t.effect_second, t.effect_primary)[0, 1]:.3f}; max |difference| {np.abs(t.effect_second - t.effect_primary).max():.3f}",
     "no-context means under second judge: " + str(t.groupby("model").no_ctx_second.first().reindex(MODEL_ORDER).to_dict()),
     "not negative or not significant under second judge: " + t[(t.ci_hi >= 0)][["model", "condition", "effect_second", "effect_primary"]].to_string(index=False)]
(OUT / "second_judge_grid_summary.txt").write_text("\n".join(S) + "\n"); print("\n".join(S))
print(t.pivot(index="model", columns="condition", values="effect_second").loc[MODEL_ORDER, [CELL_LABEL[x] for x in CELLS]].round(3).to_string())

#!/usr/bin/env python3
"""Item 1.5 — exact penalty-denominator correction.

Applies the tracked rescorer (`clinical_kb_grounding.eval.rescore_amega_grade`,
scoring variant `amega_penalty_v1`: denominator = sum of positive weights,
penalties still subtract) to every primary-grid grade, writing corrected
copies under results/grades_penalty_corrected/<dir>/ (originals untouched),
then recomputes the 35 context-minus-no-context contrasts and arm means and
compares them with the legacy values.

Records the rescorer refuses (judge omitted rubric items, so the item set is
incomplete) are copied unchanged and flagged; they are unaffected by the
correction unless they belong to one of the three penalty questions.

Outputs: results/grades_penalty_corrected/ (gitignored), outputs/penalty_correction_contrasts.csv,
         outputs/penalty_correction_arm_means.csv, outputs/penalty_correction_report.md
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import (CELLS, CELL_LABEL, GRADE_DIRS, MODEL_ORDER, NO_CTX, OUT, RESULTS,  # noqa: E402
                    cluster_boot, grades, paired)
from clinical_kb_grounding.data import load_cases  # noqa: E402
from clinical_kb_grounding.eval import read_grade, rescore_amega_grade  # noqa: E402

CORR = RESULTS / "grades_penalty_corrected"
PENALTY_QS = {"amega-8-q4", "amega-8-q5", "amega-10-q5"}


def rescore_all() -> dict:
    rubric = {q.id: [i.model_dump() for i in q.rubric]
              for c in load_cases(RESULTS.parent / "data/amega/cases.json") for q in c.questions}
    stats = {"written": 0, "changed": 0, "refused_copied": [], "max_abs_delta": 0.0}
    for sub in sorted(set(GRADE_DIRS.values())):
        (CORR / sub).mkdir(parents=True, exist_ok=True)
        for fp in sorted((RESULTS / sub).glob("*.grade.json")):
            g = read_grade(fp)
            assert g is not None, fp
            try:
                cg = rescore_amega_grade(g, rubric[g.run.question_id])
            except ValueError as e:
                stats["refused_copied"].append({"file": fp.name, "reason": str(e)[:120],
                                                "penalty_question": g.run.question_id in PENALTY_QS})
                cg = g
            delta = cg.total_score - g.total_score
            stats["max_abs_delta"] = max(stats["max_abs_delta"], abs(delta))
            stats["changed"] += int(abs(delta) > 1e-12)
            dest = CORR / sub / fp.name
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(cg.model_dump_json(indent=2)); os.replace(tmp, dest)
            stats["written"] += 1
    return stats


def main() -> None:
    OUT.mkdir(exist_ok=True)
    stats = rescore_all()
    (CORR / "_rescore_summary.json").write_text(json.dumps(stats, indent=2))

    q_leg, _ = grades()
    q_cor, _ = grades(str(CORR))
    rows = []
    for m in MODEL_ORDER:
        for arm, k in CELLS:
            bl = cluster_boot(*(lambda p: (p.d.values, p.case.values))(paired(q_leg[q_leg.model == m], (arm, k), NO_CTX, ["question_id"])))
            bc = cluster_boot(*(lambda p: (p.d.values, p.case.values))(paired(q_cor[q_cor.model == m], (arm, k), NO_CTX, ["question_id"])))
            rows.append({"model": m, "condition": CELL_LABEL[(arm, k)], "arm": arm, "k": k,
                         "legacy_effect": round(bl["effect"], 4), "legacy_lo": round(bl["ci_lo"], 4), "legacy_hi": round(bl["ci_hi"], 4),
                         "corrected_effect": round(bc["effect"], 4), "corrected_lo": round(bc["ci_lo"], 4), "corrected_hi": round(bc["ci_hi"], 4),
                         "delta": round(bc["effect"] - bl["effect"], 5),
                         "sign_change": int((bl["effect"] < 0) != (bc["effect"] < 0)),
                         "legacy_ci_below_zero": int(bl["ci_hi"] < 0), "corrected_ci_below_zero": int(bc["ci_hi"] < 0)})
    ct = pd.DataFrame(rows); ct.to_csv(OUT / "penalty_correction_contrasts.csv", index=False)

    am = []
    for m in MODEL_ORDER:
        for arm in ["no_retrieval", "relevant", "irrelevant", "oracle"]:
            am.append({"model": m, "arm": "full_source" if arm == "oracle" else arm,
                       "legacy_mean": round(q_leg[(q_leg.model == m) & (q_leg.arm == arm)].score.mean(), 4),
                       "corrected_mean": round(q_cor[(q_cor.model == m) & (q_cor.arm == arm)].score.mean(), 4)})
    am = pd.DataFrame(am); am["delta"] = (am.corrected_mean - am.legacy_mean).round(5)
    am.to_csv(OUT / "penalty_correction_arm_means.csv", index=False)

    # per affected question: how many records changed and by how much
    aff = q_cor.merge(q_leg, on=["model", "arm", "k", "question_id"], suffixes=("_c", "_l"))
    aff["delta"] = aff.score_c - aff.score_l
    perq = aff[aff.question_id.isin(PENALTY_QS)].groupby("question_id").delta.agg(["count", "mean", "min", "max"]).round(4)

    rep = [
        "# Item 1.5 — exact penalty-denominator correction",
        "",
        f"Rescored {stats['written']} primary-grid grades with `amega_penalty_v1`; {stats['changed']} totals changed "
        f"(all in the three penalty questions), max |Δ| per question-score = {stats['max_abs_delta']:.4f}.",
        f"Records the rescorer refused (incomplete item set, copied unchanged): {len(stats['refused_copied'])} — "
        + "; ".join(f"{r['file']} (penalty question: {r['penalty_question']})" for r in stats["refused_copied"]),
        "",
        "Per affected question (all models × conditions):",
        perq.to_string(),
        "",
        f"35 contrasts: max |Δ effect| = {ct.delta.abs().max():.5f} (draft's derived bound ±0.00420); "
        f"sign changes: {int(ct.sign_change.sum())}; CI-below-zero flags changed: "
        f"{int((ct.legacy_ci_below_zero != ct.corrected_ci_below_zero).sum())}.",
        f"Arm means: max |Δ| = {am.delta.abs().max():.5f}.",
        "",
        "Corrected 35-cell grid (effect [95% case-cluster CI]):",
        ct.assign(cell=lambda d: d.corrected_effect.map("{:+.3f}".format) + " [" + d.corrected_lo.map("{:+.3f}".format) + ", " + d.corrected_hi.map("{:+.3f}".format) + "]")
          .pivot(index="model", columns="condition", values="cell").loc[MODEL_ORDER, [CELL_LABEL[c] for c in CELLS]].to_string(),
    ]
    (OUT / "penalty_correction_report.md").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()

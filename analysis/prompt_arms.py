#!/usr/bin/env python3
"""Prompt-sensitivity arms — contrasts P1–P6 fixed in docs/PROMPT_ARMS_PROTOCOL.md (prompt-arms-v1, post hoc).

Inputs: results_v2/phase4/<arm>/grades_<model>__by_<judge>/ for the four new arms and their comparison arms.
Estimator as in phase4_analysis: paired differences, case-clustered bootstrap (10,000 draws), Holm within each
contrast across the five models. Primary judge gemini-3.5-flash; second judge claude-sonnet-5.

Outputs: outputs/prompt_arms_contrasts.csv (one row per model x contrast, both judges),
         outputs/prompt_arms_descriptives.csv (answer length and citation use per arm)
"""
from __future__ import annotations

import glob, json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODEL_ORDER, ROOT, holm  # noqa: E402
from phase4_analysis import P4, cell, contrast, gold_item_ids, load_all, load_dir  # noqa: E402
from common import verdicts  # noqa: E402

OUT = ROOT / "outputs"
K = ["question_id", "item_id"]; Q = ["question_id"]


def load(judge: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    q, c = load_all(judge=judge)
    if judge != "gemini-3.5-flash":   # the second judge's regrade of the primary grid is stored beside, not inside, grades_v2
        qr, cr = [], []
        for d in sorted((P4 / "grades_v2_sonnet").glob("runs*")):
            a, b = load_dir(d, judge, source=f"archive/{d.name}"); qr += a; cr += b
        c2 = pd.DataFrame(cr).drop_duplicates(["source", "model", "arm", "k", "replicate", "prompt_variant", "question_id", "item_id"])
        c2 = c2.merge(verdicts()[["question_id", "item_id", "verdict"]], on=["question_id", "item_id"], how="left")
        # the earlier k=5 subset the second judge graded duplicates cells of its full-grid regrade
        q, c = q[q.source != "phase4/second_judge_inputs"], c[c.source != "phase4/second_judge_inputs"]
        q, c = pd.concat([q, pd.DataFrame(qr)], ignore_index=True), pd.concat([c, c2], ignore_index=True)
    return q, c


def contrasts(judge: str, draws: int, revised: bool = False) -> pd.DataFrame:
    q, c = load(judge)
    if revised:   # sensitivity: criteria the full-text re-audit moved out of ABSENT are no longer counted as unsupported
        rv = pd.read_csv(ROOT / "outputs/v2/reaudit_labels.csv")[["question_id", "item_id", "revised"]]
        c = c.merge(rv, on=["question_id", "item_id"], how="left"); c["verdict"] = c.revised.where(c.verdict == "ABSENT", c.verdict)
    gold = gold_item_ids(); c["has_gold"] = [(a, b) in gold for a, b in zip(c.question_id, c.item_id)]
    oq = set(cell(c, "gold_padded").question_id); rows = []
    for m in MODEL_ORDER:
        cm, qm = c[c.model == m], q[q.model == m]
        sup = cm[(cm.verdict == "SUPPORTED") & cm.has_gold]; absn = cm[(cm.verdict == "ABSENT") & cm.question_id.isin(oq)]; qo = qm[qm.question_id.isin(oq)]
        spec = [
            # id, label, a, b, keys, population
            ("H3", "registered: gold − no context", cell(absn, "gold_padded"), cell(absn, "no_context_v2"), K, "unsupported criteria"),
            ("P1", "no citation: gold − no context", cell(absn, "gold_no_citation"), cell(absn, "no_context_no_citation"), K, "unsupported criteria"),
            ("P2", "supplement note: gold − no context", cell(absn, "gold_supplement"), cell(absn, "no_context_v2"), K, "unsupported criteria"),
            ("P1-vs-H3", "gold, no citation − gold, registered prompt", cell(absn, "gold_no_citation"), cell(absn, "gold_padded"), K, "unsupported criteria"),
            ("P2-vs-H3", "gold, supplement note − gold, registered prompt", cell(absn, "gold_supplement"), cell(absn, "gold_padded"), K, "unsupported criteria"),
            ("H1", "registered: gold − no context", cell(sup, "gold_padded"), cell(sup, "no_context_v2"), K, "supported criteria"),
            ("P3a", "no citation: gold − no context", cell(sup, "gold_no_citation"), cell(sup, "no_context_no_citation"), K, "supported criteria"),
            ("P3b", "supplement note: gold − no context", cell(sup, "gold_supplement"), cell(sup, "no_context_v2"), K, "supported criteria"),
            ("Q-H", "registered: gold − no context", cell(qo, "gold_padded"), cell(qo, "no_context_v2"), Q, "question level, 94"),
            ("P4a", "no citation: gold − no context", cell(qo, "gold_no_citation"), cell(qo, "no_context_no_citation"), Q, "question level, 94"),
            ("P4b", "supplement note: gold − no context", cell(qo, "gold_supplement"), cell(qo, "no_context_v2"), Q, "question level, 94"),
            ("P4c", "gold, no citation − gold, registered prompt", cell(qo, "gold_no_citation"), cell(qo, "gold_padded"), Q, "question level, 94"),
            ("P4d", "gold, supplement note − gold, registered prompt", cell(qo, "gold_supplement"), cell(qo, "gold_padded"), Q, "question level, 94"),
            ("P5a", "retrieved k=5 + supplement note − retrieved k=5", cell(qm, "retrieved_supplement", 5), cell(qm, "relevant", 5, pv=None), Q, "question level, 136"),
            ("P5b", "retrieved k=5 + supplement note − no context", cell(qm, "retrieved_supplement", 5), cell(qm, "no_retrieval"), Q, "question level, 136"),
            ("P5c", "retrieved k=5 + supplement note − ignore note", cell(qm, "retrieved_supplement", 5), cell(qm, "ignore_if_irrelevant", 5), Q, "question level, 136"),
            ("P5-ref", "retrieved k=5 − no context", cell(qm, "relevant", 5, pv=None), cell(qm, "no_retrieval"), Q, "question level, 136"),
            ("P6", "no context: no citation − registered prompt", cell(qo, "no_context_no_citation"), cell(qo, "no_context_v2"), Q, "question level, 94"),
        ]
        for cid, label, a, b, keys, pop in spec:
            r = contrast(a, b, keys, draws=draws)
            rows.append({"judge": judge, "labels": "revised" if revised else "original", "contrast": cid, "label": label, "population": pop, "model": m, **{k: r[k] for k in ["n", "n_cases", "mean_a", "mean_b", "effect", "ci_lo", "ci_hi", "p"]}})
    res = pd.DataFrame(rows)
    for cid in res.contrast.unique():
        i = res.contrast == cid; res.loc[i, "p_holm"] = holm(res.loc[i, "p"].tolist())
    return res


def descriptives() -> pd.DataFrame:
    rows = []
    for arm in ["no_context_v2", "no_context_no_citation", "gold_padded", "gold_no_citation", "gold_supplement", "ignore_if_irrelevant", "retrieved_supplement"]:
        for m in MODEL_ORDER:
            ans = [json.loads(Path(f).read_text())["response"]["answer"] for f in sorted(glob.glob(str(P4 / arm / f"runs_{m}" / "amega*.json")))]
            if ans:
                rows.append({"arm": arm, "model": m, "n": len(ans), "mean_words": np.mean([len(a.split()) for a in ans]),
                             "share_citing": np.mean([bool(re.search(r"\[P\d+", a)) for a in ans]), "mean_citations": np.mean([len(re.findall(r"\[P\d+", a)) for a in ans])})
    return pd.DataFrame(rows)


def main() -> None:
    rev = contrasts("gemini-3.5-flash", 10_000, revised=True)
    rev = rev[rev.contrast.isin(["H3", "P1", "P2"])]
    res = pd.concat([contrasts("gemini-3.5-flash", 10_000), contrasts("claude-sonnet-5", 10_000), rev]).round(4)
    res.to_csv(OUT / "prompt_arms_contrasts.csv", index=False)
    d = descriptives().round(4); d.to_csv(OUT / "prompt_arms_descriptives.csv", index=False)
    pd.set_option("display.width", 250)
    for j, lab in [("gemini-3.5-flash", "original"), ("claude-sonnet-5", "original"), ("gemini-3.5-flash", "revised")]:
        s = res[(res.judge == j) & (res["labels"] == lab)].assign(cell=lambda x: x.effect.map("{:+.3f}".format) + " [" + x.ci_lo.map("{:+.3f}".format) + ", " + x.ci_hi.map("{:+.3f}".format) + "]" + np.where(x.n == 0, " n=0", ""))
        print(f"\n== judge {j}, {lab} labels ==\n" + s.pivot(index=["contrast", "population", "label"], columns="model", values="cell")[MODEL_ORDER].to_string())
    print("\n" + d.pivot(index="arm", columns="model", values="mean_words")[MODEL_ORDER].round(0).to_string())
    print("\n" + d.pivot(index="arm", columns="model", values="share_citing")[MODEL_ORDER].round(2).to_string())


if __name__ == "__main__":
    main()

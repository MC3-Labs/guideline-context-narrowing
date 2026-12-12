#!/usr/bin/env python3
"""Answer length by condition, output truncation, full-guideline truncation, and the retrieval
deficit on the 94 oracle questions (response to coauthor feedback, 25 Nov 2026).

Run with CKBG_JUDGE=v2 so scores come from the final judge prompt. Reads archived runs and
grades only; never calls a model API. Writes to outputs/v2/:
  answer_length_by_condition.csv   mean/median words per model x condition, ratio to no context
  length_adjusted_effects.csv      primary-grid effect vs change in answer length, per model x condition
  full_guideline_truncation.csv    per case: passages in the guideline, passages supplied, audit labels
  k5_on_oracle_questions.csv       retrieval k=5, gold and distractor effects on the same 94 questions
  length_and_truncation_summary.txt
"""
import collections, glob, json, os, re
from pathlib import Path
import numpy as np, pandas as pd
import common as C

assert C.V2, "run with CKBG_JUDGE=v2"
ROOT, OUT = C.ROOT, C.OUT
P4 = ROOT / "results_v2/phase4"
P4_ARMS = ["no_context_v2", "gold_padded", "distractor_only", "strong_retriever", "ignore_if_irrelevant", "sandwiched_full_source"]
lines = []
def say(s): lines.append(s); print(s)

# ── A. answer length ─────────────────────────────────────────────────────────
q, crit = C.grades()
prim = q[["model", "arm", "k", "case", "question_id", "score", "answer_words", "completion_tokens"]].copy()
prim["cond"] = [a if a in ("no_retrieval", "oracle") else f"{a}_k{k}" for a, k in zip(prim.arm, prim.k)]
rows, stops = [], collections.Counter()
for arm in P4_ARMS:
    for m in C.MODEL_ORDER:
        for fp in sorted(glob.glob(str(P4 / arm / f"runs_{m}" / "amega*.json"))):
            r = json.loads(Path(fp).read_text())
            rows.append({"model": m, "cond": arm, "case": C.case_num(r["case_id"]), "question_id": r["question_id"],
                         "answer_words": len(r["response"]["answer"].split()), "completion_tokens": r["response"]["completion_tokens"]})
p4 = pd.DataFrame(rows)
allw = pd.concat([prim[["model", "cond", "question_id", "answer_words", "completion_tokens"]], p4[["model", "cond", "question_id", "answer_words", "completion_tokens"]]])
assert not allw.duplicated(["model", "cond", "question_id"]).any()
ORDER = ["no_retrieval", "relevant_k3", "relevant_k5", "relevant_k10", "irrelevant_k3", "irrelevant_k5", "irrelevant_k10", "oracle",
         "strong_retriever", "ignore_if_irrelevant", "sandwiched_full_source", "no_context_v2", "gold_padded", "distractor_only"]
BASE = {c: ("no_context_v2" if c in ("gold_padded", "distractor_only") else "no_retrieval") for c in ORDER}
L = []
for m in C.MODEL_ORDER:
    for c in ORDER:
        d = allw[(allw.model == m) & (allw.cond == c)].set_index("question_id")
        b = allw[(allw.model == m) & (allw.cond == BASE[c])].set_index("question_id").loc[d.index]
        L.append({"model": m, "condition": c, "n": len(d), "mean_words": d.answer_words.mean(), "median_words": d.answer_words.median(),
                  "baseline": BASE[c], "ratio_to_no_context": d.answer_words.mean() / b.answer_words.mean(),
                  "empty_answers": int((d.answer_words == 0).sum()), "max_completion_tokens": int(d.completion_tokens.max())})
L = pd.DataFrame(L); L.to_csv(OUT / "answer_length_by_condition.csv", index=False, float_format="%.4f")
say(f"A. answers counted: {len(allw)}; empty answers: {int((allw.answer_words == 0).sum())}")

# output caps: Claude requests carried max_tokens = 8192 (scripts/run_batch.py); Gemini requests set no output limit
cap = []
for d in ["runs", "runs_haiku", "runs_pro", "runs_lite"]:
    for fp in glob.glob(str(ROOT / "results" / d / "*.json")):
        r = json.loads(Path(fp).read_text())
        if not isinstance(r.get("response"), dict) or C.case_num(r["case_id"]) > 20: continue
        raw = r["response"].get("raw") or {}; u = raw.get("usage") or {}
        cap.append({"model": r["model"], "arm": r["arm"], "question_id": r["question_id"], "stop": raw.get("stop_reason") or raw.get("finish_reason"),
                    "visible_tokens": u.get("candidates_token_count") or u.get("output_tokens") or r["response"]["completion_tokens"]})
cap = pd.DataFrame(cap)
hit = cap[cap.stop == "max_tokens"]
say(f"   primary-grid answers recorded as stopped at the output cap: {len(hit)} " + "; ".join(f"{r.model} {r.arm} {r.question_id}" for r in hit.itertuples()))
say("   stop reason recorded for: " + ", ".join(f"{m} {int(g.stop.notna().sum())}/{len(g)}" for m, g in cap.groupby("model")))
say("   longest visible answer (tokens): " + ", ".join(f"{m} {int(g.visible_tokens.max())}" for m, g in cap.groupby("model")))

# ── B. effect vs change in length (primary grid) ─────────────────────────────
A = []
for m in C.MODEL_ORDER:
    s = prim[prim.model == m].pivot(index="question_id", columns="cond", values=["score", "answer_words"])
    for c in ORDER[1:8]:
        ds = (s["score"][c] - s["score"]["no_retrieval"]).to_numpy()
        dl = np.log(s["answer_words"][c] / s["answer_words"]["no_retrieval"]).to_numpy()
        slope, icpt = np.polyfit(dl, ds, 1)
        A.append({"model": m, "condition": c, "effect": ds.mean(), "mean_log_length_ratio": dl.mean(), "share_longer": (dl > 0).mean(),
                  "corr": np.corrcoef(dl, ds)[0, 1], "effect_at_equal_length": icpt, "effect_among_longer": ds[dl > 0].mean(), "n_longer": int((dl > 0).sum())})
A = pd.DataFrame(A); A.to_csv(OUT / "length_adjusted_effects.csv", index=False, float_format="%.4f")
say("B. effect at equal length, retrieved k=5: " + ", ".join(f"{C.MODEL_LABEL[r.model]} {r.effect_at_equal_length:+.3f} (raw {r.effect:+.3f})" for r in A[A.condition == "relevant_k5"].itertuples()))

# ── C. full-guideline truncation ─────────────────────────────────────────────
n_pdf, pdf_of = collections.Counter(), {}
for l in open(ROOT / "data/processed/indexes/bge-m3/chunks.jsonl"):
    d = json.loads(l); n_pdf[d["pdf"]] += 1
    for ci in d["case_ids"]: pdf_of[ci] = d["pdf"]
ctx = C.contexts(); ctx = ctx[ctx.arm == "oracle"].copy()
ctx["case"] = ctx.question_id.map(lambda x: C.case_num(x.rsplit("-q", 1)[0])); ctx["n_supplied"] = ctx.chunk_ids.map(len)
v = C.verdicts().copy(); v["case"] = v.question_id.map(lambda x: C.case_num(x.rsplit("-q", 1)[0]))
T = []
for ci in range(1, 21):
    g = ctx[ctx.case == ci]; vv = v[v.case == ci]
    assert g.n_supplied.nunique() == 1
    T.append({"case": ci, "passages_in_guideline": n_pdf[pdf_of[ci]], "passages_supplied": int(g.n_supplied.iloc[0]),
              "share_supplied": g.n_supplied.iloc[0] / n_pdf[pdf_of[ci]], "criteria": len(vv),
              "absent": int((vv.verdict == "ABSENT").sum()), "supported": int((vv.verdict == "SUPPORTED").sum()), "contradicted": int((vv.verdict == "CONTRADICTED").sum())})
T = pd.DataFrame(T); T["truncated"] = T.passages_in_guideline > T.passages_supplied
T.to_csv(OUT / "full_guideline_truncation.csv", index=False, float_format="%.4f")
tr, wh = T[T.truncated], T[~T.truncated]
say(f"C. guidelines truncated: {len(tr)} of 20; share supplied among truncated: mean {tr.share_supplied.mean():.2f}, min {tr.share_supplied.min():.2f}; "
    f"passages not supplied: {int((tr.passages_in_guideline - tr.passages_supplied).sum())} of {int(T.passages_in_guideline.sum())}")
say(f"   criteria in truncated cases: {int(tr.criteria.sum())}, absent {int(tr.absent.sum())} ({tr.absent.sum() / tr.criteria.sum():.1%}); "
    f"whole-guideline cases: {int(wh.criteria.sum())}, absent {int(wh.absent.sum())} ({wh.absent.sum() / wh.criteria.sum():.1%})")

# ── D. retrieval deficit on the 94 oracle questions ──────────────────────────
q94 = set(p4[p4.cond == "gold_padded"].question_id); assert len(q94) == 94
hyp = pd.read_csv(ROOT / "outputs/phase4_hypotheses.csv").set_index(["hypothesis", "model"])
D = []
for m in C.MODEL_ORDER:
    s = prim[(prim.model == m) & prim.question_id.isin(q94)]
    pr = C.paired(s, ("relevant", 5), C.NO_CTX, ["question_id"])
    b = C.cluster_boot(pr.d.to_numpy(), pr.case.to_numpy(), draws=10000); e, lo, hi = b["effect"], b["ci_lo"], b["ci_hi"]
    g, dd = hyp.loc[("Q-gold-vs-noctx", m)], hyp.loc[("Q-distr-vs-noctx", m)]
    D.append({"model": m, "n": len(pr), "k5_effect": e, "k5_lo": lo, "k5_hi": hi, "gold_effect": g.effect, "gold_lo": g.ci_lo, "gold_hi": g.ci_hi,
              "distractor_effect": dd.effect, "distractor_lo": dd.ci_lo, "distractor_hi": dd.ci_hi, "share_of_k5_deficit_removed_by_gold": 1 - g.effect / e})
D = pd.DataFrame(D); D.to_csv(OUT / "k5_on_oracle_questions.csv", index=False, float_format="%.4f")
say("D. 94 questions, k=5 vs gold (− no context): " + ", ".join(f"{C.MODEL_LABEL[r.model]} {r.k5_effect:+.3f} vs {r.gold_effect:+.3f} ({r.share_of_k5_deficit_removed_by_gold:.0%} removed)" for r in D.itertuples()))
(OUT / "length_and_truncation_summary.txt").write_text("\n".join(lines) + "\n")

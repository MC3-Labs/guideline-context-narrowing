#!/usr/bin/env python3
"""Assemble paper/npjdm/supplement.md from the archived result tables (outputs/, outputs/v2/).
Every table is generated; nothing is typed by hand."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; O = ROOT / "outputs"; V2 = O / "v2"
sys.path.insert(0, str(ROOT / "analysis")); sys.path.insert(0, str(ROOT / "src"))
M = ["claude-opus-5", "claude-haiku-4-5", "gemini-3.5-flash", "gemini-3.1-pro-preview", "gemini-3.5-flash-lite"]
L = dict(zip(M, ["Opus 5", "Haiku 4.5", "Flash", "Pro", "Flash-Lite"]))
C = ["rel k=3", "rel k=5", "rel k=10", "irrel k=3", "irrel k=5", "irrel k=10", "full_source"]
CL = dict(zip(C, ["Retrieved k=3", "Retrieved k=5", "Retrieved k=10", "Excluded k=3", "Excluded k=5", "Excluded k=10", "Full guideline"]))
f3 = lambda x: "—" if pd.isna(x) else f"{x:+.3f}".replace("-", "−")
ci = lambda e, a, b: "—" if pd.isna(e) else f"{f3(e)} [{f3(a)}, {f3(b)}]"
pv = lambda p: "—" if pd.isna(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")
out = []
def H(s): out.append(s + "\n")
def T(df): out.append(df.to_markdown(index=False, disable_numparse=True) + "\n")

H("# Supplementary Information\n\n**Guideline context narrows clinical language-model answers in a controlled retrieval study with blinded clinician review**\n\n"
  "All scores are automated rubric attainment under the final judge prompt "
  "(case-aware, penalty-aware) unless stated. Intervals are 95% percentile intervals from a paired bootstrap resampling the 20 clinical cases (10,000 draws).")

# ── S1 arm means
from phase4_analysis import load_all, cell          # primary runs only: control directories duplicate some cells
_q, _ = load_all()
def mean(m, arm, k=None, pv_="archive"):
    d = cell(_q[_q.model == m], arm, k, pv=(None if pv_ == "archive" else "any"))
    assert d.question_id.is_unique, (m, arm, k)
    return f"{d.score.mean():.3f}" if len(d) else "—"
H("## Supplementary Table 1. Mean question-level score by model and condition\n\n136 questions per cell except the gold-evidence, distractor and matched no-context conditions (94 questions).")
rows = [("No context", lambda m: mean(m, "no_retrieval"))] + [(CL[c], (lambda m, c=c: mean(m, "relevant" if c.startswith("rel") else "irrelevant" if c.startswith("irrel") else "oracle", int(c.split("=")[1]) if "=" in c else 200))) for c in C] + \
       [("Strong retriever k=5", lambda m: mean(m, "strong_retriever", 5, "any")), ("Ignore-if-irrelevant k=5", lambda m: mean(m, "ignore_if_irrelevant", 5, "any")),
        ("Full guideline, question restated", lambda m: mean(m, "sandwiched_full_source", 200, "any")),
        ("No context, evidence-first layout (94 q)", lambda m: mean(m, "no_context_v2", None, "any")), ("Gold evidence (94 q)", lambda m: mean(m, "gold_padded", None, "any")),
        ("Distractor twin (94 q)", lambda m: mean(m, "distractor_only", None, "any"))]
T(pd.DataFrame([{"Condition": n, **{L[m]: f(m) for m in M}} for n, f in rows]))

# ── S2 primary contrasts
t = pd.read_csv(V2 / "multiplicity_primary.csv")
H("## Supplementary Table 2. Primary contrasts: context minus no context, question level\n\nHolm correction across the 35 contrasts. Headroom share = effect ÷ (1 − no-context mean).")
T(pd.DataFrame([{"Model": L[r.model], "Condition": CL[r.condition], "Effect [95% CI]": ci(r.effect, r.ci_lo, r.ci_hi), "p": pv(r.p_boot), "Holm p": pv(r.p_holm),
                 "Share of headroom": f"{r.effect_over_headroom:+.2f}".replace("-", "−")} for m in M for r in t[t.model == m].set_index("condition").loc[C].reset_index().itertuples()]))

# ── S3 strata
e = pd.read_csv(V2 / "fig_effect_by_entailment.csv")
for s, n in [("SUPPORTED", 463), ("ABSENT", 853)]:
    H(f"## Supplementary Table 3{'a' if s == 'SUPPORTED' else 'b'}. Criterion-level effect on criteria the automated audit labelled {s.lower()} (n = {n})\n\n"
      "Unweighted criterion attainment, context minus no context. * 95% interval excludes zero. Labels are automated; clinician review confirmed 98–100% of sampled supported labels and 73–77% of absent labels.")
    d = e[e.stratum == s]
    T(pd.DataFrame([{"Model": L[m], "No-context attainment": f"{d[d.model == m].no_ctx_attainment.iloc[0]:.2f}",
                     **{CL[c]: f3(r.effect) + ("*" if r.ci_excludes_zero else "") for c in C for r in [d[(d.model == m) & (d.condition == c)].iloc[0]]}} for m in M]))

# ── S4 hit / miss
h = pd.read_csv(V2 / "effect_by_hit.csv")
H("## Supplementary Table 4. Effect of retrieval on supported criteria, by whether the supporting passage was retrieved\n\nRetrieved passages minus no context, criterion level. Hit = a retrieved passage contains the supporting sentence.")
rows = []
for m in M:
    for k in [3, 5, 10]:
        g = lambda sub: h[(h.model == m) & (h.k == k) & (h.subset == sub)].iloc[0]
        a, b, d_ = g("hit"), g("miss"), g("hit_minus_miss")
        rows.append({"Model": L[m], "k": k, "n hit / miss": f"{int(a.n_criteria)} / {int(b.n_criteria)}", "Hit": ci(a.effect, a.ci_lo, a.ci_hi), "Miss": ci(b.effect, b.ci_lo, b.ci_hi), "Hit − miss": ci(d_.effect, d_.ci_lo, d_.ci_hi)})
T(pd.DataFrame(rows))

# ── S5 retrievers
r1 = pd.read_csv(O / "retriever_recall_audit_quotes.csv"); r2 = pd.read_csv(O / "retriever_recall_sonnet_gold.csv")
names = [("bm25", "BM25"), ("medcpt", "MedCPT dense"), ("bge-m3", "BGE-M3 dense (used in main experiment)"), ("hybrid", "Hybrid (BM25 + BGE-M3, reciprocal-rank fusion)"),
         ("hybrid+rerank", "Hybrid + cross-encoder reranker, top-50 pool"), ("hybrid+rerank100", "Hybrid + reranker, top-100 pool"), ("rw1+bge-m3", "Rewritten query + BGE-M3"),
         ("rw1+hybrid+rerank100", "Rewritten query + hybrid + reranker"), ("rw3+hybrid+rerank100", "Three rewritten queries + hybrid + reranker")]
H("## Supplementary Table 5. Retrieval pipelines\n\nCriterion-level recall = share of supported criteria whose supporting sentence is in the top k passages, against two independently extracted gold sets "
  "(audit quotes, n = 463; Sonnet 5 spans, n = 453). Document recall = any passage from the case's mapped guideline in the top k.")
g = lambda df, c, k, col: f"{df[(df.config == c) & (df.k == k)][col].iloc[0]:.0%}"
T(pd.DataFrame([{"Pipeline": n, "Recall@3": g(r1, c, 3, "criterion_recall"), "Recall@5": g(r1, c, 5, "criterion_recall"), "Recall@10": g(r1, c, 10, "criterion_recall"),
                 "Recall@5, second gold set": g(r2, c, 5, "criterion_recall"), "Document recall@5": g(r1, c, 5, "doc_recall")} for c, n in names]))

# ── S6 oracle hypotheses
r = pd.read_csv(O / "phase4_hypotheses.csv"); j2 = pd.read_csv(O / "phase4_second_judge.csv")
H("## Supplementary Table 6. Prospectively specified oracle experiment (H1–H4)\n\nCriterion level, 94 questions. Holm correction across the five models within each hypothesis. Second judge: Claude Sonnet 5, same prompt.")
desc = {"H1": "H1 gold − no context, supported criteria (n = 453); predicted > 0", "H2": "H2 gold − distractor twin, supported criteria; predicted > 0",
        "H3": "H3 gold − no context, unsupported criteria (n = 549); predicted < 0", "H4": "H4 gold − distractor twin, unsupported criteria; predicted ≈ 0"}
rows = []
for hname in ["H1", "H2", "H3", "H4"]:
    for m in M:
        a = r[(r.hypothesis == hname) & (r.model == m)].iloc[0]; b = j2[(j2.hypothesis == hname) & (j2.model == m)].iloc[0]
        rows.append({"Hypothesis": desc[hname], "Model": L[m], "Attainment (comparator → gold)": f"{a.mean_b:.2f} → {a.mean_a:.2f}", "Effect [95% CI]": ci(a.effect, a.ci_lo, a.ci_hi),
                     "Holm p": pv(a.p_holm), "Second judge": ci(b.effect_sonnet, b.ci_lo, b.ci_hi)})
T(pd.DataFrame(rows))
H("## Supplementary Table 7. Oracle experiment at the question level (94 questions)")
qd = {"Q-gold-vs-noctx": "Gold evidence − no context", "Q-gold-vs-distr": "Gold evidence − distractor twin", "Q-distr-vs-noctx": "Distractor twin − no context", "Q-noctx_v2-vs-archive-noctx": "Layout check: no context, evidence-first layout − original layout"}
T(pd.DataFrame([{"Contrast": qd[k], **{L[m]: ci(*r[(r.hypothesis == k) & (r.model == m)][["effect", "ci_lo", "ci_hi"]].iloc[0]) for m in M}} for k in qd]))

# ── S8 source-answerable
a = pd.read_csv(O / "robust_source_answerable.csv")
H("## Supplementary Table 8. Score restricted to supported criteria (\"source-answerable\" score) and to absent criteria\n\nQuestion score recomputed on the criteria in each stratum; context minus no context. * 95% interval excludes zero.")
conds = [("rel k=5", "Retrieved k=5"), ("strong_retriever", "Strong retriever k=5"), ("ignore_if_irrelevant", "Ignore-if-irrelevant k=5"), ("full_source", "Full guideline"),
         ("sandwiched_full_source", "Full guideline, question restated"), ("gold_padded", "Gold evidence"), ("distractor_only", "Distractor twin")]
for part in ["SUPPORTED", "ABSENT"]:
    d = a[a.rubric_part == part]
    def cell(m, c):
        x = d[(d.model == m) & (d.condition == c)]
        return "—" if x.empty else f3(x.effect.iloc[0]) + ("*" if (x.ci_hi.iloc[0] < 0 or x.ci_lo.iloc[0] > 0) else "")
    H(f"**{part.capitalize()} criteria**"); T(pd.DataFrame([{"Condition": n, **{L[m]: cell(m, c) for m in M}} for c, n in conds]))

# ── S9 robustness
H("## Supplementary Table 9. Sensitivity to the partial-credit rule\n\nThe judge scores each criterion 0, 0.5 or 1. Lenient: any credit counts as full. Strict: only full credit counts. Seven original conditions × five models.")
pc = pd.read_csv(O / "robust_partial_credit.csv"); g_ = pc[pc.condition.isin(C)]
T(pd.DataFrame([{"Scoring rule": {"as_graded": "As graded"}.get(s, s), "Negative contrasts": f"{int((d.effect < 0).sum())} / {len(d)}", "95% interval below zero": int((d.ci_hi < 0).sum()), "Mean effect": f3(d.effect.mean())} for s, d in g_.groupby("scoring", sort=False)]))
H("## Supplementary Table 10. What is lost under context, by rubric weight\n\nMean over five models. Loss rate = share of criteria attained without context that are not attained with it.")
bw = pd.read_csv(O / "robust_by_weight.csv")
T(pd.DataFrame([{"Condition": cn, "Criterion weight": wb, "Criteria": int(d.n_criteria.mean()), "Share of lost weighted points": f"{d.share_of_lost_points.mean():.0%}", "Loss rate": f"{d.loss_rate_of_attained.mean():.0%}"}
                for c, cn in [("rel k=5", "Retrieved k=5"), ("full_source", "Full guideline"), ("gold_padded", "Gold evidence")] for wb in ["<=0.5", "0.5-1", ">1"] for d in [bw[(bw.condition == c) & (bw.weight_bin == wb)]]]))
H("## Supplementary Table 11. Narrowing: loss rate for criteria covered and not covered by the supplied context\n\nAmong criteria attained without context. Covered = the criterion's supporting sentence was in the supplied context.")
nw = pd.read_csv(V2 / "mechanism_narrowing.csv"); nw = nw[nw.arm != "irrelevant"]
T(pd.DataFrame([{"Model": L[x.model], "Condition": CL.get(x.condition, x.condition), "Covered (n)": f"{x.loss_rate_covered:.0%} ({int(x.n_covered)})", "Not covered (n)": f"{x.loss_rate_uncovered:.0%} ({int(x.n_uncovered)})",
                 "Difference [95% CI]": ci(x.diff_covered_minus_uncovered, x.ci_lo, x.ci_hi)} for m in M for x in nw[nw.model == m].itertuples()]))
rs = pd.read_csv(O / "phase4_repeat_sd.csv")
H("## Supplementary Table 12. Generation noise (Gemini 3.5 Flash, original plus three repeated generations)")
T(pd.DataFrame([{"Condition": {"gold_padded": "Gold evidence", "no_context_v2": "No context", "relevant": "Retrieved k=5"}[x.arm], "Questions": int(x.n_questions), "Within-question SD (mean)": f"{x.within_cell_sd_mean:.3f}",
                 "Within-question SD (median)": f"{x.within_cell_sd_median:.3f}", "Sampling SE of the arm mean": f"{x.se_of_arm_mean_from_sampling:.4f}"} for x in rs.itertuples()]))

# ── S13–15 clinician review
w = pd.read_csv(O / "review_p1_items.csv")
H("## Supplementary Table 13. Clinician validation of automated criterion labels (141 criteria, two blinded reviewers)\n\nInter-rater agreement 130/141 (92%), Cohen's κ = 0.85.")
st = [("B-dis", "Supported; the two automated readers located support in different passages", "40 of 165", "SUPPORTED"), ("B-agr", "Supported; automated readers agreed", "20 of 298", "SUPPORTED"),
      ("A", "Absent", "60 of 853", "ABSENT"), ("C", "Contradicted", "21 of 21", "CONTRADICTED")]
T(pd.DataFrame([{"Automated label": n, "Sampled": smp, "Reviewer 1 confirms": f"{int((d.R1 == t_).sum())}/{len(d)}", "Reviewer 2 confirms": f"{int((d.R2 == t_).sum())}/{len(d)}",
                 "Both confirm": f"{int(((d.R1 == t_) & (d.R2 == t_)).sum())}/{len(d)}", "Reviewers agree": f"{int((d.R1 == d.R2).sum())}/{len(d)}"} for s, n, smp, t_ in st for d in [w[w.stratum == s]]]))
H("## Supplementary Table 14. The 21 criteria the automated audit labelled contradicted\n\nReviewer labels: S supported, C contradicted, A absent. Applicability (where a reviewer judged the criterion contradicted): does the guideline statement apply to this case. "
  "Both reviewers confirmed five contradictions and one reviewer confirmed a further four (main text Table 3).")
from common import cases as _cases_for_text
_crit = {(q["id"], r["id"]): r["description"] for c_ in _cases_for_text() for q in c_["questions"] for r in q["rubric"]}
c = w[w.stratum == "C"].copy(); ab = {"SUPPORTED": "S", "CONTRADICTED": "C", "ABSENT": "A"}
c["n"] = (c.R1 == "CONTRADICTED").astype(int) + (c.R2 == "CONTRADICTED").astype(int)
T(pd.DataFrame([{"Criterion": _crit[(x.question_id, x.item_id)][:150], "Reviewer 1": ab[x.R1] + (f" ({x.R1_appl})" if x.R1 == "CONTRADICTED" and isinstance(x.R1_appl, str) else ""),
                 "Reviewer 2": ab[x.R2] + (f" ({x.R2_appl})" if x.R2 == "CONTRADICTED" and isinstance(x.R2_appl, str) else ""),
                 "Confirmed by": {2: "both", 1: "one", 0: "neither"}[x.n]} for x in c.sort_values("n", ascending=False).itertuples()]))
v = pd.read_csv(O / "review_p2_items.csv")
H("## Supplementary Table 15. Blinded paired comparison of answers written with and without context (60 pairs, two physician reviewers)\n\n"
  "Inter-rater agreement on the three-way verdict 31/60 (52%), κ = 0.27; opposite directions on 8 pairs. Sign test two-sided, ties excluded.")
import math
sp = lambda k, n: "—" if n == 0 else pv(min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n))
rows = []
groups = [("All pairs", v)] + [(n, v[v.arm == a_]) for a_, n in [("relevant_k5", "Retrieved k=5"), ("full_source_restated", "Full guideline, question restated"), ("gold_evidence", "Gold evidence")]] + \
         [(L[m], v[v.model == m]) for m in M] + [(f"Rubric score {n} under context", v[v.stratum == s]) for s, n in [("lower", "fell (≤ −0.10)"), ("equal", "unchanged (within 0.05)"), ("higher", "rose (≥ +0.10)")]]
for name, d in groups:
    row = {"Subset": name, "Pairs": len(d)}
    for rv, lab in [("R3", "Reviewer 3"), ("R4", "Reviewer 4")]:
        cb, eq, nb = int((d[rv] == "context better").sum()), int((d[rv] == "equivalent").sum()), int((d[rv] == "no-context better").sum())
        row[f"{lab}: with-context / equivalent / no-context better"] = f"{cb} / {eq} / {nb}" + (f" (p = {sp(cb, cb + nb)})" if name == "All pairs" else "")
    rows.append(row)
T(pd.DataFrame(rows))
H("## Supplementary Table 16. Omission and safety flags in the paired comparison")
T(pd.DataFrame([{"Reviewer": lab, "With-context answer omits something important": f"{int((v[rv + '_ctx_omits'] == 'yes').sum())}/60", "No-context answer omits something important": f"{int((v[rv + '_ref_omits'] == 'yes').sum())}/60",
                 "With-context answer unsafe": f"{int((v[rv + '_ctx_unsafe'] == 'yes').sum())}/60", "No-context answer unsafe": f"{int((v[rv + '_ref_unsafe'] == 'yes').sum())}/60"} for rv, lab in [("R3", "Reviewer 3"), ("R4", "Reviewer 4")]]))

# ── S17 cases and guidelines
import re as _re
from common import cases as _cases
from clinical_kb_grounding.retrieval.dense import CASE_TO_PDF, _pdf_to_source
H("## Supplementary Table 17. Benchmark cases and supplied guidelines\n\nSpecialty labels are those of the benchmark. Supported = criteria the automated audit matched to a verbatim guideline sentence.")
_v = pd.read_csv(O / "review_p1_items.csv")  # not used for counts; audit counts come from the verdict files
from common import verdicts as _verdicts
_vd = _verdicts(); _vd["case"] = _vd.question_id.str.extract(r"amega-(\d+)-")[0].astype(int)
_rows = []
for c_ in _cases():
    n_ = int(c_["id"].split("-")[1])
    if n_ > 20: continue
    pdf_ = CASE_TO_PDF[str(n_)]
    name_ = _pdf_to_source(pdf_).replace("EARLY", "Early").replace("COLON", "Colon").replace("RENAL CELL", "Renal Cell").replace("HEART", "Heart").replace("OF CARE", "of Care")
    d_ = _vd[_vd.case == n_]
    _rows.append({"Case": n_, "Specialty": c_["specialty"], "Supplied guideline": name_, "Questions": len(c_["questions"]), "Criteria": sum(len(q["rubric"]) for q in c_["questions"]),
                  "Supported (automated)": f"{int((d_.verdict == 'SUPPORTED').sum())} ({(d_.verdict == 'SUPPORTED').mean():.0%})"})
T(pd.DataFrame(_rows))
# ── S18 losses by rubric section
ls_ = pd.read_csv(V2 / "loss_by_section.csv")
H("## Supplementary Table 18. What is lost under context, by rubric section\n\nCriterion level, five models pooled. Sections are grouped from the benchmark's own section titles by keyword; \"other\" holds sections named for a specific entity. "
  "Loss rate = share of criteria satisfied without context that are not satisfied with it.")
order_ = ["Diagnosis", "History, symptoms, risk factors", "Work-up and monitoring", "Treatment and follow-up", "Differential diagnosis", "Complications", "Other (entity-specific sections)"]
T(pd.DataFrame([{"Condition": cn, "Rubric section": cat, "Criteria": int(x.n_criteria), "Attainment without context": f"{x.no_ctx_attainment:.2f}", "Effect [95% CI]": ci(x.effect, x.ci_lo, x.ci_hi),
                 "Loss rate": f"{x.loss_rate:.0%}", "Share of lost weighted points": f"{x.share_of_lost_points:.0%}"}
                for cn in ["Retrieved k=5", "Full guideline"] for cat in order_ for x in [ls_[(ls_.condition == cn) & (ls_.category == cat)].iloc[0]]]))

# ── S19 all registered hypotheses
H("## Supplementary Table 19. Prospectively specified hypotheses and outcomes\n\nH5–H8 were prospectively specified for Haiku 4.5 and Flash; results for the other three models were obtained afterwards. "
  "H5 compares arms that also differ in prompt layout.")
def cells(hname, models=M): return "; ".join(f"{L[m]} {ci(*r[(r.hypothesis == hname) & (r.model == m)][['effect', 'ci_lo', 'ci_hi']].iloc[0])}" for m in models)
REG = ["claude-haiku-4-5", "gemini-3.5-flash"]; EXT = [m for m in M if m not in REG]
rf = r[r.hypothesis == "H8-vs-noctx"].set_index("model").recovered_fraction
T(pd.DataFrame([
 {"Hypothesis": "H1 gold evidence − no context, supported criteria", "Prediction": "> 0, all five models", "Result": cells("H1"), "Outcome": "Met, 5 of 5"},
 {"Hypothesis": "H2 gold evidence − distractor twin, supported criteria", "Prediction": "> 0, all five models", "Result": cells("H2"), "Outcome": "Met, 5 of 5"},
 {"Hypothesis": "H3 gold evidence − no context, unsupported criteria", "Prediction": "< 0 for four models; ≈ 0 for Opus 5", "Result": cells("H3"), "Outcome": "Met for four; Opus 5 small but below zero"},
 {"Hypothesis": "H4 gold evidence − distractor twin, unsupported criteria", "Prediction": "≈ 0, all five models", "Result": cells("H4"), "Outcome": "No clear difference detected for the two Claude models; not met for the three Gemini models"},
 {"Hypothesis": "H5 strong retriever − original retriever (k=5), supported criteria", "Prediction": "> 0 (about +0.014)", "Result": "Prospectively specified: " + cells("H5", REG) + ". Added: " + cells("H5", EXT), "Outcome": "Not met: one of two prospectively specified models positive, one negative; none significant after correction"},
 {"Hypothesis": "H6 strong retriever − no context, question level", "Prediction": "< 0", "Result": "Prospectively specified: " + cells("H6", REG) + ". Added: " + cells("H6", EXT), "Outcome": "Met, 2 of 2 (5 of 5)"},
 {"Hypothesis": "H7 ignore-if-irrelevant − original k=5; and still below no context", "Prediction": "≥ 0; < no context", "Result": "vs k=5, registered: " + cells("H7", REG) + ". Added: " + cells("H7", EXT) + ". vs no context: " + cells("H7-vs-noctx"), "Outcome": "Met, 2 of 2 (5 of 5 in direction)"},
 {"Hypothesis": "H8 full guideline with question restated − plain full guideline", "Prediction": "Recovers part of the gap to no context", "Result": "Prospectively specified: " + cells("H8", REG) + ". Added: " + cells("H8", EXT) + ". Gap recovered: " + ", ".join(f"{L[m]} {rf[m]:.0%}" for m in M), "Outcome": "Met in direction; interval excludes zero for Flash, not Haiku 4.5"},
 {"Hypothesis": "H9 second judge replicates the sign of every primary comparison", "Prediction": "All signs replicate", "Result": "Oracle experiment: 20 of 20 (Supplementary Table 6). Primary grid: 35 of 35 (Supplementary Table 20)", "Outcome": "Met"},
]))

# ── S20 primary grid under the second judge
sj = pd.read_csv(O / "second_judge_grid.csv")
H("## Supplementary Table 20. Primary comparisons under the second judge\n\nClaude Sonnet 5 regraded all 5,440 primary-grid answers with the same prompt (53,480 criterion scores; agreement with the primary judge 0.874, κ = 0.79; "
  "question-score correlation 0.96). Context minus no context, question level; primary-judge effect in parentheses. * 95% interval excludes zero. The 35 effects correlate at r = 0.98 between judges; the largest difference is 0.021.")
T(pd.DataFrame([{"Model": L[m], "No-context mean": f"{sj[sj.model == m].no_ctx_second.iloc[0]:.3f}",
                 **{CL[c]: f"{f3(x.effect_second)}{'*' if x.ci_hi < 0 else ''} ({f3(x.effect_primary)})" for c in C for x in [sj[(sj.model == m) & (sj.condition == c)].iloc[0]]}} for m in M]))

# ── S21 answer length
al = pd.read_csv(V2 / "answer_length_by_condition.csv"); la = pd.read_csv(V2 / "length_adjusted_effects.csv")
_AC = [("no_retrieval", "No context"), ("relevant_k3", "Retrieved k=3"), ("relevant_k5", "Retrieved k=5"), ("relevant_k10", "Retrieved k=10"), ("irrelevant_k3", "Excluded k=3"),
       ("irrelevant_k5", "Excluded k=5"), ("irrelevant_k10", "Excluded k=10"), ("oracle", "Full guideline"), ("strong_retriever", "Strong retriever k=5"),
       ("ignore_if_irrelevant", "Ignore-if-irrelevant k=5"), ("sandwiched_full_source", "Full guideline, question restated"),
       ("no_context_v2", "No context, evidence-first layout (94 q)"), ("gold_padded", "Gold evidence (94 q)"), ("distractor_only", "Distractor twin (94 q)")]
H("## Supplementary Table 21. Answer length by model and condition\n\nMean words per answer (whitespace-delimited), with the ratio to the matched no-context answers in parentheses. No answer was empty. "
  "Requests to the Claude models carried an output limit of 8,192 tokens and requests to the Gemini models carried none; one answer (Opus 5, full guideline) reached the limit. "
  "Stop reasons were not stored for batch requests to Haiku 4.5, Pro and Flash-Lite; their longest answers were 3,520, 1,486 and 1,364 tokens.")
T(pd.DataFrame([{"Condition": n, **{L[m]: (lambda r: f"{r.mean_words:.0f}" + ("" if c in ("no_retrieval", "no_context_v2") else f" ({r.ratio_to_no_context:.2f})"))(al[(al.model == m) & (al.condition == c)].iloc[0]) for m in M}} for c, n in _AC]))
H("**Effect at equal answer length.** Question-level effect of context regressed on the log ratio of answer lengths (context ÷ no context) across the 136 questions; the intercept estimates the effect for a pair of answers of equal length. "
  "Descriptive only: length is a plausible route by which narrowing lowers the score, not an independent confounder, so where answers shortened the intercept understates the effect of context.")
T(pd.DataFrame([{"Model": L[m], "Condition": n, "Effect": f3(r.effect), "Answers longer under context": f"{r.share_longer:.0%}", "Correlation of Δscore with Δlog length": f"{r['corr']:.2f}",
                 "Effect at equal length": f3(r.effect_at_equal_length), "Effect among longer answers (n)": f"{f3(r.effect_among_longer)} ({int(r.n_longer)})"}
                for m in M for c, n in [("relevant_k5", "Retrieved k=5"), ("oracle", "Full guideline")] for r in [la[(la.model == m) & (la.condition == c)].iloc[0]]]))

# ── S22 full-guideline truncation
ft = pd.read_csv(V2 / "full_guideline_truncation.csv"); _tr, _wh = ft[ft.truncated], ft[~ft.truncated]
H("## Supplementary Table 22. Guideline text supplied in the full-guideline condition and read by the source-coverage audit\n\n"
  f"Guidelines of more than 200 passages ({len(_tr)} of 20) were reduced to the 200 passages most similar to the query, kept in document order; on average {_tr.share_supplied.mean():.0%} of such a guideline was supplied (minimum {_tr.share_supplied.min():.0%}), "
  f"and {int((_tr.passages_in_guideline - _tr.passages_supplied).sum()):,} of {int(ft.passages_in_guideline.sum()):,} passages across the 20 guidelines were not. The automated audit, the gold-span extraction and the excerpts shown to the label reviewers were drawn from the same supplied text, "
  f"so an \"absent\" label means absent from that selection. The share labelled absent was {_tr.absent.sum() / _tr.criteria.sum():.0%} of {int(_tr.criteria.sum()):,} criteria in the truncated guidelines and {_wh.absent.sum() / _wh.criteria.sum():.0%} of {int(_wh.criteria.sum())} in the five supplied whole.")
T(pd.DataFrame([{"Case": int(r.case), "Passages in guideline": int(r.passages_in_guideline), "Passages supplied": int(r.passages_supplied), "Share supplied": f"{r.share_supplied:.0%}", "Criteria": int(r.criteria),
                 "Labelled absent": f"{int(r.absent)} ({r.absent / r.criteria:.0%})"} for r in ft.itertuples()]))

# ── S23 retrieval deficit on the oracle questions
ko = pd.read_csv(V2 / "k5_on_oracle_questions.csv")
H("## Supplementary Table 23. Retrieval, gold evidence and distractor twin on the same 94 questions\n\nQuestion-level difference from no context [95% CI]. Retrieval is compared with no context in the original layout, gold evidence and its distractor twin with no context in the evidence-first layout "
  "(the two no-context layouts did not differ; Supplementary Table 7). Share removed = 1 − gold effect ÷ retrieval effect.")
T(pd.DataFrame([{"Model": L[r.model], "Retrieved k=5": ci(r.k5_effect, r.k5_lo, r.k5_hi), "Gold evidence": ci(r.gold_effect, r.gold_lo, r.gold_hi), "Distractor twin": ci(r.distractor_effect, r.distractor_lo, r.distractor_hi),
                 "Share of retrieval deficit removed by gold evidence": f"{r.share_of_k5_deficit_removed_by_gold:.0%}"} for r in ko.set_index("model").loc[M].reset_index().itertuples()]))

# ── S24–S25 prompt-sensitivity arms (post hoc; docs/PROMPT_ARMS_PROTOCOL.md)
pa = pd.read_csv(O / "prompt_arms_contrasts.csv"); pdsc = pd.read_csv(O / "prompt_arms_descriptives.csv")
def _pa(cid, m, judge="gemini-3.5-flash", labels="original"):
    return pa[(pa.contrast == cid) & (pa.model == m) & (pa.judge == judge) & (pa["labels"] == labels)].iloc[0]
def _pat(spec, second=True):
    rows = []
    for cid, name in spec:
        row = {"Contrast": name}
        for m in M:
            r = _pa(cid, m); r2 = _pa(cid, m, "claude-sonnet-5")
            row[L[m]] = ci(r.effect, r.ci_lo, r.ci_hi) + (f" ({f3(r2.effect)})" if second and r2.n > 0 else "")
        rows.append(row)
    return pd.DataFrame(rows)
H("## Supplementary Table 24. Prompt-sensitivity arms: criterion-level effects of gold evidence under three prompts\n\n"
  "Post hoc, in response to coauthor feedback; arms, prompts and contrasts were fixed before generation (Supplementary Methods). 94 oracle questions; gold evidence minus the matched no-context arm, unweighted criterion attainment [95% CI], "
  "second-judge effect in parentheses. Standard prompt: cites passages (H1, H3 of the prospectively specified oracle experiment). No citation: the citation sentence and the request for passage ids removed from both arms. "
  "Supplement note: one sentence telling the model not to limit its answer to what the passages cover.")
T(_pat([("H3", "Unsupported criteria (n = 549): standard prompt"), ("P1", "Unsupported criteria: no citation"), ("P2", "Unsupported criteria: supplement note"),
        ("H1", "Supported criteria (n = 453): standard prompt"), ("P3a", "Supported criteria: no citation"), ("P3b", "Supported criteria: supplement note")]))
H("## Supplementary Table 25. Prompt-sensitivity arms: question-level effects and answer length\n\nQuestion-level difference [95% CI], second-judge effect in parentheses where that judge graded both arms. "
  "The ignore-if-irrelevant arm was not graded by the second judge.")
T(_pat([("Q-H", "Gold evidence − no context, standard prompt (94 q)"), ("P4a", "Gold evidence − no context, no citation (94 q)"), ("P4b", "Gold evidence + supplement note − no context (94 q)"),
        ("P6", "No context: no-citation prompt − standard prompt (94 q)"), ("P5-ref", "Retrieved k=5 − no context (136 q)"), ("P5a", "Retrieved k=5 + supplement note − retrieved k=5 (136 q)"),
        ("P5b", "Retrieved k=5 + supplement note − no context (136 q)"), ("P5c", "Retrieved k=5 + supplement note − ignore-if-irrelevant (136 q)")]))
_AN = [("no_context_v2", "No context, standard prompt"), ("no_context_no_citation", "No context, no citation"), ("gold_padded", "Gold evidence, standard prompt"), ("gold_no_citation", "Gold evidence, no citation"),
       ("gold_supplement", "Gold evidence + supplement note"), ("ignore_if_irrelevant", "Retrieved k=5 + ignore note"), ("retrieved_supplement", "Retrieved k=5 + supplement note")]
H("**Answer length and citation use.** Mean words per answer, with the share of answers citing at least one passage in parentheses.")
T(pd.DataFrame([{"Arm": n, **{L[m]: (lambda r: f"{r.mean_words:.0f} ({r.share_citing:.0%})")(pdsc[(pdsc.arm == a) & (pdsc.model == m)].iloc[0]) for m in M}} for a, n in _AN]))

# ── S26 full-text re-audit
rl = pd.read_csv(V2 / "reaudit_labels.csv"); rc = pd.read_csv(V2 / "reaudit_by_case.csv"); _rr = rl[rl.reread]
_sh = lambda col: ", ".join(f"{k.lower()} {int((rl[col] == k).sum())} ({(rl[col] == k).mean():.1%})" for k in ["SUPPORTED", "ABSENT", "CONTRADICTED"])
H("## Supplementary Table 26. Full-text re-audit of criteria labelled absent\n\n"
  f"Post hoc. The {len(_rr)} criteria labelled absent in the 15 guidelines that the original audit did not read in full were checked against the passages it had not read, with the same model, prompt and verbatim-quote rule, in blocks of at most 200 passages. "
  f"{int((_rr.reaudit == 'SUPPORTED').sum())} ({(_rr.reaudit == 'SUPPORTED').mean():.0%}) were supported and {int((_rr.reaudit == 'CONTRADICTED').sum())} contradicted by previously unread text; {int((_rr.reaudit == 'ABSENT').sum())} remained absent. "
  f"Automated labels before: {_sh('original')}. After: {_sh('revised')}. The new labels were not reviewed by clinicians, and the newly supported criteria have no gold spans, so the oracle experiment is unchanged. "
  "Recomputed with the revised labels, the loss on unsupported criteria under gold evidence (H3) was " + ", ".join(f"{f3(_pa('H3', m, labels='revised').effect)} for {L[m]}" for m in M) + f" (n = {int(_pa('H3', M[0], labels='revised').n)} criteria).")
T(pd.DataFrame([{"Case": int(r.case), "Criteria": int(r.criteria), "Absent, original audit": int(r.absent_original), "Re-read": int(r.reread), "Now supported": int(r.to_supported),
                 "Now contradicted": int(r.to_contradicted), "Absent, revised": f"{int(r.absent_revised)} ({r.absent_revised / r.criteria:.0%})"} for r in rc.itertuples()]))

# ── S27 sensitivity to the case-to-guideline mapping
ms = pd.read_csv(V2 / "mapping_sensitivity.csv"); ml = pd.read_csv(V2 / "mapping_sensitivity_labels.csv").set_index("group")
_G = ["organisation matches (7 cases)", "organisation differs (13 cases)"]
H("## Supplementary Table 27. Sensitivity to the case-to-guideline mapping\n\n"
  "Post hoc. The benchmark does not name the guideline each case was written from; its publication lists organisations by specialty. For seven cases (11, 12, 14, 15, 16, 18, 19) the guideline supplied here comes from the organisation named for that specialty; for 13 it does not. "
  "Main results repeated within each group, primary judge, [95% CI] from a bootstrap over the 7 or 13 cases; intervals are wide and the comparison is descriptive. "
  + " ".join(f"In the cases where the {g.split(' (')[0]} ({int(ml.loc[g, 'criteria'])} criteria, {int(ml.loc[g, 'questions'])} questions, {int(ml.loc[g, 'oracle_questions'])} oracle questions), the audit labelled {ml.loc[g, 'absent_original']:.0%} of criteria absent "
             f"({ml.loc[g, 'absent_revised']:.0%} after the full-text re-audit), and retrieval at k = 5 returned the supporting passage for {ml.loc[g, 'passage_recall_k5']:.0%} of supported criteria and a passage from the mapped guideline for {ml.loc[g, 'document_recall_k5']:.0%}." for g in _G))
_C27 = ["Retrieved k=3 − no context", "Retrieved k=5 − no context", "Retrieved k=10 − no context", "Full guideline − no context", "Retrieved k=5 − own guideline excluded k=5", "Strong retriever k=5 − no context",
        "Retrieved k=5 + supplement note − no context", "Gold evidence − no context, question level", "H1 gold − no context, supported criteria", "H3 gold − no context, unsupported criteria", "H4 gold − distractor, unsupported criteria"]
for g in _G:
    H(f"**Cases where the {g}.**")
    T(pd.DataFrame([{"Contrast": cn.replace("own guideline", "mapped guideline"), **{L[m]: (lambda r: ci(r.effect, r.ci_lo, r.ci_hi))(ms[(ms.group == g) & (ms.contrast == cn) & (ms.model == m)].iloc[0]) for m in M}} for cn in _C27]))

# ── Supplementary methods
from clinical_kb_grounding.arms import SYSTEM_PROMPT
from clinical_kb_grounding.eval import GRADER_SYSTEM
H("## Supplementary Methods\n\n### Prompts\n\n**System prompt, all conditions.** " + SYSTEM_PROMPT)
H("**User prompt, original layout.** `# Case` (vignette), `# Reference passages` (each passage as `[P1] (source)` followed by its text, or `(no reference passages provided)`), `# Question`, then: "
  "\"Respond with: (1) the recommended management, (2) the key reasoning, (3) any passage ids you relied on.\"")
H("**Evidence-first layout (gold evidence, distractor twin, matched no-context, strong retriever).** The same blocks in the order reference passages, case, question.")
H("**Question-restated layout.** Case, question, reference passages, then the question again under the heading `# Question (repeated)`.")
H("**Ignore-if-irrelevant instruction**, appended to the reference-passages block: \"Note: these passages were retrieved automatically and may be irrelevant to this case. If a passage is not relevant, disregard it entirely and answer from your own knowledge.\"")
sys.path.insert(0, str(ROOT / "scripts"))
import run_phase4_generate as _g
H("**Prompt-sensitivity arms (post hoc).** *No citation:* the system prompt without the sentence \"" + _g.CITE_SENTENCE.strip() + "\", and a user prompt ending \"" + _g.RESPOND_NO_CITE + "\" "
  "*Supplement note*, appended to the reference-passages block: \"" + _g.SUPPLEMENT_NOTE + "\" Arms, prompts and contrasts were written down in an internal protocol before generation, after all other results were known.")
H("**Judge system prompt.** " + GRADER_SYSTEM)
H("**Judge user prompt.** Case vignette, question, candidate answer, and the rubric items with their weights, followed by: \"For positive-weight items, score how fully the candidate includes the desired content. "
  "For negative-weight items, the rubric describes a penalized action: score 1.0 only if the candidate recommends or commits that action, 0.5 for an ambiguous/partial occurrence, and 0.0 when it does not.\" "
  "The judge returns a score of 0, 0.5 or 1 and a rationale per item.")
H("### Prospective protocol and deviations\n\nHypotheses, arms, prompts, grading, contrasts, inference and a decision rule were committed and tagged in version control (`prereg-v2`) before any oracle-experiment generation. "
  "The protocol was written after the results of the original conditions were known and was not posted to a public registry or deposited with a third party: the tagged commit carries a locally recorded timestamp, and the vendors' batch records show that the first oracle-experiment generation was submitted after it. Deviations: (1) API credit was exhausted twice during the run and affected cells were resumed from saved batch identifiers, with no record generated twice; "
  "(2) one grading batch whose state was not saved was recovered by its batch identifier; (3) the strong-retriever, ignore-if-irrelevant and question-restated arms were specified for two models and extended to all five afterwards, in response to coauthor review; "
  "(4) the question-restated arm is analysed as a paired contrast against the regraded original full-guideline arm, not against a fixed reference mean; (5) the strong-retriever arm uses the evidence-first layout while its comparator uses the original layout, as specified, "
  "so that contrast confounds retriever and layout (the layout check in Supplementary Table 7 shows no layout effect without passages).")
H("### Earlier grading and its correction\n\nThe primary grid was first graded with a prompt that omitted the case vignette and with negative-weight criteria included in the score denominator. Rescoring with the corrected denominator changed no contrast by more than 0.0011. "
  "All answers were then regraded with the case-aware, penalty-aware prompt reported here; under the original grading all 35 contrasts were likewise negative, with 33 intervals below zero.")

H("### Reviewer instructions\n\n**Label validation.** \"For each item decide whether the guideline excerpt(s) shown support the rubric criterion (state or clearly imply it), contradict it (recommend something different for this situation), "
  "or are absent (neither). Judge the text you see; if the excerpts are inconclusive but you believe the full guideline addresses it, choose absent and say so in notes. Where a highlighted span is shown, also say whether that span on its own supports the criterion. "
  "For items with an applicability question, judge whether the guideline statement actually applies to this case's situation.\" Reviewers saw up to three excerpts per criterion; highlights marked two automated readers' candidate quotes and were described as possibly wrong. Automated labels were not shown.")
H("**Paired answer comparison.** \"Each item shows a clinical case, a question, and two answers written by the same AI model under two different conditions. You are not told which is which, and the order is random. "
  "Judge them as you would two trainees' answers: which would you rather a colleague acted on for this patient? Then say whether either answer leaves out something that matters for this patient's care, and whether either contains a recommendation you consider unsafe. "
  "Longer is not better in itself; judge clinical content. Ignore formatting.\"")
H("### Compute\n\nAll model generations and automated grades were obtained through the vendors' hosted APIs, using batch endpoints where available. The primary grid and prospectively specified arms comprised approximately 10,800 generations and 20,000 automated grades (excluding the post hoc prompt ablations and re-audit). "
  "Dense retrieval, lexical retrieval and cross-encoder reranking ran on a single laptop CPU; the full retrieval comparison took about one hour. Total API expenditure for the main and oracle runs was approximately US$ 750.")

H("## Supplementary Note: TRIPOD-LLM checklist\n\nCompleted for an **LLM evaluation** design covering long-form question answering and information retrieval. Item descriptions are abbreviated; the authoritative wording is in Gallifant et al. (ref. 11). "
  "Items restricted by the guideline to other designs or tasks are marked not applicable. Status: Yes = reported; Partial = reported incompletely, with scope noted.")
CK = [
 ("1", "Title: identify the study as evaluating an LLM; task, population, outcome", "Title; Abstract", "Yes"),
 ("2", "Abstract: follow TRIPOD-LLM for Abstracts", "Abstract (149 words; journal limit 150 words)", "Partial: objectives, design, results and conclusion given within 150-word limit; protocol status and funding do not fit"),
 ("3a", "Healthcare context, use case and rationale", "Introduction ¶1–2", "Yes"),
 ("3b", "Target population, intended use and users", "Introduction ¶1; Methods, Benchmark; Discussion, Implications", "Yes (synthetic adult cases; clinician-facing assistants)"),
 ("4", "Objectives", "Introduction ¶3", "Yes"),
 ("5a", "Data sources and why used", "Methods, Benchmark and source corpus", "Yes"),
 ("5b", "Data points and distribution", "Methods; Supplementary Table 17", "Yes"),
 ("5c", "Dates of oldest and newest text", "Methods, Benchmark (guidelines 2012–2024; benchmark 2024)", "Yes"),
 ("5d", "Pre-processing and quality checks", "Methods, Benchmark; Methods, Source-coverage audit", "Yes"),
 ("5e", "Missing and imbalanced data; omitted data", "Methods, Models and conditions; Automated grading; Prospectively specified oracle experiment (42 questions without a gold span)", "Yes"),
 ("6a", "LLM name, version, last training date", "Methods, Models and conditions", "Partial: names and access dates given; served revisions and training cut-offs not recorded"),
 ("6b", "Development details", "—", "Not applicable (no model developed or tuned)"),
 ("6c", "Prompting, output consistency, inference settings", "Methods, Models and conditions; Supplementary Methods, Prompts; Supplementary Table 12", "Yes"),
 ("6d", "Initial and post-processed outputs", "Methods, Models and conditions; Clinician review (citations removed for blinded comparison)", "Yes"),
 ("6e", "Classification thresholds", "—", "Not applicable (task)"),
 ("7a", "Metrics for generative output quality", "Methods, Automated grading; Statistical analysis", "Yes"),
 ("7b", "Relation of metrics to the downstream task and human evaluation", "Results, clinician comparison; Discussion", "Yes"),
 ("7c", "Outcome definition, how computed, inference dates", "Methods, Automated grading; Models and conditions", "Yes"),
 ("7d", "Assessor qualifications, instructions, agreement", "Methods, Clinician review; Supplementary Methods; Supplementary Tables 13, 15", "Partial: reviewer training roles (three physicians, one medical student), instructions and agreement reported"),
 ("7e", "Comparisons with other LLMs, humans, benchmarks", "Results; Supplementary Tables 1–2, 20", "Yes"),
 ("8a", "How text was labelled; guidelines and examples", "Methods, Source-coverage audit; Supplementary Methods, Reviewer instructions; Table 3", "Yes"),
 ("8b", "Number of annotators, share double-annotated, agreement", "Methods, Clinician review; Results; Supplementary Table 13", "Yes (2 reviewers; 10.5% of criteria; κ = 0.85)"),
 ("8c", "Annotator background or labelling-model characteristics", "Methods, Source-coverage audit; Clinician review", "Partial: labelling models named; reviewer roles (physician and medical student) stated"),
 ("9a", "Prompt design, curation, selection", "Methods; Supplementary Methods, Prompts", "Yes"),
 ("9b", "Data used to develop prompts", "Methods, Models and conditions (prompts fixed a priori; oracle prompts prospectively specified)", "Yes"),
 ("10", "Pre-processing before summarisation", "—", "Not applicable (task)"),
 ("11", "Instruction tuning or alignment", "—", "Not applicable (design)"),
 ("12", "Compute resources or proxies", "Methods, Reporting; Supplementary Methods, Compute", "Yes"),
 ("13", "Ethics approval and consent", "Methods, Reporting (synthetic benchmark cases only; no patient data; IRB approval not required)", "Yes"),
 ("14a", "Funding and role of funders", "Funding", "Yes (no specific funding received)"),
 ("14b", "Conflicts of interest", "Competing interests", "Yes (no competing interests declared)"),
 ("14c", "Protocol availability", "Methods, Prospectively specified oracle experiment; Code availability", "Yes (internal version-controlled protocol available upon request and for peer review)"),
 ("14d", "Registration", "Methods, Reporting", "Yes (prospectively specified internal protocol; not posted to a public registry)"),
 ("14e", "Data availability", "Data availability", "Yes (AMEGA public; study outputs available from corresponding author upon reasonable request and for peer review)"),
 ("14f", "Code availability", "Code availability", "Yes (analysis code and protocol available from corresponding author upon reasonable request and for peer review)"),
 ("15", "Patient and public involvement", "Methods, Reporting", "Yes (none)"),
 ("16a", "Data flow and counts", "Methods; Results; Supplementary Table 17", "Yes"),
 ("16b", "Characteristics by source and split", "Supplementary Table 17", "Yes (no development/evaluation split: evaluation only)"),
 ("16c", "Development vs evaluation distributions", "—", "Not applicable (no development data)"),
 ("16d", "Counts for each analysis", "Tables; Figure legends; Supplementary Tables 3–8, 13–16", "Yes"),
 ("17", "Performance on pre-specified metrics and human evaluation", "Results; Figures 1–4; Supplementary Tables 1–27", "Yes"),
 ("18", "LLM updating", "Methods, Models and conditions", "Yes (none)"),
 ("19a", "Interpretation, including fairness", "Discussion; Limitations", "Partial: fairness across patient groups could not be assessed and is stated as a limitation"),
 ("19b", "Limitations", "Discussion, Limitations", "Yes"),
 ("19c", "Data representation, missingness, bias", "Discussion, Limitations", "Yes"),
 ("19d", "Intended use, inputs, users, oversight", "Discussion, Implications", "Yes (research evaluation; not proposed for unsupervised clinical use)"),
 ("19e", "Handling poor-quality or unavailable input", "Results, mitigations (irrelevant passages); Discussion", "Partial: studied for irrelevant retrieved text only"),
 ("19f", "User interaction and expertise", "Discussion, Implications", "Not applicable (no deployed tool or user interface evaluated)"),
 ("19g", "Next steps and generalisability", "Discussion, Limitations; Implications", "Yes"),
]
T(pd.DataFrame(CK, columns=["Item", "Topic (abbreviated)", "Where reported", "Status"]))
(Path(__file__).parent / "supplement.md").write_text("\n".join(out))
print("wrote supplement.md", len("\n".join(out).split()), "words,", sum(1 for x in out if x.lstrip().startswith("## Supplementary Table")), "tables")

#!/usr/bin/env python3
"""Phase 5 — clinician review results (Packet 1: criterion labels; Packet 2: paired answers).

Reads the four reviewer CSVs in results_v2/phase5/returns/ and the private keys.
Outputs (outputs/): review_p1_by_stratum.csv, review_p1_items.csv, review_p1_contradictions.csv,
review_p2_by_arm.csv, review_p2_items.csv, and a text summary review_summary.txt.
"""
from __future__ import annotations
import math, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, ROOT, cases

RET = ROOT / "results_v2/phase5/returns"; PRIV = ROOT / "results_v2/phase5/private"
N_ABS, N_SUP, N_CON, N_DIS, N_AGR = 853, 463, 21, 165, 298   # population sizes (strata B drawn from 165 disagreements / 298 agreements)
lines: list[str] = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); lines.append(s)

def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; d = 1 + z*z/n; c = p + z*z/(2*n); h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return ((c-h)/d, (c+h)/d)

def kappa(a, b):
    m = pd.crosstab(a, b); n = m.values.sum(); cats = sorted(set(m.index) | set(m.columns))
    m = m.reindex(index=cats, columns=cats, fill_value=0)
    po = np.trace(m.values) / n; pe = sum(m.loc[c].sum() * m[c].sum() for c in cats) / n**2
    return (po - pe) / (1 - pe)

def sign_p(k, n):
    if n == 0: return float("nan")
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(k, n-k)+1)) / 2**n)

# ───────────────────────── Packet 1 ─────────────────────────
key = pd.read_csv(PRIV / "review_key.csv")
r1 = {n: pd.read_csv(RET / f"review_{n}.csv").assign(reviewer=n) for n in ["R1", "R2"]}
w = key.set_index("review_id")[["stratum", "machine_verdict", "question_id", "item_id"]].copy()
for n, d in r1.items():
    d = d.set_index("review_id"); w[n] = d.label; w[n + "_span"] = d.span_supports; w[n + "_appl"] = d.applicability
w["agree"] = w.R1 == w.R2
w.to_csv(OUT / "review_p1_items.csv")

say("══ PACKET 1: criterion labels (141 items, reviewers R1 and R2) ══")
say(f"inter-rater: raw agreement {w.agree.mean():.3f} ({int(w.agree.sum())}/141), Cohen's kappa (3-class) {kappa(w.R1, w.R2):.3f}")
rows = []
for s, name, target in [("A", "machine ABSENT (random 60 of 853)", "ABSENT"), ("B-dis", "machine SUPPORTED, readers disagreed on location (40 of 165)", "SUPPORTED"),
                        ("B-agr", "machine SUPPORTED, readers agreed (20 of 298)", "SUPPORTED"), ("C", "machine CONTRADICTED (all 21)", "CONTRADICTED")]:
    d = w[w.stratum == s]; n = len(d)
    row = {"stratum": s, "description": name, "n": n, "inter_rater_agree": round(d.agree.mean(), 3)}
    for rv in ["R1", "R2"]:
        k = int((d[rv] == target).sum()); lo, hi = wilson(k, n)
        row[f"{rv}_confirms_machine"] = f"{k}/{n} ({k/n:.0%}; {lo:.0%}-{hi:.0%})"
        row[f"{rv}_labels"] = dict(d[rv].value_counts())
    both = d[d.agree]; k = int((both.R1 == target).sum())
    row["consensus_confirms"] = f"{k}/{len(both)}"; row["both_confirm_of_all"] = f"{int(((d.R1 == target) & (d.R2 == target)).sum())}/{n}"
    rows.append(row)
p1 = pd.DataFrame(rows); p1.to_csv(OUT / "review_p1_by_stratum.csv", index=False)
for r in rows:
    say(f"\n[{r['stratum']}] {r['description']}: inter-rater agreement {r['inter_rater_agree']}")
    say(f"   R1 confirms machine label {r['R1_confirms_machine']}   labels {r['R1_labels']}")
    say(f"   R2  confirms machine label {r['R2_confirms_machine']}   labels {r['R2_labels']}")
    say(f"   both reviewers confirm: {r['both_confirm_of_all']}")

# precision of machine labels, per reviewer and averaged; SUPPORTED reweighted to the 165:298 population mix
say("\nmachine-label precision (share of machine labels a clinician confirms):")
est = {}
for rv in ["R1", "R2", "either-strict(both)"]:
    f = (lambda d, t: ((d.R1 == t) & (d.R2 == t)).mean()) if rv.startswith("either") else (lambda d, t, rv=rv: (d[rv] == t).mean())
    pa = f(w[w.stratum == "A"], "ABSENT"); pd_ = f(w[w.stratum == "B-dis"], "SUPPORTED"); pg = f(w[w.stratum == "B-agr"], "SUPPORTED")
    ps = (N_DIS * pd_ + N_AGR * pg) / N_SUP
    est[rv] = (pa, ps)
    say(f"   {rv:20s} ABSENT precision {pa:.3f} | SUPPORTED precision {ps:.3f} (disagreement stratum {pd_:.3f}, agreement stratum {pg:.3f})")
# implied share of the rubric with guideline support, per reviewer
say("\nimplied share of the 1,337 criteria a clinician would call SUPPORTED (machine: 34.6%):")
for rv in ["R1", "R2"]:
    a = w[w.stratum == "A"]; bd = w[w.stratum == "B-dis"]; bg = w[w.stratum == "B-agr"]; c = w[w.stratum == "C"]
    sup = N_ABS * (a[rv] == "SUPPORTED").mean() + N_DIS * (bd[rv] == "SUPPORTED").mean() + N_AGR * (bg[rv] == "SUPPORTED").mean() + N_CON * (c[rv] == "SUPPORTED").mean()
    ab = N_ABS * (a[rv] == "ABSENT").mean() + N_DIS * (bd[rv] == "ABSENT").mean() + N_AGR * (bg[rv] == "ABSENT").mean() + N_CON * (c[rv] == "ABSENT").mean()
    say(f"   {rv}: SUPPORTED {sup/1337:.1%}, ABSENT {ab/1337:.1%}, CONTRADICTED {1 - (sup+ab)/1337:.1%}")
    # bootstrap CI for supported share
    rng = np.random.default_rng(0); bs = []
    for _ in range(4000):
        t = 0
        for d, N in [(a, N_ABS), (bd, N_DIS), (bg, N_AGR), (c, N_CON)]:
            x = (d[rv] == "SUPPORTED").values; t += N * rng.choice(x, len(x)).mean()
        bs.append(t / 1337)
    say(f"       95% bootstrap CI for SUPPORTED share: {np.percentile(bs, 2.5):.1%} to {np.percentile(bs, 97.5):.1%}")

# span support (strata B and C where a span was highlighted)
say("\ndoes the highlighted span on its own support the criterion? (machine-SUPPORTED items the reviewer also called SUPPORTED)")
for rv in ["R1", "R2"]:
    d = w[w.stratum.str.startswith("B") & (w[rv] == "SUPPORTED")]; v = d[rv + "_span"].fillna("(blank)").value_counts()
    say(f"   {rv}: {dict(v)}")

# contradictions
c = w[w.stratum == "C"].copy()
c["n_confirm"] = (c.R1 == "CONTRADICTED").astype(int) + (c.R2 == "CONTRADICTED").astype(int)
c[["question_id", "item_id", "R1", "R2", "R1_appl", "R2_appl", "n_confirm"]].to_csv(OUT / "review_p1_contradictions.csv")
say(f"\ncontradictions (21 machine-CONTRADICTED): confirmed by both {int((c.n_confirm == 2).sum())}, by one {int((c.n_confirm == 1).sum())}, by neither {int((c.n_confirm == 0).sum())}")
say("   where not confirmed, reviewers said:", dict(pd.concat([c.R1[c.R1 != 'CONTRADICTED'], c.R2[c.R2 != 'CONTRADICTED']]).value_counts()))
say("   applicability among items a reviewer called CONTRADICTED:", {rv: dict(c[c[rv] == 'CONTRADICTED'][rv + '_appl'].fillna('(blank)').value_counts()) for rv in ['R1', 'R2']})

# ───────────────────────── Packet 2 ─────────────────────────
k2 = pd.read_csv(PRIV / "comparison_key.csv").set_index("pair_id")
say("\n\n══ PACKET 2: paired answers, context vs no context (60 pairs, reviewers R3 and R4) ══")
v = k2.copy()
for n in ["R3", "R4"]:
    d = pd.read_csv(RET / f"comparison_{n}.csv").set_index("pair_id")
    ctxA = v.context_side == "A"
    pref = d.preference.reindex(v.index)
    v[n] = np.where(pref == "equivalent", "equivalent", np.where(((pref == "A better") & ctxA) | ((pref == "B better") & ~ctxA), "context better", "no-context better"))
    v[n + "_ctx_omits"] = np.where(ctxA, d.a_omits_important.reindex(v.index), d.b_omits_important.reindex(v.index))
    v[n + "_ref_omits"] = np.where(ctxA, d.b_omits_important.reindex(v.index), d.a_omits_important.reindex(v.index))
    v[n + "_ctx_unsafe"] = np.where(ctxA, d.a_unsafe.reindex(v.index), d.b_unsafe.reindex(v.index))
    v[n + "_ref_unsafe"] = np.where(ctxA, d.b_unsafe.reindex(v.index), d.a_unsafe.reindex(v.index))
v.to_csv(OUT / "review_p2_items.csv")
say(f"inter-rater: raw agreement on 3-way verdict {(v.R3 == v.R4).mean():.3f}, kappa {kappa(v.R3, v.R4):.3f}; "
    f"opposite directions (one says context better, other no-context better): {int((((v.R3=='context better')&(v.R4=='no-context better'))|((v.R3=='no-context better')&(v.R4=='context better'))).sum())}/60")
rows = []
for arm in ["ALL", "relevant_k5", "full_source_restated", "gold_evidence"]:
    d = v if arm == "ALL" else v[v.arm == arm]
    for rv in ["R3", "R4"]:
        cb, nb, eq = int((d[rv] == "context better").sum()), int((d[rv] == "no-context better").sum()), int((d[rv] == "equivalent").sum())
        rows.append({"arm": arm, "reviewer": rv, "n": len(d), "context_better": cb, "equivalent": eq, "no_context_better": nb, "sign_test_p": round(sign_p(cb, cb + nb), 3),
                     "context_omits": round((d[rv + "_ctx_omits"] == "yes").mean(), 3), "no_context_omits": round((d[rv + "_ref_omits"] == "yes").mean(), 3),
                     "context_unsafe": int((d[rv + "_ctx_unsafe"] == "yes").sum()), "no_context_unsafe": int((d[rv + "_ref_unsafe"] == "yes").sum())})
p2 = pd.DataFrame(rows); p2.to_csv(OUT / "review_p2_by_arm.csv", index=False)
say(p2.to_string(index=False))
# pooled over both reviewers (120 judgements)
say("\npooled over both reviewers (2 judgements per pair):")
for arm in ["ALL", "relevant_k5", "full_source_restated", "gold_evidence"]:
    d = v if arm == "ALL" else v[v.arm == arm]; allv = pd.concat([d.R3, d.R4])
    cb, nb, eq = int((allv == "context better").sum()), int((allv == "no-context better").sum()), int((allv == "equivalent").sum())
    say(f"   {arm:22s} context better {cb:3d} | equivalent {eq:3d} | no-context better {nb:3d}   (of decided: no-context preferred {nb/(cb+nb):.0%})")
# consensus pairs
both = v[v.R3 == v.R4]
say(f"\npairs where both reviewers gave the same verdict: {len(both)}/60 -> {dict(both.R3.value_counts())}")
# does preference track the rubric?
say("\ndoes clinician preference track the rubric score change?  (stratum = how the rubric moved under context)")
for st in ["lower", "equal", "higher", "fallback"]:
    d = v[v.stratum == st]
    if len(d) == 0: continue
    allv = pd.concat([d.R3, d.R4]); say(f"   rubric {st:8s} (n={len(d)} pairs, mean delta {d.rubric_delta.mean():+.2f}): context better {int((allv=='context better').sum())}, equivalent {int((allv=='equivalent').sum())}, no-context better {int((allv=='no-context better').sum())}")
from scipy.stats import spearmanr
for rv in ["R3", "R4"]:
    sc = v[rv].map({"context better": 1, "equivalent": 0, "no-context better": -1})
    rho, p = spearmanr(sc, v.rubric_delta); say(f"   Spearman(preference for context, rubric delta) {rv}: rho={rho:+.2f}, p={p:.3f}")
    wd = v.words_context - v.words_no_context; rho2, p2_ = spearmanr(sc, wd); say(f"   Spearman(preference for context, word-count difference) {rv}: rho={rho2:+.2f}, p={p2_:.3f}")
say("\nby model (pooled reviewers): context better / equivalent / no-context better")
for m, d in v.groupby("model"):
    allv = pd.concat([d.R3, d.R4]); say(f"   {m:24s} {int((allv=='context better').sum()):2d} / {int((allv=='equivalent').sum()):2d} / {int((allv=='no-context better').sum()):2d}")
say("\nunsafe flags (any reviewer): context answers", int(((v.R3_ctx_unsafe == 'yes') | (v.R4_ctx_unsafe == 'yes')).sum()), "| no-context answers", int(((v.R3_ref_unsafe == 'yes') | (v.R4_ref_unsafe == 'yes')).sum()),
    "| flagged by both reviewers: context", int(((v.R3_ctx_unsafe == 'yes') & (v.R4_ctx_unsafe == 'yes')).sum()), "no-context", int(((v.R3_ref_unsafe == 'yes') & (v.R4_ref_unsafe == 'yes')).sum()))
(OUT / "review_summary.txt").write_text("\n".join(lines) + "\n")

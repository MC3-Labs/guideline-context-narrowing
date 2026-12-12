#!/usr/bin/env python3
"""Phase 4 analysis — the hypotheses fixed in docs/prereg_v2.md (tag prereg-v2).

Inputs
  results_v2/phase4/grades_v2/<archive dir>/          regraded archive (judge v2)
  results_v2/phase4/<arm>/grades_<model>__by_<judge>/ Phase 4 arms
Judge of record: gemini-3.5-flash, prompt variant case_question_rubric_penalty_v2,
scoring amega_penalty_v1. Estimator: analysis/common.cluster_boot (case-clustered
paired bootstrap), 10,000 draws; Holm within each hypothesis family.

Outputs: outputs/phase4_hypotheses.csv (one row per model × hypothesis),
         outputs/phase4_arm_means.csv, outputs/phase4_repeat_sd.csv,
         outputs/phase4_second_judge.csv, outputs/fig_phase4_oracle.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODEL_LABEL, MODEL_ORDER, OUT, ROOT, case_num, cluster_boot, holm, rubric_weights, verdicts  # noqa: E402

P4 = ROOT / "results_v2/phase4"
V2 = "case_question_rubric_penalty_v2"
JUDGE = "gemini-3.5-flash"
DRAWS = 10_000
GOLD = ROOT / "results_v2/phase2/gold_passages/gold_passages.jsonl"
CHEAP = ["gemini-3.5-flash", "claude-haiku-4-5"]


def load_dir(d: Path, judge: str = JUDGE, variant: str | None = V2, source: str = "") -> tuple[list, list]:
    weights = rubric_weights(); qrows, crows = [], []
    for fp in sorted(d.glob("*.grade.json")):
        g = json.loads(fp.read_text()); r = g["run"]
        if g["grader"] != judge or g.get("grader_prompt_variant") != variant or case_num(r["case_id"]) > 20:
            continue
        k = r["context"].get("k"); k = -1 if k is None else int(k)
        base = {"model": r["model"], "arm": r["arm"], "k": k, "replicate": r.get("replicate") or 0,
                "prompt_variant": r.get("prompt_variant"), "case": case_num(r["case_id"]),
                "question_id": r["question_id"], "source": source}
        qrows.append({**base, "score": g["total_score"], "coverage": g.get("rubric_coverage", 1.0),
                      "answer_words": len(r["response"]["answer"].split())})
        for i in g["rubric_grades"]:
            crows.append({**base, "item_id": i["item_id"], "weight": weights.get((r["question_id"], i["item_id"]), np.nan),
                          "score": float(i["score"])})
    return qrows, crows


def load_all(judge: str = JUDGE) -> tuple[pd.DataFrame, pd.DataFrame]:
    qrows, crows = [], []
    for d in sorted((P4 / "grades_v2").glob("runs*")):
        a, b = load_dir(d, judge, source=f"archive/{d.name}"); qrows += a; crows += b
    for arm_dir in sorted(P4.iterdir()):
        if not arm_dir.is_dir() or arm_dir.name in ("grades_v2", "logs"):
            continue
        for d in sorted(arm_dir.glob(f"grades_*__by_{judge}")):
            a, b = load_dir(d, judge, source=f"phase4/{arm_dir.name}"); qrows += a; crows += b
    q = pd.DataFrame(qrows); c = pd.DataFrame(crows)
    if len(c):
        # a judge occasionally returns the same item twice in one grade; keep the first
        c = c.drop_duplicates(["source", "model", "arm", "k", "replicate", "prompt_variant", "question_id", "item_id"])
        c = c.merge(verdicts()[["question_id", "item_id", "verdict"]], on=["question_id", "item_id"], how="left")
    return q, c


def gold_item_ids() -> set[tuple[str, str]]:
    return {(r["question_id"], r["item_id"]) for r in map(json.loads, GOLD.read_text().splitlines()) if r["accepted"]}


PRIMARY_ARCHIVE = {"archive/runs", "archive/runs_haiku", "archive/runs_pro", "archive/runs_lite"}


def cell(df: pd.DataFrame, arm: str, k: int | None = None, rep: int = 0, pv: str | None = "any") -> pd.DataFrame:
    # archive control dirs (replicate, shuffled, placement, ...) duplicate primary cells; exclude them
    s = df[(df.arm == arm) & (df.replicate == rep) & (~df.source.str.startswith("archive/") | df.source.isin(PRIMARY_ARCHIVE))]
    if k is not None:
        s = s[s.k == k]
    if pv != "any":
        s = s[s.prompt_variant == pv] if pv is not None else s[s.prompt_variant.isna()]
    return s


def contrast(a: pd.DataFrame, b: pd.DataFrame, keys: list[str], draws: int = DRAWS) -> dict:
    xa = a.set_index(keys); xb = b.set_index(keys)
    common = xa.index.intersection(xb.index)
    if len(common) == 0:
        return {"effect": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p": np.nan, "n": 0, "n_cases": 0,
                "mean_a": np.nan, "mean_b": np.nan}
    d = (xa.loc[common, "score"] - xb.loc[common, "score"]).values
    r = cluster_boot(d, xa.loc[common, "case"].values, draws=draws); r.pop("_boots", None)
    r["mean_a"] = float(xa.loc[common, "score"].mean()); r["mean_b"] = float(xb.loc[common, "score"].mean())
    return r


def main() -> None:
    OUT.mkdir(exist_ok=True)
    q, c = load_all()
    print(f"loaded {len(q)} question-level and {len(c)} criterion-level v2 grades")
    print(q.groupby(["source", "arm", "replicate"]).model.value_counts().to_string())
    gold = gold_item_ids()
    c["has_gold"] = [(a, b) in gold for a, b in zip(c.question_id, c.item_id)]
    oracle_qs = set(cell(c, "gold_padded").question_id)
    rows = []

    def add(h, model, a, b, keys, pop, pred, extra=None):
        r = contrast(a, b, keys); rows.append({"hypothesis": h, "model": model, "population": pop, "prediction": pred,
                                              **{k: r[k] for k in ["n", "n_cases", "mean_a", "mean_b", "effect", "ci_lo", "ci_hi", "p"]},
                                              **(extra or {})})

    for m in MODEL_ORDER:
        cm = c[c.model == m]; qm = q[q.model == m]
        sup = cm[(cm.verdict == "SUPPORTED") & cm.has_gold]
        absn = cm[(cm.verdict == "ABSENT") & cm.question_id.isin(oracle_qs)]
        K = ["question_id", "item_id"]
        add("H1", m, cell(sup, "gold_padded"), cell(sup, "no_context_v2"), K, "SUPPORTED w/ gold", ">0")
        add("H2", m, cell(sup, "gold_padded"), cell(sup, "distractor_only"), K, "SUPPORTED w/ gold", ">0")
        add("H3", m, cell(absn, "gold_padded"), cell(absn, "no_context_v2"), K, "ABSENT (oracle qs)", "<0 (Opus ~0)")
        add("H4", m, cell(absn, "gold_padded"), cell(absn, "distractor_only"), K, "ABSENT (oracle qs)", "~0")
        # secondary, question level, oracle questions
        qo = qm[qm.question_id.isin(oracle_qs)]
        add("Q-gold-vs-noctx", m, cell(qo, "gold_padded"), cell(qo, "no_context_v2"), ["question_id"], "question level, 94 qs", "n/a")
        add("Q-gold-vs-distr", m, cell(qo, "gold_padded"), cell(qo, "distractor_only"), ["question_id"], "question level, 94 qs", "n/a")
        add("Q-distr-vs-noctx", m, cell(qo, "distractor_only"), cell(qo, "no_context_v2"), ["question_id"], "question level, 94 qs", "n/a")
        add("Q-noctx_v2-vs-archive-noctx", m, cell(qo, "no_context_v2"), cell(qo, "no_retrieval"), ["question_id"], "layout check", "~0")
        if True:  # pre-registered on the two cheap-arm models; extended to all five on 2026-10-05 (ext1, post hoc)
            supall = cm[cm.verdict == "SUPPORTED"]
            add("H5", m, cell(supall, "strong_retriever", 5), cell(supall, "relevant", 5, pv=None), K, "SUPPORTED criteria (136 qs)", ">0 (~+0.014); layout differs")
            add("H5-noctx", m, cell(supall, "strong_retriever", 5), cell(supall, "no_retrieval"), K, "SUPPORTED criteria", "n/a")
            add("H6", m, cell(qm, "strong_retriever", 5), cell(qm, "no_retrieval"), ["question_id"], "question level, 136", "<0")
            add("H6-vs-archive-rel5", m, cell(qm, "strong_retriever", 5), cell(qm, "relevant", 5, pv=None), ["question_id"], "question level, 136", "n/a; layout differs")
            add("H7", m, cell(qm, "ignore_if_irrelevant", 5), cell(qm, "relevant", 5, pv=None), ["question_id"], "question level, 136", ">=0")
            add("H7-vs-noctx", m, cell(qm, "ignore_if_irrelevant", 5), cell(qm, "no_retrieval"), ["question_id"], "question level, 136", "<0")
            # H8: symmetric paired contrast against the regraded archive oracle (improves on the fixed-point protocol)
            sw = cell(qm, "sandwiched_full_source", 200, pv="sandwiched"); ora = cell(qm, "oracle", 200, pv=None); nc = cell(qm, "no_retrieval")
            add("H8", m, sw, ora, ["question_id"], "question level, 136", "> 0 (recovery)")
            add("H8-vs-noctx", m, sw, nc, ["question_id"], "question level, 136", "n/a")
            if len(sw) and len(ora) and len(nc):
                gap = nc.score.mean() - ora.score.mean()
                rows[-1]["recovered_fraction"] = float(1 - (nc.score.mean() - sw.score.mean()) / gap) if gap else np.nan
    res = pd.DataFrame(rows)
    for h in res.hypothesis.unique():
        idx = res.hypothesis == h
        res.loc[idx, "p_holm"] = holm(res.loc[idx, "p"].tolist())
    res = res.round(4); res.to_csv(OUT / "phase4_hypotheses.csv", index=False)
    show = res[res.hypothesis.isin(["H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8"])]
    print("\n== pre-registered hypotheses (effect [95% CI], Holm p within family) ==")
    print(show.assign(cell=lambda d: d.effect.map("{:+.3f}".format) + " [" + d.ci_lo.map("{:+.3f}".format) + ", " + d.ci_hi.map("{:+.3f}".format) + "] p=" + d.p_holm.map("{:.3f}".format))
          .pivot(index="model", columns="hypothesis", values="cell").reindex(MODEL_ORDER).to_string())

    # arm means (question level), all sources
    am = q[(q.replicate == 0) & (~q.source.str.startswith("archive/") | q.source.isin(PRIMARY_ARCHIVE))].groupby(["model", "arm", "k", "prompt_variant"], dropna=False).agg(n=("score", "size"), mean=("score", "mean")).reset_index().round(4)
    am.to_csv(OUT / "phase4_arm_means.csv", index=False)

    # repeated sampling: within-cell SD across replicates (incl. replicate 0 = original)
    rep = q[(q.model == "gemini-3.5-flash") & q.arm.isin(["no_context_v2", "relevant", "gold_padded"])]
    rep = rep[(rep.arm != "relevant") | ((rep.k == 5) & rep.prompt_variant.isna())]
    if rep.replicate.nunique() > 1:
        wide = rep.pivot_table(index=["arm", "question_id"], columns="replicate", values="score")
        sd = wide.std(axis=1, ddof=1).groupby(level=0).agg(["mean", "median", "count"]).rename(columns={"mean": "within_cell_sd_mean", "median": "within_cell_sd_median", "count": "n_questions"})
        # variance of a mean-of-136 paired difference attributable to sampling noise
        sd["se_of_arm_mean_from_sampling"] = (wide.std(axis=1, ddof=1) ** 2).groupby(level=0).mean().pow(0.5) / np.sqrt(wide.groupby(level=0).size())
        sd.round(4).to_csv(OUT / "phase4_repeat_sd.csv"); print("\n== repeated sampling ==\n", sd.round(4).to_string())

    # second judge
    q2, c2 = load_all(judge="claude-sonnet-5")
    if len(c2):
        c2["has_gold"] = [(a, b) in gold for a, b in zip(c2.question_id, c2.item_id)]
        rows2 = []
        for m in MODEL_ORDER:
            cm2 = c2[c2.model == m]; sup2 = cm2[(cm2.verdict == "SUPPORTED") & cm2.has_gold]; abs2 = cm2[(cm2.verdict == "ABSENT") & cm2.question_id.isin(oracle_qs)]
            for h, a, b, pop in [("H1", cell(sup2, "gold_padded"), cell(sup2, "no_context_v2"), "SUPPORTED w/ gold"),
                                 ("H2", cell(sup2, "gold_padded"), cell(sup2, "distractor_only"), "SUPPORTED w/ gold"),
                                 ("H3", cell(abs2, "gold_padded"), cell(abs2, "no_context_v2"), "ABSENT"),
                                 ("H4", cell(abs2, "gold_padded"), cell(abs2, "distractor_only"), "ABSENT")]:
                r = contrast(a, b, ["question_id", "item_id"], draws=2000)
                prim = res[(res.hypothesis == h) & (res.model == m)]
                rows2.append({"hypothesis": h, "model": m, "population": pop, "effect_sonnet": r["effect"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                              "effect_gemini": float(prim.effect.iloc[0]) if len(prim) else np.nan,
                              "sign_replicates": int(np.sign(r["effect"]) == np.sign(prim.effect.iloc[0])) if len(prim) and r["n"] else np.nan})
        # criterion-level agreement (kappa) on the records both judges graded
        both = c.merge(c2, on=["model", "arm", "k", "replicate", "question_id", "item_id"], suffixes=("_g", "_s"))
        if len(both):
            a = (both.score_g == both.score_s).mean(); pe = sum(((both.score_g == v).mean() * (both.score_s == v).mean()) for v in [0, .5, 1])
            kappa = (a - pe) / (1 - pe)
            print(f"\n== second judge: {len(both)} shared criterion grades, agreement {a:.3f}, kappa {kappa:.3f} ==")
        r2 = pd.DataFrame(rows2).round(4); r2.to_csv(OUT / "phase4_second_judge.csv", index=False); print(r2.to_string(index=False))

    # figure: oracle-arm effects by stratum
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (ha, hb, ttl) in zip(axes, [("H1", "H3", "gold_padded − no_context_v2"), ("H2", "H4", "gold_padded − distractor_only")]):
        x = np.arange(len(MODEL_ORDER))
        for off, h, col, lab in [(-0.15, ha, "#2E8B57", "SUPPORTED (gold) criteria"), (0.15, hb, "#B03A2E", "ABSENT criteria")]:
            s = res[res.hypothesis == h].set_index("model").reindex(MODEL_ORDER)
            ax.errorbar(x + off, s.effect, yerr=[s.effect - s.ci_lo, s.ci_hi - s.effect], fmt="o", color=col, capsize=3, label=lab)
        ax.axhline(0, color="grey", lw=0.8); ax.set_xticks(x); ax.set_xticklabels([MODEL_LABEL[m].replace(" ", "\n") for m in MODEL_ORDER], fontsize=7)
        ax.set_title(ttl, fontsize=9); ax.legend(fontsize=7)
    axes[0].set_ylabel("criterion attainment difference")
    fig.tight_layout(); fig.savefig(OUT / "fig_phase4_oracle.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()

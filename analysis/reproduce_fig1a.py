#!/usr/bin/env python3
"""Phase 0.5 regression test: reproduce Figure 1a, Table 2 and Table 4 of the
draft (docs/RESULTS_SUMMARY.md rev 2 / amega-attrib.pdf) from the grade archive.

Reads the primary-judge grades for the five-model grid, restricts to AMEGA
cases 1-20, and recomputes:

  * Table 4  - arm means over 136 questions (relevant / excluded pooled over k)
  * Fig 1a   - 35 context-minus-no-context paired contrasts, with 95%
               case-clustered paired bootstrap intervals (2,000 draws over the
               20 cases, questions kept within case)
  * Table 2  - relevant minus source-excluded at matched k, same intervals

Outputs (all under outputs/):
  fig1a_reproduction.csv        35 cells: point estimate, CI, published value, diff
  table4_reproduction.csv       arm means, published value, diff
  table2_reproduction.csv       matched-k contrasts
  fig1a_reproduction.png        the heatmap, same layout as the draft's Fig 1a
  fig1a_reproduction_report.md  one-paragraph comparison

The original bootstrap script is not tracked in the repo (draft, S3.3), so the
seed is unknown; point estimates are deterministic and must match exactly,
intervals are expected to agree to about +-0.002.

Usage:  python analysis/reproduce_fig1a.py [--grades-root results] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Where each model's primary-judge grades live locally (mirrors of
# gs://your-gcs-bucket/llm_w_wo_kb/results/<dir>/<snapshot>/).
GRADE_DIRS = {
    "claude-opus-5": "grades",
    "gemini-3.5-flash": "grades",
    "claude-haiku-4-5": "grades_haiku",
    "gemini-3.1-pro-preview": "grades_pro",
    "gemini-3.5-flash-lite": "grades_lite",
}
MODEL_ORDER = ["claude-opus-5", "claude-haiku-4-5", "gemini-3.5-flash",
               "gemini-3.1-pro-preview", "gemini-3.5-flash-lite"]
MODEL_LABEL = {"claude-opus-5": "Claude Opus 5", "claude-haiku-4-5": "Claude Haiku 4.5",
               "gemini-3.5-flash": "Gemini 3.5 Flash",
               "gemini-3.1-pro-preview": "Gemini 3.1 Pro Preview",
               "gemini-3.5-flash-lite": "Gemini 3.5 Flash Lite"}
JUDGE = "gemini-3.5-flash"
CELLS = [("relevant", 3), ("relevant", 5), ("relevant", 10),
         ("irrelevant", 3), ("irrelevant", 5), ("irrelevant", 10),
         ("oracle", 200)]
CELL_LABEL = {("relevant", 3): "rel k=3", ("relevant", 5): "rel k=5", ("relevant", 10): "rel k=10",
              ("irrelevant", 3): "irrel k=3", ("irrelevant", 5): "irrel k=5",
              ("irrelevant", 10): "irrel k=10", ("oracle", 200): "full_source"}

# Published values (docs/RESULTS_SUMMARY.md rev 2 == draft Fig 1a / Table 4 / Table 2).
PUB_FIG1A = {
    "claude-opus-5":          [-0.016, -0.022, -0.016, -0.022, -0.018, -0.016, -0.037],
    "claude-haiku-4-5":       [-0.088, -0.119, -0.121, -0.118, -0.124, -0.122, -0.030],
    "gemini-3.5-flash":       [-0.087, -0.112, -0.130, -0.075, -0.076, -0.101, -0.087],
    "gemini-3.1-pro-preview": [-0.052, -0.132, -0.152, -0.045, -0.095, -0.100, -0.094],
    "gemini-3.5-flash-lite":  [-0.095, -0.106, -0.118, -0.105, -0.094, -0.103, -0.082],
}
PUB_STAR = {  # '*' = CI entirely below zero in the published table
    "claude-opus-5":          [1, 1, 0, 1, 1, 0, 1],
    "claude-haiku-4-5":       [1] * 7,
    "gemini-3.5-flash":       [1] * 7,
    "gemini-3.1-pro-preview": [1] * 7,
    "gemini-3.5-flash-lite":  [1] * 7,
}
PUB_TABLE4 = {  # no_retrieval, relevant, irrelevant, full_source
    "claude-opus-5": [0.915, 0.897, 0.897, 0.878],
    "claude-haiku-4-5": [0.714, 0.605, 0.593, 0.684],
    "gemini-3.5-flash": [0.714, 0.604, 0.630, 0.627],
    "gemini-3.1-pro-preview": [0.675, 0.563, 0.595, 0.581],
    "gemini-3.5-flash-lite": [0.649, 0.543, 0.548, 0.567],
}
PUB_TABLE2 = {  # relevant - irrelevant at k=3,5,10: (est, lo, hi)
    "claude-opus-5": [(0.006, -0.008, 0.019), (-0.004, -0.018, 0.010), (-0.000, -0.023, 0.020)],
    "claude-haiku-4-5": [(0.030, 0.005, 0.057), (0.004, -0.029, 0.039), (0.001, -0.030, 0.037)],
    "gemini-3.5-flash": [(-0.012, -0.045, 0.023), (-0.037, -0.065, -0.010), (-0.030, -0.071, 0.008)],
    "gemini-3.1-pro-preview": [(-0.007, -0.027, 0.015), (-0.038, -0.072, -0.003), (-0.052, -0.092, -0.016)],
    "gemini-3.5-flash-lite": [(0.010, -0.023, 0.046), (-0.013, -0.051, 0.029), (-0.015, -0.055, 0.025)],
}


def case_num(case_id: str) -> int:
    return int(re.findall(r"\d+", case_id)[-1])


def load_grades(grades_root: Path) -> pd.DataFrame:
    rows = []
    for model, sub in GRADE_DIRS.items():
        for fp in sorted((grades_root / sub).glob("*.grade.json")):
            g = json.loads(fp.read_text())
            r = g["run"]
            if r["model"] != model or g["grader"] != JUDGE:
                continue
            if case_num(r["case_id"]) > 20:
                continue
            rows.append({
                "model": model, "case_id": r["case_id"], "case": case_num(r["case_id"]),
                "question_id": r["question_id"], "arm": r["arm"],
                "k": r["context"].get("k"), "score": g["total_score"],
                "coverage": g.get("rubric_coverage", 1.0), "file": fp.name,
            })
    df = pd.DataFrame(rows)
    df["k"] = df["k"].fillna(-1).astype(int)
    return df


def paired_contrast(df: pd.DataFrame, model: str, a: tuple, b: tuple,
                    rng: np.random.Generator, draws: int):
    """Mean of (a - b) per question, with a case-clustered paired bootstrap.
    a, b are (arm, k) with k=-1 for no_retrieval."""
    sub = df[df.model == model]
    xa = sub[(sub.arm == a[0]) & (sub.k == a[1])].set_index("question_id")
    xb = sub[(sub.arm == b[0]) & (sub.k == b[1])].set_index("question_id")
    common = xa.index.intersection(xb.index)
    assert len(common) == 136, (model, a, b, len(common))
    d = (xa.loc[common, "score"] - xb.loc[common, "score"])
    cases = xa.loc[common, "case"].values
    est = float(d.mean())
    # cluster bootstrap: resample the 20 cases with replacement, keep all of a
    # case's questions, take the mean difference over the resampled questions
    uniq = np.unique(cases)
    by_case = {c: d.values[cases == c] for c in uniq}
    boots = np.empty(draws)
    for i in range(draws):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        boots[i] = np.concatenate([by_case[c] for c in pick]).mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return est, float(lo), float(hi), int(len(common))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grades-root", default=str(ROOT / "results"))
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--draws", type=int, default=2000)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    df = load_grades(Path(args.grades_root))
    n_cells = df.groupby(["model", "arm", "k"]).size()
    assert (n_cells == 136).all(), n_cells[n_cells != 136]
    print(f"loaded {len(df)} question-level grades, {len(n_cells)} model x condition cells, "
          f"{(df.coverage < 1).sum()} with rubric_coverage < 1")

    # ---- Table 4: arm means -------------------------------------------------
    t4 = []
    for m in MODEL_ORDER:
        s = df[df.model == m]
        vals = [s[s.arm == "no_retrieval"].score.mean(), s[s.arm == "relevant"].score.mean(),
                s[s.arm == "irrelevant"].score.mean(), s[s.arm == "oracle"].score.mean()]
        for name, v, p in zip(["no_retrieval", "relevant", "irrelevant", "full_source"], vals, PUB_TABLE4[m]):
            t4.append({"model": m, "arm": name, "mean": round(v, 4), "published": p,
                       "diff_at_3dp": round(round(v, 3) - p, 3)})
    t4 = pd.DataFrame(t4); t4.to_csv(out / "table4_reproduction.csv", index=False)

    # ---- Fig 1a: 35 contrasts -----------------------------------------------
    rng = np.random.default_rng(args.seed)
    f1 = []
    for m in MODEL_ORDER:
        for j, (arm, k) in enumerate(CELLS):
            est, lo, hi, n = paired_contrast(df, m, (arm, k), ("no_retrieval", -1), rng, args.draws)
            f1.append({"model": m, "condition": CELL_LABEL[(arm, k)], "arm": arm, "k": k, "n": n,
                       "effect": round(est, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                       "sig_below_zero": int(hi < 0),
                       "published": PUB_FIG1A[m][j], "published_star": PUB_STAR[m][j],
                       "diff_at_3dp": round(round(est, 3) - PUB_FIG1A[m][j], 3)})
    f1 = pd.DataFrame(f1); f1.to_csv(out / "fig1a_reproduction.csv", index=False)

    # ---- Table 2: matched-k relevant - irrelevant ---------------------------
    t2 = []
    for m in MODEL_ORDER:
        for j, k in enumerate([3, 5, 10]):
            est, lo, hi, n = paired_contrast(df, m, ("relevant", k), ("irrelevant", k), rng, args.draws)
            pe, pl, ph = PUB_TABLE2[m][j]
            t2.append({"model": m, "k": k, "effect": round(est, 4), "ci_lo": round(lo, 4),
                       "ci_hi": round(hi, 4), "published": pe, "published_lo": pl, "published_hi": ph,
                       "diff_at_3dp": round(round(est, 3) - pe, 3),
                       "ci_lo_diff": round(round(lo, 3) - pl, 3), "ci_hi_diff": round(round(hi, 3) - ph, 3)})
    t2 = pd.DataFrame(t2); t2.to_csv(out / "table2_reproduction.csv", index=False)

    # ---- Figure ----------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mat = f1.pivot(index="model", columns="condition", values="effect").loc[
        MODEL_ORDER, [CELL_LABEL[c] for c in CELLS]]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    im = ax.imshow(mat.values, cmap="Blues_r", vmin=-0.16, vmax=0.0, aspect="auto")
    ax.set_xticks(range(len(CELLS)))
    ax.set_xticklabels(["Relevant\nk=3", "Relevant\nk=5", "Relevant\nk=10", "Excluded\nk=3",
                        "Excluded\nk=5", "Excluded\nk=10", "Full\nsource"])
    ax.set_yticks(range(len(MODEL_ORDER)))
    ax.set_yticklabels([MODEL_LABEL[m] for m in MODEL_ORDER])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9,
                    color="white" if v < -0.08 else "black")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Rubric-attainment difference")
    ax.set_title("a  AMEGA context experiment: score change vs. no context (reproduced)", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "fig1a_reproduction.png", dpi=200); plt.close(fig)

    # ---- Report ----------------------------------------------------------------
    n_exact = int((f1.diff_at_3dp == 0).sum())
    n_star_match = int((f1.sig_below_zero == f1.published_star).sum())
    t4_exact = int((t4.diff_at_3dp == 0).sum())
    t2_exact = int((t2.diff_at_3dp == 0).sum())
    ci_maxdev = float(max(t2.ci_lo_diff.abs().max(), t2.ci_hi_diff.abs().max()))
    rep = [
        "# Phase 0.5 - reproduction of Fig 1a / Table 2 / Table 4 from the grade archive",
        "",
        f"Source: local mirrors of gs://your-gcs-bucket/llm_w_wo_kb/results/ "
        f"({', '.join(sorted(set(GRADE_DIRS.values())))}), judge = {JUDGE}, cases 1-20, "
        f"{len(df)} question-level grades.",
        f"Bootstrap: {args.draws} case-clustered paired draws, numpy default_rng(seed={args.seed}). "
        "The original script is untracked (draft S3.3), so the seed is unknown.",
        "",
        f"- Fig 1a point estimates: {n_exact}/35 match the published values exactly at 3 dp.",
        f"- Fig 1a significance stars (CI entirely below 0): {n_star_match}/35 agree with the published table.",
        f"- Table 4 arm means: {t4_exact}/20 match exactly at 3 dp.",
        f"- Table 2 matched-k point estimates: {t2_exact}/15 match exactly at 3 dp; "
        f"largest CI-bound deviation {ci_maxdev:.3f} (seed-dependent).",
        "",
        "Non-matching cells (if any):",
    ]
    bad = f1[f1.diff_at_3dp != 0]
    rep += [f"  Fig1a {r.model} {r.condition}: got {r.effect:.4f}, published {r.published}" for r in bad.itertuples()] or ["  none"]
    bad4 = t4[t4.diff_at_3dp != 0]
    rep += [f"  Table4 {r.model} {r.arm}: got {r['mean']:.4f}, published {r.published}" for _, r in bad4.iterrows()]
    badstar = f1[f1.sig_below_zero != f1.published_star]
    rep += [f"  Star {r.model} {r.condition}: CI [{r.ci_lo:.3f}, {r.ci_hi:.3f}] vs published star={r.published_star}" for r in badstar.itertuples()]
    (out / "fig1a_reproduction_report.md").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))
    if n_exact != 35 or t4_exact != 20 or t2_exact != 15 or n_star_match != 35:
        raise SystemExit("REGRESSION: the archived Fig 1a / Table 2 / Table 4 no longer reproduce exactly")


if __name__ == "__main__":
    main()

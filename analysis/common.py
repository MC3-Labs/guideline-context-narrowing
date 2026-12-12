"""Shared loaders and estimators for the Phase 1 analyses.

Everything reads the local result directories (results/, results_v2/; see data/README.md) and
never calls a model API. The estimator is the one fixed in Phase 0
(analysis/reproduce_fig1a.py): paired differences, case-clustered bootstrap
over the 20 AMEGA cases, percentile intervals.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
# CKBG_JUDGE=v2 reruns any analysis on the pre-registered judge prompt (the full regrade under
# results_v2/phase4/grades_v2) and writes to outputs/v2/, so manuscript numbers share one judge.
import os as _os
V2 = _os.environ.get("CKBG_JUDGE") == "v2"
V2_ROOT = ROOT / "results_v2/phase4/grades_v2"
OUT = ROOT / ("outputs/v2" if V2 else "outputs")

JUDGE = "gemini-3.5-flash"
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
CELLS = [("relevant", 3), ("relevant", 5), ("relevant", 10),
         ("irrelevant", 3), ("irrelevant", 5), ("irrelevant", 10),
         ("oracle", 200)]
CELL_LABEL = {("relevant", 3): "rel k=3", ("relevant", 5): "rel k=5", ("relevant", 10): "rel k=10",
              ("irrelevant", 3): "irrel k=3", ("irrelevant", 5): "irrel k=5",
              ("irrelevant", 10): "irrel k=10", ("oracle", 200): "full_source"}
CELL_TICK = ["Relevant\nk=3", "Relevant\nk=5", "Relevant\nk=10", "Excluded\nk=3",
             "Excluded\nk=5", "Excluded\nk=10", "Full\nsource"]
STRATA = ["SUPPORTED", "ABSENT", "CONTRADICTED"]
NO_CTX = ("no_retrieval", -1)


def case_num(case_id: str) -> int:
    return int(re.findall(r"\d+", case_id)[-1])


def norm(s: str) -> str:
    return " ".join(s.split()).lower()


@lru_cache(maxsize=None)
def cases() -> list[dict]:
    return json.loads((ROOT / "data/amega/cases.json").read_text())


def rubric_weights() -> dict[tuple[str, str], float]:
    return {(q["id"], r["id"]): r["weight"] for c in cases() for q in c["questions"] for r in q["rubric"]}


@lru_cache(maxsize=None)
def verdicts() -> pd.DataFrame:
    """Entailment audit, one row per (question_id, item_id)."""
    rows = []
    for fp in sorted((RESULTS / "staleness_all").glob("*.check.json")):
        for c in json.loads(fp.read_text())["checks"]:
            rows.append({"question_id": c["question_id"], "item_id": c["item_id"],
                         "verdict": c["verdict"], "quote": c["quote"],
                         "quote_norm": norm(c["quote"])[:160] if c["quote"] else ""})
    df = pd.DataFrame(rows)
    assert len(df) == 1337 and df.duplicated(["question_id", "item_id"]).sum() == 0
    return df


@lru_cache(maxsize=None)
def grades(grades_root: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(question-level, criterion-level) tables for the primary grid.

    question-level: model, arm, k, case, question_id, score, coverage, answer_chars,
                    answer_words, completion_tokens, prompt_tokens, n_attained
    criterion-level: model, arm, k, case, question_id, item_id, weight, score
    Judge-omitted items are absent from the criterion table (not imputed).
    """
    root = Path(grades_root) if grades_root else (V2_ROOT if V2 else RESULTS)
    weights = rubric_weights()
    qrows, crows = [], []
    for model, sub in GRADE_DIRS.items():
        if V2 and not grades_root:
            sub = sub.replace("grades", "runs", 1)          # grades_v2/<runs dir>/
        seen = set()
        for fp in sorted((root / sub).glob("*.grade.json")):
            g = json.loads(fp.read_text())
            r = g["run"]
            if r["model"] != model or g["grader"] != JUDGE or case_num(r["case_id"]) > 20:
                continue
            if V2 and not grades_root and g.get("grader_prompt_variant") != "case_question_rubric_penalty_v2":
                continue
            k = r["context"].get("k")
            k = -1 if k is None else int(k)
            base = {"model": model, "arm": r["arm"], "k": k, "case": case_num(r["case_id"]),
                    "question_id": r["question_id"]}
            ans = r["response"]["answer"]
            items = g["rubric_grades"]
            qrows.append({**base, "score": g["total_score"], "coverage": g.get("rubric_coverage", 1.0),
                          "answer_chars": len(ans), "answer_words": len(ans.split()),
                          "completion_tokens": r["response"]["completion_tokens"],
                          "prompt_tokens": r["response"]["prompt_tokens"],
                          "n_attained": sum(1 for i in items if i["score"] >= 1.0),
                          "n_items": len(items)})
            for i in items:
                if (r["question_id"], r["arm"], k, i["item_id"]) in seen or (r["question_id"], i["item_id"]) not in weights:
                    continue
                seen.add((r["question_id"], r["arm"], k, i["item_id"]))
                crows.append({**base, "item_id": i["item_id"],
                              "weight": weights[(r["question_id"], i["item_id"])],
                              "score": float(i["score"])})
    q = pd.DataFrame(qrows)
    c = pd.DataFrame(crows).merge(verdicts()[["question_id", "item_id", "verdict"]],
                                  on=["question_id", "item_id"], how="left")
    assert c.verdict.notna().all()
    return q, c


@lru_cache(maxsize=None)
def contexts() -> pd.DataFrame:
    """Stored passages per (question_id, arm, k), from the natively captured
    gemini-3.5-flash records (identical across models, see inventory 0.4)."""
    rows = []
    for fp in sorted((RESULTS / "runs").glob("*gemini-3.5-flash*.json")):
        r = json.loads(fp.read_text())
        if r["arm"] == "no_retrieval" or case_num(r["case_id"]) > 20:
            continue
        rows.append({"question_id": r["question_id"], "arm": r["arm"], "k": int(r["context"]["k"]),
                     "chunk_ids": [p["id"] for p in r["context"]["passages"]],
                     "chunk_norm": [norm(p["text"]) for p in r["context"]["passages"]],
                     "sources": [p["source"] for p in r["context"]["passages"]]})
    return pd.DataFrame(rows)


def paired(df: pd.DataFrame, a: tuple, b: tuple, keys: list[str]) -> pd.DataFrame:
    """Rows of df for condition a joined to condition b on keys; adds d = score_a - score_b."""
    xa = df[(df.arm == a[0]) & (df.k == a[1])].set_index(keys)
    xb = df[(df.arm == b[0]) & (df.k == b[1])].set_index(keys)
    common = xa.index.intersection(xb.index)
    out = xa.loc[common, ["case", "score"]].rename(columns={"score": "score_a"})
    out["score_b"] = xb.loc[common, "score"]
    out["d"] = out.score_a - out.score_b
    return out.reset_index()


def cluster_boot(d: np.ndarray, cases_: np.ndarray, draws: int = 2000, seed: int = 0,
                 alpha: float = 0.05) -> dict:
    """Mean of d with a case-clustered percentile bootstrap and a two-sided
    bootstrap p-value (share of draws on the other side of zero, doubled)."""
    d = np.asarray(d, float); cases_ = np.asarray(cases_)
    if len(d) == 0:
        return {"effect": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p": np.nan, "n": 0, "n_cases": 0}
    rng = np.random.default_rng(seed)
    uniq = np.unique(cases_)
    by = {c: d[cases_ == c] for c in uniq}
    boots = np.empty(draws)
    for i in range(draws):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        boots[i] = np.concatenate([by[c] for c in pick]).mean()
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"effect": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "p": float(min(p, 1.0)), "n": int(len(d)), "n_cases": int(len(uniq)),
            "_boots": boots}


def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (NaNs pass through)."""
    p = np.asarray(pvals, float)
    m = int(np.isfinite(p).sum())
    order = np.argsort(np.where(np.isfinite(p), p, np.inf))
    adj = np.full_like(p, np.nan)
    running = 0.0
    for rank, idx in enumerate(order):
        if not np.isfinite(p[idx]):
            continue
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj.tolist()


def heatmap(mat: pd.DataFrame, title: str, path: Path, vmin: float = -0.25, vmax: float = 0.05,
            ax=None, fmt: str = "{:.3f}") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(9, 3.6))
    im = ax.imshow(mat.values, cmap="RdBu", vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(mat.shape[1])); ax.set_xticklabels(CELL_TICK[: mat.shape[1]], fontsize=8)
    ax.set_yticks(range(mat.shape[0])); ax.set_yticklabels([MODEL_LABEL.get(m, m) for m in mat.index], fontsize=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            ax.text(j, i, "n/a" if np.isnan(v) else fmt.format(v), ha="center", va="center", fontsize=7,
                    color="white" if (not np.isnan(v) and abs(v) > 0.12) else "black")
    ax.set_title(title, loc="left", fontsize=9)
    if own:
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).set_label("difference vs no context")
        fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
    return im

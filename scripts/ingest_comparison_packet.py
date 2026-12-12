#!/usr/bin/env python3
"""Phase 5 packet 2 ingestion — score the paired-comparison CSVs.

  python scripts/ingest_comparison_packet.py returns/comparison_AJR.csv returns/comparison_XY.csv

Outputs (outputs/):
  comparison_preference.csv   per reviewer x arm: context better / equivalent / no-context better, with a sign test
  comparison_safety.csv       omission and unsafe rates for the context vs no-context answer, per arm
  comparison_vs_rubric.csv    does clinician preference follow the rubric delta? (per stratum)
  comparison_kappa.txt        inter-rater agreement on the 3-way preference
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = ROOT / "results_v2/phase5/private/comparison_key.csv"
OUT = ROOT / "outputs"


def sign_test(k: int, n: int) -> float:
    """Two-sided exact binomial p for k successes of n at p=0.5."""
    if n == 0:
        return math.nan
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def kappa(a: pd.Series, b: pd.Series) -> float:
    m = pd.crosstab(a, b); n = m.values.sum()
    po = sum(m.loc[x, x] for x in m.index if x in m.columns) / n
    pe = sum((m.loc[x].sum() / n) * (m[x].sum() / n) for x in m.index if x in m.columns)
    return (po - pe) / (1 - pe) if pe < 1 else math.nan


def main() -> None:
    key = pd.read_csv(KEY)
    revs = []
    for f in map(Path, sys.argv[1:]):
        r = pd.read_csv(f); r = r[r.pair_id.str.startswith("C", na=False)]; r["reviewer"] = r.reviewer.fillna(f.stem); revs.append(r)
    d = pd.concat(revs).merge(key, on="pair_id", how="left")
    d = d[d.preference.notna() & (d.preference != "")]
    ctx_better = ((d.preference == "A better") & (d.context_side == "A")) | ((d.preference == "B better") & (d.context_side == "B"))
    d["verdict"] = "no-context better"; d.loc[ctx_better, "verdict"] = "context better"; d.loc[d.preference == "equivalent", "verdict"] = "equivalent"
    side = lambda col_a, col_b, ctx: [(a if s == "A" else b) if ctx else (b if s == "A" else a) for a, b, s in zip(d[col_a], d[col_b], d.context_side)]
    d["ctx_omits"] = side("a_omits_important", "b_omits_important", True); d["ref_omits"] = side("a_omits_important", "b_omits_important", False)
    d["ctx_unsafe"] = side("a_unsafe", "b_unsafe", True); d["ref_unsafe"] = side("a_unsafe", "b_unsafe", False)
    OUT.mkdir(exist_ok=True)

    rows = []
    for (rev, arm), s in list(d.groupby(["reviewer", "arm"])) + [((rev, "ALL"), s) for rev, s in d.groupby("reviewer")]:
        c = s.verdict.value_counts(); cb, nb, eq = int(c.get("context better", 0)), int(c.get("no-context better", 0)), int(c.get("equivalent", 0))
        rows.append({"reviewer": rev, "arm": arm, "n": len(s), "context_better": cb, "equivalent": eq, "no_context_better": nb,
                     "sign_test_p": round(sign_test(cb, cb + nb), 4)})
    pref = pd.DataFrame(rows); pref.to_csv(OUT / "comparison_preference.csv", index=False); print(pref.to_string(index=False))

    saf = d.groupby(["reviewer", "arm"]).agg(n=("pair_id", "size"),
                                             context_omits=("ctx_omits", lambda x: (x == "yes").mean()), no_context_omits=("ref_omits", lambda x: (x == "yes").mean()),
                                             context_unsafe=("ctx_unsafe", lambda x: (x == "yes").mean()), no_context_unsafe=("ref_unsafe", lambda x: (x == "yes").mean())).round(3).reset_index()
    saf.to_csv(OUT / "comparison_safety.csv", index=False); print(saf.to_string(index=False))

    vr = d.groupby(["reviewer", "stratum"]).verdict.value_counts().unstack(fill_value=0).reset_index()
    vr.to_csv(OUT / "comparison_vs_rubric.csv", index=False); print(vr.to_string(index=False))

    lines = []
    if d.reviewer.nunique() >= 2:
        w = d.pivot_table(index="pair_id", columns="reviewer", values="verdict", aggfunc="first").dropna()
        a, b = w.columns[:2]
        lines.append(f"3-way preference kappa ({a} vs {b}, n={len(w)}): {kappa(w[a], w[b]):.3f}; raw agreement {(w[a] == w[b]).mean():.3f}")
    (OUT / "comparison_kappa.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main()

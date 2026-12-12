#!/usr/bin/env python3
"""Phase 5.1 / 5.2 ingestion — score reviewer CSVs exported from the packet.

  python scripts/ingest_review_packets.py results_v2/phase5/returns/review_AJR.csv results_v2/phase5/returns/review_XY.csv

Outputs (outputs/):
  review_agreement.csv     per reviewer: agreement with the machine label by stratum, with Wilson 95 % CI
  review_kappa.txt         inter-rater Cohen's kappa (3-class) and span-support agreement
  review_adjudication.csv  items where reviewers disagree with each other or with the machine
  contradiction_table.csv  the 21 CONTRADICTED criteria with both applicability judgements (paper table)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = ROOT / "results_v2/phase5/private/review_key.csv"
OUT = ROOT / "outputs"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def kappa(a: pd.Series, b: pd.Series) -> float:
    m = pd.crosstab(a, b); n = m.values.sum(); po = sum(m.loc[x, x] for x in m.index if x in m.columns) / n
    pe = sum((m.loc[x].sum() / n) * (m[x].sum() / n) for x in m.index if x in m.columns)
    return (po - pe) / (1 - pe) if pe < 1 else math.nan


def main() -> None:
    files = [Path(f) for f in sys.argv[1:]]
    key = pd.read_csv(KEY)
    key["stratum_group"] = key.stratum.str[0]
    revs = []
    for f in files:
        r = pd.read_csv(f); r = r[r.review_id.str.startswith("R", na=False)]
        r["reviewer"] = r.reviewer.fillna(f.stem); revs.append(r)
    allr = pd.concat(revs).merge(key, on="review_id", how="left")
    OUT.mkdir(exist_ok=True)
    rows = []
    for (rev, grp), s in allr.groupby(["reviewer", "stratum_group"]):
        s = s[s.label.notna() & (s.label != "")]
        k = int((s.label == s.machine_verdict).sum()); n = len(s); lo, hi = wilson(k, n)
        rows.append({"reviewer": rev, "stratum": {"A": "ABSENT", "B": "SUPPORTED", "C": "CONTRADICTED"}[grp], "n_labelled": n,
                     "agree_with_machine": k, "accuracy": round(k / n, 3) if n else math.nan, "ci_lo": round(lo, 3), "ci_hi": round(hi, 3),
                     "reviewer_says_supported": int((s.label == "SUPPORTED").sum()), "reviewer_says_absent": int((s.label == "ABSENT").sum()),
                     "reviewer_says_contradicted": int((s.label == "CONTRADICTED").sum())})
    ag = pd.DataFrame(rows); ag.to_csv(OUT / "review_agreement.csv", index=False); print(ag.to_string(index=False))
    lines = []
    if len(revs) >= 2:
        w = allr.pivot_table(index="review_id", columns="reviewer", values="label", aggfunc="first").dropna()
        a, b = w.columns[:2]
        lines.append(f"3-class Cohen's kappa ({a} vs {b}, n={len(w)}): {kappa(w[a], w[b]):.3f}; raw agreement {(w[a] == w[b]).mean():.3f}")
        ws = allr.pivot_table(index="review_id", columns="reviewer", values="span_supports", aggfunc="first").dropna()
        if len(ws):
            lines.append(f"span-support agreement (n={len(ws)}): {(ws[a] == ws[b]).mean():.3f}")
        both = w.merge(key.set_index("review_id"), left_index=True, right_index=True)
        adj = both[(both[a] != both[b]) | (both[a] != both.machine_verdict)]
        adj[[a, b, "machine_verdict", "stratum", "question_id", "item_id"]].to_csv(OUT / "review_adjudication.csv")
        lines.append(f"adjudication list: {len(adj)} items -> outputs/review_adjudication.csv")
        # label accuracy pooled over reviewers after treating exact agreement as consensus
        cons = both[both[a] == both[b]]
        for grp, name in [("A", "ABSENT"), ("B", "SUPPORTED"), ("C", "CONTRADICTED")]:
            s = cons[cons.stratum_group == grp]; k = int((s[a] == s.machine_verdict).sum()); lo, hi = wilson(k, len(s))
            lines.append(f"consensus items, machine {name}: {k}/{len(s)} confirmed ({lo:.2f}–{hi:.2f})")
    (OUT / "review_kappa.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
    ct = allr[allr.stratum == "C"].pivot_table(index=["review_id", "question_id", "item_id", "machine_quote"], columns="reviewer",
                                                values=["label", "applicability", "notes"], aggfunc="first")
    ct.columns = [f"{a}_{b}" for a, b in ct.columns]; ct.reset_index().to_csv(OUT / "contradiction_table.csv", index=False)
    print(f"contradiction table: {len(ct)} rows -> outputs/contradiction_table.csv")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Full-text re-audit: revised source-coverage labels (docs/PROMPT_ARMS_PROTOCOL.md).

Inputs: results/staleness_all/ (original audit), results_v2/reaudit_full/ (scripts/reaudit_full_guideline.py).
A criterion labelled ABSENT becomes SUPPORTED if any block of previously unread guideline text supports it with a
verbatim quote, and CONTRADICTED only if a block contradicts it and none supports it.

Outputs (outputs/v2/): reaudit_labels.csv (one row per criterion), reaudit_by_case.csv, reaudit_summary.txt
"""
from __future__ import annotations

import json, sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

RA = C.ROOT / "results_v2/reaudit_full"
OUT = C.ROOT / "outputs/v2"


def revised_labels() -> pd.DataFrame:
    v = C.verdicts()[["question_id", "item_id", "verdict", "quote"]].rename(columns={"verdict": "original", "quote": "original_quote"}).copy()
    v["case"] = v.question_id.map(lambda x: C.case_num(x.rsplit("-q", 1)[0]))
    rows, expected, got_blocks = [], {}, {}
    for fp in sorted(RA.glob("*.check.json")):
        r = json.loads(fp.read_text()); expected[r["question_id"]] = r["n_blocks"]; got_blocks.setdefault(r["question_id"], set()).add(r["block"])
        for c in r["checks"]:
            rows.append({"question_id": c["question_id"], "item_id": c["item_id"], "block": r["block"], "verdict": c["verdict"],
                         "raw": c["verdict_before_quote_check"], "quote": c["quote"], "reasoning": c["reasoning"]})
    incomplete = sorted(q for q in expected if len(got_blocks[q]) < expected[q])
    assert not incomplete, f"blocks missing for {incomplete[:5]}"
    ra = pd.DataFrame(rows)
    def fold(g: pd.DataFrame) -> pd.Series:
        s = g[g.verdict == "SUPPORTED"]; k = g[g.verdict == "CONTRADICTED"]
        hit = s if len(s) else k
        return pd.Series({"reaudit": "SUPPORTED" if len(s) else "CONTRADICTED" if len(k) else "ABSENT", "blocks_read": len(g),
                          "unverified_quote": bool(((g.raw != "ABSENT") & (g.verdict == "ABSENT")).any()),
                          "reaudit_quote": hit.quote.iloc[0] if len(hit) else "", "reaudit_reasoning": hit.reasoning.iloc[0] if len(hit) else ""})
    f = ra.groupby(["question_id", "item_id"]).apply(fold).reset_index()
    v = v.merge(f, on=["question_id", "item_id"], how="left")
    v["reread"] = v.reaudit.notna()
    v["revised"] = v.original.where(~v.reread, v.reaudit)
    assert (v[v.reread].original == "ABSENT").all()
    return v


def main() -> None:
    v = revised_labels()
    # quotes and reasoning reproduce guideline and rubric text; they are not written to the shared table
    v.drop(columns=["original_quote", "reaudit_quote", "reaudit_reasoning"]).to_csv(OUT / "reaudit_labels.csv", index=False)
    lines = []
    def say(s): lines.append(s); print(s)
    ab = v[v.original == "ABSENT"]; rr = ab[ab.reread]
    say(f"criteria: {len(v)}; originally absent: {len(ab)}; in guidelines not read in full: {int((ab.case.isin(rr.case.unique())).sum())}; re-read: {len(rr)}")
    say("re-read outcome: " + ", ".join(f"{k} {n} ({n / len(rr):.1%})" for k, n in rr.reaudit.value_counts().items()))
    say(f"re-read criteria where a non-absent verdict was demoted for an unverifiable quote: {int(rr.unverified_quote.sum())}")
    for name, col in [("original", "original"), ("revised", "revised")]:
        say(f"{name} shares: " + ", ".join(f"{k} {n} ({n / len(v):.1%})" for k, n in v[col].value_counts().items()))
    bc = v.groupby("case").agg(criteria=("item_id", "size"), absent_original=("original", lambda s: int((s == "ABSENT").sum())), reread=("reread", "sum"),
                               to_supported=("reaudit", lambda s: int((s == "SUPPORTED").sum())), to_contradicted=("reaudit", lambda s: int((s == "CONTRADICTED").sum())),
                               absent_revised=("revised", lambda s: int((s == "ABSENT").sum()))).reset_index()
    bc.to_csv(OUT / "reaudit_by_case.csv", index=False); print(bc.to_string(index=False))
    (OUT / "reaudit_summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Restore passage provenance to run records written by the batch runner.

The batch runner wrote RetrievedContext(passages=[]), so records generated
through it cannot show which passages they received. The prompts were correct
— retrieval is deterministic (fixed FAISS index, cached query vectors, exact
search), and rebuilding contexts reproduced the synchronous runs byte for byte
— but "trust me, it's deterministic" is not provenance a reader can check.

This rebuilds each record's context from the same code path that generated it
and writes it back. It verifies against the recorded prompt_tokens: if the
rebuilt context implies a materially different prompt size, the record is left
alone and reported, because a silent mismatch is worse than a missing field.

Usage:
  python scripts/backfill_context.py --runs-dir results/runs_haiku [--dry-run]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinical_kb_grounding.arms import _build_user_prompt  # noqa: E402
from clinical_kb_grounding.data import load_cases  # noqa: E402
from clinical_kb_grounding.retrieval.dense import (  # noqa: E402
    DenseRetriever, build_retrieval_query, case_to_pdf,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--cases", default=str(ROOT / "data/amega/cases.json"))
    ap.add_argument("--oracle-k", type=int, default=200)
    ap.add_argument("--stitched", action="store_true",
                    help="Record was generated with --stitch-oracle.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cases = {c.id: c for c in load_cases(args.cases)}
    r = DenseRetriever(embedder="bge-m3", bucket="your-gcs-bucket",
                      gcs_project="your-gcp-project")
    print(f"{len(r.passages)} passages indexed", flush=True)

    filled = already = skipped = mismatch = 0
    for f in sorted(glob.glob(str(Path(args.runs_dir) / "*.json"))):
        d = json.load(open(f))
        if d["context"]["passages"]:
            already += 1
            continue
        if d["arm"] == "no_retrieval":
            already += 1          # legitimately empty
            continue
        c = cases.get(d["case_id"])
        q = next((x for x in c.questions if x.id == d["question_id"]), None) if c else None
        if q is None:
            skipped += 1
            continue
        rq = build_retrieval_query(c.vignette, q.text)
        pdf = case_to_pdf(c.id)
        k = d["context"].get("k")
        if d["arm"] == "relevant":
            ps = r.retrieve(rq, k=k)
        elif d["arm"] == "irrelevant":
            ps = r.retrieve_for_pdf(rq, k, exclude_pdf=pdf)
        else:
            ps = r.oracle_document(rq, max_chunks=k or args.oracle_k, pdf=pdf)
            if args.stitched:
                ps = r.stitch(ps)

        # Sanity gate: rebuild the WHOLE user prompt, not just the passages.
        # Comparing passage tokens to total prompt tokens fails on small-k
        # records, where the vignette and scaffolding dominate — the first cut
        # of this gate flagged a k=3 record as mismatched for exactly that
        # reason. Tokenizers differ by provider, so the band stays wide.
        approx = len(_build_user_prompt(c, q, ps)) / 4
        recorded = d["response"]["prompt_tokens"]
        if recorded and approx and not (0.55 <= approx / recorded <= 1.45):
            mismatch += 1
            print(f"  MISMATCH {Path(f).name}: rebuilt ~{approx:,.0f} tok "
                  f"vs recorded {recorded:,} — left unchanged", flush=True)
            continue

        if not args.dry_run:
            d["context"]["passages"] = [p.model_dump() for p in ps]
            d["context"]["retriever"] = (
                "oracle" if d["arm"] == "oracle"
                else "distractor" if d["arm"] == "irrelevant" else "DenseRetriever")
            tmp = f + ".tmp"
            Path(tmp).write_text(json.dumps(d, indent=2))
            os.replace(tmp, f)
        filled += 1

    print(f"\nfilled {filled}  already-had-context {already}  "
          f"skipped {skipped}  mismatched {mismatch}")
    if args.dry_run:
        print("(dry run — nothing written)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Check AMEGA rubric criteria against the guideline documents they came from.

Targets criteria that failed in EVERY arm — including oracle, where the model
had the guideline in front of it. Such a criterion is either beyond the model
or no longer matches the guideline, and only the second is a rubric problem.

Batched per QUESTION, not per criterion. Criteria from one question share one
guideline, so per-criterion calls re-send the same document N times and force a
narrow evidence window to stay affordable. Piloting that way, 6 of 8 sampled
ABSENT verdicts had relevant text outside the 15-chunk window — the verdict was
measuring retrieval, not the guideline. Batching pays for the document once and
buys the FULL oracle context, which also makes the check a direct parallel of
the oracle arm: given exactly what the model saw, does the guideline support
these criteria?

Writes one JSON per question so the pass resumes without re-spending.

Usage:
  python scripts/check_rubric_staleness.py --limit 5   # pilot
  python scripts/check_rubric_staleness.py             # full
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinical_kb_grounding.eval import _parse_grader_json, is_quota_error  # noqa: E402
from clinical_kb_grounding.models import get_client  # noqa: E402

SYSTEM = (
    "You compare clinical rubric criteria against the guideline document they "
    "were written from. You are NOT judging any model answer, and you must NOT "
    "rely on your own knowledge of current practice — only on the supplied "
    "excerpts.\n\n"
    "For EACH criterion return exactly one verdict:\n"
    "  SUPPORTED    — the excerpts state or clearly imply it.\n"
    "  CONTRADICTED — the excerpts recommend something DIFFERENT (a different "
    "drug, threshold, dose, sequence, or a reversed recommendation). This is "
    "the important case: the rubric no longer matches its own source.\n"
    "  ABSENT       — the excerpts neither support nor contradict it.\n\n"
    "For SUPPORTED or CONTRADICTED you MUST quote the decisive sentence "
    "VERBATIM from the excerpts. If you cannot quote it word for word, the "
    "verdict is ABSENT. Never paraphrase in the quote field.\n\n"
    "Prefer ABSENT when uncertain. A wrong CONTRADICTED wastes a clinician's "
    "time; a wrong SUPPORTED hides a real guideline change."
)


def norm(s: str) -> str:
    return " ".join(s.split()).lower()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini:gemini-3.5-flash")
    ap.add_argument("--out", default=str(ROOT / "results/staleness"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--circuit-breaker", type=int, default=10)
    ap.add_argument(
        "--all-criteria", action="store_true",
        help="Check EVERY rubric criterion, not just those that failed in all four "
             "arms. Required for the mechanism test: the always-failing subset has "
             "oracle and no_retrieval both below 1.0 by construction, so the "
             "per-verdict grounding deltas are floored near zero and cannot "
             "distinguish the hypotheses.",
    )
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cases = json.load(open(ROOT / "data/amega/cases.json"))
    qmeta = {
        q["id"]: (q["text"], {r["id"]: r["description"] for r in q["rubric"]})
        for c in cases for q in c["questions"]
    }
    oracle_ctx: dict[str, list] = {}
    for f in glob.glob(str(ROOT / "results/runs/*oracle*.json")):
        r = json.load(open(f))
        oracle_ctx[r["question_id"]] = r["context"]["passages"]

    by: dict = defaultdict(dict)
    for f in glob.glob(str(ROOT / "results/grades/*.grade.json")):
        g = json.load(open(f))
        if g["run"]["model"] != "gemini-3.5-flash":
            continue
        for i in g["rubric_grades"]:
            by[(g["run"]["question_id"], i["item_id"])].setdefault(
                g["run"]["arm"], []
            ).append(i["score"])
    if args.all_criteria:
        cand = [
            (qid, iid) for qid, (_, crits) in qmeta.items() for iid in crits
            if qid in oracle_ctx
        ]
    else:
        cand = [
            k for k, v in by.items()
            if len(v) == 4 and all(sum(s) / len(s) < 1.0 for s in v.values())
        ]
    per_q: dict = defaultdict(list)
    for qid, iid in sorted(cand):
        per_q[qid].append(iid)
    qids = sorted(q for q in per_q if q in qmeta and q in oracle_ctx)
    if args.limit:
        qids = qids[: args.limit]

    todo = []
    for qid in qids:
        dest = out / f"{qid}.check.json"
        if dest.exists():
            try:
                json.load(open(dest))
                continue
            except Exception:
                dest.unlink()
        todo.append((dest, qid))
    print(f"{len(cand)} candidate criteria across {len(qids)} questions; "
          f"to check {len(todo)}", flush=True)

    client = get_client(args.model)
    n = 0
    fails: list = []
    consec = 0
    tripped = False
    lock = Lock()

    def one(dest: Path, qid: str):
        qtext, crits = qmeta[qid]
        ids = per_q[qid]
        ps = oracle_ctx[qid]
        ev = "\n\n".join(f"[E{i}] {p['text']}" for i, p in enumerate(ps, 1))
        listing = "\n".join(f"- {iid}: {crits[iid]}" for iid in ids if iid in crits)
        user = (
            f"# Clinical question\n{qtext}\n\n"
            f"# Criteria to check\n{listing}\n\n"
            f"# Guideline excerpts\n{ev}\n\n"
            'Return JSON: {"checks": [{"item_id": "...", '
            '"verdict": "SUPPORTED"|"CONTRADICTED"|"ABSENT", '
            '"quote": "verbatim sentence from the excerpts, or empty", '
            '"reasoning": "one sentence"}]}'
        )
        resp = client.complete(SYSTEM, user)
        parsed = _parse_grader_json(resp.answer)
        hay = norm(" ".join(p["text"] for p in ps))
        yr = None
        m = re.search(r"\b(19|20)\d{2}\b", (ps[0].get("source") or "") if ps else "")
        if m:
            yr = int(m.group())
        rows = []
        for c in parsed.get("checks", []):
            iid = c.get("item_id", "")
            if iid not in crits:
                continue
            v = str(c.get("verdict", "ABSENT")).upper().strip()
            if v not in ("SUPPORTED", "CONTRADICTED", "ABSENT"):
                v = "ABSENT"
            q = (c.get("quote") or "").strip()
            # An unverifiable quote is a fabrication; demote rather than trust.
            ok = bool(q) and norm(q)[:160] in hay
            if v in ("SUPPORTED", "CONTRADICTED") and not ok:
                v = "ABSENT"
            rows.append({
                "question_id": qid, "item_id": iid, "criterion": crits[iid],
                "verdict": v, "quote": q, "quote_verified": ok,
                "reasoning": c.get("reasoning", ""),
                "guideline": (ps[0].get("source") if ps else ""),
                "guideline_year": yr, "checker": client.name,
                "n_evidence_chunks": len(ps),
            })
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps({"question_id": qid, "checks": rows}, indent=2))
        os.replace(tmp, dest)
        return len(rows)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(one, *t): t for t in todo}
        for fut in as_completed(futs):
            dest, qid = futs[fut]
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001
                with lock:
                    fails.append((qid, f"{type(e).__name__}: {e}"))
                    if is_quota_error(e):
                        consec += 1
                        if consec >= args.circuit_breaker and not tripped:
                            tripped = True
                            print(f"\nSTOPPING: {consec} consecutive quota refusals — "
                                  f"account-level. {n} done; re-run to resume.", flush=True)
                            for f2 in futs:
                                f2.cancel()
                    else:
                        consec = 0
                continue
            with lock:
                consec = 0
                n += 1
                if n % 20 == 0:
                    print(f"  {n}/{len(todo)}", flush=True)

    print(f"checked {n} questions -> {out}")
    if fails:
        print(f"WARNING: {len(fails)} failed")
        for a, b in fails[:5]:
            print(f"  {a}: {b[:110]}")


if __name__ == "__main__":
    main()

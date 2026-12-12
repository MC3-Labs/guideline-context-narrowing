#!/usr/bin/env python3
"""Item 2.1 — gold-passage extraction for the 463 SUPPORTED criteria.

One Anthropic Message Batches request per question that has >= 1 SUPPORTED
criterion (95 questions). The model sees the full mapped source guideline in
document order (the exact passages the entailment audit and the full-source
arm received, taken from the stored oracle contexts) and the list of that
question's SUPPORTED criteria, and returns for each a minimal contiguous
verbatim span plus a self-reported confidence. Each span is verified as a
substring of the source after whitespace normalisation; rejected spans are
retried once with the rejection reason, and are stored with accepted=false
if they still fail.

DRY RUN BY DEFAULT: prints the request count, token estimate and cost and
writes nothing. --execute submits the batch (requires ANTHROPIC_API_KEY).
--collect polls an existing batch id from the state file and writes outputs.

Outputs (local, then mirrored to gs://your-gcs-bucket/llm_w_wo_kb/results_v2/phase2/gold_passages/):
  gold_passages.jsonl   one row per criterion
  manifest.json         model, prompt sha256, config, timestamp, batch ids, cost
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))
from common import cases, norm, verdicts  # noqa: E402
from clinical_kb_grounding.eval import _parse_grader_json  # noqa: E402

MODEL = "claude-sonnet-5"
EFFORT = "medium"
MAX_TOKENS = 8192
OUT_DIR = ROOT / "results_v2/phase2/gold_passages"
GCS_PREFIX = "llm_w_wo_kb/results_v2/phase2/gold_passages"
STATE = ROOT / ".batch_extract_gold.json"
BATCH_RATES = {"claude-sonnet-5": (1.00, 5.00)}  # $/MTok, batch; intro pricing through 2026-08-31

SYSTEM = (
    "You extract evidence spans from a clinical guideline. For each rubric criterion "
    "you are given, return the SHORTEST contiguous passage of the supplied guideline "
    "text that, on its own, supports the criterion. The span must be copied VERBATIM "
    "from the guideline text — do not paraphrase, abbreviate, or join separate "
    "sentences. Prefer one sentence; use two or three adjacent sentences only when a "
    "single one is insufficient. Do not use your own clinical knowledge; if the "
    "guideline text does not support the criterion, return an empty span with "
    "confidence 0. Return strict JSON."
)


def user_prompt(question_text: str, criteria: list[tuple[str, str]], evidence: list[dict]) -> str:
    ev = "\n\n".join(f"[E{i}] {p['text']}" for i, p in enumerate(evidence, 1))
    listing = "\n".join(f"- {iid}: {desc}" for iid, desc in criteria)
    return (
        f"# Clinical question\n{question_text}\n\n"
        f"# Criteria\n{listing}\n\n"
        f"# Guideline text\n{ev}\n\n"
        'Return JSON: {"spans": [{"item_id": "...", "span": "verbatim text or empty", '
        '"confidence": 0.0-1.0, "note": "one short phrase"}]} with one entry per criterion.'
    )


def build_requests() -> list[dict]:
    v = verdicts(); sup = v[v.verdict == "SUPPORTED"]
    crit_desc = {(q["id"], r["id"]): r["description"] for c in cases() for q in c["questions"] for r in q["rubric"]}
    qtext = {q["id"]: q["text"] for c in cases() for q in c["questions"]}
    oracle = {}
    for fp in sorted((ROOT / "results/runs").glob("*oracle__gemini-3.5-flash*.json")):
        r = json.loads(fp.read_text()); oracle[r["question_id"]] = r["context"]["passages"]
    reqs = []
    for qid, grp in sup.groupby("question_id"):
        crits = [(iid, crit_desc[(qid, iid)]) for iid in grp.item_id]
        reqs.append({"question_id": qid, "criteria": crits, "evidence": oracle[qid],
                     "user": user_prompt(qtext[qid], crits, oracle[qid])})
    return reqs


def estimate(reqs: list[dict]) -> dict:
    # oracle prompt tokens as recorded by the sync flash runs are a good proxy for the guideline text
    tok = {}
    for fp in (ROOT / "results/runs").glob("*oracle__gemini-3.5-flash*.json"):
        r = json.loads(fp.read_text()); tok[r["question_id"]] = r["response"]["prompt_tokens"]
    pin = sum(tok[r["question_id"]] + 200 for r in reqs)
    pout = sum(120 * len(r["criteria"]) for r in reqs)
    ci, co = BATCH_RATES[MODEL]
    return {"requests": len(reqs), "criteria": sum(len(r["criteria"]) for r in reqs),
            "est_input_tokens": pin, "est_output_tokens": pout,
            "est_cost_usd_batch": round(pin * ci / 1e6 + pout * co / 1e6, 2)}


def verify(span: str, evidence: list[dict]) -> dict | None:
    """Locate span in the concatenated normalised source; return offsets and chunk id."""
    s = norm(span)
    if not s:
        return None
    for p in evidence:
        t = norm(p["text"]); i = t.find(s)
        if i >= 0:
            return {"chunk_id": p["id"], "source": p["source"], "char_start": i, "char_end": i + len(s)}
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true"); ap.add_argument("--collect", action="store_true")
    ap.add_argument("--poll-seconds", type=int, default=60)
    args = ap.parse_args()
    reqs = build_requests()
    est = estimate(reqs)
    prompt_sha = hashlib.sha256((SYSTEM + "\n".join(r["user"] for r in reqs)).encode()).hexdigest()
    print(json.dumps({**est, "model": MODEL, "prompt_sha256": prompt_sha[:16]}, indent=2))
    if not (args.execute or args.collect):
        print("dry run — nothing submitted. Re-run with --execute after approval."); return

    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    state = json.loads(STATE.read_text()) if STATE.exists() else {}

    def submit(batch_reqs: list[tuple[str, str]]) -> str:
        b = client.messages.batches.create(requests=[
            {"custom_id": cid, "params": {"model": MODEL, "max_tokens": MAX_TOKENS, "system": SYSTEM,
                                          "output_config": {"effort": EFFORT},
                                          "messages": [{"role": "user", "content": u}]}}
            for cid, u in batch_reqs])
        return b.id

    def collect(bid: str) -> dict[str, str]:
        while client.messages.batches.retrieve(bid).processing_status != "ended":
            time.sleep(args.poll_seconds)
        out = {}
        for r in client.messages.batches.results(bid):
            if r.result.type == "succeeded":
                out[r.custom_id] = "".join(b.text for b in r.result.message.content if b.type == "text")
        return out

    if args.execute and "batch_1" not in state:
        state["batch_1"] = submit([(r["question_id"], r["user"]) for r in reqs])
        state["started"] = datetime.now(timezone.utc).isoformat()
        STATE.write_text(json.dumps(state, indent=2)); print("submitted", state["batch_1"])
    answers = collect(state["batch_1"])
    by_q = {r["question_id"]: r for r in reqs}
    rows, retry = [], []
    for qid, text in answers.items():
        r = by_q[qid]; parsed = _parse_grader_json(text)
        got = {s.get("item_id"): s for s in parsed.get("spans", [])}
        for iid, _ in r["criteria"]:
            s = got.get(iid, {}); span = (s.get("span") or "").strip()
            loc = verify(span, r["evidence"])
            row = {"question_id": qid, "item_id": iid, "span": span, "confidence": s.get("confidence"),
                   "note": s.get("note", ""), "accepted": loc is not None, **(loc or {}), "attempt": 1}
            if loc is None and span:
                retry.append((qid, iid, span))
            rows.append(row)
    if retry and "batch_2" not in state:
        rq = []
        for qid, iid, span in retry:
            r = by_q[qid]
            rq.append((f"{qid}__{iid}", r["user"] + f"\n\nYour previous span for {iid} was not a verbatim substring of "
                                                     f"the guideline text: \"{span[:200]}\". Return JSON for {iid} only, "
                                                     f"copying the text exactly."))
        state["batch_2"] = submit(rq); STATE.write_text(json.dumps(state, indent=2)); print("submitted retry", state["batch_2"])
    if "batch_2" in state:
        for cid, text in collect(state["batch_2"]).items():
            qid, iid = cid.split("__"); r = by_q[qid]
            parsed = _parse_grader_json(text); s = next((x for x in parsed.get("spans", []) if x.get("item_id") == iid), {})
            span = (s.get("span") or "").strip(); loc = verify(span, r["evidence"])
            for row in rows:
                if row["question_id"] == qid and row["item_id"] == iid:
                    row.update({"span": span, "confidence": s.get("confidence"), "accepted": loc is not None,
                                **(loc or {}), "attempt": 2})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gold_passages.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    manifest = {"model": MODEL, "effort": EFFORT, "max_tokens": MAX_TOKENS, "prompt_sha256": prompt_sha,
                "system_prompt": SYSTEM, "n_requests": len(reqs), "n_criteria": len(rows),
                "n_accepted": sum(r["accepted"] for r in rows), "batches": state,
                "estimate": est, "timestamp": datetime.now(timezone.utc).isoformat(),
                "evidence": "stored oracle contexts (results/runs, gemini-3.5-flash records), document order"}
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"accepted {manifest['n_accepted']}/{len(rows)} -> {OUT_DIR}")
    from clinical_kb_grounding.storage import gcs_client, upload_dir
    n = upload_dir(gcs_client(project="your-gcp-project"), "your-gcs-bucket", OUT_DIR, GCS_PREFIX)
    print(f"uploaded {n} files to gs://your-gcs-bucket/{GCS_PREFIX}/")


if __name__ == "__main__":
    main()

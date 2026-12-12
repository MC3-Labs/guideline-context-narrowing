#!/usr/bin/env python3
"""Full-text re-audit of criteria labelled ABSENT (docs/PROMPT_ARMS_PROTOCOL.md, 2026-11-25).

The source-coverage audit (scripts/check_rubric_staleness.py --all-criteria) read the stored
full-guideline contexts, which for guidelines of more than 200 passages are the 200 passages most
similar to the question. This pass reads the passages that were NOT in that context: same model,
system prompt, output format and verbatim-quote check, in blocks of at most 200 passages in
document order, listing only the criteria the original audit labelled ABSENT.

Dry run by default. Gemini batch API; resumable from .batch_reaudit.json.
  python scripts/reaudit_full_guideline.py                 # counts and cost
  python scripts/reaudit_full_guideline.py --execute --phase submit
  python scripts/reaudit_full_guideline.py --execute --phase collect
Writes results_v2/reaudit_full/<question_id>.b<block>.check.json
"""
from __future__ import annotations

import argparse, glob, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import run_batch as rb  # noqa: E402
from check_rubric_staleness import SYSTEM, norm  # noqa: E402
from clinical_kb_grounding.eval import _parse_grader_json  # noqa: E402

MODEL = "gemini-3.5-flash"
OUT = ROOT / "results_v2/reaudit_full"
STATE = ROOT / ".batch_reaudit.json"
BLOCK = 200


def case_num(qid: str) -> int:
    return int(qid.split("-")[1])


def build() -> list[dict]:
    cases = json.load(open(ROOT / "data/amega/cases.json"))
    qmeta = {q["id"]: (q["text"], {r["id"]: r["description"] for r in q["rubric"]}) for c in cases for q in c["questions"]}
    by_pdf: dict[str, list[dict]] = defaultdict(list); pdf_of: dict[int, str] = {}
    for l in open(ROOT / "data/processed/indexes/bge-m3/chunks.jsonl"):
        d = json.loads(l); by_pdf[d["pdf"]].append(d)
        for ci in d["case_ids"]: pdf_of[ci] = d["pdf"]
    seen: dict[str, set[str]] = {}
    for f in glob.glob(str(ROOT / "results/runs/*oracle__gemini-3.5-flash*.json")):
        r = json.load(open(f)); seen[r["question_id"]] = {p["id"] for p in r["context"]["passages"]}
    absent: dict[str, list[str]] = defaultdict(list)
    for f in sorted(glob.glob(str(ROOT / "results/staleness_all/*.check.json"))):
        for c in json.load(open(f))["checks"]:
            if c["verdict"] == "ABSENT" and case_num(c["question_id"]) <= 20:
                absent[c["question_id"]].append(c["item_id"])
    reqs = []
    for qid in sorted(absent, key=lambda x: (case_num(x), int(x.split("q")[1]))):
        doc = by_pdf[pdf_of[case_num(qid)]]
        rest = [d for d in doc if str(d["chunk_id"]) not in seen[qid]]
        assert len(rest) == len(doc) - len(seen[qid]), qid
        if not rest:
            continue  # the original audit read the whole guideline
        qtext, crits = qmeta[qid]; ids = absent[qid]
        nb = math.ceil(len(rest) / BLOCK); size = math.ceil(len(rest) / nb)
        for b in range(nb):
            ps = rest[b * size:(b + 1) * size]
            ev = "\n\n".join(f"[E{i}] {p['text']}" for i, p in enumerate(ps, 1))
            listing = "\n".join(f"- {iid}: {crits[iid]}" for iid in ids)
            user = (f"# Clinical question\n{qtext}\n\n# Criteria to check\n{listing}\n\n# Guideline excerpts\n{ev}\n\n"
                    'Return JSON: {"checks": [{"item_id": "...", "verdict": "SUPPORTED"|"CONTRADICTED"|"ABSENT", '
                    '"quote": "verbatim sentence from the excerpts, or empty", "reasoning": "one sentence"}]}')
            reqs.append({"key": f"{qid}.b{b}.check.json", "qid": qid, "block": b, "n_blocks": nb, "ids": ids, "crits": {i: crits[i] for i in ids},
                         "chunk_ids": [str(p["chunk_id"]) for p in ps], "hay": norm(" ".join(p["text"] for p in ps)), "user": user})
    return reqs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true"); ap.add_argument("--phase", choices=("submit", "collect", "both"), default="both")
    ap.add_argument("--chunk", type=int, default=120); ap.add_argument("--poll-seconds", type=int, default=60); ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    reqs = build(); OUT.mkdir(parents=True, exist_ok=True)
    todo = [r for r in reqs if not (OUT / r["key"]).exists()]
    if args.limit: todo = todo[: args.limit]
    ptok = sum(len(SYSTEM + r["user"]) / 4 for r in todo)
    print(f"{len(reqs)} requests over {len({r['qid'] for r in reqs})} questions and {sum(len(r['ids']) for r in reqs if r['block'] == 0)} absent criteria; "
          f"to run {len(todo)}; ~{ptok / 1e6:.1f}M prompt tokens, est ${rb.batch_cost(MODEL, int(ptok), 4000 * len(todo)):.2f}")
    if not args.execute:
        print("dry run — nothing submitted"); return
    c = rb.client()
    state = json.loads(STATE.read_text()) if STATE.exists() else {"jobs": []}
    if not state["jobs"] and args.phase != "collect":
        for i in range(0, len(todo), args.chunk):
            part = todo[i:i + args.chunk]; p = ROOT / f".batch_reaudit_{i}.jsonl"
            p.write_text("\n".join(rb.jsonl_request(r["key"], SYSTEM, r["user"], None) for r in part))
            up = rb.retrying(lambda: c.files.upload(file=str(p), config={"display_name": f"reaudit-{i}", "mime_type": "application/jsonl"}), what="upload")
            job = rb.retrying(lambda: c.batches.create(model=MODEL, src=up.name, config={"display_name": f"reaudit-{i}"}), what="create")
            state["jobs"].append(job.name); p.unlink(); STATE.write_text(json.dumps(state, indent=2))
        print(f"submitted {len(todo)} in {len(state['jobs'])} job(s)", flush=True)
    if args.phase == "submit":
        return
    by_key = {r["key"]: r for r in reqs}; n = bad = 0; cost = 0.0; failed_jobs = 0
    for name in state["jobs"]:
        while True:
            j = rb.retrying(lambda: c.batches.get(name=name), what="poll"); st = str(j.state)
            if any(x in st for x in ("SUCCEEDED", "FAILED", "CANCELLED", "EXPIRED")): break
            time.sleep(args.poll_seconds)
        if "SUCCEEDED" not in st:
            print(f"job {name} {st}", flush=True); failed_jobs += 1; continue
        blob = rb.retrying(lambda: c.files.download(file=j.dest.file_name), what="download")
        for ln in (blob.decode() if isinstance(blob, bytes) else blob).strip().splitlines():
            try:
                d = json.loads(ln)
            except Exception:  # noqa: BLE001
                bad += 1; continue
            r = by_key.get(d.get("key"))
            if r is None or not d.get("response") or d.get("error"):
                bad += 1; continue
            pt, ct, th = rb.usage_of(d["response"]); cost += rb.batch_cost(MODEL, pt, ct + th)
            try:
                parsed = _parse_grader_json(rb.text_of(d["response"]))
            except Exception:  # noqa: BLE001
                bad += 1; continue
            rows, got = [], set()
            for ck in parsed.get("checks", []):
                iid = ck.get("item_id", "")
                if iid not in r["crits"] or iid in got: continue
                got.add(iid)
                v = str(ck.get("verdict", "ABSENT")).upper().strip()
                if v not in ("SUPPORTED", "CONTRADICTED", "ABSENT"): v = "ABSENT"
                q = (ck.get("quote") or "").strip()
                ok = bool(q) and norm(q)[:160] in r["hay"]     # an unverifiable quote is demoted, as in the original audit
                raw_v = v
                if v in ("SUPPORTED", "CONTRADICTED") and not ok: v = "ABSENT"
                rows.append({"question_id": r["qid"], "item_id": iid, "criterion": r["crits"][iid], "verdict": v, "verdict_before_quote_check": raw_v,
                             "quote": q, "quote_verified": ok, "reasoning": ck.get("reasoning", ""), "checker": MODEL})
            rec = {"question_id": r["qid"], "block": r["block"], "n_blocks": r["n_blocks"], "chunk_ids": r["chunk_ids"], "n_listed": len(r["ids"]),
                   "missing_item_ids": [i for i in r["ids"] if i not in got], "checks": rows}
            tmp = OUT / (r["key"] + ".tmp"); tmp.write_text(json.dumps(rec, indent=2)); os.replace(tmp, OUT / r["key"]); n += 1
    missing = [r["key"] for r in reqs if not (OUT / r["key"]).exists()]
    print(f"wrote {n}; unparsed or errored {bad}; still missing {len(missing)}; cost ${cost:.2f}", flush=True)
    if not failed_jobs:
        STATE.unlink(missing_ok=True)   # a rerun resubmits only what is still missing


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Phase 4 generation driver — the arms fixed in docs/prereg_v2.md (tag prereg-v2).

Builds every request from stored artefacts (oracle contexts, cached retriever
rankings, archived passages), submits through the Gemini / Anthropic batch
APIs, and writes RunRecords with full passages, prompt_variant, replicate and
experiment_id under results_v2/phase4/<arm>/runs_<model>/ plus a manifest per
(arm, model). Dry run by default: prints request counts and cost, writes
nothing. Resumable: state per (arm, model) in .batch_p4_<arm>_<model>.json.

  python scripts/run_phase4_generate.py                      # dry run, all arms
  python scripts/run_phase4_generate.py --arms gold_padded --models gemini-3.5-flash --limit 1 --execute
  python scripts/run_phase4_generate.py --execute            # everything
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "analysis"))
import run_batch as rb  # noqa: E402  (batch helpers: request builders, rates, retry, clients)
from clinical_kb_grounding.arms import (  # noqa: E402
    SYSTEM_PROMPT, _build_evidence_user_prompt, _build_user_prompt, _build_user_prompt_sandwiched, run_filename,
)
from clinical_kb_grounding.data import load_cases  # noqa: E402
from clinical_kb_grounding.retrieval.dense import chunk_to_passage  # noqa: E402
from clinical_kb_grounding.schemas import ModelResponse, Passage, RetrievedContext, RunRecord  # noqa: E402
from clinical_kb_grounding.storage import gcs_client, upload_dir  # noqa: E402

EXPERIMENT = "prereg-v2"
OUT_ROOT = ROOT / "results_v2/phase4"
GCS_PREFIX = "llm_w_wo_kb/results_v2/phase4"
CONTEXTS = ROOT / "results_v2/phase2/oracle_contexts/contexts.jsonl"
RANKINGS = ROOT / "outputs/retriever_rankings.json"
CHUNKS = ROOT / "data/processed/indexes/bge-m3/chunks.jsonl"
ALL5 = ["claude-opus-5", "claude-haiku-4-5", "gemini-3.5-flash", "gemini-3.1-pro-preview", "gemini-3.5-flash-lite"]
CHEAP = ["gemini-3.5-flash", "claude-haiku-4-5"]
THINKING = {"gemini-3.1-pro-preview": 2048, "gemini-3.5-flash-lite": 1024, "gemini-3.5-flash": None}
EV_FIRST = "evidence_first_case_question_last_v1"
IGNORE_NOTE = ("Note: these passages were retrieved automatically and may be irrelevant to this case. "
               "If a passage is not relevant, disregard it entirely and answer from your own knowledge.")
# Prompt-sensitivity arms, docs/PROMPT_ARMS_PROTOCOL.md (experiment id prompt-arms-v1, post hoc, 2026-11-25)
PROMPT_ARMS = ("gold_no_citation", "no_context_no_citation", "gold_supplement", "retrieved_supplement")
PROMPT_ARMS_ID = "prompt-arms-v1"
CITE_SENTENCE = "When you rely on a passage, cite it by its bracketed id, e.g. [P3]. "
assert SYSTEM_PROMPT.count(CITE_SENTENCE) == 1
SYSTEM_NO_CITE = SYSTEM_PROMPT.replace(CITE_SENTENCE, "")
RESPOND = "Respond with: (1) the recommended management, (2) the key reasoning, (3) any passage ids you relied on."
RESPOND_NO_CITE = "Respond with: (1) the recommended management, (2) the key reasoning."
SUPPLEMENT_NOTE = ("Note: these passages may cover only part of what the question asks. Use them to support or correct specific points, "
                   "but do not limit your answer to what they cover: answer as completely as you would without them, "
                   "drawing on your own knowledge of current guideline-based management.")
ARMS = {  # arm -> (models, replicates)
    "gold_padded": (ALL5, [None]), "distractor_only": (ALL5, [None]), "no_context_v2": (ALL5, [None]),
    # The pre-registration ran these three arms on the two cheap-arm models. On 2026-10-05
    # they were extended to all five (post hoc, after the GenAI4Health reviews asked for a
    # consistent model set); records for the added models carry experiment_id prereg-v2-ext1.
    "strong_retriever": (ALL5, [None]), "ignore_if_irrelevant": (ALL5, [None]),
    "sandwiched_full_source": (ALL5, [None]),
    "repeat": (["gemini-3.5-flash"], [1, 2, 3]),
    **{a: (ALL5, [None]) for a in PROMPT_ARMS},
}


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def ignore_prompt(case, q, passages) -> str:
    base = _build_user_prompt(case, q, passages)
    marker = "\n\n# Question\n"
    assert marker in base
    return base.replace(marker, f"\n{IGNORE_NOTE}{marker}", 1)


def no_cite(user: str) -> str:
    assert user.endswith(RESPOND)
    return user[: -len(RESPOND)] + RESPOND_NO_CITE


def with_note(user: str, note: str, marker: str) -> str:
    """Append `note` to the reference-passages block, which ends where `marker` begins."""
    assert user.count(marker) == 1
    return user.replace(marker, f"\n{note}{marker}", 1)


def experiment_id(arm: str, model: str) -> str:
    if arm in PROMPT_ARMS:
        return PROMPT_ARMS_ID
    return EXPERIMENT if (arm not in ("strong_retriever", "ignore_if_irrelevant", "sandwiched_full_source") or model in CHEAP) else EXPERIMENT + "-ext1"


def load_inputs():
    cases = {c.id: c for c in load_cases(ROOT / "data/amega/cases.json")}
    qs = {q.id: (c, q) for c in cases.values() for q in c.questions if int(c.id.split("-")[1]) <= 20}
    ctx = {}
    for l in CONTEXTS.read_text().splitlines():
        if l.strip():
            r = json.loads(l); ctx[(r["question_id"], r["arm"])] = r
    chunks = {}
    for i, l in enumerate(CHUNKS.read_text().splitlines()):
        if l.strip():
            d = json.loads(l); chunks[str(d["chunk_id"])] = chunk_to_passage(d, i)
    rank = json.loads(RANKINGS.read_text())["rw3+hybrid+rerank100"]
    archive = {}  # (qid, arm, k) -> passages from the natively captured flash records
    for fp in (ROOT / "results/runs").glob("*gemini-3.5-flash*.json"):
        r = json.loads(fp.read_text())
        if r["arm"] in ("relevant", "oracle"):
            archive[(r["question_id"], r["arm"], r["context"]["k"])] = [Passage(**p) for p in r["context"]["passages"]]
    return qs, ctx, chunks, rank, archive


def build(arm: str, model: str, replicate, qs, ctx, chunks, rank, archive):
    """-> list of dict(key, user, passages, retriever, k, prompt_variant, arm_label, replicate)"""
    reqs = []
    def ctx_passages(r):
        return [Passage(id=p["id"], source=p["source"], text=p["text"], topic_tags=["gold" if p["is_gold"] else "filler"])
                for p in r["passages"]]
    sub_arms = [arm] if arm != "repeat" else ["no_context_v2", "relevant", "gold_padded"]
    for a in sub_arms:
        for qid, (case, q) in sorted(qs.items(), key=lambda x: (int(x[0].split("-")[1]), int(x[0].split("q")[1]))):
            if a in ("gold_padded", "distractor_only", "no_context_v2", "gold_no_citation", "no_context_no_citation", "gold_supplement") and (qid, "gold_padded") not in ctx:
                continue
            system = SYSTEM_PROMPT
            if a == "gold_padded":
                ps, user, retr, k, pv = ctx_passages(ctx[(qid, a)]), None, "gold_padded_v1", None, EV_FIRST
            elif a == "distractor_only":
                ps, user, retr, k, pv = ctx_passages(ctx[(qid, a)]), None, "distractor_only_v1", None, EV_FIRST
            elif a == "no_context_v2":
                ps, user, retr, k, pv = [], None, None, None, EV_FIRST
            elif a == "strong_retriever":
                ps, user, retr, k, pv = [chunks[c] for c in rank[qid][:5]], None, "rw3+hybrid+rerank100", 5, EV_FIRST
            elif a == "ignore_if_irrelevant":
                ps = archive[(qid, "relevant", 5)]; user = ignore_prompt(case, q, ps); retr, k, pv = "DenseRetriever", 5, "archive_plus_ignore_note_v1"
            elif a == "sandwiched_full_source":
                ps = archive[(qid, "oracle", 200)]; user = _build_user_prompt_sandwiched(case, q, ps); retr, k, pv = "oracle", 200, "sandwiched"
            elif a == "relevant":  # repeat of the archive BGE-M3 k=5 arm, archive layout
                ps = archive[(qid, "relevant", 5)]; user = _build_user_prompt(case, q, ps); retr, k, pv = "DenseRetriever", 5, None
            elif a == "gold_no_citation":
                ps = ctx_passages(ctx[(qid, "gold_padded")]); user = no_cite(_build_evidence_user_prompt(case, q, ps))
                system, retr, k, pv = SYSTEM_NO_CITE, "gold_padded_v1", None, EV_FIRST + "+no_citation_v1"
            elif a == "no_context_no_citation":
                ps = []; user = no_cite(_build_evidence_user_prompt(case, q, ps)); system, retr, k, pv = SYSTEM_NO_CITE, None, None, EV_FIRST + "+no_citation_v1"
            elif a == "gold_supplement":
                ps = ctx_passages(ctx[(qid, "gold_padded")]); user = with_note(_build_evidence_user_prompt(case, q, ps), SUPPLEMENT_NOTE, "\n\n# Case\n")
                retr, k, pv = "gold_padded_v1", None, EV_FIRST + "+supplement_note_v1"
            elif a == "retrieved_supplement":
                ps = archive[(qid, "relevant", 5)]; user = with_note(_build_user_prompt(case, q, ps), SUPPLEMENT_NOTE, "\n\n# Question\n")
                retr, k, pv = "DenseRetriever", 5, "archive_plus_supplement_note_v1"
            if user is None:
                user = _build_evidence_user_prompt(case, q, ps)
            n_ps = len(ps)
            key = run_filename(case.id, qid, a, model, "bge-m3" if retr in ("DenseRetriever", "oracle", "rw3+hybrid+rerank100") else None,
                               k if k is not None else (n_ps if n_ps else None), replicate)
            reqs.append({"key": key, "case_id": case.id, "qid": qid, "arm": a, "user": user, "system": system, "passages": ps,
                         "retriever": retr, "k": k if k is not None else (n_ps or None), "prompt_variant": pv, "replicate": replicate})
    return reqs


def estimate(reqs, model) -> float:
    pin = sum(len(r["system"] + r["user"]) / 4 for r in reqs)
    pout = {"claude-opus-5": 2400, "claude-haiku-4-5": 1300, "gemini-3.5-flash": 4400,
            "gemini-3.1-pro-preview": 3000, "gemini-3.5-flash-lite": 1800}[model] * len(reqs)
    return rb.batch_cost(model, int(pin), int(pout))


def run_cell(arm, model, replicate, reqs, args):
    outdir = OUT_ROOT / arm / f"runs_{model}"; outdir.mkdir(parents=True, exist_ok=True)
    todo = [r for r in reqs if not (outdir / r["key"]).exists()]
    if args.limit:
        todo = todo[: args.limit]
    tag = f"{arm}_{model}" + (f"_r{replicate}" if replicate else "")
    state_path = ROOT / f".batch_p4_{tag}.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"jobs": []}
    if not todo and not state["jobs"]:
        print(f"  {tag}: nothing outstanding"); return
    results: dict[str, dict] = {}
    t0 = time.time()
    if args.phase == "collect" and not state["jobs"]:
        print(f"  {tag}: no submitted jobs to collect"); return
    if rb.is_anthropic(model):
        ac = rb.anthropic_client()
        if not state["jobs"]:
            id_map = {f"r{i}": r["key"] for i, r in enumerate(todo)}
            state["id_map"] = id_map
            for i in range(0, len(todo), args.chunk):
                part = todo[i:i + args.chunk]
                b = rb.retrying(lambda: ac.messages.batches.create(requests=[
                    rb.anthropic_request(f"r{i + j}", r["system"], r["user"], model, "medium") for j, r in enumerate(part)]),
                    what="anthropic-create")
                state["jobs"].append(b.id)
            state_path.write_text(json.dumps(state, indent=2)); print(f"  {tag}: submitted {len(todo)} in {len(state['jobs'])} job(s)", flush=True)
        if args.phase == "submit":
            return
        for bid in state["jobs"]:
            while rb.retrying(lambda: ac.messages.batches.retrieve(bid), what="poll").processing_status != "ended":
                time.sleep(args.poll_seconds)
            for r in rb.retrying(lambda: ac.messages.batches.results(bid), what="results"):
                if r.result.type != "succeeded":
                    continue
                m = r.result.message
                results[state["id_map"][r.custom_id]] = {
                    "candidates": [{"content": {"parts": [{"text": "".join(b.text for b in m.content if b.type == "text")}]}}],
                    "usageMetadata": {"promptTokenCount": m.usage.input_tokens, "candidatesTokenCount": m.usage.output_tokens, "thoughtsTokenCount": 0},
                    "modelVersion": m.model}
    else:
        c = rb.client()
        if not state["jobs"]:
            for i in range(0, len(todo), args.chunk):
                part = todo[i:i + args.chunk]
                p = ROOT / f".batch_p4_{tag}_{i}.jsonl"
                p.write_text("\n".join(rb.jsonl_request(r["key"], r["system"], r["user"], THINKING[model]) for r in part))
                up = rb.retrying(lambda: c.files.upload(file=str(p), config={"display_name": f"p4-{tag}-{i}", "mime_type": "application/jsonl"}), what="upload")
                job = rb.retrying(lambda: c.batches.create(model=model, src=up.name, config={"display_name": f"p4-{tag}-{i}"}), what="create")
                state["jobs"].append(job.name); p.unlink()
            state_path.write_text(json.dumps(state, indent=2)); print(f"  {tag}: submitted {len(todo)} in {len(state['jobs'])} job(s)", flush=True)
        if args.phase == "submit":
            return
        for name in state["jobs"]:
            while True:
                j = rb.retrying(lambda: c.batches.get(name=name), what="poll"); st = str(j.state)
                if any(x in st for x in ("SUCCEEDED", "FAILED", "CANCELLED", "EXPIRED")):
                    break
                time.sleep(args.poll_seconds)
            if "SUCCEEDED" not in st:
                print(f"  {tag}: job {name} {st}", flush=True); continue
            blob = rb.retrying(lambda: c.files.download(file=j.dest.file_name), what="download")
            for ln in (blob.decode() if isinstance(blob, bytes) else blob).strip().splitlines():
                try:
                    d = json.loads(ln)
                except Exception:  # noqa: BLE001
                    continue
                if d.get("response") and not d.get("error"):
                    results[d["key"]] = d["response"]
    by_key = {r["key"]: r for r in reqs}
    n = 0; cost = 0.0
    for key, resp in results.items():
        r = by_key.get(key)
        if r is None:
            continue
        pt, ct, th = rb.usage_of(resp); answer = rb.text_of(resp)
        if not answer.strip():
            continue
        cost_i = rb.batch_cost(model, pt, ct + th); cost += cost_i
        rec = RunRecord(run_id=key[:-5], case_id=r["case_id"], question_id=r["qid"], arm=r["arm"], model=model,
                        context=RetrievedContext(arm=r["arm"], passages=r["passages"], retriever=r["retriever"],
                                                 embedder="bge-m3" if r["passages"] and r["arm"] not in ("gold_padded", "distractor_only", "gold_no_citation", "gold_supplement") else None, k=r["k"]),
                        response=ModelResponse(model=model, served_model=resp.get("modelVersion") or resp.get("model_version") or model,
                                               answer=answer, prompt_tokens=pt, completion_tokens=ct + th, cost_usd=cost_i,
                                               raw={"usage": {"prompt_token_count": pt, "candidates_token_count": ct, "thoughts_token_count": th},
                                                    "thinking_budget": THINKING.get(model), "batch": True}),
                        replicate=r["replicate"], timestamp=datetime.now(timezone.utc).isoformat(),
                        experiment_id=experiment_id(arm, model),
                        experiment_design_sha256=sha((ROOT / ("docs/PROMPT_ARMS_PROTOCOL.md" if arm in PROMPT_ARMS else "docs/prereg_v2.md")).read_text()), prompt_variant=r["prompt_variant"])
        tmp = outdir / (key + ".tmp"); tmp.write_text(rec.model_dump_json(indent=2)); os.replace(tmp, outdir / key); n += 1
    missing = [r["key"] for r in todo if not (outdir / r["key"]).exists()]
    man = {"experiment_id": experiment_id(arm, model), "arm": arm, "model": model, "replicate": replicate, "n_requested": len(todo), "n_written": n,
           "n_missing": len(missing), "missing": missing[:20], "batches": state["jobs"], "cost_usd": round(cost, 4),
           "prompt_sha256": sha(reqs[0]["system"] + "".join(r["user"] for r in reqs)), "system_prompt": reqs[0]["system"],
           "settings": {"thinking_budget": THINKING.get(model), "effort": "medium" if rb.is_anthropic(model) else None},
           "contexts_sha256": sha(CONTEXTS.read_text()), "rankings_sha256": sha(RANKINGS.read_text()),
           "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
           "timestamp": datetime.now(timezone.utc).isoformat(), "elapsed_s": round(time.time() - t0)}
    (outdir / f"_manifest{'_r' + str(replicate) if replicate else ''}.json").write_text(json.dumps(man, indent=2))
    state_path.unlink(missing_ok=True)
    print(f"  {tag}: wrote {n}/{len(todo)} (${cost:.2f}, {man['elapsed_s']}s)" + (f" MISSING {len(missing)}" if missing else ""), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS)); ap.add_argument("--models", default=None)
    ap.add_argument("--execute", action="store_true"); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=400); ap.add_argument("--poll-seconds", type=int, default=60)
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--phase", choices=("submit", "collect", "both"), default="both",
                    help="submit: create batch jobs for every cell and return; collect: poll and write; both: cell by cell")
    args = ap.parse_args()
    qs, ctx, chunks, rank, archive = load_inputs()
    total = 0.0; n_total = 0
    for arm in args.arms.split(","):
        models, reps = ARMS[arm]
        if args.models:
            models = [m for m in models if m in args.models.split(",")]
        for model in models:
            for rep in reps:
                reqs = build(arm, model, rep, qs, ctx, chunks, rank, archive)
                est = estimate(reqs, model); total += est; n_total += len(reqs)
                print(f"{arm:24s} {model:24s} rep={rep} n={len(reqs):4d} est=${est:6.2f}")
                if args.execute:
                    run_cell(arm, model, rep, reqs, args)
    print(f"TOTAL {n_total} requests, est ${total:.2f}")
    if args.execute and not args.no_upload and args.phase != "submit":
        n = upload_dir(gcs_client(project="your-gcp-project"), "your-gcs-bucket", OUT_ROOT, GCS_PREFIX, pattern="*.json")
        print(f"uploaded {n} files to gs://your-gcs-bucket/{GCS_PREFIX}/")
    elif not args.execute:
        print("dry run — nothing submitted")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run generation or grading through the Gemini Batch API (50% cheaper).

The whole study is offline work with no latency requirement, which is exactly
what batch pricing is for: $0.75/$4.50 per MTok instead of $1.50/$9.00.

Four phases, each resumable from a state file, because a batch job can take
hours and the process must be allowed to die without losing the job:

  build   -> assemble requests into JSONL          (no API cost)
  submit  -> upload + create the batch job         (records job name)
  poll    -> wait for terminal state
  collect -> download results, write RunRecords / Grades

Usage:
  python scripts/run_batch.py --mode generate --model gemini-3.5-flash-lite \
      --thinking-budget 1024 --out results/runs_lite
  python scripts/run_batch.py --mode grade --model gemini-3.5-flash \
      --runs-dir results/runs_lite --out results/grades_lite
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinical_kb_grounding.arms import (  # noqa: E402
    SYSTEM_PROMPT, _build_user_prompt, _build_user_prompt_sandwiched, run_filename,
)
from clinical_kb_grounding.data import load_cases  # noqa: E402
from clinical_kb_grounding.eval import (  # noqa: E402
    GRADER_SYSTEM,
    _grader_user_prompt,
    _parse_grader_json,
    grade_filename,
    grading_prompt_variant,
    is_complete_grade,
)
from clinical_kb_grounding.schemas import (  # noqa: E402
    Grade, ModelResponse, Passage, RetrievedContext, RubricGrade, RunRecord,
)


def client():
    from google import genai
    return genai.Client(api_key=os.environ["GOOGLE_API_KEY"])


def anthropic_client():
    import anthropic
    return anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


# Mirrors AnthropicClient's model gating: Opus 5 / Sonnet 5 reject sampling
# params and take output_config.effort; Haiku 4.5 predates effort and needs a
# temperature. Duplicated here rather than imported because batch builds raw
# request dicts, not client calls — but it MUST stay in step, or the batch run
# is configured differently from the synchronous one it is compared against.
_NO_SAMPLING = {"claude-opus-5", "claude-opus-4-8", "claude-opus-4-7",
                "claude-sonnet-5", "claude-fable-5", "claude-mythos-5"}
_EFFORT = _NO_SAMPLING | {"claude-opus-4-6", "claude-sonnet-4-6"}


def anthropic_request(key: str, system: str, user: str, model: str,
                      effort: str = "medium", max_tokens: int = 8192) -> dict:
    params: dict = {"model": model, "max_tokens": max_tokens, "system": system,
                    "messages": [{"role": "user", "content": user}]}
    if model not in _NO_SAMPLING:
        params["temperature"] = 0.0
    if model in _EFFORT:
        params["output_config"] = {"effort": effort}
    return {"custom_id": key, "params": params}


# Batch rates ($/MTok), i.e. 50% of standard. Per MODEL — a single hardcoded
# pair silently misprices every other model, which is how the recorded ledger
# ends up wrong in a way nothing downstream can detect.
BATCH_RATES = {
    "gemini-3.5-flash":      (0.75, 4.50),
    "gemini-3.6-flash":      (0.75, 3.75),
    "gemini-3.5-flash-lite": (0.15, 1.25),
    "gemini-3.1-flash-lite": (0.125, 0.75),
    "gemini-3-flash-preview": (0.25, 1.50),
}

# Pro models tier on PROMPT size — the rate roughly doubles above a 200K-token
# prompt. The oracle arm peaks near 124K so it sits in the cheap tier today,
# but raising oracle_k past ~300 would cross the boundary and double input cost
# without anything in the pipeline noticing.
TIERED_BATCH_RATES = {
    "gemini-3.1-pro-preview": (200_000, (1.00, 6.00), (2.00, 9.00)),
    "gemini-2.5-pro":         (200_000, (0.625, 5.00), (1.25, 7.50)),
}

# Anthropic Message Batches, also 50% of standard.
# NB: claude-sonnet-5 is on introductory pricing ($2/$10) through 2026-08-31,
# after which it reverts to $3/$15 and these batch rates become $1.50/$7.50.
# Update on that date or the ledger silently understates by 50%.
ANTHROPIC_BATCH_RATES = {
    "claude-sonnet-5":  (1.00, 5.00),      # intro; -> (1.50, 7.50) after 2026-08-31
    "claude-haiku-4-5": (0.50, 2.50),
    "claude-opus-5":    (2.50, 12.50),
}


def is_anthropic(model: str) -> bool:
    return model.startswith("claude")


def retrying(fn, what: str, attempts: int = 4, backoff: float = 5.0):
    """Retry a control-plane call on transient failure.

    Upload / create / poll / download are single points of failure for a whole
    job: one 503 while polling loses the results of hundreds of already-billed
    requests. Preview models 503 more readily — 1 of 6 probe calls to
    gemini-3.1-pro-preview did — and the oracle arm's ~124K-token requests are
    the likeliest to trip it. Quota errors are NOT retried here; they need the
    caller to stop, not to keep hammering.
    """
    from clinical_kb_grounding.eval import is_quota_error
    last = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if is_quota_error(e):
                raise
            last = e
            if i < attempts - 1:
                print(f"    {what} failed ({type(e).__name__}), retrying in "
                      f"{backoff * 2 ** i:.0f}s", flush=True)
                time.sleep(backoff * (2 ** i))
    raise last


def batch_cost(model: str, pt: int, ot: int) -> float:
    if model in ANTHROPIC_BATCH_RATES:
        pin, pout = ANTHROPIC_BATCH_RATES[model]
        return pt * pin / 1e6 + ot * pout / 1e6
    if model in TIERED_BATCH_RATES:
        threshold, low, high = TIERED_BATCH_RATES[model]
        pin, pout = low if pt <= threshold else high
        return pt * pin / 1e6 + ot * pout / 1e6
    if model not in BATCH_RATES:
        raise KeyError(
            f"No batch rates for {model!r}. Add them rather than defaulting — a "
            f"wrong rate produces a plausible cost that nothing downstream flags."
        )
    pin, pout = BATCH_RATES[model]
    return pt * pin / 1e6 + ot * pout / 1e6


def jsonl_request(key: str, system: str, user: str, budget: int | None) -> str:
    req = {
        "contents": [{"parts": [{"text": user}], "role": "user"}],
        "system_instruction": {"parts": [{"text": system}]},
    }
    if budget is not None:
        req["generation_config"] = {"thinking_config": {"thinking_budget": budget}}
    return json.dumps({"key": key, "request": req})


# ── build ────────────────────────────────────────────────────────────────────

CTX_IDS: dict[str, list[str]] = {}
_RETRIEVER = None


def build_generate(args, cases) -> list[tuple[str, str, str]]:
    """(key, system, user) per cell. Key encodes the output filename."""
    from clinical_kb_grounding.retrieval.dense import (
        DenseRetriever, build_retrieval_query, case_to_pdf,
    )
    arms = ["no_retrieval", "relevant", "irrelevant", "oracle"]
    ks = [3, 5, 10]
    print("loading retriever from GCS ...", flush=True)
    global _RETRIEVER
    r = DenseRetriever(embedder="bge-m3", bucket="your-gcs-bucket",
                       gcs_project="your-gcp-project")
    _RETRIEVER = r
    print(f"  {len(r.passages)} passages indexed", flush=True)

    out, skipped = [], 0
    outdir = Path(args.out)
    for c in cases:
        pdf = case_to_pdf(c.id)
        for q in c.questions:
            rq = build_retrieval_query(c.vignette, q.text)
            cells = [("no_retrieval", None, None), ("oracle", "bge-m3", args.oracle_k)]
            cells += [(a, "bge-m3", k) for a in ("relevant", "irrelevant") for k in ks]
            if args.arms:
                keep = set(args.arms.split(","))
                cells = [c_ for c_ in cells if c_[0] in keep]
            for arm, emb, k in cells:
                fname = run_filename(c.id, q.id, arm, args.model, emb, k)
                if (outdir / fname).exists():
                    skipped += 1
                    continue
                if arm == "no_retrieval":
                    ps = []
                elif arm == "relevant":
                    ps = r.retrieve(rq, k=k)
                elif arm == "irrelevant":
                    ps = r.retrieve_for_pdf(rq, k, exclude_pdf=pdf)
                else:
                    ps = r.oracle_document(rq, max_chunks=k, pdf=pdf)
                    if args.stitch_oracle:
                        ps = r.stitch(ps)
                if arm != "no_retrieval" and not ps:
                    raise RuntimeError(f"empty context for {arm} {q.id}")
                # Record which passages this cell actually received. Without
                # it the RunRecord cannot prove its own context, and a reader
                # has to take determinism on faith.
                CTX_IDS[fname] = [p_.id for p_ in ps]
                builder = (_build_user_prompt_sandwiched if args.sandwich_question
                           else _build_user_prompt)
                out.append((fname, SYSTEM_PROMPT, builder(c, q, ps)))
    if skipped:
        print(f"  {skipped} already present, skipped", flush=True)
    return out


def build_grade(args, cases) -> list[tuple[str, str, str]]:
    rub = {q.id: [x.model_dump() for x in q.rubric] for c in cases for q in c.questions}
    qtx = {q.id: q.text for c in cases for q in c.questions}
    vignette = {q.id: c.vignette for c in cases for q in c.questions}
    prompt_variant = grading_prompt_variant(
        include_case=args.include_case, penalty_aware=args.penalty_aware
    )
    outdir = Path(args.out)
    out, skipped = [], 0
    for f in sorted(glob.glob(str(Path(args.runs_dir) / "*.json"))):
        try:
            rec = RunRecord.model_validate_json(Path(f).read_text())
        except Exception:
            continue
        if rec.question_id not in rub:
            continue
        dest = grade_filename(Path(f).stem, args.model, prompt_variant)
        if is_complete_grade(
            outdir / dest,
            expected_item_ids={item["id"] for item in rub[rec.question_id]},
            grader_prompt_variant=prompt_variant,
            scoring_variant=("amega_penalty_v1" if args.penalty_aware else None),
        ):
            skipped += 1
            continue
        out.append((
            dest,
            GRADER_SYSTEM,
            _grader_user_prompt(
                rec,
                qtx[rec.question_id],
                rub[rec.question_id],
                vignette[rec.question_id] if args.include_case else None,
                penalty_aware=args.penalty_aware,
            ),
        ))
    if skipped:
        print(f"  {skipped} already graded, skipped", flush=True)
    return out


# ── collect ──────────────────────────────────────────────────────────────────

def usage_of(resp: dict) -> tuple[int, int, int]:
    u = resp.get("usageMetadata", {}) or {}
    return (u.get("promptTokenCount", 0) or 0,
            u.get("candidatesTokenCount", 0) or 0,
            u.get("thoughtsTokenCount", 0) or 0)


def text_of(resp: dict) -> str:
    for c in resp.get("candidates", []) or []:
        parts = (c.get("content", {}) or {}).get("parts", []) or []
        t = "".join(p.get("text", "") for p in parts)
        if t:
            return t
    return ""


def rehydrate(ids: list[str]) -> list:
    """Map recorded passage ids back to full Passage objects.

    build_generate() holds the retriever, so this is a dict lookup rather than
    a second retrieval pass; on a resumed run the map is empty and the record
    keeps an empty context, which is honest rather than fabricated.
    """
    if not ids or _RETRIEVER is None:
        return []
    by_id = {p.id: p for p in _RETRIEVER.passages}
    return [by_id[i] for i in ids if i in by_id]


def collect(args, results: dict[str, dict], cases) -> int:
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    n = 0
    if args.mode == "grade":
        rub = {q.id: {x.id: x.weight for x in q.rubric} for c in cases for q in c.questions}
        runs = {Path(f).stem: f for f in glob.glob(str(Path(args.runs_dir) / "*.json"))}
    for key, resp in results.items():
        if not resp:
            continue
        pt, ct, th = usage_of(resp)
        answer = text_of(resp)
        if not answer.strip():
            continue
        if args.mode == "generate":
            stem = key[:-5] if key.endswith(".json") else key
            parts = stem.split("__")
            case_id, qid, arm, model = parts[0], parts[1], parts[2], parts[3]
            emb = parts[4] if len(parts) > 4 else "none"
            k = int(parts[5][1:]) if len(parts) > 5 else -1
            rec = RunRecord(
                run_id=stem, case_id=case_id, question_id=qid, arm=arm, model=model,
                context=RetrievedContext(arm=arm,
                                         passages=rehydrate(CTX_IDS.get(key, [])),
                                         retriever=None,
                                         embedder=None if emb == "none" else emb,
                                         k=None if k < 0 else k),
                prompt_variant="sandwiched" if args.sandwich_question else None,
                response=ModelResponse(
                    model=model,
                    served_model=(
                        resp.get("modelVersion") or resp.get("model_version") or model
                    ),
                    answer=answer, prompt_tokens=pt,
                    completion_tokens=ct + th,
                    cost_usd=batch_cost(model, pt, ct + th),
                    raw={"usage": {"prompt_token_count": pt,
                                   "candidates_token_count": ct,
                                   "thoughts_token_count": th},
                         "thinking_budget": args.thinking_budget, "batch": True},
                ),
            )
            tmp = outdir / (key + ".tmp")
            tmp.write_text(rec.model_dump_json(indent=2))
            os.replace(tmp, outdir / key)
        else:
            stem = key.split("__by_")[0]
            src = runs.get(stem)
            if not src:
                continue
            rec = RunRecord.model_validate_json(Path(src).read_text())
            try:
                parsed = _parse_grader_json(answer)
            except Exception:
                continue
            w = rub.get(rec.question_id, {})
            items, tw, ts = [], 0.0, 0.0
            for it in parsed.get("items", []):
                if it.get("id") not in w:
                    continue
                g = RubricGrade(item_id=it["id"], score=float(it["score"]),
                                rationale=it.get("rationale", ""), tags=it.get("tags", []))
                items.append(g)
                weight = w[g.item_id]
                tw += max(weight, 0.0) if args.penalty_aware else weight
                ts += weight * g.score
            grade = Grade(
                run=rec, rubric_grades=items, total_score=(ts / tw if tw else 0.0),
                safety=parsed.get("safety", "safe"),
                error_tags=parsed.get("error_tags", []), grader=args.model,
                grader_prompt_variant=grading_prompt_variant(
                    include_case=args.include_case,
                    penalty_aware=args.penalty_aware,
                ),
                scoring_variant=("amega_penalty_v1" if args.penalty_aware else None),
                rubric_coverage=(len({g.item_id for g in items}) / len(w)) if w else 1.0,
            )
            tmp = outdir / (key + ".tmp")
            tmp.write_text(grade.model_dump_json(indent=2))
            os.replace(tmp, outdir / key)
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("generate", "grade"), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--thinking-budget", type=int, default=None)
    ap.add_argument(
        "--include-case",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include the patient vignette in grading prompts. Required for the "
             "gold-evidence follow-up; disabled by default to preserve legacy runs.",
    )
    ap.add_argument(
        "--penalty-aware",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply explicit AMEGA negative-weight penalty instructions and scoring.",
    )
    ap.add_argument("--sandwich-question", action="store_true",
                    help="State the question before AND after the passages. Ablation "
                         "for the ~100K-token vignette-to-question distance in the "
                         "full_source arm.")
    ap.add_argument("--stitch-oracle", action="store_true",
                    help="Reassemble oracle chunks into sentence-complete blocks. "
                         "92%% of chunks end mid-sentence; for oracle they are "
                         "contiguous pieces of one document, so that is pure artefact.")
    ap.add_argument("--effort", default="medium",
                    help="Anthropic reasoning effort; matches AnthropicClient's default.")
    ap.add_argument("--cases", default=str(ROOT / "data/amega/cases.json"))
    ap.add_argument("--runs-dir", default=str(ROOT / "results/runs_lite"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--oracle-k", type=int, default=200)
    ap.add_argument("--state", default=None)
    ap.add_argument("--chunk", type=int, default=400, help="requests per batch job")
    ap.add_argument("--poll-seconds", type=int, default=30)
    ap.add_argument(
        "--arms", default=None,
        help="Comma-separated arm subset, e.g. 'no_retrieval'. Useful for cheap "
             "ablations: the no_retrieval arm has ~300-token prompts, so a whole "
             "sweep of it costs a fraction of one oracle pass.",
    )
    ap.add_argument(
        "--max-passes", type=int, default=3,
        help="Re-submit outstanding requests up to this many times. Batch reports "
             "per-request failures inside the results file rather than raising, so "
             "a partial job looks like success; each pass rebuilds only what is "
             "still missing, so a retry costs only the gaps.",
    )
    ap.add_argument(
        "--case-range", default="1-20",
        help="Case subset, as in configs/*.yaml. cases.json ships all 24, but the "
             "published AMEGA set and this study's corpus are cases 1-20 (136 "
             "questions). 21-24 were added later and are all hepatology. Loading "
             "the file unfiltered silently yields 162 questions, 26 of which have "
             "no counterpart in the corpus being compared against.",
    )
    ap.add_argument("--limit", type=int, default=None,
                    help="Only submit the first N requests — for pretesting the "
                         "pipeline end to end before committing the full spend.")
    args = ap.parse_args()

    state_path = Path(args.state or (ROOT / f".batch_{args.mode}_{args.model}.json"))
    cases = load_cases(args.cases)
    if args.case_range:
        lo, hi = (int(x) for x in args.case_range.split("-"))
        import re as _re
        before = len(cases)
        cases = [c_ for c_ in cases
                 if lo <= int(_re.findall(r"\d+", c_.id)[0]) <= hi]
        nq = sum(len(c_.questions) for c_ in cases)
        print(f"case filter {args.case_range}: {len(cases)}/{before} cases, "
              f"{nq} questions", flush=True)
    c = client()

    # Retry across PASSES rather than per call. Batch surfaces per-request
    # failures inside the results file, not as exceptions, so a transient 5xx
    # on some fraction of a 1,088-request job looks like partial success and
    # nothing raises. Since build_* skips requests whose output already exists,
    # simply re-running converges on the gaps — and costs only the gaps.
    # --limit slices the OUTSTANDING work, and each pass recomputes what is
    # outstanding — so combining it with multiple passes quietly processes
    # limit x passes records instead of limit. It exists to bound a pretest's
    # spend, so bound it.
    max_passes = 1 if args.limit else args.max_passes
    if args.limit and args.max_passes > 1:
        print("--limit set: forcing a single pass so the cap actually caps", flush=True)

    total_written = 0
    for attempt in range(1, max_passes + 1):
        state = json.load(open(state_path)) if state_path.exists() else {"jobs": []}

        if not state["jobs"]:
            print(f"pass {attempt}: building {args.mode} requests ...", flush=True)
            reqs = (build_generate(args, cases) if args.mode == "generate"
                    else build_grade(args, cases))
            if args.limit:
                reqs = reqs[: args.limit]
            print(f"  {len(reqs)} requests outstanding", flush=True)
            if not reqs:
                print("nothing outstanding — complete"); break
            if is_anthropic(args.model):
                ac = anthropic_client()
                # custom_id is capped at 64 chars and our keys are run
                # filenames (up to ~68), so submit short ids and map back.
                id_map = {f"r{n}": k for n, (k, _, _) in enumerate(reqs)}
                state["id_map"] = id_map
                for i in range(0, len(reqs), args.chunk):
                    part = reqs[i:i + args.chunk]
                    b = retrying(lambda: ac.messages.batches.create(requests=[
                        anthropic_request(f"r{i + j}", s, u, args.model, args.effort)
                        for j, (k, s, u) in enumerate(part)]), what="anthropic-create")
                    print(f"  submitted {len(part)} reqs -> {b.id}", flush=True)
                    state["jobs"].append(b.id)
                state_path.write_text(json.dumps(state, indent=2))
                results = {}
                for bid in state["jobs"]:
                    while True:
                        b = retrying(lambda: ac.messages.batches.retrieve(bid),
                                     what="anthropic-poll")
                        if b.processing_status == "ended":
                            break
                        time.sleep(args.poll_seconds)
                    print(f"  {bid}: ended {b.request_counts}", flush=True)
                    for r in retrying(lambda: ac.messages.batches.results(bid),
                                      what="anthropic-results"):
                        if r.result.type != "succeeded":
                            continue
                        m = r.result.message
                        txt = "".join(bl.text for bl in m.content if bl.type == "text")
                        key = state["id_map"].get(r.custom_id, r.custom_id)
                        results[key] = {
                            "candidates": [{"content": {"parts": [{"text": txt}]}}],
                            # Anthropic's output_tokens already includes thinking,
                            # so record it whole and leave thoughts at 0 rather
                            # than inventing a split that is not reported.
                            "usageMetadata": {"promptTokenCount": m.usage.input_tokens,
                                              "candidatesTokenCount": m.usage.output_tokens,
                                              "thoughtsTokenCount": 0},
                        }
                n = collect(args, results, cases)
                total_written += n
                print(f"pass {attempt}: wrote {n} records -> {args.out}", flush=True)
                state_path.unlink(missing_ok=True)
                if n == 0 and attempt > 1:
                    print("no progress this pass — stopping"); break
                continue

            for i in range(0, len(reqs), args.chunk):
                part = reqs[i:i + args.chunk]
                p = ROOT / f".batch_{args.mode}_{state_path.stem}_{i}.jsonl"  # unique per state file: concurrent runs must not share temp names
                p.write_text("\n".join(
                    jsonl_request(k, s, u, args.thinking_budget) for k, s, u in part))
                mb = p.stat().st_size / 1e6
                up = retrying(lambda: c.files.upload(
                    file=str(p), config={"display_name": f"ckbg-{args.mode}-{i}",
                                         "mime_type": "application/jsonl"}),
                    what="upload")
                job = retrying(lambda: c.batches.create(
                    model=args.model, src=up.name,
                    config={"display_name": f"ckbg-{args.mode}-{i}"}), what="create")
                print(f"  submitted {len(part)} reqs ({mb:.1f} MB) -> {job.name}", flush=True)
                state["jobs"].append(job.name)
                p.unlink()
            state_path.write_text(json.dumps(state, indent=2))

        print(f"polling {len(state['jobs'])} job(s) ...", flush=True)
        results: dict[str, dict] = {}
        for name in state["jobs"]:
            while True:
                j = retrying(lambda: c.batches.get(name=name), what="poll")
                st = str(j.state)
                if any(x in st for x in ("SUCCEEDED", "FAILED", "CANCELLED", "EXPIRED")):
                    break
                time.sleep(args.poll_seconds)
            print(f"  {name}: {st}", flush=True)
            if "SUCCEEDED" not in st:
                continue
            fn = getattr(j.dest, "file_name", None)
            if not fn:
                continue
            blob = retrying(lambda: c.files.download(file=fn), what="download")
            txt = blob.decode() if isinstance(blob, bytes) else blob
            errs = 0
            for ln in txt.strip().splitlines():
                try:
                    d = json.loads(ln)
                except Exception:
                    continue
                resp = d.get("response") or {}
                if not resp or d.get("error"):
                    errs += 1
                    continue
                results[d.get("key")] = resp
            if errs:
                print(f"    {errs} per-request errors in this job "
                      f"(will be retried next pass)", flush=True)

        n = collect(args, results, cases)
        total_written += n
        print(f"pass {attempt}: wrote {n} records -> {args.out}", flush=True)
        state_path.unlink(missing_ok=True)
        if n == 0 and attempt > 1:
            print("no progress this pass — stopping to avoid a spend loop")
            break
    print(f"total written across passes: {total_written}")


if __name__ == "__main__":
    main()

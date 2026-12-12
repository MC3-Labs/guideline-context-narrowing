#!/usr/bin/env python3
"""Item 2.3 addendum — LLM query rewriting, as production RAG pipelines do.

One synchronous Sonnet 5 call per question (136). The rewriter sees the case
vignette and question and returns one focused search query and three
complementary queries for a guideline corpus. The rewriter is fixed for all
candidate models so retrieved contexts stay model-independent.

Dry run by default; --execute calls the API. Outputs
results_v2/phase2/query_rewrites/{queries.jsonl,manifest.json} (+ GCS mirror).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "analysis"))
from common import cases  # noqa: E402
from clinical_kb_grounding.eval import _parse_grader_json  # noqa: E402

MODEL = "claude-sonnet-5"
OUT_DIR = ROOT / "results_v2/phase2/query_rewrites"
GCS_PREFIX = "llm_w_wo_kb/results_v2/phase2/query_rewrites"
SYSTEM = (
    "You are the retrieval component of a clinical decision-support system. The corpus "
    "is a set of clinical practice guidelines (ESC, ESMO, KDIGO, GINA, GOLD, ADA, AHA, etc.). "
    "Given a patient case and a question, write search queries that would retrieve the "
    "guideline passages needed to answer the question. Queries should name the condition, "
    "the clinical decision at stake, and specific entities (drugs, thresholds, tests, "
    "staging) a guideline would use. Do not answer the question. Return strict JSON."
)
USER = ("# Case\n{vignette}\n\n# Question\n{question}\n\n"
        'Return JSON: {{"single": "one best search query (<= 30 words)", '
        '"multi": ["query 1", "query 2", "query 3"]}} — the three multi queries should cover '
        "different aspects (diagnosis/criteria, management/therapy, thresholds/monitoring) "
        "as relevant to the question.")


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--execute", action="store_true"); args = ap.parse_args()
    qs = [(c, q) for c in cases() if int(c["id"].split("-")[1]) <= 20 for q in c["questions"]]
    prompts = [(q["id"], USER.format(vignette=c["vignette"], question=q["text"])) for c, q in qs]
    est_in = sum(len(SYSTEM + u) // 4 for _, u in prompts); est_out = 150 * len(prompts)
    print(json.dumps({"calls": len(prompts), "est_input_tokens": est_in, "est_output_tokens": est_out,
                      "est_cost_usd_standard": round(est_in * 3 / 1e6 + est_out * 15 / 1e6, 2), "model": MODEL}))
    if not args.execute:
        print("dry run"); return
    from clinical_kb_grounding.models import get_client
    client = get_client(f"anthropic:{MODEL}")
    rows, cost_in, cost_out = [], 0, 0
    for i, (qid, u) in enumerate(prompts):
        for attempt in range(3):
            resp = client.complete(SYSTEM, u)
            try:
                p = _parse_grader_json(resp.answer)
                single, multi = str(p["single"]).strip(), [str(x).strip() for x in p["multi"]][:3]
                assert single and len(multi) == 3
                break
            except Exception:  # noqa: BLE001
                continue
        cost_in += resp.prompt_tokens; cost_out += resp.completion_tokens
        rows.append({"question_id": qid, "single": single, "multi": multi, "attempt": attempt + 1})
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(prompts)}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "queries.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    manifest = {"model": MODEL, "effort": "medium", "system_prompt": SYSTEM, "user_template": USER,
                "prompt_sha256": hashlib.sha256((SYSTEM + USER).encode()).hexdigest(),
                "n": len(rows), "input_tokens": cost_in, "output_tokens": cost_out,
                "cost_usd_standard": round(cost_in * 3 / 1e6 + cost_out * 15 / 1e6, 3),
                "timestamp": datetime.now(timezone.utc).isoformat()}
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print({k: manifest[k] for k in ["n", "input_tokens", "output_tokens", "cost_usd_standard"]})
    from clinical_kb_grounding.storage import gcs_client, upload_dir
    print("uploaded", upload_dir(gcs_client(project="your-gcp-project"), "your-gcs-bucket", OUT_DIR, GCS_PREFIX))


if __name__ == "__main__":
    main()

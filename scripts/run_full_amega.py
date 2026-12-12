"""Run the full 24-case AMEGA 4-arm evaluation.

Reads configuration from configs/full_amega.yaml (or --config path).
Writes one RunRecord JSON per trial to --out (resumable on restart, and
directly consumable by `ckbg grade`). Also writes a lightweight cost/audit
JSONL log, uploaded to GCS.

Usage:
    python scripts/run_full_amega.py
    python scripts/run_full_amega.py --cases 1-20          # published AMEGA scope
    python scripts/run_full_amega.py --config configs/full_amega.yaml --arms no_retrieval relevant
    python scripts/run_full_amega.py --model anthropic:claude-opus-5
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent


def _load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def question_number(question_id: str) -> int:
    """Question number within its case, from an id like 'amega-6-q3'."""
    return int(re.findall(r"\d+", question_id)[-1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/full_amega.yaml"))
    parser.add_argument("--arms", nargs="*", default=None, help="Override arms from config")
    parser.add_argument("--model", default=None, help="Run a single model (provider:model)")
    parser.add_argument("--embedder", default=None, help="Override embedder (bge-m3 or medcpt)")
    parser.add_argument("--k", type=int, default=None, help="Single k value")
    parser.add_argument(
        "--oracle-k", type=int, default=None,
        help="Chunk budget for the oracle arm (default: retrieval.oracle_k in config, or 200)",
    )
    parser.add_argument(
        "--cases", default=None,
        help="Case subset, e.g. '1-20' (the published AMEGA scope) or '1-5,10'. "
             "Overrides the `cases` key in the config. Omit to run every loaded case.",
    )
    parser.add_argument(
        "--questions", default=None,
        help="Optional question-number subset within each case, e.g. '4-8' to run only "
             "management questions. Default is ALL questions — the primary analysis. "
             "Question number is recorded in every run record, so stratified analyses "
             "can also be done post hoc without re-running.",
    )
    parser.add_argument(
        "--out", default=str(ROOT / "results/runs"), help="Local output dir for RunRecord JSON files"
    )
    args = parser.parse_args()

    cfg = _load_config(args.config)
    gcs_cfg = cfg.get("gcs", {})
    bucket = gcs_cfg.get("bucket", "your-gcs-bucket")
    gcs_project = gcs_cfg.get("project")
    retrieval_cfg = cfg.get("retrieval", {})

    from clinical_kb_grounding.arms import (
        SYSTEM_PROMPT,
        _build_user_prompt,
        is_complete_run,
        run_filename,
        write_run,
    )
    from clinical_kb_grounding.cost import CostAccumulator
    from clinical_kb_grounding.data import filter_cases, load_cases_gcs
    from clinical_kb_grounding.models import get_client
    from clinical_kb_grounding.retrieval.dense import (
        DenseRetriever,
        build_retrieval_query,
        case_to_pdf,
    )
    from clinical_kb_grounding.schemas import RetrievedContext, RunRecord
    from clinical_kb_grounding.storage import gcs_client, upload_dir, upload_gcs_bytes

    cases = load_cases_gcs(
        bucket=bucket,
        blob_path=gcs_cfg["cases_blob"],
        gcs_project=gcs_project,
    )
    print(f"Loaded {len(cases)} cases from GCS.")

    case_spec = args.cases if args.cases is not None else cfg.get("cases")
    if case_spec:
        cases = filter_cases(cases, case_spec)
        print(f"Case subset {case_spec!r}: {len(cases)} cases selected.")

    # Fail fast on an unmapped case before spending any API budget.
    for c in cases:
        case_to_pdf(c.id)

    q_filter = None
    if args.questions:
        from clinical_kb_grounding.data import parse_case_spec

        q_filter = parse_case_spec(args.questions)
        n_before = sum(len(c.questions) for c in cases)
        for c in cases:
            c.questions = [q for q in c.questions if question_number(q.id) in q_filter]
        n_after = sum(len(c.questions) for c in cases)
        print(f"Question subset {args.questions!r}: {n_after} of {n_before} questions.")
        if not n_after:
            raise SystemExit(f"Question spec {args.questions!r} matched nothing.")

    embedder_name = args.embedder or retrieval_cfg.get("embedder", "bge-m3")
    k_values = [args.k] if args.k else retrieval_cfg.get("k_values", [5])
    oracle_k = args.oracle_k or retrieval_cfg.get("oracle_k", 200)
    arms = args.arms or cfg.get("arms", ["no_retrieval", "relevant", "irrelevant", "oracle"])
    models = [args.model] if args.model else cfg.get("models", [])

    retriever: DenseRetriever | None = None
    # NB: "oracle" belongs here. Omitting it meant `--arms oracle` built no
    # retriever, and the oracle branch below — guarded on `and retriever` —
    # silently fell through to an empty context, collapsing the arm to
    # no_retrieval with no error. A full run masked it because it always
    # included "relevant".
    if any(a in ("relevant", "irrelevant", "oracle") for a in arms):
        print(f"Loading DenseRetriever ({embedder_name}) from GCS …")
        retriever = DenseRetriever(
            embedder=embedder_name,
            bucket=bucket,
            gcs_project=gcs_project,
        )
        print(f"  {len(retriever.passages)} passages indexed.")

        # Check cache coverage against the queries this run will actually
        # issue, before spending any API budget. A stale or missing cache is
        # otherwise invisible until the encoder loads mid-run.
        planned = [
            build_retrieval_query(c.vignette, q.text)
            for c in cases for q in c.questions
        ]
        cov = retriever.cache_coverage(planned)
        print(f"  query cache: {retriever.query_cache_size} entries, "
              f"{cov:.0%} coverage of this run's {len(planned)} queries")
        if cov < 0.9:
            print(
                f"  WARNING: {1 - cov:.0%} of queries are not cached, so the query "
                f"encoder will load (~2.2GB) and may be OOM-killed on a memory-"
                f"constrained machine. Regenerate with:\n"
                f"    python scripts/precompute_query_embeddings.py --embedder {embedder_name}"
            )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    costlog_path = out_dir / f"costlog_{run_timestamp}.jsonl"

    # Partial writes from an interrupted run. write_run() renames atomically, so
    # a leftover ".json.tmp" is debris rather than data.
    stray = list(out_dir.glob("*.json.tmp"))
    for f in stray:
        f.unlink()
    if stray:
        print(f"Cleared {len(stray)} partial write(s) from an interrupted run.")

    cost_acc = CostAccumulator()
    n_written = 0
    n_skipped = 0
    n_repaired = 0

    with costlog_path.open("a") as costlog_file:
        for model_spec in models:
            client = get_client(model_spec)
            for case in cases:
                for question in case.questions:
                    for arm in arms:
                        if arm == "no_retrieval":
                            embedder_k_combos = [(None, None)]
                        elif arm == "oracle":
                            embedder_k_combos = [(embedder_name, oracle_k)]
                        else:
                            embedder_k_combos = [(embedder_name, k) for k in k_values]

                        for embedder, k in embedder_k_combos:
                            fpath = out_dir / run_filename(
                                case.id, question.id, arm, client.name, embedder, k
                            )
                            # Parseability, not just existence: a record left
                            # truncated by an interrupted write would otherwise
                            # be skipped forever. Corrupt ones are removed here
                            # and regenerated by this run.
                            if is_complete_run(fpath):
                                n_skipped += 1
                                continue
                            if fpath.exists():
                                fpath.unlink()
                                n_repaired += 1

                            # The retrieval query includes the case vignette:
                            # AMEGA's first questions per case are generic
                            # templates naming no condition, so question text
                            # alone retrieves boilerplate. See
                            # build_retrieval_query() for the measured effect.
                            rq = build_retrieval_query(case.vignette, question.text)

                            passages = []
                            retriever_label = None
                            # Every arm but no_retrieval needs a retriever. Fail
                            # loudly: an arm that quietly produces an empty
                            # context is indistinguishable from no_retrieval in
                            # the output, so the design collapses without error.
                            if arm != "no_retrieval" and retriever is None:
                                raise RuntimeError(
                                    f"Arm {arm!r} requires a retriever but none was built. "
                                    f"An empty context would silently make this arm identical "
                                    f"to no_retrieval."
                                )
                            if arm == "no_retrieval":
                                passages = []
                            elif arm == "relevant" and retriever:
                                passages = retriever.retrieve(rq, k=k)
                                retriever_label = type(retriever).__name__
                            elif arm == "irrelevant" and retriever:
                                case_pdf = case_to_pdf(case.id)
                                passages = retriever.retrieve_for_pdf(
                                    rq, k, exclude_pdf=case_pdf
                                )
                                retriever_label = "distractor"
                            elif arm == "oracle" and retriever:
                                # Deliberately a much larger budget than the relevant/
                                # irrelevant arms' k_values: oracle should approximate
                                # "broad access to the correct guideline," not perform
                                # the same fine-grained top-k search.
                                #
                                # oracle_document() returns the guideline in DOCUMENT
                                # order, and the whole document when it fits the
                                # budget. Plain top-k here delivered a 53%-inverted
                                # shuffle covering 52% of each document's span — that
                                # is not "the model has the guideline".
                                case_pdf = case_to_pdf(case.id)
                                passages = retriever.oracle_document(
                                    rq, max_chunks=oracle_k, pdf=case_pdf
                                )
                                retriever_label = "oracle"

                            user_prompt = _build_user_prompt(case, question, passages)

                            try:
                                resp = client.complete(SYSTEM_PROMPT, user_prompt)
                            except Exception as e:
                                print(
                                    f"ERROR model={client.name} arm={arm} "
                                    f"case={case.id} q={question.id}: {e}"
                                )
                                time.sleep(1.0)
                                continue

                            try:
                                cost = cost_acc.add(client.name, resp.prompt_tokens, resp.completion_tokens)
                            except ValueError:
                                cost = 0.0
                            resp = resp.model_copy(update={"cost_usd": cost})

                            ctx = RetrievedContext(
                                arm=arm, passages=passages, retriever=retriever_label,
                                embedder=embedder, k=k,
                            )
                            record = RunRecord(
                                case_id=case.id,
                                question_id=question.id,
                                arm=arm,
                                model=client.name,
                                context=ctx,
                                response=resp,
                                timestamp=datetime.now(timezone.utc).isoformat(),
                            )
                            write_run(record, out_dir)
                            n_written += 1

                            costlog_file.write(json.dumps({
                                "run_id": record.run_id,
                                "timestamp": record.timestamp,
                                "case_id": case.id,
                                "question_id": question.id,
                                "model": client.name,
                                "arm": arm,
                                "embedder": embedder,
                                "k": k,
                                "prompt_tokens": resp.prompt_tokens,
                                "completion_tokens": resp.completion_tokens,
                                "cost_usd": cost,
                            }) + "\n")
                            costlog_file.flush()

                            print(
                                f"[{arm}] case={case.id} q={question.id} "
                                f"model={client.name} emb={embedder or '-'} k={k} "
                                f"| tok={resp.prompt_tokens}+{resp.completion_tokens} cost=${cost:.5f} "
                                f"total=${cost_acc.total_usd:.3f}"
                            )
                            time.sleep(0.5)

    msg = f"\nWrote {n_written} new run records ({n_skipped} already existed)"
    if n_repaired:
        msg += f", {n_repaired} corrupt record(s) regenerated"
    print(msg + f" → {out_dir}")
    print(f"Cost summary: {json.dumps(cost_acc.summary(), indent=2)}")
    if retriever is not None:
        st = retriever.cache_stats
        print(f"Query cache: {st['hits']} hits / {st['misses']} misses "
              f"({st['hit_rate']:.0%}) | encoder loaded: {retriever.model_is_loaded}")

    if gcs_cfg and n_written:
        prefix = cfg.get("output", {}).get("gcs_results_prefix", "results")
        gcs = gcs_client(project=gcs_project)

        # Every run record, so colleagues can review the raw outputs — not just
        # the aggregate — without needing this laptop.
        run_prefix = f"{prefix}/runs/{run_timestamp}"
        n_up = upload_dir(gcs, bucket, out_dir, run_prefix, pattern="*.json")
        print(f"Uploaded {n_up} run records to gs://{bucket}/{run_prefix}/")

        blob_path = f"{prefix}/costlog/costlog_{run_timestamp}.jsonl"
        upload_gcs_bytes(gcs, bucket, blob_path, costlog_path.read_bytes(), "application/json")
        print(f"Cost log uploaded to gs://{bucket}/{blob_path}")

        # Snapshot the exact config this run used, so a result set is
        # self-describing (which models, arms, k values, case subset).
        upload_gcs_bytes(gcs, bucket, f"{run_prefix}/_config_used.yaml",
                         Path(args.config).read_bytes(), "text/yaml")
        print(f"Config snapshot -> gs://{bucket}/{run_prefix}/_config_used.yaml")


if __name__ == "__main__":
    main()

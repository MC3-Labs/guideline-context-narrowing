"""Typer CLI exposing build-index / run-arm / grade entrypoints."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import typer

from .arms import read_run, run_question, write_run
from .data import load_cases, load_passages
from .eval import (
    aggregate_by_arm,
    flagged_incorrect,
    grade_filename,
    grade_run_with_retry,
    graders_present,
    grading_prompt_variant,
    is_complete_grade,
    is_quota_error,
    load_grades,
    sample_pass_verdicts,
    write_grade,
)
from .models import get_client
from .retrieval.bm25 import BM25Retriever
from .schemas import Arm, Grade


app = typer.Typer(add_completion=False, help="Clinical KB Grounding CLI")


@app.command("build-index")
def build_index(
    corpus: Path = typer.Option(..., help="Path to JSONL of Passage objects."),
    out: Path = typer.Option(..., help="Where to write the pickled retriever."),
) -> None:
    """Build a BM25 index over a guideline corpus."""
    passages = load_passages(corpus)
    retriever = BM25Retriever()
    retriever.index(passages)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        pickle.dump({"retriever": retriever, "passages": passages}, f)
    typer.echo(f"Indexed {len(passages)} passages -> {out}")


@app.command("run-arm")
def run_arm(
    arm: Arm = typer.Option(..., help="Which arm to run."),
    model: str = typer.Option(..., help="provider:model, e.g. openai:gpt-4.1"),
    cases: Path = typer.Option(..., help="AMEGA cases JSON."),
    corpus: Path = typer.Option(..., help="Passages JSONL (needed for distractor/oracle)."),
    index: Path | None = typer.Option(None, help="Pickled BM25 index (for arm=relevant)."),
    k: int = typer.Option(5, help="Top-k passages to retrieve."),
    out_dir: Path = typer.Option(Path("results/runs"), help="Where to write run records."),
) -> None:
    cases_list = load_cases(cases)
    passages = load_passages(corpus)
    retriever = None
    if arm == "relevant":
        if index is None:
            raise typer.BadParameter("--index is required for arm=relevant")
        with index.open("rb") as f:
            retriever = pickle.load(f)["retriever"]
    client = get_client(model)

    n = 0
    for case in cases_list:
        for q in case.questions:
            record = run_question(arm, case, q, client, passages, retriever=retriever, k=k)
            write_run(record, out_dir)
            n += 1
    typer.echo(f"Wrote {n} run records to {out_dir}")


@app.command("grade")
def grade(
    runs_dir: Path = typer.Option(..., help="Directory of *.json run records."),
    cases: Path = typer.Option(..., help="AMEGA cases JSON (for rubric + question text)."),
    grader_model: str = typer.Option("anthropic:claude-opus-5", help="provider:model for the grader."),
    out_dir: Path = typer.Option(Path("results/grades"), help="Where to write *.grade.json."),
    gcs_bucket: str = typer.Option("your-gcs-bucket", help="GCS bucket to mirror grades into."),
    gcs_prefix: str = typer.Option("llm_w_wo_kb/results", help="GCS prefix for results."),
    gcs_project: str = typer.Option("your-gcp-project", help="GCS billing project."),
    upload: bool = typer.Option(True, help="Mirror grades to GCS so colleagues can review them."),
    workers: int = typer.Option(
        8, help="Concurrent grading calls. Grading is I/O-bound; 1 restores serial behaviour."
    ),
    resume: bool = typer.Option(
        True, help="Skip runs that already have a valid grade from this grader model."
    ),
    include_case: bool = typer.Option(
        False,
        help="Include the patient vignette in the grading prompt. Required for the gold-evidence follow-up.",
    ),
    penalty_aware: bool = typer.Option(
        False,
        help="Apply explicit AMEGA negative-weight penalty instructions and scoring.",
    ),
    sample: int = typer.Option(
        None,
        help="Grade only a stratified random sample of this many runs, balanced across "
             "arm x candidate model. For a second judge used to measure judge bias "
             "without paying to grade the whole corpus twice.",
    ),
    sample_seed: int = typer.Option(0, help="Seed for --sample. Same seed = same sample."),
    quota_circuit_breaker: int = typer.Option(
        10,
        help="Stop the pass after this many consecutive quota/rate refusals. They are "
             "an account-level condition, so continuing just burns the work list.",
    ),
) -> None:
    import random
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from datetime import datetime, timezone
    from threading import Lock

    cases_list = load_cases(cases)
    rubric_by_qid = {q.id: [r.model_dump() for r in q.rubric] for c in cases_list for q in c.questions}
    qtext_by_qid = {q.id: q.text for c in cases_list for q in c.questions}
    vignette_by_qid = {q.id: c.vignette for c in cases_list for q in c.questions}
    grader = get_client(grader_model)
    out_dir.mkdir(parents=True, exist_ok=True)
    grader_prompt_variant = grading_prompt_variant(
        include_case=include_case, penalty_aware=penalty_aware
    )

    # Resolve the whole work list up front so resume/skip decisions are made
    # once, and the progress denominator is real rather than discovered.
    eligible: list[tuple[Path, object]] = []
    skipped_unreadable: list[str] = []
    for fp in sorted(runs_dir.glob("*.json")):
        # Never let one bad record abort a grading pass that costs real money.
        run = read_run(fp)
        if run is None:
            skipped_unreadable.append(fp.name)
            continue
        if run.question_id not in rubric_by_qid:
            continue
        eligible.append(
            (
                out_dir / grade_filename(fp.stem, grader.name, grader_prompt_variant),
                run,
            )
        )

    # Sample BEFORE the resume filter, so the sampled set is a function of
    # (seed, corpus) alone. Sampling the un-graded remainder instead would make
    # a resumed run pick a different sample than the run it is resuming.
    if sample is not None and sample < len(eligible):
        strata: dict[tuple[str, str], list] = defaultdict(list)
        for item in eligible:
            strata[(item[1].arm, item[1].model)].append(item)
        rng = random.Random(sample_seed)
        per = sample // len(strata)
        picked = []
        for key in sorted(strata):
            cell = sorted(strata[key], key=lambda it: it[0].name)
            rng.shuffle(cell)
            picked.extend(cell[:per])
        eligible = picked
        typer.echo(
            f"Stratified sample: {len(eligible)} runs, {per} per cell "
            f"across {len(strata)} arm x model cells (seed={sample_seed})"
        )

    todo: list[tuple[Path, object]] = []
    n_resumed = 0
    for dest, run in eligible:
        expected_ids = {item["id"] for item in rubric_by_qid[run.question_id]}
        if resume and is_complete_grade(
            dest,
            expected_item_ids=expected_ids,
            grader_prompt_variant=grader_prompt_variant,
            scoring_variant=("amega_penalty_v1" if penalty_aware else None),
        ):
            n_resumed += 1
            continue
        if dest.exists():
            dest.unlink()  # truncated or unparseable — regrade it
        todo.append((dest, run))

    typer.echo(
        f"Grading {len(todo)} runs with {grader.name} "
        f"({workers} workers, {n_resumed} already graded)"
    )

    n = 0
    failures: list[tuple[str, str]] = []
    lock = Lock()
    consecutive_quota = 0
    tripped = False

    def _one(dest: Path, run) -> None:
        g = grade_run_with_retry(
            run,
            qtext_by_qid[run.question_id],
            rubric_by_qid[run.question_id],
            grader,
            case_vignette=vignette_by_qid[run.question_id] if include_case else None,
            grader_prompt_variant=grader_prompt_variant,
            penalty_aware=penalty_aware,
        )
        write_grade(g, dest)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_one, dest, run): (dest, run) for dest, run in todo}
        for fut in as_completed(futures):
            dest, run = futures[fut]
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001
                # One bad grader response must not cost the other N-1 results.
                with lock:
                    failures.append((dest.name, f"{type(e).__name__}: {e}"))
                    if is_quota_error(e):
                        consecutive_quota += 1
                        # A quota refusal is an account-level condition, not a
                        # property of these records. Marching the rest of the
                        # work list through it turns one cause into N confusing
                        # per-record failures and forfeits the chance to resume
                        # cleanly once it clears.
                        if consecutive_quota >= quota_circuit_breaker and not tripped:
                            tripped = True
                            typer.echo(
                                f"\nSTOPPING: {consecutive_quota} consecutive quota "
                                f"refusals from {grader.name}. This is an account-level "
                                f"limit, not a problem with these records.\n"
                                f"  {failures[-1][1][:160]}\n"
                                f"  {n} graded this pass. Re-run the same command once "
                                f"it clears — resume grades only what is missing."
                            )
                            for f2 in futures:
                                f2.cancel()
                    else:
                        consecutive_quota = 0
                continue
            with lock:
                consecutive_quota = 0
                n += 1
                if n % 100 == 0:
                    typer.echo(f"  {n}/{len(todo)} graded")

    typer.echo(f"Graded {n} runs -> {out_dir}")
    if skipped_unreadable:
        typer.echo(
            f"WARNING: skipped {len(skipped_unreadable)} unreadable run record(s): "
            f"{', '.join(skipped_unreadable[:5])}"
            f"{' …' if len(skipped_unreadable) > 5 else ''}\n"
            f"  Re-run scripts/run_full_amega.py to regenerate them, then grade again."
        )
    if failures:
        typer.echo(
            f"WARNING: {len(failures)} run(s) failed grading after retries and were "
            f"left ungraded:"
        )
        for name, err in failures[:5]:
            typer.echo(f"  {name}: {err[:120]}")
        if len(failures) > 5:
            typer.echo(f"  … and {len(failures) - 5} more")
        typer.echo("  Re-run the same command to retry only these (resume skips the rest).")

    if upload and n:
        from .storage import gcs_client, upload_dir

        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest = f"{gcs_prefix}/grades/{ts}"
        gcs = gcs_client(project=gcs_project)
        n_up = upload_dir(gcs, gcs_bucket, out_dir, dest, pattern="*.grade.json")
        typer.echo(f"Uploaded {n_up} grade files to gs://{gcs_bucket}/{dest}/")


@app.command("summarize")
def summarize(
    grades_dir: Path = typer.Option(..., help="Directory of *.grade.json files."),
    grader: str = typer.Option(
        None, help="Judge model to summarize. Required when more than one judge has graded."
    ),
) -> None:
    present = graders_present(grades_dir)
    if grader is None and len(present) > 1:
        raise typer.BadParameter(
            f"{len(present)} judges have graded this directory ({', '.join(present)}). "
            f"Aggregating across them would count each answer once per judge. "
            f"Pass --grader to pick one."
        )
    grades: list[Grade] = load_grades(grades_dir, grader=grader)
    summary = aggregate_by_arm(grades)
    typer.echo(json.dumps(
        {"grader": grader or (present[0] if present else None), "by_arm": summary},
        indent=2,
    ))


@app.command("export-review-packet")
def export_review_packet(
    grades_dir: Path = typer.Option(..., help="Directory of *.grade.json files from `grade`."),
    cases: Path = typer.Option(..., help="AMEGA cases JSON (for vignette/question text)."),
    out_dir: Path = typer.Option(
        Path("results/clinician_review"), help="Where to write the blinded packet + private key."
    ),
    sample_rate: float = typer.Option(
        0.05, help="Fraction of the judge's full-credit (pass) verdicts to also send for validation."
    ),
    seed: int = typer.Option(0, help="Seed for pass-verdict sampling and review_id assignment order."),
    gcs_bucket: str = typer.Option("your-gcs-bucket", help="GCS bucket to upload the packet into."),
    gcs_prefix: str = typer.Option("llm_w_wo_kb/results", help="GCS prefix for shareable results."),
    gcs_key_prefix: str = typer.Option(
        "llm_w_wo_kb/private/review_keys",
        help="SEPARATE GCS prefix for review_key.csv, so the deblinding map can carry "
             "different access control from the packet clinicians see.",
    ),
    gcs_project: str = typer.Option("your-gcp-project", help="GCS billing project."),
    upload: bool = typer.Option(True, help="Upload packet to GCS for sharing."),
) -> None:
    """Export a blinded clinician-review packet with two kinds of rows:

      flagged_incorrect     — every criterion the judge marked less than
                               fully correct. The clinician's job: is this
                               really wrong, or is the model actually right
                               (e.g. guideline changed since AMEGA's rubric
                               was written) / did the judge misread it?
      pass_validation_sample — a random sample of the judge's full-credit
                               verdicts, to measure how often the judge
                               over-credits a wrong answer (a "pass" is
                               otherwise never double-checked).

    Writes:
      out_dir/manifest.csv     — one row per reviewed criterion
      out_dir/packets/<id>.md  — full case/question/response context, blinded
      out_dir/review_key.csv   — PRIVATE: review_id -> run/model/arm/k mapping
    """
    import csv
    import random

    grades = load_grades(grades_dir)
    cases_list = load_cases(cases)
    q_by_id = {q.id: (c, q) for c in cases_list for q in c.questions}

    incorrect_by_run: dict[str, list] = {}
    for g in grades:
        items = flagged_incorrect(g)
        if items:
            incorrect_by_run[g.run.run_id] = items

    sampled = sample_pass_verdicts(grades, rate=sample_rate, seed=seed)
    pass_sample_by_run: dict[str, list] = {}
    for g, rg in sampled:
        pass_sample_by_run.setdefault(g.run.run_id, []).append(rg)

    grades_by_run = {g.run.run_id: g for g in grades}
    reviewed_run_ids = list(set(incorrect_by_run) | set(pass_sample_by_run))

    if not reviewed_run_ids:
        typer.echo("Nothing flagged and nothing sampled — no runs to export.")
        return

    # Shuffle so review_id order can't be reverse-engineered from any
    # natural ordering (e.g. alphabetical by model) in grades_dir.
    random.Random(seed).shuffle(reviewed_run_ids)

    out_dir.mkdir(parents=True, exist_ok=True)
    packets_dir = out_dir / "packets"
    packets_dir.mkdir(exist_ok=True)

    manifest_rows = []
    key_rows = []

    for i, run_id in enumerate(reviewed_run_ids, start=1):
        review_id = f"REVIEW-{i:04d}"
        grade = grades_by_run[run_id]
        run = grade.run
        case, question = q_by_id[run.question_id]
        rubric_by_id = {r.id: r for r in question.rubric}

        packet_lines = [
            f"# {review_id}",
            "",
            f"**Specialty:** {case.specialty}",
            "",
            "## Case",
            case.vignette,
            "",
            "## Question",
            question.text,
            "",
            "## Response",
            run.response.answer,
        ]
        (packets_dir / f"{review_id}.md").write_text("\n".join(packet_lines))

        for rg in incorrect_by_run.get(run_id, []):
            item = rubric_by_id.get(rg.item_id)
            manifest_rows.append({
                "review_id": review_id,
                "criterion_id": rg.item_id,
                "criterion_description": item.description if item else "",
                "review_reason": "flagged_incorrect",
                "judge_score": rg.score,
                "judge_rationale": rg.rationale,
                "judge_tags": "; ".join(rg.tags),
                "is_actual_error": "",       # clinician fills in: yes / no
                "reason_if_not_error": "",   # e.g. guideline_updated / valid_alternative / judge_misread
                "severity_if_error": "",     # e.g. minor / moderate / severe
                "judge_pass_correct": "",
                "notes": "",
            })

        for rg in pass_sample_by_run.get(run_id, []):
            item = rubric_by_id.get(rg.item_id)
            manifest_rows.append({
                "review_id": review_id,
                "criterion_id": rg.item_id,
                "criterion_description": item.description if item else "",
                "review_reason": "pass_validation_sample",
                "judge_score": rg.score,
                "judge_rationale": rg.rationale,
                "judge_tags": "; ".join(rg.tags),
                "is_actual_error": "",
                "reason_if_not_error": "",
                "severity_if_error": "",
                "judge_pass_correct": "",     # clinician fills in: yes / no — did the judge correctly pass this?
                "notes": "",
            })

        key_rows.append({
            "review_id": review_id,
            "run_id": run.run_id,
            "case_id": run.case_id,
            "question_id": run.question_id,
            "model": run.model,
            "arm": run.arm,
            "embedder": run.context.embedder or "",
            "k": run.context.k if run.context.k is not None else "",
            "retriever": run.context.retriever or "",
            "grader": grade.grader,
        })

    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    key_path = out_dir / "review_key.csv"
    with key_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(key_rows[0].keys()))
        writer.writeheader()
        writer.writerows(key_rows)

    n_incorrect = sum(len(v) for v in incorrect_by_run.values())
    n_sampled = len(sampled)
    typer.echo(
        f"Exported {len(reviewed_run_ids)} responses for review "
        f"({n_incorrect} flagged-incorrect + {n_sampled} pass-validation-sample rows) -> {out_dir}\n"
        f"  manifest.csv and packets/ are safe to share with clinicians (blinded).\n"
        f"  review_key.csv is PRIVATE — do not share, do not commit."
    )

    if upload:
        from datetime import datetime, timezone

        from .storage import gcs_client, upload_dir, upload_gcs_bytes

        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        gcs = gcs_client(project=gcs_project)

        # Blinded packet — the thing clinicians get.
        dest = f"{gcs_prefix}/clinician_review/{ts}"
        upload_gcs_bytes(gcs, gcs_bucket, f"{dest}/manifest.csv",
                         manifest_path.read_bytes(), "text/csv")
        n_pk = upload_dir(gcs, gcs_bucket, packets_dir, f"{dest}/packets", pattern="*.md")
        typer.echo(f"\nBlinded packet -> gs://{gcs_bucket}/{dest}/  (manifest.csv + {n_pk} packets)")

        # Deblinding key — deliberately a DIFFERENT top-level prefix so it can be
        # locked down separately from the packet reviewers are given.
        key_dest = f"{gcs_key_prefix}/{ts}/review_key.csv"
        upload_gcs_bytes(gcs, gcs_bucket, key_dest, key_path.read_bytes(), "text/csv")
        typer.echo(f"Deblinding key -> gs://{gcs_bucket}/{key_dest}  (do NOT share this prefix)")


@app.command("sync-results")
def sync_results(
    local_dir: Path = typer.Option(Path("results"), help="Local directory to mirror."),
    gcs_bucket: str = typer.Option("your-gcs-bucket", help="Destination bucket."),
    gcs_prefix: str = typer.Option("llm_w_wo_kb/results", help="Destination prefix."),
    gcs_project: str = typer.Option("your-gcp-project", help="GCS billing project."),
    label: str = typer.Option("", help="Optional subfolder label, e.g. a run name or date."),
) -> None:
    """Mirror a local results tree to GCS so colleagues can review it.

    Skips results/clinician_review/ — that directory holds review_key.csv, the
    deblinding map, which `export-review-packet` uploads to a separate
    access-controlled prefix. Sync it here and you would place the key next to
    the blinded packet, defeating the blinding.
    """
    from .storage import gcs_client, upload_dir

    if not local_dir.exists():
        raise typer.BadParameter(f"{local_dir} does not exist.")

    gcs = gcs_client(project=gcs_project)
    dest = f"{gcs_prefix}/{label}".rstrip("/") if label else gcs_prefix
    total = 0
    for sub in sorted(p for p in local_dir.iterdir() if p.is_dir()):
        if sub.name == "clinician_review":
            typer.echo(f"  skipping {sub}/ (contains the deblinding key; "
                       f"use export-review-packet to publish it safely)")
            continue
        n = upload_dir(gcs, gcs_bucket, sub, f"{dest}/{sub.name}")
        typer.echo(f"  {sub} -> gs://{gcs_bucket}/{dest}/{sub.name}/  ({n} files)")
        total += n
    typer.echo(f"Synced {total} files to gs://{gcs_bucket}/{dest}/")


if __name__ == "__main__":
    app()

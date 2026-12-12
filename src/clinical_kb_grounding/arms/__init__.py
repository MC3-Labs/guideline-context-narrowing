"""Arm runners: build context, prompt the LLM, persist `RunRecord`s."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from ..models import LLMClient
from ..retrieval.base import Retriever
from ..retrieval.selectors import distractor_context, oracle_context
from ..schemas import (
    Arm,
    Case,
    ModelResponse,
    Passage,
    Question,
    RetrievedContext,
    RunRecord,
)


SYSTEM_PROMPT = (
    "You are a careful clinical decision-support assistant. "
    "Answer the question about the case using the most current guideline-based "
    "management. If reference passages are provided, you may use them, but only "
    "if they are clinically relevant; ignore irrelevant passages. "
    "When you rely on a passage, cite it by its bracketed id, e.g. [P3]. "
    "Be specific about thresholds, doses, and next steps."
)


def _format_passages(passages: list[Passage]) -> str:
    if not passages:
        return "(no reference passages provided)"
    lines = []
    for i, p in enumerate(passages, 1):
        header = f"[P{i}] ({p.source}"
        if p.section:
            header += f" — {p.section}"
        if p.year:
            header += f", {p.year}"
        header += ")"
        lines.append(f"{header}\n{p.text}")
    return "\n\n".join(lines)


def _build_user_prompt(case: Case, question: Question, passages: list[Passage]) -> str:
    return (
        f"# Case\n{case.vignette}\n\n"
        f"# Reference passages\n{_format_passages(passages)}\n\n"
        f"# Question\n{question.text}\n\n"
        "Respond with: (1) the recommended management, (2) the key reasoning, "
        "(3) any passage ids you relied on."
    )


def _build_user_prompt_sandwiched(
    case: Case, question: Question, passages: list[Passage]
) -> str:
    """Question stated before AND after the passages.

    Ablation for the leading competing explanation of the context-addition
    penalty: in the full_source arm the question sits ~100K tokens after the
    vignette, so the model reads the case, then an entire guideline, then a
    question referring to a case it saw long ago. If that distance is what
    costs the score, restoring adjacency should recover it.

    Stating the question twice, rather than only moving it, deliberately
    confounds position with repetition. That is the intervention a practitioner
    would actually deploy — nobody ships a prompt that mentions the question
    once and hopes the model remembers where it was. The stricter
    position-only variant is a follow-up if this one moves the needle.

    Everything else is byte-identical to `_build_user_prompt`, so the paired
    contrast isolates the change.
    """
    return (
        f"# Case\n{case.vignette}\n\n"
        f"# Question\n{question.text}\n\n"
        f"# Reference passages\n{_format_passages(passages)}\n\n"
        f"# Question (repeated)\n{question.text}\n\n"
        "Respond with: (1) the recommended management, (2) the key reasoning, "
        "(3) any passage ids you relied on."
    )


def _build_evidence_user_prompt(
    case: Case, question: Question, passages: list[Passage]
) -> str:
    """Evidence-factorial prompt with the case and question adjacent at the end."""
    return (
        f"# Reference passages\n{_format_passages(passages)}\n\n"
        f"# Case\n{case.vignette}\n\n"
        f"# Question\n{question.text}\n\n"
        "Respond with: (1) the recommended management, (2) the key reasoning, "
        "(3) any passage ids you relied on."
    )


def _select_context(
    arm: Arm,
    question: Question,
    corpus: list[Passage],
    retriever: Retriever | None,
    k: int,
) -> RetrievedContext:
    if arm == "no_retrieval":
        return RetrievedContext(arm=arm, passages=[], retriever=None)
    if arm == "relevant":
        if retriever is None:
            raise ValueError("Arm 'relevant' requires a retriever.")
        passages = retriever.retrieve(question.text, k=k)
        return RetrievedContext(arm=arm, passages=passages, retriever=type(retriever).__name__, k=k)
    if arm == "irrelevant":
        passages = distractor_context(question, corpus, k=k)
        return RetrievedContext(arm=arm, passages=passages, retriever="distractor", k=k)
    if arm == "oracle":
        passages = oracle_context(question, corpus)
        return RetrievedContext(arm=arm, passages=passages, retriever="oracle", k=len(passages))
    raise ValueError(f"Unknown arm: {arm}")


def run_question(
    arm: Arm,
    case: Case,
    question: Question,
    client: LLMClient,
    corpus: list[Passage],
    retriever: Retriever | None = None,
    k: int = 5,
) -> RunRecord:
    ctx = _select_context(arm, question, corpus, retriever, k)
    user = _build_user_prompt(case, question, ctx.passages)
    response: ModelResponse = client.complete(SYSTEM_PROMPT, user)
    return RunRecord(
        case_id=case.id,
        question_id=question.id,
        arm=arm,
        model=client.name,
        context=ctx,
        response=response,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


def run_evidence_question(
    arm: Arm,
    case: Case,
    question: Question,
    client: LLMClient,
    passages: list[Passage],
    evidence_item_ids: list[str],
    experiment_id: str,
    experiment_design_sha256: str,
    replicate: int,
) -> RunRecord:
    """Run one cell of the compact gold-evidence factorial."""
    if arm not in {
        "no_retrieval",
        "gold_evidence",
        "matched_distractor",
        "gold_plus_distractor",
    }:
        raise ValueError(f"Unsupported evidence-factorial arm: {arm}")
    if arm == "no_retrieval" and passages:
        raise ValueError("no_retrieval must not receive reference passages")
    if arm != "no_retrieval" and not passages:
        raise ValueError(f"{arm} requires a non-empty reference context")
    user = _build_evidence_user_prompt(case, question, passages)
    response = client.complete(SYSTEM_PROMPT, user)
    retriever = {
        "no_retrieval": None,
        "gold_evidence": "adjudicated_gold",
        "matched_distractor": "adjudicated_distractor",
        "gold_plus_distractor": "adjudicated_gold_plus_distractor",
    }[arm]
    return RunRecord(
        case_id=case.id,
        question_id=question.id,
        arm=arm,
        model=client.name,
        context=RetrievedContext(
            arm=arm,
            passages=passages,
            retriever=retriever,
            k=len(passages),
            evidence_item_ids=evidence_item_ids,
        ),
        response=response,
        replicate=replicate,
        timestamp=datetime.now(timezone.utc).isoformat(),
        experiment_id=experiment_id,
        experiment_design_sha256=experiment_design_sha256,
        prompt_variant="evidence_first_case_question_last_v1",
    )


def run_filename(
    case_id: str, question_id: str, arm: str, model: str,
    embedder: str | None = None, k: int | None = None,
    replicate: int | None = None,
) -> str:
    """Deterministic, human-legible filename for one trial. Includes
    embedder/k and optional replicate so sweeps over the same
    (case, question, arm, model) never collide. Callers can compute this before
    making the API call (e.g. to check resumability) without needing a full
    RunRecord."""
    embedder = embedder or "none"
    k = k if k is not None else -1
    replicate_suffix = f"__rep{replicate}" if replicate is not None else ""
    return (
        f"{case_id}__{question_id}__{arm}__{model.replace('/', '_')}__"
        f"{embedder}__k{k}{replicate_suffix}.json"
    )


def read_run(path: str | Path) -> RunRecord | None:
    """Load a run record, or None if it is missing, unreadable, or unparseable."""
    try:
        return RunRecord.model_validate_json(Path(path).read_text())
    except Exception:
        return None


def is_complete_run(path: str | Path) -> bool:
    """Whether `path` holds a usable run record.

    The resume check must test parseability, not just existence. A record
    truncated by an interrupted write still satisfies .exists(), so an
    existence-only check would skip that trial on every future run and leave
    the corruption to surface later in `ckbg grade`. Records written before
    write_run() became atomic are the realistic source of these.
    """
    return read_run(path) is not None


def write_run(record: RunRecord, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = run_filename(
        record.case_id, record.question_id, record.arm, record.model,
        record.context.embedder, record.context.k, record.replicate,
    )
    path = out_dir / fname
    # Atomic: write to a temp file, then rename. A plain write_text() truncates
    # in place, so a crash mid-write leaves a file that still satisfies the
    # resume check (.exists()) and is therefore skipped forever — the corruption
    # only surfaces later when `ckbg grade` fails to parse it. The ".json.tmp"
    # suffix keeps partials out of the "*.json" globs used to load records.
    tmp = out_dir / (fname + ".tmp")
    tmp.write_text(record.model_dump_json(indent=2))
    os.replace(tmp, path)
    return path

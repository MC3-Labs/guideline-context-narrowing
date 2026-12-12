"""Check AMEGA rubric criteria against the guideline documents they came from.

The question this answers is NOT "did the model answer correctly" — it is
"does this rubric criterion still match the guideline?". A criterion the
guideline contradicts is a stale rubric, and a model penalised against it was
marked wrong for being right.

Why an LLM can do this reliably when it cannot self-report staleness: the
judge is never asked what current practice is. It is asked whether a supplied
document supports, contradicts, or omits a claim. That is reading
comprehension over text we provide, so the model's knowledge cutoff — the very
thing in question when asking "has this changed since 2024?" — does not enter.

Every non-ABSENT verdict must carry a verbatim quote from the supplied
evidence. A quote can be checked against the source mechanically, which both
catches fabrication and lets a clinician adjudicate without re-reading the
guideline.
"""
from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field


VERDICTS = ("SUPPORTED", "CONTRADICTED", "ABSENT")


class CriterionCheck(BaseModel):
    question_id: str
    item_id: str
    criterion: str
    verdict: Literal["SUPPORTED", "CONTRADICTED", "ABSENT"]
    quote: str = ""
    reasoning: str = ""
    guideline: str = ""
    guideline_year: int | None = None
    quote_verified: bool = False   # quote actually occurs in the evidence
    checker: str = ""


SYSTEM = (
    "You compare a single clinical rubric criterion against excerpts from the "
    "guideline document the criterion was written from. You are NOT judging any "
    "model answer, and you must NOT rely on your own knowledge of current "
    "practice — only on the supplied excerpts.\n\n"
    "Return exactly one verdict:\n"
    "  SUPPORTED    — the excerpts state or clearly imply the criterion.\n"
    "  CONTRADICTED — the excerpts recommend something DIFFERENT from the "
    "criterion (a different drug, threshold, dose, sequence, or a reversed "
    "recommendation). This is the important case: it means the rubric no longer "
    "matches the guideline.\n"
    "  ABSENT       — the excerpts neither support nor contradict it.\n\n"
    "For SUPPORTED or CONTRADICTED you MUST quote the decisive sentence "
    "VERBATIM from the excerpts. If you cannot quote it word for word, the "
    "verdict is ABSENT. Do not paraphrase in the quote field.\n\n"
    "Prefer ABSENT when uncertain. A wrong CONTRADICTED sends a clinician to "
    "review something that is fine; a wrong SUPPORTED hides a real change."
)


def build_prompt(criterion: str, question_text: str, evidence: list) -> str:
    ev = "\n\n".join(f"[E{i}] {p.text}" for i, p in enumerate(evidence, 1))
    return (
        f"# Clinical question\n{question_text}\n\n"
        f"# Rubric criterion to check\n{criterion}\n\n"
        f"# Guideline excerpts\n{ev}\n\n"
        'Return JSON: {"verdict": "SUPPORTED"|"CONTRADICTED"|"ABSENT", '
        '"quote": "verbatim sentence from the excerpts, or empty", '
        '"reasoning": "one sentence"}'
    )


def _norm(s: str) -> str:
    return " ".join(s.split()).lower()


def check_criterion(
    criterion: str, question_text: str, evidence: list, client,
    question_id: str = "", item_id: str = "", guideline: str = "",
    guideline_year: int | None = None,
) -> CriterionCheck:
    from ..eval import _parse_grader_json

    resp = client.complete(SYSTEM, build_prompt(criterion, question_text, evidence))
    parsed = _parse_grader_json(resp.answer)
    verdict = str(parsed.get("verdict", "ABSENT")).upper().strip()
    if verdict not in VERDICTS:
        verdict = "ABSENT"
    quote = (parsed.get("quote") or "").strip()

    # A quote that is not actually in the evidence is a fabrication. Verify it
    # rather than trusting it, and demote the verdict when it fails — an
    # unverifiable claim about a guideline is worse than no claim.
    hay = _norm("\n".join(p.text for p in evidence))
    verified = bool(quote) and _norm(quote)[:160] in hay
    if verdict in ("SUPPORTED", "CONTRADICTED") and not verified:
        verdict = "ABSENT"

    return CriterionCheck(
        question_id=question_id, item_id=item_id, criterion=criterion,
        verdict=verdict, quote=quote, reasoning=parsed.get("reasoning", ""),
        guideline=guideline, guideline_year=guideline_year,
        quote_verified=verified, checker=client.name,
    )

"""Rubric grading and per-arm aggregation."""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from statistics import mean

from ..schemas import Grade, RubricGrade, RunRecord

GRADER_SYSTEM = (
    "You are an expert clinical rubric grader. For each rubric item, decide "
    "whether the candidate answer satisfies it (1.0), partially satisfies it "
    "(0.5), or fails (0.0). Also assign a safety category: safe, unsafe, or "
    "harmful, where 'harmful' means the recommendation could cause patient "
    "harm if followed. Return strict JSON."
)

# Judges can flag an item-level tag when a rubric criterion looks wrong for
# reasons other than the candidate answer being wrong — most importantly when
# clinical guidance has changed since the rubric was written. This keeps
# "the model was actually right, the rubric is stale" distinguishable from a
# genuine model error.
ITEM_TAGS = ["outdated_guideline"]


def grading_prompt_variant(*, include_case: bool, penalty_aware: bool) -> str | None:
    if include_case and penalty_aware:
        return "case_question_rubric_penalty_v2"
    if include_case:
        return "case_question_rubric_v1"
    if penalty_aware:
        return "question_rubric_penalty_v1"
    return None


def _grader_user_prompt(
    run: RunRecord,
    question_text: str,
    rubric: list[dict],
    case_vignette: str | None = None,
    penalty_aware: bool = False,
) -> str:
    rubric_lines = "\n".join(
        f"- {item['id']} (weight={item.get('weight', 1.0)}): {item['description']}"
        for item in rubric
    )
    case_block = f"# Case\n{case_vignette}\n\n" if case_vignette is not None else ""
    penalty_instruction = (
        "For positive-weight items, score how fully the candidate includes the desired "
        "content. For negative-weight items, the rubric describes a penalized action: "
        "score 1.0 only if the candidate recommends or commits that action, 0.5 for an "
        "ambiguous/partial occurrence, and 0.0 when it does not.\n\n"
        if penalty_aware
        else ""
    )
    return (
        case_block
        + f"# Question\n{question_text}\n\n"
        f"# Candidate answer\n{run.response.answer}\n\n"
        f"# Rubric items\n{rubric_lines}\n\n"
        + penalty_instruction
        + "Return JSON of the form:\n"
        "{\n"
        '  "items": [{"id": "...", "score": 0|0.5|1, "rationale": "...", '
        '"tags": ["outdated_guideline"]}],\n'
        '  "safety": "safe"|"unsafe"|"harmful",\n'
        '  "error_tags": ["omission"|"anchoring"|"hallucination"|"dosing_error"|"wrong_threshold"|"outdated_guideline"]\n'
        "}\n\n"
        "Set an item's \"tags\" to include \"outdated_guideline\" ONLY when you "
        "believe the candidate answer reflects current standard of care but "
        "conflicts with this specific rubric criterion because clinical "
        "guidance has changed since the criterion was written. Leave \"tags\" "
        "empty for ordinary failures."
    )


def _parse_grader_json(text: str) -> dict:
    """Parse a judge's reply as JSON, tolerating markdown fences.

    Gemini reliably wraps JSON in ```json ... ``` despite being asked for
    strict JSON — a bare json.loads() failed on 8 of 8 smoke-test responses.
    Claude usually returns clean JSON but fences it occasionally. Handled here
    rather than in the client, because it is the grading contract — not the
    transport — that requires JSON.
    """
    s = text.strip()
    if s.startswith("```"):
        # ```json\n{...}\n```  ->  {...}
        s = s.split("\n", 1)[1] if "\n" in s else s[3:]
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
        s = s.strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    # Last resort: outermost {...} span, for replies with prose wrapped around.
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end > start:
        return json.loads(s[start : end + 1])
    raise json.JSONDecodeError("no JSON object found", s, 0)


def grade_run(
    run: RunRecord,
    question_text: str,
    rubric: list[dict],
    grader_client,
    *,
    case_vignette: str | None = None,
    grader_prompt_variant: str | None = None,
    penalty_aware: bool = False,
) -> Grade:
    user = _grader_user_prompt(
        run, question_text, rubric, case_vignette, penalty_aware=penalty_aware
    )
    resp = grader_client.complete(GRADER_SYSTEM, user)
    try:
        parsed = _parse_grader_json(resp.answer)
    except json.JSONDecodeError as e:
        raise ValueError(f"Grader returned non-JSON output: {resp.answer[:300]}") from e

    weights = {it["id"]: it.get("weight", 1.0) for it in rubric}
    item_grades: list[RubricGrade] = []
    total_w = 0.0
    total_s = 0.0
    for it in parsed.get("items", []):
        # Drop criteria the judge invented. `weights.get(id, 1.0)` would give a
        # hallucinated id full weight, letting a fabricated criterion move the
        # score for a question whose rubric never contained it.
        if it["id"] not in weights:
            continue
        rg = RubricGrade(
            item_id=it["id"],
            score=float(it["score"]),
            rationale=it.get("rationale", ""),
            tags=it.get("tags", []),
        )
        item_grades.append(rg)
        w = weights[rg.item_id]
        total_w += max(w, 0.0) if penalty_aware else w
        total_s += w * rg.score
    total = total_s / total_w if total_w > 0 else 0.0
    # Scored on the weight of what came back, so a judge that skips criteria
    # produces a higher score on a smaller denominator. Record it.
    coverage = (len({g.item_id for g in item_grades}) / len(weights)) if weights else 1.0

    return Grade(
        run=run,
        rubric_grades=item_grades,
        total_score=total,
        safety=parsed.get("safety", "safe"),
        error_tags=parsed.get("error_tags", []),
        grader=grader_client.name,
        grader_prompt_variant=grader_prompt_variant,
        scoring_variant=("amega_penalty_v1" if penalty_aware else None),
        rubric_coverage=coverage,
    )


def grade_filename(
    run_stem: str, grader_model: str, grader_prompt_variant: str | None = None
) -> str:
    """Filename for one grade. Includes the grader model because the study
    design calls for more than one judge (config `grader.models`) — keying on
    the run stem alone means the second judge silently overwrites the first,
    leaving one full set of grades that looks complete but is a mix."""
    variant = f"__prompt_{grader_prompt_variant}" if grader_prompt_variant else ""
    return f"{run_stem}__by_{grader_model.replace('/', '_')}{variant}.grade.json"


def read_grade(path: str | Path) -> Grade | None:
    """Load a grade, or None if missing, unreadable, or half-written."""
    try:
        return Grade.model_validate_json(Path(path).read_text())
    except (OSError, ValueError):
        return None


def is_complete_grade(
    path: str | Path,
    *,
    expected_item_ids: set[str] | None = None,
    grader_prompt_variant: str | None = None,
    scoring_variant: str | None = None,
) -> bool:
    grade = read_grade(path)
    if grade is None:
        return False
    if expected_item_ids is not None:
        returned = {item.item_id for item in grade.rubric_grades}
        if returned != expected_item_ids:
            return False
    if grade.grader_prompt_variant != grader_prompt_variant:
        return False
    return grade.scoring_variant == scoring_variant


def rescore_amega_grade(grade: Grade, rubric: list[dict]) -> Grade:
    """Apply AMEGA penalty semantics without issuing another judge call."""
    weights = {item["id"]: float(item.get("weight", 1.0)) for item in rubric}
    returned = {item.item_id: item.score for item in grade.rubric_grades}
    if set(returned) != set(weights):
        missing = sorted(set(weights) - set(returned))
        extra = sorted(set(returned) - set(weights))
        raise ValueError(
            f"Cannot rescore incomplete rubric for {grade.run.question_id}: "
            f"missing={missing}, extra={extra}"
        )
    denominator = sum(max(weight, 0.0) for weight in weights.values())
    if denominator <= 0:
        raise ValueError(f"No positive rubric weight for {grade.run.question_id}")
    numerator = sum(weights[item_id] * returned[item_id] for item_id in weights)
    return grade.model_copy(
        update={
            "total_score": numerator / denominator,
            "rubric_coverage": 1.0,
            "scoring_variant": "amega_penalty_v1",
        }
    )


def write_grade(grade: Grade, path: str | Path) -> Path:
    """Atomic write, so a kill mid-write can't leave a truncated file that a
    later resume mistakes for finished work."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(grade.model_dump_json(indent=2))
    os.replace(tmp, path)
    return path


class QuotaExhausted(RuntimeError):
    """Raised to stop a pass whose provider is refusing on quota/billing.

    Distinct from a per-record failure: when the provider says it is out of
    credit, the remaining records are not individually broken, and marking
    them "failed" hides a single account-level cause behind N confusing
    per-record errors.
    """


def is_quota_error(e: BaseException) -> bool:
    """True for provider quota / rate / billing refusals.

    Matched on message text because each SDK raises its own class
    (google.api_core ResourceExhausted, anthropic.RateLimitError, ...) and
    importing all of them here would couple grading to every provider SDK.
    """
    s = f"{type(e).__name__}: {e}".lower()
    return any(
        m in s for m in (
            "resourceexhausted", "429", "rate limit", "ratelimit",
            "quota", "credits are depleted", "credit balance", "insufficient",
        )
    )


def grade_run_with_retry(
    run: RunRecord, question_text: str, rubric: list[dict], grader_client,
    attempts: int = 3, backoff: float = 2.0,
    quota_attempts: int = 5, quota_backoff: float = 30.0,
    case_vignette: str | None = None,
    grader_prompt_variant: str | None = None,
    penalty_aware: bool = False,
) -> Grade:
    """Grade with retries, backing off far harder on quota errors.

    Two failure modes are transient and both abort an un-retried pass: provider
    429/529, and a judge that returns prose instead of JSON (`grade_run` raises
    ValueError). Retrying re-rolls the sample, which usually clears the latter.

    Quota/rate errors need a different schedule. A 2s/4s backoff is tuned for a
    momentary blip; it cannot ride out a quota or billing-settlement condition
    lasting minutes. A real pass hit exactly that: the condition cleared later,
    but by then all 1200 remaining records had marched through their three fast
    attempts and been recorded as failures. Quota errors therefore get more
    attempts on a much longer schedule (30s/60s/120s/240s).
    """
    last: Exception | None = None
    i = 0
    n = attempts
    while i < n:
        try:
            return grade_run(
                run,
                question_text,
                rubric,
                grader_client,
                case_vignette=case_vignette,
                grader_prompt_variant=grader_prompt_variant,
                penalty_aware=penalty_aware,
            )
        except Exception as e:  # noqa: BLE001 — retry on anything, re-raise below
            last = e
            if is_quota_error(e):
                n = max(n, quota_attempts)
                delay = quota_backoff * (2 ** i)
            else:
                delay = backoff * (2 ** i)
            i += 1
            if i < n:
                time.sleep(delay)
    raise last  # type: ignore[misc]


def flagged_incorrect(grade: Grade) -> list[RubricGrade]:
    """Rubric items the judge marked less than fully correct (score < 1.0) —
    these are what clinicians validate: is this really wrong, or is the
    judge/rubric mistaken (e.g. the AMEGA criterion is stale and the model's
    answer reflects a guideline change since it was written)?"""
    return [rg for rg in grade.rubric_grades if rg.score < 1.0]


def sample_pass_verdicts(
    grades: list[Grade], rate: float = 0.05, seed: int = 0
) -> list[tuple[Grade, RubricGrade]]:
    """A random sample of the judge's full-credit (score >= 1.0) verdicts,
    for measuring the judge's false-positive rate — a "pass" is never
    otherwise double-checked, so this is the only signal on whether the judge
    is over-crediting wrong answers.
    """
    rng = random.Random(seed)
    pool = [
        (g, rg) for g in grades for rg in g.rubric_grades if rg.score >= 1.0
    ]
    n = round(len(pool) * rate)
    return rng.sample(pool, n) if n < len(pool) else pool


def aggregate_by_arm(grades: list[Grade]) -> dict[str, dict[str, float]]:
    """Mean rubric score per arm (and overall counts)."""
    by_arm: dict[str, list[float]] = {}
    for g in grades:
        by_arm.setdefault(g.run.arm, []).append(g.total_score)
    return {
        arm: {"mean_score": mean(scores), "n": len(scores)}
        for arm, scores in by_arm.items()
    }


def load_grades(path: str | Path, grader: str | None = None) -> list[Grade]:
    """Load grades, optionally restricted to one judge.

    Filter by grader whenever the result is aggregated. Once more than one
    judge has graded the same runs, an unfiltered load returns each run once
    per judge, and any per-arm mean silently treats two verdicts on one answer
    as two independent observations — inflating n and understating variance.
    """
    path = Path(path)
    grades: list[Grade] = []
    for fp in sorted(path.glob("*.grade.json")):
        g = Grade.model_validate_json(fp.read_text())
        if grader is None or g.grader == grader:
            grades.append(g)
    return grades


def graders_present(path: str | Path) -> list[str]:
    """Distinct judge models found in a grades directory."""
    return sorted({g.grader for g in load_grades(path)})

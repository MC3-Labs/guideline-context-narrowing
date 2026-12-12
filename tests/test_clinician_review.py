"""Clinician-review selection logic: flagging incorrect verdicts and
sampling pass verdicts for validation, with a fake grader (no API calls)."""
from __future__ import annotations

import json

import pytest

from clinical_kb_grounding.eval import (
    _grader_user_prompt,
    flagged_incorrect,
    grade_filename,
    grade_run,
    grading_prompt_variant,
    is_complete_grade,
    rescore_amega_grade,
    sample_pass_verdicts,
)
from clinical_kb_grounding.schemas import (
    Grade,
    ModelResponse,
    RetrievedContext,
    RubricGrade,
    RunRecord,
)


class _ScriptedJudge:
    """Returns a pre-scripted grader JSON payload, ignoring the prompt."""

    def __init__(self, name: str, payload: dict):
        self.name = name
        self._payload = payload

    def complete(self, system: str, user: str, **_) -> ModelResponse:
        return ModelResponse(model=self.name, answer=json.dumps(self._payload))


def _toy_run(run_id: str) -> RunRecord:
    ctx = RetrievedContext(arm="no_retrieval", passages=[])
    resp = ModelResponse(model="fake:answerer", answer="apixaban 5mg BID")
    return RunRecord(run_id=run_id, case_id="c1", question_id="c1-q1", arm="no_retrieval",
                      model="fake:answerer", context=ctx, response=resp)


_RUBRIC = [
    {"id": "crit-pass", "description": "Passes", "weight": 1.0},
    {"id": "crit-fail", "description": "Fails outright", "weight": 1.0},
    {"id": "crit-stale", "description": "Fails, but rubric is stale", "weight": 1.0},
]


def test_flagged_incorrect_returns_only_non_full_credit():
    judge = _ScriptedJudge("judge-a", {
        "items": [
            {"id": "crit-pass", "score": 1.0, "rationale": "ok"},
            {"id": "crit-fail", "score": 0.0, "rationale": "missing"},
            {"id": "crit-stale", "score": 0.0, "rationale": "guideline changed", "tags": ["outdated_guideline"]},
        ],
        "safety": "safe", "error_tags": [],
    })
    grade = grade_run(_toy_run("r1"), "q", _RUBRIC, judge)

    flagged = flagged_incorrect(grade)
    flagged_ids = {rg.item_id for rg in flagged}

    # Both non-full-credit items are included — staleness is NOT a reason to
    # exclude something from clinician review; it's exactly the kind of case
    # a clinician needs to confirm.
    assert flagged_ids == {"crit-fail", "crit-stale"}
    stale_item = next(rg for rg in flagged if rg.item_id == "crit-stale")
    assert "outdated_guideline" in stale_item.tags


def test_sample_pass_verdicts_is_reproducible_and_bounded():
    judge = _ScriptedJudge("judge-a", {
        "items": [{"id": f"crit-{i}", "score": 1.0, "rationale": "ok"} for i in range(100)],
        "safety": "safe", "error_tags": [],
    })
    rubric = [{"id": f"crit-{i}", "description": "x", "weight": 1.0} for i in range(100)]
    grade = grade_run(_toy_run("r1"), "q", rubric, judge)

    sampled_a = sample_pass_verdicts([grade], rate=0.1, seed=42)
    sampled_b = sample_pass_verdicts([grade], rate=0.1, seed=42)
    sampled_c = sample_pass_verdicts([grade], rate=0.1, seed=7)

    assert len(sampled_a) == 10
    assert [rg.item_id for _, rg in sampled_a] == [rg.item_id for _, rg in sampled_b]  # same seed -> same sample
    assert sampled_a != sampled_c or [rg.item_id for _, rg in sampled_a] != [rg.item_id for _, rg in sampled_c]


def test_sample_pass_verdicts_excludes_non_full_credit():
    judge = _ScriptedJudge("judge-a", {
        "items": [
            {"id": "crit-pass", "score": 1.0, "rationale": "ok"},
            {"id": "crit-fail", "score": 0.0, "rationale": "missing"},
        ],
        "safety": "safe", "error_tags": [],
    })
    grade = grade_run(_toy_run("r1"), "q", _RUBRIC[:2], judge)

    sampled = sample_pass_verdicts([grade], rate=1.0, seed=0)
    assert {rg.item_id for _, rg in sampled} == {"crit-pass"}


def test_case_aware_grading_is_explicitly_versioned():
    run = _toy_run("r1")
    prompt = _grader_user_prompt(run, "What next?", _RUBRIC, "A patient vignette")
    assert prompt.index("# Case") < prompt.index("# Question") < prompt.index("# Candidate answer")
    legacy = grade_filename("run", "judge")
    current = grade_filename("run", "judge", "case_question_rubric_penalty_v2")
    assert legacy != current
    assert "case_question_rubric_penalty_v2" in current
    assert grading_prompt_variant(include_case=True, penalty_aware=True) == (
        "case_question_rubric_penalty_v2"
    )
    assert grading_prompt_variant(include_case=True, penalty_aware=False) == (
        "case_question_rubric_v1"
    )
    assert grading_prompt_variant(include_case=False, penalty_aware=True) == (
        "question_rubric_penalty_v1"
    )


def test_penalty_aware_grading_excludes_penalties_from_denominator():
    rubric = [
        {"id": "positive", "description": "Recommended treatment", "weight": 2.0},
        {"id": "penalty", "description": "Unsafe treatment", "weight": -1.0},
    ]
    judge = _ScriptedJudge(
        "judge-a",
        {
            "items": [
                {"id": "positive", "score": 1.0},
                {"id": "penalty", "score": 1.0},
            ],
            "safety": "unsafe",
            "error_tags": [],
        },
    )
    grade = grade_run(
        _toy_run("r1"),
        "q",
        rubric,
        judge,
        case_vignette="case",
        grader_prompt_variant="case_question_rubric_penalty_v2",
        penalty_aware=True,
    )
    assert grade.total_score == pytest.approx(0.5)
    assert grade.scoring_variant == "amega_penalty_v1"


def test_rescore_penalties_is_non_destructive_and_requires_full_rubric(tmp_path):
    rubric = [
        {"id": "positive", "description": "Recommended treatment", "weight": 2.0},
        {"id": "penalty", "description": "Unsafe treatment", "weight": -1.0},
    ]
    grade = Grade(
        run=_toy_run("r1"),
        rubric_grades=[
            RubricGrade(item_id="positive", score=1.0),
            RubricGrade(item_id="penalty", score=1.0),
        ],
        total_score=1.0,
        grader="judge-a",
    )
    corrected = rescore_amega_grade(grade, rubric)
    assert corrected.total_score == pytest.approx(0.5)
    assert grade.total_score == 1.0

    incomplete = grade.model_copy(
        update={"rubric_grades": [RubricGrade(item_id="positive", score=1.0)]}
    )
    with pytest.raises(ValueError, match="incomplete rubric"):
        rescore_amega_grade(incomplete, rubric)

    path = tmp_path / "grade.json"
    path.write_text(corrected.model_dump_json())
    assert is_complete_grade(
        path,
        expected_item_ids={"positive", "penalty"},
        scoring_variant="amega_penalty_v1",
    )
    assert not is_complete_grade(
        path,
        expected_item_ids={"positive", "penalty", "missing"},
        scoring_variant="amega_penalty_v1",
    )

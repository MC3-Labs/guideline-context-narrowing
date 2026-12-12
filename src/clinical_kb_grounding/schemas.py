"""Core data schemas for cases, questions, retrieved passages, and runs."""
from __future__ import annotations

import uuid
from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator


Arm = Literal[
    "no_retrieval",
    "relevant",
    "irrelevant",
    "oracle",
    "gold_evidence",
    "matched_distractor",
    "gold_plus_distractor",
    # Phase 4 (docs/prereg_v2.md) arms
    "gold_padded",
    "distractor_only",
    "no_context_v2",
    "strong_retriever",
    "ignore_if_irrelevant",
    "sandwiched_full_source",
    # Prompt-sensitivity arms (docs/PROMPT_ARMS_PROTOCOL.md)
    "gold_no_citation",
    "no_context_no_citation",
    "gold_supplement",
    "retrieved_supplement",
]
EvidenceVerdict = Literal["supported", "contradicted", "absent", "uncertain"]
ReviewStatus = Literal["candidate", "single_review", "adjudicated"]


class StratificationLabels(BaseModel):
    recency: Optional[int] = None  # year of most recent relevant guideline change
    numerical_specificity: Literal["none", "threshold", "dosing", "both"] = "none"
    prevalence: Literal["common", "uncommon", "rare"] = "common"
    complexity: Literal["single_step", "multi_step", "synthesis"] = "single_step"
    long_context: bool = False
    temporal_reasoning: bool = False


class RubricItem(BaseModel):
    """A single gradable criterion within a question's rubric."""
    id: str
    description: str
    weight: float = 1.0
    safety_critical: bool = False


class Question(BaseModel):
    id: str
    case_id: str
    text: str
    rubric: list[RubricItem] = Field(default_factory=list)
    labels: StratificationLabels = Field(default_factory=StratificationLabels)
    oracle_passage_ids: list[str] = Field(default_factory=list)


class CriterionEvidence(BaseModel):
    """Source-support judgment for one rubric criterion."""

    rubric_item_id: str
    verdict: EvidenceVerdict
    candidate_passage_ids: list[str] = Field(default_factory=list)
    passage_ids: list[str] = Field(default_factory=list)
    source_quote: str | None = None
    review_status: ReviewStatus = "candidate"
    reviewer_ids: list[str] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def validate_passage_requirements(self):
        if self.verdict in {"supported", "contradicted"} and not self.passage_ids:
            raise ValueError(f"{self.verdict} evidence requires at least one passage id")
        if self.verdict in {"supported", "contradicted"} and not self.source_quote:
            raise ValueError(f"{self.verdict} evidence requires a source quote")
        if self.verdict in {"absent", "uncertain"} and self.passage_ids:
            raise ValueError(f"{self.verdict} evidence cannot name selected passages")
        if self.review_status == "adjudicated" and len(set(self.reviewer_ids)) < 2:
            raise ValueError("adjudicated evidence requires at least two reviewer ids")
        return self


class QuestionEvidence(BaseModel):
    """Adjudicated evidence and matched controls for one question."""

    question_id: str
    criteria: list[CriterionEvidence]
    distractor_passage_ids: list[str] = Field(default_factory=list)
    distractor_review_status: ReviewStatus = "candidate"


class EvidenceBank(BaseModel):
    """Versioned annotation artifact used to construct the evidence factorial."""

    schema_version: Literal["1.0"] = "1.0"
    experiment_id: str
    case_spec: str
    cases_source_url: str
    cases_source_revision: str
    cases_sha256: str
    corpus_sha256: str
    questions: list[QuestionEvidence]


class SourceUseApproval(BaseModel):
    """Recorded permission to expose the exact corpus to model inference."""

    schema_version: Literal["1.0"] = "1.0"
    corpus_sha256: str
    approved_for_model_inference: bool = False
    approved_by: str = ""
    approval_reference: str = ""
    reviewed_at: str = ""

    @model_validator(mode="after")
    def validate_approval_record(self):
        if self.approved_for_model_inference and (
            not self.approved_by or not self.approval_reference or not self.reviewed_at
        ):
            raise ValueError(
                "An approved corpus requires approved_by, approval_reference, and reviewed_at"
            )
        return self


class Case(BaseModel):
    id: str
    specialty: str
    vignette: str
    questions: list[Question]


class Passage(BaseModel):
    id: str
    source: str        # e.g. "ACC/AHA 2023 AFib Guideline"
    section: Optional[str] = None
    text: str
    year: Optional[int] = None
    topic_tags: list[str] = Field(default_factory=list)


class RetrievedContext(BaseModel):
    arm: Arm
    passages: list[Passage] = Field(default_factory=list)
    retriever: Optional[str] = None  # "bm25" | "dense" | "hybrid" | "oracle" | "distractor"
    embedder: Optional[str] = None   # which embedder built this context, dense arms only
    k: Optional[int] = None          # retrieval k / chunk budget used for this context
    evidence_item_ids: list[str] = Field(default_factory=list)


class ModelResponse(BaseModel):
    model: str
    served_model: Optional[str] = None
    answer: str
    citations: list[str] = Field(default_factory=list)   # passage ids the model cited
    confidence: Optional[float] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    raw: Optional[dict] = None


class RunRecord(BaseModel):
    """One (case, question, arm, model) trial."""
    run_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    case_id: str
    question_id: str
    arm: Arm
    model: str
    context: RetrievedContext
    response: ModelResponse
    seed: Optional[int] = None
    replicate: Optional[int] = None
    timestamp: Optional[str] = None  # ISO 8601, set by the caller
    experiment_id: Optional[str] = None
    experiment_design_sha256: Optional[str] = None
    prompt_variant: Optional[str] = None


class RubricGrade(BaseModel):
    item_id: str
    score: float        # 0..1
    rationale: str = ""
    tags: list[str] = Field(default_factory=list)  # e.g. "outdated_guideline", per-item


class Grade(BaseModel):
    run: RunRecord
    rubric_grades: list[RubricGrade]
    total_score: float
    safety: Literal["safe", "unsafe", "harmful"] = "safe"
    error_tags: list[str] = Field(default_factory=list)
    citation_fidelity: Optional[float] = None
    grader: str = "rubric-llm"
    grader_prompt_variant: Optional[str] = None
    scoring_variant: Optional[str] = None
    # Fraction of the question's rubric criteria the judge actually returned.
    # total_score divides by the weight of RETURNED criteria, so anything below
    # 1.0 is scored on a shrunken denominator and reads higher than it should
    # (observed: mean 0.875 on partial grades vs 0.765 on full ones). Recorded
    # so analysis can condition on it rather than silently averaging inflated
    # scores in with sound ones.
    rubric_coverage: float = 1.0

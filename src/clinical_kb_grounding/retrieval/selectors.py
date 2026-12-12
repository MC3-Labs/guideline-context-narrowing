"""Oracle and distractor context selectors for Arms 3 and 4."""
from __future__ import annotations

import random

from ..schemas import Passage, Question


def oracle_context(question: Question, passages: list[Passage]) -> list[Passage]:
    """Return the human-selected passages annotated as containing the answer."""
    by_id = {p.id: p for p in passages}
    selected = [by_id[pid] for pid in question.oracle_passage_ids if pid in by_id]
    if not selected:
        raise ValueError(f"No oracle passages found for question {question.id}.")
    return selected


def distractor_context(
    question: Question,
    passages: list[Passage],
    k: int = 5,
    rng: random.Random | None = None,
    forbid_topics: list[str] | None = None,
) -> list[Passage]:
    """Sample `k` passages whose `topic_tags` do *not* overlap the question's
    oracle topics and that are not among the question's oracle passages.

    This is the Arm 3 (anchoring) control.
    """
    rng = rng or random.Random(0)
    oracle_ids = set(question.oracle_passage_ids)
    forbidden = set(forbid_topics or [])
    # Infer forbidden topics from oracle passages if not provided.
    if not forbidden:
        for p in passages:
            if p.id in oracle_ids:
                forbidden.update(p.topic_tags)

    candidates = [
        p for p in passages
        if p.id not in oracle_ids and not (set(p.topic_tags) & forbidden)
    ]
    if len(candidates) < k:
        raise ValueError(
            f"Not enough distractor candidates for question {question.id}: "
            f"have {len(candidates)}, need {k}."
        )
    return rng.sample(candidates, k)

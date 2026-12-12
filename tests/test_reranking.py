"""Deterministic ordering behavior around optional cross-encoder scores."""
from __future__ import annotations

import pytest

from clinical_kb_grounding.reranking import rank_passages_by_scores
from clinical_kb_grounding.schemas import Passage


def test_reranker_orders_scores_and_breaks_ties_by_passage_id():
    passages = [
        Passage(id="b", source="s", text="second"),
        Passage(id="a", source="s", text="first"),
    ]
    assert [passage.id for passage in rank_passages_by_scores(passages, [1.0, 1.0], 2)] == [
        "a",
        "b",
    ]
    assert rank_passages_by_scores(passages, [1.0, 2.0], 1)[0].id == "a"


def test_reranker_rejects_misaligned_scores():
    passages = [Passage(id="a", source="s", text="first")]
    with pytest.raises(ValueError, match="same length"):
        rank_passages_by_scores(passages, [], 1)
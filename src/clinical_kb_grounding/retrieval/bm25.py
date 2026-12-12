"""BM25 baseline retriever."""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from ..schemas import Passage


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class BM25Retriever:
    def __init__(self) -> None:
        self._passages: list[Passage] = []
        self._bm25: BM25Okapi | None = None

    def index(self, passages: list[Passage]) -> None:
        if not passages:
            raise ValueError("Cannot index an empty passage list.")
        self._passages = list(passages)
        corpus = [_tokenize(p.text) for p in self._passages]
        self._bm25 = BM25Okapi(corpus)

    def retrieve(self, query: str, k: int = 5) -> list[Passage]:
        if self._bm25 is None:
            raise RuntimeError("Retriever not indexed. Call .index(passages) first.")
        scores = self._bm25.get_scores(_tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self._passages[i] for i in order[:k]]

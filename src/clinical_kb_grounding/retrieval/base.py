"""Retriever interface."""
from __future__ import annotations

from typing import Protocol

from ..schemas import Passage


class Retriever(Protocol):
    """Common interface for BM25, dense, and hybrid retrievers."""

    def index(self, passages: list[Passage]) -> None: ...

    def retrieve(self, query: str, k: int = 5) -> list[Passage]: ...

"""Retriever implementations and arm-specific context selectors."""
from .base import Retriever
from .bm25 import BM25Retriever
from .selectors import distractor_context, oracle_context

__all__ = [
    "Retriever",
    "BM25Retriever",
    "DenseRetriever",
    "oracle_context",
    "distractor_context",
]


def __getattr__(name: str):
    if name == "DenseRetriever":
        from .dense import DenseRetriever  # lazy so faiss/torch are optional

        return DenseRetriever
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

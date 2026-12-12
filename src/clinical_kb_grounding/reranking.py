"""Optional cross-encoder ranking for clinician evidence candidates."""
from __future__ import annotations

from .schemas import Passage

DEFAULT_RERANKER = "ncbi/MedCPT-Cross-Encoder"
DEFAULT_RERANKER_REVISION = "71caf65d4927987813984f54c284405a13fcca49"


def rank_passages_by_scores(
    passages: list[Passage], scores: list[float], k: int
) -> list[Passage]:
    if len(passages) != len(scores):
        raise ValueError("Passages and scores must have the same length")
    order = sorted(
        range(len(passages)),
        key=lambda index: (-scores[index], passages[index].id),
    )
    return [passages[index] for index in order[: max(k, 0)]]


class CrossEncoderReranker:
    """Thin Hugging Face sequence-classification reranker."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER,
        *,
        revision: str = DEFAULT_RERANKER_REVISION,
        device: str = "auto",
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        resolved_device = (
            "cuda" if device == "auto" and torch.cuda.is_available() else device
        )
        if resolved_device == "auto":
            resolved_device = "cpu"
        self.model_name = model_name
        self.revision = revision
        self.device = resolved_device
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            model_name, revision=revision
        )
        self._model.to(self.device)
        self._model.eval()

    def rank(
        self,
        query: str,
        passages: list[Passage],
        *,
        k: int,
        batch_size: int = 32,
        max_length: int = 512,
    ) -> list[Passage]:
        if not passages or k <= 0:
            return []
        scores: list[float] = []
        with self._torch.no_grad():
            for start in range(0, len(passages), batch_size):
                batch = passages[start : start + batch_size]
                pairs = [[query, passage.text] for passage in batch]
                encoded = self._tokenizer(
                    pairs,
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                    max_length=max_length,
                )
                encoded = {name: value.to(self.device) for name, value in encoded.items()}
                logits = self._model(**encoded).logits.reshape(-1).float().cpu().tolist()
                scores.extend(float(score) for score in logits)
        return rank_passages_by_scores(passages, scores, k)
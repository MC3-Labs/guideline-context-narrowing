"""API cost tracking for inference and grading runs.

Prices are per 1M tokens (USD) as of July 2026.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# ── Pricing tables ────────────────────────────────────────────────────────────

MODEL_PRICING: dict[str, dict[str, float]] = {
    # Anthropic — verified against anthropic.com/pricing 2026-07-27.
    # Prior entries here were wrong: claude-opus-4-8 was listed at $15/$75
    # (that's actually the retired Opus 4/4.1 rate) and haiku at $0.80/$4.00
    # (actual is $1/$5). Every earlier cost estimate that used Claude Opus
    # was overstated by ~3x as a result.
    "claude-opus-5": {"input": 5.00, "output": 25.00},
    "claude-opus-4-8": {"input": 5.00, "output": 25.00},
    "claude-sonnet-4-6": {"input": 3.00, "output": 15.00},
    "claude-sonnet-4": {"input": 3.00, "output": 15.00},
    "claude-haiku-4-5-20251001": {"input": 1.00, "output": 5.00},
    # OpenAI
    "gpt-4.1": {"input": 2.00, "output": 8.00},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    # Google
    "gemini-3.5-flash": {"input": 1.50, "output": 9.00},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    # gemini-2.0-flash shut down 2026-06-01; removed rather than left as a
    # pricing entry for a model that can no longer be called.
}

# Rough on-demand GPU hourly rates (USD/hr) for compute-equivalent reference
GPU_HOURLY_RATES: dict[str, float] = {
    "A100_40GB": 2.21,
    "A100_80GB": 3.67,
    "H100_80GB": 5.89,
    "T4": 0.35,
}


def compute_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Return API cost in USD for one call.

    Uses the canonical model id (provider-side). Raises ValueError for unknown
    models so billing gaps don't silently become zero-cost.
    """
    if model not in MODEL_PRICING:
        raise ValueError(
            f"Unknown model for pricing: {model!r}. "
            f"Add it to cost.MODEL_PRICING. Available: {sorted(MODEL_PRICING)}"
        )
    p = MODEL_PRICING[model]
    return round(
        (prompt_tokens / 1_000_000) * p["input"]
        + (completion_tokens / 1_000_000) * p["output"],
        8,
    )


@dataclass
class CostAccumulator:
    """Thread-unsafe running tally for a single run."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_usd: float = 0.0
    calls: int = 0
    _by_model: dict[str, float] = field(default_factory=dict)

    def add(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        cost = compute_cost(model, prompt_tokens, completion_tokens)
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.total_usd = round(self.total_usd + cost, 8)
        self.calls += 1
        self._by_model[model] = round(self._by_model.get(model, 0.0) + cost, 8)
        return cost

    def summary(self) -> dict:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_usd": round(self.total_usd, 4),
            "by_model_usd": dict(self._by_model),
        }

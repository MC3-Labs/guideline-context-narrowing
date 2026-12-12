"""Thin LLM client wrappers with a uniform `complete()` interface."""
from __future__ import annotations

import os
from typing import Protocol

from ..schemas import ModelResponse


class LLMClient(Protocol):
    name: str

    def complete(self, system: str, user: str, **kwargs) -> ModelResponse: ...


class OpenAIClient:
    def __init__(self, model: str = "gpt-4.1", api_key: str | None = None) -> None:
        from openai import OpenAI  # lazy import
        self.name = model
        self._client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    def complete(self, system: str, user: str, **kwargs) -> ModelResponse:
        resp = self._client.chat.completions.create(
            model=self.name,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=kwargs.get("temperature", 0.0),
        )
        text = resp.choices[0].message.content or ""
        usage = resp.usage
        ptok = usage.prompt_tokens if usage else 0
        ctok = usage.completion_tokens if usage else 0
        return ModelResponse(
            model=self.name,
            served_model=resp.model,
            answer=text,
            prompt_tokens=ptok, completion_tokens=ctok,
            raw=resp.model_dump(),
        )


# Claude Opus 4.7 and later removed the sampling parameters entirely: sending
# temperature, top_p, or top_k returns a 400. There is no replacement knob —
# behaviour is steered by prompting, and reasoning depth by `effort`. The same
# models accept `output_config.effort`.
_NO_SAMPLING_PARAMS = {
    "claude-opus-5", "claude-opus-4-8", "claude-opus-4-7",
    "claude-fable-5", "claude-mythos-5", "claude-sonnet-5",
}
_SUPPORTS_EFFORT = _NO_SAMPLING_PARAMS | {"claude-opus-4-6", "claude-sonnet-4-6"}


class AnthropicClient:
    """Anthropic client.

    On Claude Opus 5 thinking is ON by default and `max_tokens` caps thinking
    plus response text together, so the default budget here is generous.

    We deliberately do NOT disable thinking: on Opus 5 a disabled-thinking
    request can leak `<thinking>` tags into the visible response, and that text
    is exactly what the judge grades.
    """

    def __init__(
        self,
        model: str = "claude-opus-5",
        api_key: str | None = None,
        effort: str = "medium",
    ) -> None:
        import anthropic  # lazy import
        self.name = model
        self.effort = effort
        self._client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    def complete(self, system: str, user: str, **kwargs) -> ModelResponse:
        params: dict = {
            "model": self.name,
            "system": system,
            # Generous: on Opus 5 this budget covers thinking + answer.
            "max_tokens": kwargs.get("max_tokens", 8192),
            "messages": [{"role": "user", "content": user}],
        }
        if self.name not in _NO_SAMPLING_PARAMS:
            params["temperature"] = kwargs.get("temperature", 0.0)
        if self.name in _SUPPORTS_EFFORT:
            params["output_config"] = {"effort": kwargs.get("effort", self.effort)}

        resp = self._client.messages.create(**params)
        # Text blocks only — thinking blocks carry no `.text`.
        text = "".join(b.text for b in resp.content if b.type == "text")
        return ModelResponse(
            model=self.name,
            served_model=resp.model,
            answer=text,
            prompt_tokens=resp.usage.input_tokens,
            completion_tokens=resp.usage.output_tokens,
            raw=resp.model_dump(),
        )


class GeminiClient:
    """Google Gemini client via the google-genai SDK.

    Migrated from the EOL `google-generativeai` package, which rejects
    `thinking_config` outright. That knob is not optional for this study:
    gemini-3.5-flash reasons by default (~52% of output) while
    gemini-3.5-flash-lite does NOT (0%), so comparing them as shipped measures
    reasoning-mode, not capability. `thinking_budget` makes that an explicit,
    stated choice instead of a silent asymmetry.

    `thinking_budget=None` sends no thinking_config at all, preserving each
    model's default. That path is byte-for-byte the same request the old SDK
    sent, which is what keeps the judge comparable to grades already collected.
    """

    def __init__(
        self,
        model: str = "gemini-3.5-flash",
        api_key: str | None = None,
        thinking_budget: int | None = None,
    ) -> None:
        from google import genai  # lazy import

        self.name = model
        self.thinking_budget = thinking_budget
        self._client = genai.Client(api_key=api_key or os.environ.get("GOOGLE_API_KEY"))

    def complete(self, system: str, user: str, **kwargs) -> ModelResponse:
        from google.genai import types

        budget = kwargs.get("thinking_budget", self.thinking_budget)
        cfg_kw: dict = {"system_instruction": system}
        if budget is not None:
            cfg_kw["thinking_config"] = types.ThinkingConfig(thinking_budget=budget)

        resp = self._client.models.generate_content(
            model=self.name,
            contents=user,
            config=types.GenerateContentConfig(**cfg_kw),
        )
        text = resp.text or ""
        u = resp.usage_metadata
        ptok = (u.prompt_token_count or 0) if u else 0
        cand = (u.candidates_token_count or 0) if u else 0
        # This SDK reports thinking directly, so it no longer has to be
        # recovered as total - prompt - candidates.
        thoughts = (getattr(u, "thoughts_token_count", None) or 0) if u else 0

        # candidates_token_count counts ONLY the visible answer; thinking is
        # excluded from it but billed at the output rate. Anthropic's
        # output_tokens already includes thinking, so add it here to keep the
        # two providers' output figures comparable and the cost ledger honest.
        return ModelResponse(
            model=self.name,
            served_model=getattr(resp, "model_version", None),
            answer=text,
            prompt_tokens=ptok,
            completion_tokens=cand + thoughts,
            raw={
                "usage": {
                    "prompt_token_count": ptok,
                    "candidates_token_count": cand,
                    "thoughts_token_count": thoughts,
                    "total_token_count": (u.total_token_count or 0) if u else 0,
                },
                "thinking_budget": budget,
                "finish_reason": str(resp.candidates[0].finish_reason)
                if resp.candidates else None,
            },
        )


def model_name_from_spec(spec: str) -> str:
    """Return the provider-side model id encoded by `provider:model[@option]`."""
    if ":" not in spec:
        raise ValueError(f"Model spec must be provider:model, got {spec!r}")
    provider, model = spec.split(":", 1)
    if provider == "gemini" and "@" in model:
        model, _ = model.rsplit("@", 1)
    return model


def get_client(spec: str) -> LLMClient:
    """Resolve a client from a `provider:model` string, e.g. `openai:gpt-4.1`.

    Supported providers: openai, anthropic, gemini.
    """
    model_name_from_spec(spec)
    provider, model = spec.split(":", 1)
    if provider == "openai":
        return OpenAIClient(model=model)
    if provider == "anthropic":
        return AnthropicClient(model=model)
    if provider == "gemini":
        # `gemini:model@budget` pins a thinking budget, e.g.
        # `gemini:gemini-3.5-flash-lite@2048`. Without it the model's default
        # applies — which for flash-lite means no thinking at all.
        if "@" in model:
            model, budget = model.rsplit("@", 1)
            return GeminiClient(model=model, thinking_budget=int(budget))
        return GeminiClient(model=model)
    raise ValueError(
        f"Unknown provider: {provider!r}. Options: openai, anthropic, gemini"
    )

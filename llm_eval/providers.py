"""LLM providers.

Every provider exposes the same tiny interface::

    complete(prompt: str, system: str | None = None) -> str

- ``MockProvider``  — offline, deterministic; returns canned answers so the
  harness runs with zero API keys (used for demos and CI).
- ``OpenAIProvider`` / ``AnthropicProvider`` — real API calls, lazily importing
  their SDKs so the base install stays dependency-light.
"""

from __future__ import annotations

import os
from typing import Protocol


class Provider(Protocol):
    """Structural type implemented by every provider."""

    name: str
    model: str

    def complete(self, prompt: str, system: str | None = None) -> str: ...


class MockProvider:
    """Deterministic, offline provider.

    Looks each prompt up in ``answers`` (typically built from the suite's
    ``mock_response`` fields) and returns a fixed fallback otherwise.
    """

    name = "mock"

    def __init__(self, model: str = "mock-1", answers: dict[str, str] | None = None):
        self.model = model
        self._answers = answers or {}

    def complete(self, prompt: str, system: str | None = None) -> str:
        return self._answers.get(prompt, "I don't know.")


class OpenAIProvider:
    """OpenAI chat-completions provider (temperature 0 for reproducibility)."""

    name = "openai"

    def __init__(self, model: str = "gpt-4o-mini"):
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "OpenAI SDK not installed. Run: pip install 'llm-eval-harness[openai]'"
            ) from exc
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("Set OPENAI_API_KEY to use the OpenAI provider.")
        self._client = OpenAI()
        self.model = model

    def complete(self, prompt: str, system: str | None = None) -> str:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = self._client.chat.completions.create(
            model=self.model, messages=messages, temperature=0
        )
        return resp.choices[0].message.content or ""


class AnthropicProvider:
    """Anthropic Messages API provider."""

    name = "anthropic"

    def __init__(self, model: str = "claude-haiku-4-5-20251001"):
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "Anthropic SDK not installed. Run: pip install 'llm-eval-harness[anthropic]'"
            ) from exc
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("Set ANTHROPIC_API_KEY to use the Anthropic provider.")
        self._client = anthropic.Anthropic()
        self.model = model

    def complete(self, prompt: str, system: str | None = None) -> str:
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system or "",
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in resp.content if block.type == "text")


def get_provider(
    name: str,
    model: str | None = None,
    answers: dict[str, str] | None = None,
) -> Provider:
    """Factory: build a provider by name (``mock`` | ``openai`` | ``anthropic``)."""
    key = name.lower()
    if key == "mock":
        return MockProvider(model=model or "mock-1", answers=answers)
    if key == "openai":
        return OpenAIProvider(model=model or "gpt-4o-mini")
    if key == "anthropic":
        return AnthropicProvider(model=model or "claude-haiku-4-5-20251001")
    raise ValueError(f"Unknown provider {name!r}. Choose: mock, openai, anthropic.")

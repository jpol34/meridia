from __future__ import annotations

import os

import openai

from transitforge.llm.provider import LLMResponse


class MissingAPIKeyError(RuntimeError):
    pass


class OpenAIProvider:
    """Second LLMProvider implementation, used to A/B candidate-detector quality against
    AnthropicProvider in `evolve` runs. Reads OPENAI_API_KEY from the environment -- raises
    immediately (not at first .generate() call) if it's unset, so a live `evolve` run fails
    fast before any budget-tracked work happens."""

    def __init__(self, model: str = "gpt-5.2", max_output_tokens: int = 4000) -> None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise MissingAPIKeyError(
                "OPENAI_API_KEY is not set. `transitforge evolve --provider openai` makes real, "
                "billed calls to the OpenAI API and requires this environment variable."
            )
        self.model = model
        self.max_output_tokens = max_output_tokens
        # Mirrors AnthropicProvider: delegate retry/backoff to the SDK's own max_retries rather
        # than hand-rolling a second retry loop.
        self._client = openai.OpenAI(api_key=api_key, max_retries=6)

    def generate(self, system: str, messages: list[dict[str, str]]) -> LLMResponse:
        # max_completion_tokens, not max_tokens -- max_tokens is deprecated and explicitly
        # documented as incompatible with reasoning-tier models (o1/gpt-5.x class).
        response = self._client.chat.completions.create(
            model=self.model,
            max_completion_tokens=self.max_output_tokens,
            messages=[{"role": "system", "content": system}, *messages],
        )
        # Reasoning models can spend their whole token budget on invisible reasoning tokens and
        # return no visible text -- guard against None so this fails as an unparseable response
        # (existing repair-retry path) rather than crashing on a NoneType downstream.
        text = response.choices[0].message.content or ""
        return LLMResponse(
            text=text,
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
            model=self.model,
        )

from __future__ import annotations

import os

import anthropic

from transitforge.llm.provider import LLMResponse


class MissingAPIKeyError(RuntimeError):
    pass


class AnthropicProvider:
    """The only LLMProvider implementation for Milestone 3. Reads ANTHROPIC_API_KEY from the
    environment -- raises immediately (not at first .generate() call) if it's unset, so a live
    `evolve` run fails fast before any budget-tracked work happens."""

    def __init__(self, model: str = "claude-sonnet-5", max_output_tokens: int = 4000) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise MissingAPIKeyError(
                "ANTHROPIC_API_KEY is not set. `transitforge evolve` makes real, billed calls "
                "to the Anthropic API and requires this environment variable."
            )
        self.model = model
        self.max_output_tokens = max_output_tokens
        self._client = anthropic.Anthropic(api_key=api_key)

    def generate(self, system: str, prompt: str) -> LLMResponse:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_output_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(block.text for block in response.content if block.type == "text")
        return LLMResponse(
            text=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            model=self.model,
        )

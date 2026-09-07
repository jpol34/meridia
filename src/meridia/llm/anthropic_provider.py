from __future__ import annotations

import os

import anthropic

from meridia.llm.provider import LLMResponse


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
                "ANTHROPIC_API_KEY is not set. `meridia evolve` makes real, billed calls "
                "to the Anthropic API and requires this environment variable."
            )
        self.model = model
        self.max_output_tokens = max_output_tokens
        # SDK default is 2 retries with short backoff -- not enough to ride out a real network
        # blip (an `evolve` run observed this kill the whole process 3 generations in on a single
        # sustained APIConnectionError). The SDK already retries connection errors, timeouts, and
        # 429/5xx with exponential backoff internally; raising this reuses that vetted logic
        # instead of hand-rolling a second retry loop on top of it.
        #
        # Explicit per-attempt timeout: the SDK default (600s) combined with max_retries=6 let a
        # single generate() call block silently for 25+ minutes with zero log output (an `evolve`
        # run stalled this way with no visible cause -- generate() logs nothing until it returns,
        # so a hung/slow-retrying call is indistinguishable from a live one in the logs). 180s is
        # generous for a max_output_tokens=4000 completion; a call that exceeds it now raises
        # (still retried up to max_retries times) instead of hanging indefinitely.
        self._client = anthropic.Anthropic(api_key=api_key, max_retries=6, timeout=180.0)

    def generate(self, system: str, messages: list[dict]) -> LLMResponse:
        """Deliberately omits `temperature`: the Messages API defaults it to 1.0 (its maximum)
        when unset, so every call already samples at maximum temperature. Phase 2 (docs/ROADMAP.md
        2.3, ~/.claude/plans/llm-mutation-loop-improvements.md's Phase 2d) considered and DROPPED
        adding a per-sibling `temperature` parameter for exactly this reason -- it could only ever
        REDUCE diversity from where it already sits, the opposite of Phase 2's goal. Direction
        assignment (llm/directions.py) is the diversity lever instead. Do not reintroduce a
        `temperature` kwarg here without re-deriving why this was rejected -- see
        `tests/test_anthropic_provider.py::test_generate_never_sends_temperature`, a regression
        guard against exactly that."""
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_output_tokens,
            system=[
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                }
            ],
            messages=messages,
        )
        text = "".join(block.text for block in response.content if block.type == "text")
        # Defensive getattr chain: `cache_creation` (the 1h/5m breakdown) is Optional on the SDK's
        # Usage type and may be absent entirely on an older/mocked response.
        cache_creation = getattr(response.usage, "cache_creation", None)
        cache_creation_1h_input_tokens = (
            getattr(cache_creation, "ephemeral_1h_input_tokens", 0) or 0
        )
        return LLMResponse(
            text=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            model=self.model,
            cache_creation_input_tokens=getattr(response.usage, "cache_creation_input_tokens", 0)
            or 0,
            cache_read_input_tokens=getattr(response.usage, "cache_read_input_tokens", 0) or 0,
            cache_creation_1h_input_tokens=cache_creation_1h_input_tokens,
        )

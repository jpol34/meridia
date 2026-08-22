from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str


@runtime_checkable
class LLMProvider(Protocol):
    """Common interface so a second provider could be added later without touching the
    evolution loop. `model` must be known up front (not just on the response) so the budget
    tracker can estimate a call's worst-case cost before making it."""

    model: str

    def generate(self, system: str, messages: list[dict[str, str]]) -> LLMResponse: ...


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int, pricing: dict) -> float:
    """`pricing` is the `models` mapping loaded from configs/llm_pricing.yaml. Raises KeyError
    if `model` has no pricing entry -- callers should fail loudly rather than silently under-
    counting spend against an unpriced model."""
    entry = pricing[model]
    input_cost = (input_tokens / 1000.0) * entry["input_usd_per_1k"]
    output_cost = (output_tokens / 1000.0) * entry["output_usd_per_1k"]
    return input_cost + output_cost

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    # Anthropic's cache_creation_input_tokens/cache_read_input_tokens are separate counts, not a
    # subset of input_tokens (confirmed via the anthropic SDK's Usage type) -- default 0 so a
    # provider that doesn't support caching needs no changes.
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    # Subset of cache_creation_input_tokens billed at the 1-hour TTL write rate; the remainder
    # (cache_creation_input_tokens - cache_creation_1h_input_tokens) is billed at the 5-minute rate.
    cache_creation_1h_input_tokens: int = 0


@runtime_checkable
class LLMProvider(Protocol):
    """Common interface so a second provider could be added later without touching the
    evolution loop. `model` must be known up front (not just on the response) so the budget
    tracker can estimate a call's worst-case cost before making it."""

    model: str

    def generate(self, system: str, messages: list[dict]) -> LLMResponse: ...


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    pricing: dict,
    cache_creation_input_tokens: int = 0,
    cache_read_input_tokens: int = 0,
    cache_creation_1h_input_tokens: int = 0,
) -> float:
    """`pricing` is the `models` mapping loaded from configs/llm_pricing.yaml. Raises KeyError
    if `model` has no pricing entry -- callers should fail loudly rather than silently under-
    counting spend against an unpriced model.

    Cache write/read pricing falls back to Anthropic's documented multipliers (1.25x / 0.1x of
    plain input) via `.get(...)` when a pricing entry hasn't been migrated to carry the two new
    keys yet -- see configs/llm_pricing.yaml. `cache_creation_1h_input_tokens` is the subset of
    `cache_creation_input_tokens` written at the 1-hour TTL (billed ~2x plain input vs. ~1.25x for
    the 5-minute TTL) -- the remainder is priced at the 5-minute rate."""
    entry = pricing[model]
    input_usd_per_1k = entry["input_usd_per_1k"]
    input_cost = (input_tokens / 1000.0) * input_usd_per_1k
    output_cost = (output_tokens / 1000.0) * entry["output_usd_per_1k"]
    cache_write_usd_per_1k = entry.get("cache_write_usd_per_1k", input_usd_per_1k * 1.25)
    cache_write_1h_usd_per_1k = entry.get("cache_write_1h_usd_per_1k", input_usd_per_1k * 2.0)
    cache_read_usd_per_1k = entry.get("cache_read_usd_per_1k", input_usd_per_1k * 0.1)
    cache_creation_5m_input_tokens = cache_creation_input_tokens - cache_creation_1h_input_tokens
    cache_write_cost = (cache_creation_5m_input_tokens / 1000.0) * cache_write_usd_per_1k + (
        cache_creation_1h_input_tokens / 1000.0
    ) * cache_write_1h_usd_per_1k
    cache_read_cost = (cache_read_input_tokens / 1000.0) * cache_read_usd_per_1k
    return input_cost + output_cost + cache_write_cost + cache_read_cost

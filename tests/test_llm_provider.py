from __future__ import annotations

import pytest

from transitforge.llm.provider import LLMProvider, LLMResponse, estimate_cost_usd

_PRICING = {
    "fake-model": {"input_usd_per_1k": 1.0, "output_usd_per_1k": 2.0},
}


class FakeLLMProvider:
    """Test double satisfying the LLMProvider Protocol -- used throughout the evolution-loop
    tests so no real API calls happen."""

    model = "fake-model"

    def __init__(self, responses: list[str] | None = None) -> None:
        self._responses = responses or []
        self._calls = 0

    def generate(self, system: str, messages: list[dict[str, str]]) -> LLMResponse:
        text = self._responses[self._calls] if self._calls < len(self._responses) else ""
        self._calls += 1
        return LLMResponse(text=text, input_tokens=100, output_tokens=50, model=self.model)


def test_fake_provider_satisfies_protocol():
    provider = FakeLLMProvider(["hello"])
    assert isinstance(provider, LLMProvider)
    response = provider.generate("system", [{"role": "user", "content": "prompt"}])
    assert response.text == "hello"


def test_estimate_cost_usd_arithmetic():
    cost = estimate_cost_usd("fake-model", input_tokens=2000, output_tokens=1000, pricing=_PRICING)
    assert cost == pytest.approx(2.0 * 1.0 + 1.0 * 2.0)


def test_estimate_cost_usd_missing_model_raises_keyerror():
    with pytest.raises(KeyError):
        estimate_cost_usd("unknown-model", 100, 100, _PRICING)


def test_estimate_cost_usd_cache_tokens_use_explicit_pricing_when_present():
    pricing = {
        "fake-model": {
            "input_usd_per_1k": 1.0,
            "output_usd_per_1k": 2.0,
            "cache_write_usd_per_1k": 3.0,
            "cache_read_usd_per_1k": 0.5,
        }
    }
    cost = estimate_cost_usd(
        "fake-model",
        input_tokens=0,
        output_tokens=0,
        pricing=pricing,
        cache_creation_input_tokens=1000,
        cache_read_input_tokens=1000,
    )
    assert cost == pytest.approx(3.0 + 0.5)


def test_estimate_cost_usd_cache_tokens_fall_back_to_multipliers_when_unpriced():
    # _PRICING has no cache_write/cache_read keys -- falls back to Anthropic's documented
    # 1.25x/0.1x-of-input multipliers rather than hard-failing on an unmigrated pricing file.
    cost = estimate_cost_usd(
        "fake-model",
        input_tokens=0,
        output_tokens=0,
        pricing=_PRICING,
        cache_creation_input_tokens=1000,
        cache_read_input_tokens=1000,
    )
    assert cost == pytest.approx(1.0 * 1.25 + 1.0 * 0.1)
    # A cache read must always be cheaper than an equivalent plain input token, cache write pricier.
    plain_input_cost = estimate_cost_usd(
        "fake-model", input_tokens=1000, output_tokens=0, pricing=_PRICING
    )
    read_only_cost = estimate_cost_usd(
        "fake-model",
        input_tokens=0,
        output_tokens=0,
        pricing=_PRICING,
        cache_read_input_tokens=1000,
    )
    write_only_cost = estimate_cost_usd(
        "fake-model",
        input_tokens=0,
        output_tokens=0,
        pricing=_PRICING,
        cache_creation_input_tokens=1000,
    )
    assert read_only_cost < plain_input_cost < write_only_cost


def test_estimate_cost_usd_1h_write_tokens_use_explicit_pricing_when_present():
    pricing = {
        "fake-model": {
            "input_usd_per_1k": 1.0,
            "output_usd_per_1k": 2.0,
            "cache_write_usd_per_1k": 3.0,
            "cache_write_1h_usd_per_1k": 5.0,
            "cache_read_usd_per_1k": 0.5,
        }
    }
    cost = estimate_cost_usd(
        "fake-model",
        input_tokens=0,
        output_tokens=0,
        pricing=pricing,
        cache_creation_input_tokens=1000,
        cache_creation_1h_input_tokens=1000,
    )
    assert cost == pytest.approx(5.0)


def test_estimate_cost_usd_1h_write_tokens_fall_back_to_2x_multiplier_when_unpriced():
    # _PRICING has no cache_write_1h_usd_per_1k -- falls back to 2x plain input.
    cost = estimate_cost_usd(
        "fake-model",
        input_tokens=0,
        output_tokens=0,
        pricing=_PRICING,
        cache_creation_input_tokens=1000,
        cache_creation_1h_input_tokens=1000,
    )
    assert cost == pytest.approx(1.0 * 2.0)


def test_estimate_cost_usd_splits_mixed_5m_and_1h_write_tokens():
    pricing = {
        "fake-model": {
            "input_usd_per_1k": 1.0,
            "output_usd_per_1k": 2.0,
            "cache_write_usd_per_1k": 3.0,
            "cache_write_1h_usd_per_1k": 5.0,
            "cache_read_usd_per_1k": 0.5,
        }
    }
    cost = estimate_cost_usd(
        "fake-model",
        input_tokens=0,
        output_tokens=0,
        pricing=pricing,
        cache_creation_input_tokens=1000,
        cache_creation_1h_input_tokens=400,
    )
    # 600 tokens at the 5m rate (3.0/1k) + 400 tokens at the 1h rate (5.0/1k)
    assert cost == pytest.approx(0.6 * 3.0 + 0.4 * 5.0)


def test_estimate_cost_usd_cache_creation_1h_defaults_to_zero():
    # Existing calls that don't pass cache_creation_1h_input_tokens are unaffected.
    with_default = estimate_cost_usd(
        "fake-model",
        input_tokens=0,
        output_tokens=0,
        pricing=_PRICING,
        cache_creation_input_tokens=1000,
    )
    explicit_zero = estimate_cost_usd(
        "fake-model",
        input_tokens=0,
        output_tokens=0,
        pricing=_PRICING,
        cache_creation_input_tokens=1000,
        cache_creation_1h_input_tokens=0,
    )
    assert with_default == pytest.approx(explicit_zero)

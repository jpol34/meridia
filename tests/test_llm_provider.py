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

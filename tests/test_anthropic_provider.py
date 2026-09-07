from __future__ import annotations

from dataclasses import dataclass

import pytest

from meridia.llm.anthropic_provider import AnthropicProvider, MissingAPIKeyError


@dataclass
class _FakeBlock:
    type: str
    text: str


@dataclass
class _FakeCacheCreation:
    ephemeral_1h_input_tokens: int
    ephemeral_5m_input_tokens: int


@dataclass
class _FakeUsage:
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation: _FakeCacheCreation | None = None


@dataclass
class _FakeMessage:
    content: list
    usage: _FakeUsage


class _FakeMessagesResource:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeMessage(
            content=[_FakeBlock(type="text", text="ok")],
            usage=_FakeUsage(input_tokens=10, output_tokens=5),
        )


class _FakeAnthropicClient:
    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.messages = _FakeMessagesResource()


def _make_provider(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("meridia.llm.anthropic_provider.anthropic.Anthropic", _FakeAnthropicClient)
    return AnthropicProvider(model="claude-sonnet-5")


def test_missing_api_key_raises():
    import os

    old = os.environ.pop("ANTHROPIC_API_KEY", None)
    try:
        with pytest.raises(MissingAPIKeyError):
            AnthropicProvider()
    finally:
        if old is not None:
            os.environ["ANTHROPIC_API_KEY"] = old


def test_generate_sends_cache_control_on_system_prompt(monkeypatch):
    provider = _make_provider(monkeypatch)
    messages = [{"role": "user", "content": "hello"}]

    provider.generate("a system prompt", messages)

    call = provider._client.messages.calls[0]
    assert call["system"] == [
        {
            "type": "text",
            "text": "a system prompt",
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        }
    ]
    assert call["messages"] == messages


def test_generate_never_sends_temperature(monkeypatch):
    """Phase 2.3 (docs/ROADMAP.md; ~/.claude/plans/llm-mutation-loop-improvements.md's Phase 2d):
    the Messages API defaults `temperature` to 1.0 (its maximum) when omitted, so every call today
    already samples at max temperature -- adding a per-sibling `temperature` kwarg could only ever
    REDUCE diversity, the opposite of what Phase 2 wants. This asserts the omission stays an
    omission (not e.g. an explicit `temperature=1.0`, which would be equivalent in behavior today
    but would invite a later PR to "helpfully" start varying it) so a future change doesn't
    silently reintroduce the dropped lever."""
    provider = _make_provider(monkeypatch)

    provider.generate("system", [{"role": "user", "content": "hi"}])

    call = provider._client.messages.calls[0]
    assert "temperature" not in call


def test_generate_returns_parsed_response(monkeypatch):
    provider = _make_provider(monkeypatch)

    response = provider.generate("system", [{"role": "user", "content": "hi"}])

    assert response.text == "ok"
    assert response.input_tokens == 10
    assert response.output_tokens == 5
    assert response.model == "claude-sonnet-5"
    assert response.cache_creation_input_tokens == 0
    assert response.cache_read_input_tokens == 0
    assert response.cache_creation_1h_input_tokens == 0


def test_generate_captures_cache_token_usage(monkeypatch):
    provider = _make_provider(monkeypatch)

    def _create_with_cache(**kwargs):
        provider._client.messages.calls.append(kwargs)
        return _FakeMessage(
            content=[_FakeBlock(type="text", text="ok")],
            usage=_FakeUsage(
                input_tokens=10,
                output_tokens=5,
                cache_creation_input_tokens=200,
                cache_read_input_tokens=1800,
            ),
        )

    monkeypatch.setattr(provider._client.messages, "create", _create_with_cache)

    response = provider.generate("system", [{"role": "user", "content": "hi"}])

    assert response.cache_creation_input_tokens == 200
    assert response.cache_read_input_tokens == 1800
    assert response.cache_creation_1h_input_tokens == 0


def test_generate_captures_1h_cache_breakdown(monkeypatch):
    provider = _make_provider(monkeypatch)

    def _create_with_1h_breakdown(**kwargs):
        provider._client.messages.calls.append(kwargs)
        return _FakeMessage(
            content=[_FakeBlock(type="text", text="ok")],
            usage=_FakeUsage(
                input_tokens=10,
                output_tokens=5,
                cache_creation_input_tokens=200,
                cache_read_input_tokens=1800,
                cache_creation=_FakeCacheCreation(
                    ephemeral_1h_input_tokens=150, ephemeral_5m_input_tokens=50
                ),
            ),
        )

    monkeypatch.setattr(provider._client.messages, "create", _create_with_1h_breakdown)

    response = provider.generate("system", [{"role": "user", "content": "hi"}])

    assert response.cache_creation_1h_input_tokens == 150


def test_timeout_floor_matches_small_default_output_budget(monkeypatch):
    """The constructor's own `max_output_tokens=4000` default must keep the original 180s floor
    -- a caller that never overrides it (or explicitly wants a small completion budget) still
    gets the "don't hang silently for 25+ minutes" guarantee this timeout exists for."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("meridia.llm.anthropic_provider.anthropic.Anthropic", _FakeAnthropicClient)

    provider = AnthropicProvider(model="claude-sonnet-5")

    assert provider._client.init_kwargs["timeout"] == 180.0


def test_timeout_scales_up_for_larger_configured_output_budget(monkeypatch):
    """Regression for a real production bug (2026-09-07): `configs/budgets.railway.yaml` sets
    `llm_max_output_tokens: 20000`, 5x the constructor's small default, but the per-attempt HTTP
    timeout used to stay flat at 180s regardless -- a value calibrated for the small default,
    never revisited when the larger production config shipped. A call approaching the larger
    budget needs real headroom to actually finish (not just to get flagged as "hung"); this
    asserts the timeout now tracks the configured `max_output_tokens` instead of ignoring it."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("meridia.llm.anthropic_provider.anthropic.Anthropic", _FakeAnthropicClient)

    provider = AnthropicProvider(model="claude-sonnet-5", max_output_tokens=20000)

    assert provider._client.init_kwargs["timeout"] == 900.0


def test_generate_handles_missing_cache_creation_breakdown(monkeypatch):
    """Older/mocked responses may have cache_creation_input_tokens but no `cache_creation`
    breakdown object at all -- the getattr chain must not raise."""
    provider = _make_provider(monkeypatch)

    def _create_without_breakdown(**kwargs):
        provider._client.messages.calls.append(kwargs)
        return _FakeMessage(
            content=[_FakeBlock(type="text", text="ok")],
            usage=_FakeUsage(
                input_tokens=10,
                output_tokens=5,
                cache_creation_input_tokens=200,
                cache_read_input_tokens=1800,
                cache_creation=None,
            ),
        )

    monkeypatch.setattr(provider._client.messages, "create", _create_without_breakdown)

    response = provider.generate("system", [{"role": "user", "content": "hi"}])

    assert response.cache_creation_1h_input_tokens == 0

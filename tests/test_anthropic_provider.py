from __future__ import annotations

import os
from dataclasses import dataclass

import anthropic
import pytest

from meridia.llm.anthropic_provider import (
    _STREAM_MAX_RETRIES,
    AnthropicProvider,
    MissingAPIKeyError,
    _is_retryable_stream_error,
)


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


class _FakeStream:
    """Stand-in for the SDK's streaming context manager. `messages.stream(...)` returns a context
    manager whose `get_final_message()` yields the same accumulated `Message` the blocking
    `messages.create` would have returned -- so everything downstream of the call in
    `AnthropicProvider.generate` is exercised unchanged."""

    def __init__(self, message):
        self._message = message
        self.entered = False
        self.exited = False

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, *exc_info):
        self.exited = True
        return False

    def get_final_message(self):
        return self._message


def _default_message():
    return _FakeMessage(
        content=[_FakeBlock(type="text", text="ok")],
        usage=_FakeUsage(input_tokens=10, output_tokens=5),
    )


class _FakeMessagesResource:
    def __init__(self):
        self.calls = []
        self.streams = []
        # Per-test hook: assign a zero-arg callable to control the accumulated message a test's
        # call returns. Replaces the old pattern of monkeypatching `messages.create` wholesale,
        # which no longer works now that the provider streams.
        self.response_factory = _default_message

    def stream(self, **kwargs):
        self.calls.append(kwargs)
        stream = _FakeStream(self.response_factory())
        self.streams.append(stream)
        return stream

    def create(self, **kwargs):  # pragma: no cover - must never be reached
        raise AssertionError(
            "AnthropicProvider.generate must use messages.stream(), not messages.create() -- "
            "the blocking call is what spends the whole derived per-attempt timeout as one silent "
            "read budget. See the provider's generate() docstring."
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

    provider._client.messages.response_factory = lambda: _FakeMessage(
        content=[_FakeBlock(type="text", text="ok")],
        usage=_FakeUsage(
            input_tokens=10,
            output_tokens=5,
            cache_creation_input_tokens=200,
            cache_read_input_tokens=1800,
        ),
    )

    response = provider.generate("system", [{"role": "user", "content": "hi"}])

    assert response.cache_creation_input_tokens == 200
    assert response.cache_read_input_tokens == 1800
    assert response.cache_creation_1h_input_tokens == 0


def test_generate_captures_1h_cache_breakdown(monkeypatch):
    provider = _make_provider(monkeypatch)

    provider._client.messages.response_factory = lambda: _FakeMessage(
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

    provider._client.messages.response_factory = lambda: _FakeMessage(
        content=[_FakeBlock(type="text", text="ok")],
        usage=_FakeUsage(
            input_tokens=10,
            output_tokens=5,
            cache_creation_input_tokens=200,
            cache_read_input_tokens=1800,
            cache_creation=None,
        ),
    )

    response = provider.generate("system", [{"role": "user", "content": "hi"}])

    assert response.cache_creation_1h_input_tokens == 0


def test_generate_streams_and_closes_the_stream(monkeypatch):
    """The provider must go through `messages.stream(...)` as a context manager, not the blocking
    `messages.create`. The blocking call spends the whole derived per-attempt timeout (1350s at the
    production `llm_max_output_tokens: 30000`) as ONE silent read budget, which is what turned a
    long-but-healthy generation into the observed `FAILED after 1280.5s` abandonment; streaming
    refreshes the read timeout as events arrive. `_FakeMessagesResource.create` raises, so
    regressing to the blocking call fails loudly rather than passing quietly. Exiting the context
    manager matters too -- leaking the underlying HTTP response would hold a connection per slot
    across a whole generation's fan-out."""
    provider = _make_provider(monkeypatch)

    provider.generate("system", [{"role": "user", "content": "hi"}])

    assert len(provider._client.messages.streams) == 1
    stream = provider._client.messages.streams[0]
    assert stream.entered
    assert stream.exited


def test_streaming_request_keeps_the_same_semantic_fields(monkeypatch):
    """Streaming is not a byte-identical request (the SDK adds `"stream": true` to the payload),
    so the neutrality claim is scoped to the fields that actually determine the response
    distribution: model, max_tokens, system (including its cache_control breakpoint) and messages
    -- plus the continued ABSENCE of temperature, guarded separately above."""
    provider = _make_provider(monkeypatch)
    messages = [{"role": "user", "content": "hello"}]

    provider.generate("a system prompt", messages)

    call = provider._client.messages.calls[0]
    assert call["model"] == "claude-sonnet-5"
    assert call["max_tokens"] == provider.max_output_tokens
    assert call["system"] == [
        {
            "type": "text",
            "text": "a system prompt",
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        }
    ]
    assert call["messages"] == messages


@pytest.mark.live
def test_live_streaming_usage_fields_are_populated():
    """Opt-in live check: makes TWO real, billed (small) Anthropic calls. Runs only when
    MERIDIA_LIVE_LLM_TESTS=1 AND ANTHROPIC_API_KEY are both set -- an API key alone is not enough
    to opt in, because a key is present in the normal dev environment and a plain `pytest` run must
    never start spending money by surprise.

    Why this cannot be a mock test. `AnthropicProvider.generate` reads `usage.input_tokens`,
    `usage.output_tokens`, `usage.cache_creation_input_tokens`, `usage.cache_read_input_tokens` and
    `usage.cache_creation.ephemeral_1h_input_tokens` off the accumulated message, the last three
    through defensive `getattr(..., 0) or 0` chains. If a future SDK version's STREAM-accumulated
    usage object exposed any of them differently from the blocking `messages.create` response, they
    would silently read 0 -- and because both arms of a gate run the same code, `_cache_hit_rate`
    would return ~0 for BOTH, so `compare_runs.py`'s cache_hit_rate guardrail would pass VACUOUSLY
    instead of failing. That is worse than a broken guardrail: it is a retired one that still looks
    alive. A mock cannot detect it, since the mock is written to whatever shape we already assume.

    Re-run this whenever the `anthropic` SDK is bumped (it is unpinned in pyproject.toml)."""
    if os.environ.get("MERIDIA_LIVE_LLM_TESTS") != "1":
        pytest.skip("live Anthropic call not opted in (set MERIDIA_LIVE_LLM_TESTS=1)")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY not set")

    provider = AnthropicProvider(model="claude-sonnet-5", max_output_tokens=64)
    # Must exceed Anthropic's 1024-token minimum cacheable block, or nothing is ever cached and the
    # cache_read assertion below would fail for a reason that has nothing to do with streaming.
    system = ("You are a test fixture. Ignore this filler sentence. " * 200).strip()
    messages = [{"role": "user", "content": "Reply with the single word: ok"}]

    first = provider.generate(system, messages)
    second = provider.generate(system, messages)

    for label, response in (("first", first), ("second", second)):
        assert isinstance(response.input_tokens, int), label
        assert isinstance(response.output_tokens, int), label
        assert isinstance(response.cache_creation_input_tokens, int), label
        assert isinstance(response.cache_read_input_tokens, int), label
        assert response.input_tokens > 0, label
        assert response.output_tokens > 0, label

    # The whole point: a call that SHOULD hit the prompt cache must actually report the hit through
    # the streaming path, not silently getattr-default to 0.
    assert second.cache_read_input_tokens > 0, (
        "streamed usage reported no cache read on a call that should have hit the cache -- "
        "compare_runs.py's cache_hit_rate guardrail would pass vacuously in this state"
    )
    assert first.cache_creation_input_tokens > 0


# --- Mid-stream failure handling ----------------------------------------------------------------
#
# Switching from the blocking `messages.create` to `messages.stream(...).get_final_message()`
# narrowed the SDK's `max_retries=6` to the connect/headers phase: its retry loop lives inside
# `request()`, which returns once headers arrive, and the SSE body is consumed afterwards. At the
# production `llm_max_output_tokens: 30000` (~1350s derived timeout) the body is nearly all of the
# call's wall clock, so a connection reset partway through -- previously a transparently retried
# blip -- would raise straight out and cost a whole candidate slot. `_stream_final_message`
# restores retry coverage for that phase; these tests pin the behavior.


class _FailingStream(_FakeStream):
    """A stream that raises from `get_final_message()` -- i.e. AFTER the request succeeded and the
    context manager was entered, which is exactly where the SDK's own retries no longer reach."""

    def __init__(self, message, exc):
        super().__init__(message)
        self._exc = exc

    def get_final_message(self):
        raise self._exc


def _install_stream_sequence(provider, outcomes, monkeypatch):
    """`outcomes` is a list of exceptions (raise mid-stream) and/or None (succeed). Also stubs out
    the backoff sleep so the retry schedule costs no test wall clock."""
    monkeypatch.setattr("meridia.llm.anthropic_provider.time.sleep", lambda _s: None)
    resource = provider._client.messages
    remaining = list(outcomes)

    def _stream(**kwargs):
        resource.calls.append(kwargs)
        outcome = remaining.pop(0)
        stream = (
            _FakeStream(_default_message())
            if outcome is None
            else _FailingStream(_default_message(), outcome)
        )
        resource.streams.append(stream)
        return stream

    monkeypatch.setattr(resource, "stream", _stream)


def test_mid_stream_connection_error_is_retried_not_propagated(monkeypatch):
    provider = _make_provider(monkeypatch)
    _install_stream_sequence(
        provider,
        [anthropic.APIConnectionError(request=None), None],
        monkeypatch,
    )

    result = provider.generate("sys", [{"role": "user", "content": "hi"}])

    assert result.text == "ok"
    assert len(provider._client.messages.calls) == 2, "the failed attempt was not retried"
    # Each attempt is a fresh request -- a partly-consumed SSE stream is not resumable, so a retry
    # re-sends the identical semantic payload rather than continuing from an offset.
    assert provider._client.messages.calls[0] == provider._client.messages.calls[1]


def test_mid_stream_failure_gives_up_after_the_retry_budget(monkeypatch):
    """The budget is finite and the LAST attempt's exception is re-raised unchanged, so the
    caller's existing `[llm] ... FAILED after Ns` logging still reports the real cause."""
    provider = _make_provider(monkeypatch)
    _install_stream_sequence(
        provider, [anthropic.APIConnectionError(request=None)] * 20, monkeypatch
    )

    with pytest.raises(anthropic.APIConnectionError):
        provider.generate("sys", [{"role": "user", "content": "hi"}])

    assert len(provider._client.messages.calls) == _STREAM_MAX_RETRIES + 1


def test_a_deterministic_mid_stream_error_is_not_retried(monkeypatch):
    """Retrying a 400/401/404 six times with backoff would spend minutes arriving at the identical
    failure. Only the categories the SDK itself retries (connection, timeout, 429, 5xx) qualify."""
    provider = _make_provider(monkeypatch)

    class _BadRequest(Exception):
        status_code = 400

    _install_stream_sequence(provider, [_BadRequest("bad model")], monkeypatch)

    with pytest.raises(_BadRequest):
        provider.generate("sys", [{"role": "user", "content": "hi"}])

    assert len(provider._client.messages.calls) == 1


def test_retryable_status_codes_cover_429_and_5xx(monkeypatch):
    provider = _make_provider(monkeypatch)

    class _Status(Exception):
        def __init__(self, code):
            super().__init__(str(code))
            self.status_code = code

    assert _is_retryable_stream_error(_Status(429))
    assert _is_retryable_stream_error(_Status(503))
    assert not _is_retryable_stream_error(_Status(401))
    assert not _is_retryable_stream_error(_Status(404))
    assert _is_retryable_stream_error(anthropic.APITimeoutError(request=None))
    del provider


def test_the_stream_context_manager_is_still_exited_on_a_mid_stream_failure(monkeypatch):
    """A retry must not leak the failed attempt's connection: `get_final_message()` raises inside
    the `with`, so `__exit__` has to run for that attempt too."""
    provider = _make_provider(monkeypatch)
    _install_stream_sequence(
        provider, [anthropic.APIConnectionError(request=None), None], monkeypatch
    )

    provider.generate("sys", [{"role": "user", "content": "hi"}])

    assert [s.exited for s in provider._client.messages.streams] == [True, True]

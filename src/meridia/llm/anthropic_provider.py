from __future__ import annotations

import os
import random
import time

import anthropic

from meridia.llm.provider import LLMResponse


class MissingAPIKeyError(RuntimeError):
    pass


# Call-site retry budget for the STREAMING half of a request. Matches the `max_retries=6` handed
# to the SDK client below on purpose -- see `_STREAM_RETRYABLE` and `generate`'s docstring for why
# the SDK's own budget does not cover this phase.
_STREAM_MAX_RETRIES = 6
_STREAM_BACKOFF_BASE_SECONDS = 0.5
_STREAM_BACKOFF_MAX_SECONDS = 30.0

# What counts as a transient mid-stream failure. Deliberately the same categories the SDK itself
# retries in `request()` -- connection errors, timeouts, 429 and 5xx -- and nothing else: a 400
# (bad request), a 401 (bad key) or a 404 (bad model) is deterministic, and retrying it six times
# with backoff would just spend minutes arriving at the same failure. APIStatusError is filtered
# by status code rather than by class for that reason.
_STREAM_RETRYABLE = (anthropic.APIConnectionError, anthropic.APITimeoutError)


def _is_retryable_stream_error(exc: BaseException) -> bool:
    if isinstance(exc, _STREAM_RETRYABLE):
        return True
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and (status == 429 or status >= 500)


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
        # Explicit per-attempt timeout, DERIVED from `max_output_tokens` rather than a flat
        # constant: a hardcoded `timeout=180.0` here was found (2026-09-07, live on Railway,
        # `[llm] gen=1 slot=1 attempt=0 FAILED after 1280.5s` -- ~6 retries x 180s + backoff, the
        # exact APITimeoutError-after-max_retries pattern RESEARCH_LOG's Phase 1 gate also hit) to
        # have been calibrated for this constructor's `max_output_tokens=4000` DEFAULT and never
        # revisited when `configs/budgets.railway.yaml` bumped the production value to
        # `llm_max_output_tokens` (20000 at the time of that incident, 30000 today -- 7.5x the
        # constructor default), with no corresponding timeout change. A
        # call generating anywhere near that cap plausibly needs more than 180s even without
        # anything actually being wrong (observed successful calls in the same run already ran
        # 1000s+ under the old flat timeout, showing real headroom exists once the response starts
        # streaming back -- it's specifically a SLOW OR STALLED start, or a stretch with no bytes
        # arriving, that a too-tight timeout kills prematurely on a large-output config). Scaled
        # linearly from that original 180s-at-4000-tokens calibration point (so a caller still on
        # the small default gets exactly the original 180s -- no behavior change there), floored
        # at 180s for anything smaller.
        #
        # WORKED EXAMPLE, KEPT CURRENT: the production value is `llm_max_output_tokens: 30000`
        # (configs/budgets.railway.yaml), which derives 180 * 30000/4000 = **1350s (22.5 min)**.
        # This paragraph previously worked the example through 20000 -> 900s; that number expired
        # when commit 458486e raised the config 20000 -> 30000. The derivation is
        # config-dependent by construction, so re-check it against
        # `configs/budgets.railway.yaml` rather than trusting the number written here whenever
        # that config moves. (The companion assertions in tests/test_anthropic_provider.py pin the
        # FORMULA at two points, not the production config value, so they stay green across such a
        # bump -- which is exactly why this comment, and not a test, is what goes stale.)
        #
        # The old claim that 1350s is "comfortably above every successful call duration observed"
        # is likewise not something this file can vouch for: those observations were made under
        # the previous 900s derivation and were never re-measured after the bump. Nothing in the
        # DB recorded call durations at all until `llm_calls.duration_seconds` was added, so the
        # honest statement is that this timeout is derived, not calibrated. Retuning it toward a
        # measured p99 is deliberately deferred until that column has real data (see
        # ~/.claude/plans/meridia-gate-perf.md P4-3) -- abandoning a call that would have succeeded
        # turns its slot into a no-candidate, so this is a correctness dial, not just a speed one.
        #
        # A call that still exceeds this raises (retried up to max_retries times) instead of
        # hanging indefinitely. Note that under the streaming call in generate() the read timeout
        # is refreshed as stream events arrive, rather than being one silent end-to-end budget --
        # and that `max_retries` covers only the connect/headers phase there, with
        # `_stream_final_message`'s own loop covering the streamed body.
        timeout_seconds = max(180.0, 180.0 * max_output_tokens / 4000.0)
        self._client = anthropic.Anthropic(api_key=api_key, max_retries=6, timeout=timeout_seconds)

    def _stream_final_message(self, system: str, messages: list[dict]):
        """One `messages.stream(...)` request, retried at THIS call site on a transient failure.

        Why this loop exists on top of the client's `max_retries=6`: the SDK's retry loop lives
        inside `request()`, which returns as soon as response HEADERS arrive. A blocking
        `messages.create` consumes the whole body inside that call, so its retries covered the
        entire request/response cycle. `messages.stream(...).get_final_message()` consumes the SSE
        body AFTER `request()` has already returned -- so switching to streaming silently narrowed
        the SDK's coverage to the connect/headers phase only, and a connection reset partway
        through a long generation now raises straight out of `get_final_message()` with nothing
        retrying it. At the production `llm_max_output_tokens: 30000` the streamed body is the
        overwhelming majority of the call's ~1350s wall clock, i.e. almost all of the exposure.
        The cost of not retrying is a whole candidate slot lost to what used to be an
        automatically-handled blip.

        This restores retry coverage for that phase rather than reproducing the SDK's machinery:
        the whole `with stream(...) as s: s.get_final_message()` block is re-attempted from
        scratch (a partially-consumed SSE stream is not resumable -- there is no
        continue-from-offset in the Messages API), so a retry is a fresh, fully-billed request.
        That is the same tradeoff `max_retries=6` already accepted for the connect phase.

        Only transient categories retry (`_is_retryable_stream_error`); anything deterministic
        propagates on the first attempt. Backoff is exponential with jitter, matching the SDK's
        convention, and the final attempt's exception is re-raised unchanged so the caller's
        existing `[llm] ... FAILED after Ns` logging keeps reporting the real cause."""
        last_exc: BaseException | None = None
        for attempt in range(_STREAM_MAX_RETRIES + 1):
            try:
                with self._client.messages.stream(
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
                ) as stream:
                    return stream.get_final_message()
            except Exception as exc:
                if attempt >= _STREAM_MAX_RETRIES or not _is_retryable_stream_error(exc):
                    raise
                last_exc = exc
                delay = min(
                    _STREAM_BACKOFF_MAX_SECONDS, _STREAM_BACKOFF_BASE_SECONDS * (2**attempt)
                )
                time.sleep(delay * (0.5 + random.random() / 2.0))
        raise last_exc  # pragma: no cover - unreachable; the loop either returns or raises

    def generate(self, system: str, messages: list[dict]) -> LLMResponse:
        """Deliberately omits `temperature`: the Messages API defaults it to 1.0 (its maximum)
        when unset, so every call already samples at maximum temperature. Phase 2 (docs/ROADMAP.md
        2.3, ~/.claude/plans/llm-mutation-loop-improvements.md's Phase 2d) considered and DROPPED
        adding a per-sibling `temperature` parameter for exactly this reason -- it could only ever
        REDUCE diversity from where it already sits, the opposite of Phase 2's goal. Direction
        assignment (llm/directions.py) is the diversity lever instead. Do not reintroduce a
        `temperature` kwarg here without re-deriving why this was rejected -- see
        `tests/test_anthropic_provider.py::test_generate_never_sends_temperature`, a regression
        guard against exactly that.

        Uses `messages.stream(...).get_final_message()` rather than a blocking `messages.create`.
        This is NOT a byte-identical request -- the SDK adds `"stream": true` to the payload -- but
        it is a semantically identical one: same model, same max_tokens, same system blocks (same
        cache_control), same messages, still no temperature. What changes is the failure mode, and
        that is the point: a blocking create at the production `llm_max_output_tokens: 30000`
        spends its whole derived per-attempt timeout (1350s) as ONE silent read budget, so a long
        generation that is progressing normally is indistinguishable from a stalled connection and
        can be killed after the fact -- the observed `[llm] gen=1 slot=1 attempt=0 FAILED after
        1280.5s` class of failure, which costs a whole generation slot and, because the generation
        barrier waits on every future, stalls the run. Streaming refreshes the read timeout as
        events arrive, so the timeout goes back to meaning "nothing is coming back" instead of
        "this took a while". The one thing streaming COSTS is retry coverage of the body, which
        the SDK's `max_retries` no longer reaches once `request()` has returned its headers --
        `_stream_final_message` restores that, and its docstring is where the reasoning lives.

        Output distribution is unaffected: sampling is unchanged (temperature is still unset, i.e.
        1.0) and `get_final_message()` returns the same accumulated `Message` shape the blocking
        call returns, including `usage`. That last part is the one thing a mock cannot prove -- the
        usage fields below are read through defensive `getattr(..., 0) or 0` chains, so if the
        accumulated usage object ever exposed them differently they would silently read 0 for
        BOTH arms of a gate, and `compare_runs.py`'s `cache_hit_rate` guardrail would pass
        vacuously rather than fail loudly. See
        `tests/test_anthropic_provider.py::test_live_streaming_usage_fields_are_populated`, an
        opt-in live check (skipped without an API key) to re-run whenever the SDK is bumped."""
        response = self._stream_final_message(system, messages)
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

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
        # is refreshed as stream events arrive, rather than being one silent end-to-end budget.
        timeout_seconds = max(180.0, 180.0 * max_output_tokens / 4000.0)
        self._client = anthropic.Anthropic(api_key=api_key, max_retries=6, timeout=timeout_seconds)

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
        "this took a while".

        Output distribution is unaffected: sampling is unchanged (temperature is still unset, i.e.
        1.0) and `get_final_message()` returns the same accumulated `Message` shape the blocking
        call returns, including `usage`. That last part is the one thing a mock cannot prove -- the
        usage fields below are read through defensive `getattr(..., 0) or 0` chains, so if the
        accumulated usage object ever exposed them differently they would silently read 0 for
        BOTH arms of a gate, and `compare_runs.py`'s `cache_hit_rate` guardrail would pass
        vacuously rather than fail loudly. See
        `tests/test_anthropic_provider.py::test_live_streaming_usage_fields_are_populated`, an
        opt-in live check (skipped without an API key) to re-run whenever the SDK is bumped."""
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
            response = stream.get_final_message()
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

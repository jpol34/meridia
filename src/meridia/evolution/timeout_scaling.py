"""Phase 3 follow-up (docs/ROADMAP.md): a cadence-aware per-item sandbox timeout, found live during
the Phase 3 B1 re-gate (2026-09-08/09) -- `FunnelConfig.per_star_timeout_seconds` is a single flat
wall-clock kill applied identically to every (star, case, seed) sandbox call, but ~8% of this
project's stars are TESS 20-second fast-cadence products with ~5.5-6x the sample count of a normal
2-minute-cadence star (109,000-118,000 vs ~20,000 points; see RESEARCH_LOG.md's dated entry for the
specific TICs and numbers). Any reasonably thorough candidate (segmented detrending, per-cycle
refinement, ...) does proportionally more work on those stars and disproportionately times out on
them -- independent of algorithm quality, a bias in the harness rather than a candidate defect.

Deliberately part of `FunnelConfig` (a nested field, see `FunnelConfig.timeout_scaling`), NOT a
separate sibling config with its own excluded hash the way `PropertyCheckConfig` is. A property
check only changes which already-broken candidates get filtered at stage1; this dial changes which
sandbox calls get killed and therefore which items become `crashed`/`not_recovered` rows feeding
`recall_by_case` -> `F(q)` -> `pauc` -> the promotion bootstrap (`configs/budgets.railway.yaml`'s
own comment on `per_star_timeout_seconds` says this explicitly) -- it is scope-defining in exactly
the way `FunnelConfig`'s other fields already are, and `evolution/loop.py::_hash_funnel_config`
already hashes `FunnelConfig` as a whole. Excluding it from that hash (the `PropertyCheckConfig`
pattern) would let dial-on and dial-off runs share one archive scope key and mix stage3 rows scored
under two different timeout regimes into one promotion history -- silently wrong. Nesting it here
means the existing whole-config hash covers it for free, with no new schema, no new CLI flag, no
new `runs` column, and no new resume-mismatch check to build or forget.

Ships enabled=False (byte-identical to today's flat-timeout behavior). Revisit trigger: reopen only
once a dedicated two-arm A/B gate has run with `enabled: true` on one arm and reported that
`at_or_above_timeout` (scripts/benchmark_eval_throughput.py) falls, that no star's timeout
decreased, and that the pAUC/promotion effect is measured rather than assumed. That benchmark
script's `at_or_above_timeout` statistic currently compares against a single flat `timeout_seconds`
and needs its own per-item rework before such a gate is meaningful -- see its module docstring.
Status as of this commit: gate NOT YET RUN; the benchmark rework NOT YET BUILT. Do not flip
`enabled: true` in any shipped config until both exist.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field


class TimeoutScalingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # OFF by default -- see module docstring's revisit trigger. When False, every function below
    # is a pure pass-through to today's flat `per_star_timeout_seconds` behavior.
    enabled: bool = False
    # The sample count `per_star_timeout_seconds` is calibrated against -- a normal 2-minute-cadence
    # star in this project's dataset has ~20,000 samples. Dataset-shaped, not universal: revisit if
    # the manifest's typical star size changes (e.g. a future multi-sector-stitched expansion).
    # gt=0 (not ge=0): scaled_timeout_seconds/make_timeout_resolver already treat a non-positive
    # value as degenerate and fall back to the flat base timeout, so a config-level bound here
    # turns a typo (e.g. 0 or a negative) into a startup error instead of a silently inert dial --
    # the runtime fallback in those functions is defense-in-depth for a value that changes after
    # validation, not a substitute for validating the config itself.
    reference_samples: int = Field(default=20_000, gt=0)
    # Absolute ceiling in seconds, not a multiplier on `per_star_timeout_seconds` -- kept legible
    # against `max_candidate_runtime_seconds` and stable if that base value is ever retuned.
    # 150.0 = ~7.5x today's 20.0s base, with ~27% headroom over the largest fast-cadence star
    # measured in this dataset (~118,000 samples -> 5.9x -> ~118s) so a modest dataset refresh
    # isn't clipped, while still bounding a runaway/pathological item to a fixed wall-clock cost
    # rather than letting it hold a worker indefinitely.
    max_timeout_seconds: float = Field(default=150.0, gt=0)


def scaled_timeout_seconds(base_seconds: float, n_samples: int, cfg: TimeoutScalingConfig) -> float:
    """Pure, deterministic: a function of (base_seconds, n_samples, cfg) only -- no clock, no I/O,
    no global/concurrency state. `n_samples` is the star's OWN sample count, invariant across every
    candidate/case/seed evaluating it (injection/control-scrambling/property-probe time-shift all
    preserve array length -- see funnel.py's callers), which is what makes the resulting timeout
    fair across candidates: two candidates evaluating the same star get the identical deadline.

    Floor is always `base_seconds` (never less than today's flat behavior, so enabling this can
    only move items away from the timeout, never toward it) and the ceiling is
    `cfg.max_timeout_seconds` (never more, so a pathological/runaway item still can't hold a worker
    indefinitely) -- unless `base_seconds` itself already exceeds the ceiling, in which case the
    ceiling silently stops mattering and `base_seconds` wins; see `make_timeout_resolver`'s guard
    against shipping that combination without a warning."""
    if not cfg.enabled:
        return base_seconds
    if cfg.reference_samples <= 0 or n_samples <= 0:
        return base_seconds
    scale = max(1.0, n_samples / float(cfg.reference_samples))
    return min(max(base_seconds, base_seconds * scale), max(base_seconds, cfg.max_timeout_seconds))


def make_timeout_resolver(
    base_seconds: float, cfg: TimeoutScalingConfig
) -> Callable[[object], float] | None:
    """Returns `None` when the dial is off, so the caller (sandbox/pool.py's dispatch loop) takes
    the exact pre-existing code path rather than a scaling path that happens to compute the same
    number -- the byte-identical-no-op guarantee is structural, not numerical.

    When on, returns a resolver `(time_arr) -> effective_timeout_seconds`, meant to be called
    exactly once per item, AFTER the star's prepared time array is available and BEFORE the
    sandbox deadline is armed (see sandbox/pool.py::_dispatch_loop and _InlineSandboxPool._loop)."""
    if not cfg.enabled:
        return None
    if cfg.max_timeout_seconds <= base_seconds:
        # Not an error -- scaled_timeout_seconds's floor/ceiling logic degrades gracefully to
        # base_seconds in this case -- but it silently makes the whole dial a no-op, which is easy
        # to ship by accident (e.g. editing per_star_timeout_seconds upward without noticing this
        # config exists). Warn once at construction time rather than fail every star silently.
        warnings.warn(
            f"TimeoutScalingConfig.max_timeout_seconds ({cfg.max_timeout_seconds}) <= base "
            f"per_star_timeout_seconds ({base_seconds}) -- scaling is enabled but every star will "
            "resolve to exactly the flat base timeout. Raise max_timeout_seconds or disable the "
            "dial.",
            stacklevel=2,
        )

    def _resolve(time_arr) -> float:
        return scaled_timeout_seconds(base_seconds, int(len(time_arr)), cfg)

    return _resolve

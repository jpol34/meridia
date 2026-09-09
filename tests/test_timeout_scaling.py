from __future__ import annotations

import pytest
from pydantic import ValidationError

from meridia.evolution.timeout_scaling import (
    TimeoutScalingConfig,
    make_timeout_resolver,
    scaled_timeout_seconds,
)


def test_disabled_config_is_a_pure_no_op():
    cfg = TimeoutScalingConfig()
    assert cfg.enabled is False
    assert scaled_timeout_seconds(20.0, 118_000, cfg) == 20.0
    assert scaled_timeout_seconds(20.0, 1, cfg) == 20.0


def test_disabled_config_resolver_is_none():
    """The structural no-op guarantee: `make_timeout_resolver` returns None (not a resolver that
    happens to compute the same number) so sandbox/pool.py's dispatch loop takes the exact
    pre-existing code path when the dial is off."""
    assert make_timeout_resolver(20.0, TimeoutScalingConfig()) is None


def test_floor_never_below_base_seconds():
    cfg = TimeoutScalingConfig(enabled=True, reference_samples=20_000, max_timeout_seconds=150.0)
    assert scaled_timeout_seconds(20.0, 1, cfg) == 20.0
    assert scaled_timeout_seconds(20.0, 0, cfg) == 20.0
    assert scaled_timeout_seconds(20.0, 19_999, cfg) == 20.0


def test_ceiling_never_above_max_timeout_seconds():
    cfg = TimeoutScalingConfig(enabled=True, reference_samples=20_000, max_timeout_seconds=150.0)
    assert scaled_timeout_seconds(20.0, 1_000_000, cfg) == 150.0


def test_real_ratio_from_the_live_finding():
    """The actual numbers from the fast-cadence stars found in the live gate."""
    cfg = TimeoutScalingConfig(enabled=True, reference_samples=20_000, max_timeout_seconds=150.0)
    assert scaled_timeout_seconds(20.0, 118_000, cfg) == pytest.approx(118.0)
    assert scaled_timeout_seconds(20.0, 20_000, cfg) == 20.0


def test_determinism_same_length_same_result():
    cfg = TimeoutScalingConfig(enabled=True)
    a = scaled_timeout_seconds(20.0, 109_000, cfg)
    b = scaled_timeout_seconds(20.0, 109_000, cfg)
    assert a == b


def test_non_positive_reference_samples_or_max_timeout_rejected_at_construction():
    """gt=0 bounds turn a config typo (0 or negative) into a startup error rather than a silently
    inert dial -- confirmed for both fields."""
    with pytest.raises(ValidationError):
        TimeoutScalingConfig(enabled=True, reference_samples=0)
    with pytest.raises(ValidationError):
        TimeoutScalingConfig(enabled=True, reference_samples=-1)
    with pytest.raises(ValidationError):
        TimeoutScalingConfig(enabled=True, max_timeout_seconds=0.0)


def test_degenerate_reference_samples_falls_back_to_base_as_defense_in_depth():
    """scaled_timeout_seconds's own non-positive guard is defense-in-depth for a config that
    bypassed validation (e.g. via model_construct), not the primary safeguard -- that's the gt=0
    Field bound, tested above. Construct one directly to exercise this runtime fallback path."""
    cfg = TimeoutScalingConfig.model_construct(
        enabled=True, reference_samples=0, max_timeout_seconds=150.0
    )
    assert scaled_timeout_seconds(20.0, 118_000, cfg) == 20.0


def test_extra_field_rejected():
    with pytest.raises(ValidationError):
        TimeoutScalingConfig.model_validate({"enabled": True, "not_a_real_field": 1})


def test_make_timeout_resolver_computes_from_array_length():
    cfg = TimeoutScalingConfig(enabled=True, reference_samples=20_000, max_timeout_seconds=150.0)
    resolver = make_timeout_resolver(20.0, cfg)
    assert resolver is not None
    assert resolver([0.0] * 118_000) == pytest.approx(118.0)
    assert resolver([0.0] * 20_000) == 20.0


def test_self_disabling_ceiling_warns(recwarn):
    """cfg.max_timeout_seconds <= base_seconds silently makes the dial a no-op for every star --
    not an error (scaled_timeout_seconds degrades gracefully), but easy to ship by accident, so
    make_timeout_resolver warns once at construction time."""
    cfg = TimeoutScalingConfig(enabled=True, max_timeout_seconds=10.0)
    resolver = make_timeout_resolver(20.0, cfg)
    assert resolver is not None
    assert any("max_timeout_seconds" in str(w.message) for w in recwarn.list)
    # And the degraded behavior itself: every star gets exactly the base timeout regardless.
    assert resolver([0.0] * 1_000_000) == 20.0

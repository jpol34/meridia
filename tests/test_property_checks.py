from __future__ import annotations

from pathlib import Path

import pytest

from meridia.evolution.failure_artifacts import classify_failure_kind
from meridia.evolution.property_checks import (
    PropertyCheckConfig,
    check_constant_score,
    check_determinism,
    check_time_shift,
    format_property_violations,
    load_property_check_config,
)


def _row(top_score, injected_rp_rs=0.12):
    return {"top_score": top_score, "injected_rp_rs": injected_rp_rs, "case": "easy"}


# --- check_constant_score ------------------------------------------------------------------


def test_constant_score_identical_across_nine_items_is_a_violation():
    rows = [_row(0.5) for _ in range(9)]
    violation = check_constant_score(rows, PropertyCheckConfig())
    assert violation is not None
    assert violation.kind == "constant_score"


def test_constant_score_below_min_items_is_none():
    rows = [_row(0.5) for _ in range(3)]
    assert check_constant_score(rows, PropertyCheckConfig()) is None


def test_constant_score_all_none_is_none():
    rows = [_row(None) for _ in range(9)]
    assert check_constant_score(rows, PropertyCheckConfig()) is None


def test_constant_score_one_differing_value_is_none():
    rows = [_row(0.5) for _ in range(8)] + [_row(0.9)]
    assert check_constant_score(rows, PropertyCheckConfig()) is None


def test_constant_score_ignores_control_rows():
    # Nine control (non-injected) rows with identical scores must NOT trigger a violation --
    # only injected rows count.
    rows = [_row(0.5, injected_rp_rs=None) for _ in range(9)]
    assert check_constant_score(rows, PropertyCheckConfig()) is None


def test_constant_score_disabled_is_none():
    rows = [_row(0.5) for _ in range(9)]
    cfg = PropertyCheckConfig(constant_score_enabled=False)
    assert check_constant_score(rows, cfg) is None


# --- check_time_shift -----------------------------------------------------------------------


def test_time_shift_small_delta_is_none():
    assert check_time_shift(3.500, 3.501, PropertyCheckConfig()) is None


def test_time_shift_harmonic_jump_is_a_violation():
    violation = check_time_shift(3.5, 7.0, PropertyCheckConfig())
    assert violation is not None
    assert violation.kind == "time_shift_variance"


def test_time_shift_baseline_none_is_none():
    assert check_time_shift(None, 3.5, PropertyCheckConfig()) is None
    assert check_time_shift(None, None, PropertyCheckConfig()) is None


def test_time_shift_shifted_none_with_baseline_present_is_a_violation():
    violation = check_time_shift(3.5, None, PropertyCheckConfig())
    assert violation is not None
    assert violation.kind == "time_shift_variance"


def test_time_shift_disabled_is_none():
    cfg = PropertyCheckConfig(time_shift_enabled=False)
    assert check_time_shift(3.5, 7.0, cfg) is None


# --- check_determinism -----------------------------------------------------------------------


def test_determinism_identical_is_none():
    assert check_determinism((3.5, 0.9), (3.5, 0.9), PropertyCheckConfig()) is None


def test_determinism_last_digit_differing_is_a_violation():
    violation = check_determinism((3.5, 0.9), (3.5, 0.9000001), PropertyCheckConfig())
    assert violation is not None
    assert violation.kind == "nondeterministic"


def test_determinism_period_differing_is_a_violation():
    violation = check_determinism((3.5, 0.9), (3.50001, 0.9), PropertyCheckConfig())
    assert violation is not None
    assert violation.kind == "nondeterministic"


def test_determinism_disabled_is_none():
    cfg = PropertyCheckConfig(determinism_enabled=False)
    assert check_determinism((3.5, 0.9), (3.5, 0.9999), cfg) is None


# --- cross-module contract -------------------------------------------------------------------


def test_format_property_violations_classifies_as_property_violation():
    from meridia.evolution.property_checks import PropertyViolation

    rendered = format_property_violations(
        [PropertyViolation(kind="constant_score", detail="all scores identical")]
    )
    assert rendered.startswith("property check failed")
    assert classify_failure_kind(status="rejected_at_stage1", stage="stage1", error=rendered) == (
        "property_violation"
    )


def test_format_property_violations_renders_multiple_kinds_semicolon_joined():
    from meridia.evolution.property_checks import PropertyViolation

    rendered = format_property_violations(
        [
            PropertyViolation(kind="constant_score", detail="d1"),
            PropertyViolation(kind="time_shift_variance", detail="d2"),
        ]
    )
    assert "constant_score (d1)" in rendered
    assert "time_shift_variance (d2)" in rendered
    assert rendered.index("constant_score") < rendered.index("time_shift_variance")


# --- load_property_check_config ---------------------------------------------------------------


def test_load_property_check_config_reads_real_config_file():
    cfg = load_property_check_config(Path("configs/property_checks.yaml"))
    assert cfg.enabled is False
    assert cfg.constant_score_min_items == 4


def test_property_check_config_rejects_unknown_fields():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        PropertyCheckConfig.model_validate({"enabled": False, "not_a_real_field": 1})

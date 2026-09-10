"""Tests for evaluation/promotion_gate.py (Phase 5.5-B: pre-promotion real-data sanity gate).

Mirrors tests/test_racing.py's isolation style, but at the boundary one level up: rather than
exercising the real reliability-check battery, `check_promotion_candidate` is tested by
monkeypatching `promotion_gate_module.run_reliability_check` to return canned
`ReliabilityCheckReport` fixtures -- the module's own job is purely to classify whatever comes back
into the infra/inconclusive vs. detection-outcome buckets described in its module docstring, not to
re-verify reliability_check.py's own battery logic (already covered by tests/test_reliability_check.py).
"""

from __future__ import annotations

import meridia.evaluation.promotion_gate as promotion_gate_module
from meridia.evaluation.promotion_gate import check_promotion_candidate
from meridia.evaluation.reliability_check import ReliabilityCheckReport, ReliabilitySourceResult

_ARGS = dict(
    store=None,
    scope_key="m:f:1",
    selection_config=None,
    manifest=None,
    cache_dir=None,
    seed=1,
    q=0.10,
    per_star_timeout_seconds=20.0,
    max_wall_clock_seconds=900.0,
    far_cap=0.50,
    candidate_id=42,
    source_code="def detect(...): ...",
    star_cache=None,
    max_stars=15,
)


def _champion_result(
    candidate_id: int | None = 42,
    threshold: float | None = 1.0,
    inverted_far: float | None = 0.1,
    inverted_scrambled_far: float | None = 0.1,
) -> ReliabilitySourceResult:
    return ReliabilitySourceResult(
        label="champion",
        candidate_id=candidate_id,
        n_stars_scored=15,
        threshold=threshold,
        scr_variant_far=0.1,
        identity_far=0.0,
        inverted_far=inverted_far,
        inverted_scrambled_far=inverted_scrambled_far,
    )


def _report(**overrides) -> ReliabilityCheckReport:
    defaults = dict(
        scope_key="m:f:1",
        q=0.10,
        champion_is_baseline=False,
        n_stars_total=15,
        n_stars_evaluated=15,
        budget_exhausted=False,
        champion=_champion_result(),
        bls_baseline=None,
        errors=[],
    )
    defaults.update(overrides)
    return ReliabilityCheckReport(**defaults)


def test_check_promotion_candidate_pass(monkeypatch):
    monkeypatch.setattr(promotion_gate_module, "run_reliability_check", lambda *a, **kw: _report())
    result = check_promotion_candidate(**_ARGS)
    assert result.ran is True
    assert result.passed is True
    assert result.inverted_far == 0.1
    assert result.inverted_scrambled_far == 0.1
    assert result.infra_error is None


def test_check_promotion_candidate_fail_over_cap(monkeypatch):
    monkeypatch.setattr(
        promotion_gate_module,
        "run_reliability_check",
        lambda *a, **kw: _report(champion=_champion_result(inverted_far=0.9)),
    )
    result = check_promotion_candidate(**_ARGS)
    assert result.ran is True
    assert result.passed is False
    assert result.inverted_far == 0.9


def test_check_promotion_candidate_crash_is_infra_not_veto(monkeypatch):
    def _raise(*a, **kw):
        raise RuntimeError("MAST is down")

    monkeypatch.setattr(promotion_gate_module, "run_reliability_check", _raise)
    result = check_promotion_candidate(**_ARGS)
    assert result.ran is False
    assert result.passed is None
    assert "MAST is down" in result.infra_error


def test_check_promotion_candidate_none_report_is_infra(monkeypatch):
    monkeypatch.setattr(promotion_gate_module, "run_reliability_check", lambda *a, **kw: None)
    result = check_promotion_candidate(**_ARGS)
    assert result.ran is False
    assert result.passed is None
    assert result.infra_error is not None


def test_check_promotion_candidate_baseline_degrade_is_infra_not_pass(monkeypatch):
    """The hazard the adversarial review flagged: if the requested candidate's source degraded to
    baseline-only reporting inside reliability_check.py (empty/invalid source), the returned
    report's "champion" numbers are really the BLS baseline's, which would trivially clear a
    real_far_cap -- this must never read as a pass."""
    monkeypatch.setattr(
        promotion_gate_module,
        "run_reliability_check",
        lambda *a, **kw: _report(
            champion_is_baseline=True,
            champion=_champion_result(
                candidate_id=None, inverted_far=0.0, inverted_scrambled_far=0.0
            ),
        ),
    )
    result = check_promotion_candidate(**_ARGS)
    assert result.ran is False
    assert result.passed is None
    assert "baseline" in result.infra_error.lower()


def test_check_promotion_candidate_identity_mismatch_is_infra(monkeypatch):
    monkeypatch.setattr(
        promotion_gate_module,
        "run_reliability_check",
        lambda *a, **kw: _report(champion=_champion_result(candidate_id=999)),
    )
    result = check_promotion_candidate(**_ARGS)
    assert result.ran is False
    assert result.passed is None
    assert "mismatch" in result.infra_error.lower()


def test_check_promotion_candidate_budget_exhausted_is_infra(monkeypatch):
    monkeypatch.setattr(
        promotion_gate_module,
        "run_reliability_check",
        lambda *a, **kw: _report(budget_exhausted=True),
    )
    result = check_promotion_candidate(**_ARGS)
    assert result.ran is False
    assert result.passed is None


def test_check_promotion_candidate_too_few_stars_is_infra(monkeypatch):
    monkeypatch.setattr(
        promotion_gate_module,
        "run_reliability_check",
        lambda *a, **kw: _report(n_stars_evaluated=1),
    )
    result = check_promotion_candidate(**_ARGS)
    assert result.ran is False
    assert result.passed is None


def test_check_promotion_candidate_no_threshold_is_infra(monkeypatch):
    monkeypatch.setattr(
        promotion_gate_module,
        "run_reliability_check",
        lambda *a, **kw: _report(
            champion=_champion_result(
                threshold=None, inverted_far=None, inverted_scrambled_far=None
            )
        ),
    )
    result = check_promotion_candidate(**_ARGS)
    assert result.ran is False
    assert result.passed is None


def test_check_promotion_candidate_forwards_gate_config_to_reliability_check(monkeypatch):
    """The gate must actually pass champion_override/include_baseline=False/max_stars through --
    a regression against silently reverting to the full paired-baseline battery in the promotion
    hot path."""
    captured = {}

    def _capture(*args, **kwargs):
        captured.update(kwargs)
        return _report()

    monkeypatch.setattr(promotion_gate_module, "run_reliability_check", _capture)
    check_promotion_candidate(**_ARGS)
    assert captured["include_baseline"] is False
    assert captured["max_stars"] == 15
    assert captured["champion_override"].candidate_id == 42
    assert captured["champion_override"].source_code == "def detect(...): ..."
    assert captured["champion_override"].is_baseline is False

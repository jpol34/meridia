"""Tests for the trapezoid-template-bank reference detector
(detectors/reference/trapezoid_gof.py) -- the other half of the shape-GOF ablation described in
that module's docstring and docs/ROADMAP.md's Phase 5.5 entry."""

from __future__ import annotations

import numpy as np

from meridia.detectors.reference.trapezoid_gof import _INGRESS_FRACTIONS, TrapezoidGOFDetector
from meridia.injection.inject import InjectionParams, inject_transit


def test_trapezoid_gof_recovers_obvious_signal(synthetic_light_curve):
    time, flux, flux_err = synthetic_light_curve
    true_period = 3.5
    params = InjectionParams(
        period_days=true_period, rp_rs=0.08, t0_btjd=1.0, inclination_deg=89.0, a_rs=10.0
    )
    injected = inject_transit(time, flux, params)

    result = TrapezoidGOFDetector().detect(time, injected, flux_err)

    assert len(result.candidates) > 0
    top = result.candidates[0]
    assert abs(top.period_days - true_period) / true_period < 0.01
    assert top.depth_ppm is not None and top.depth_ppm > 0
    assert np.isfinite(top.score)


def test_trapezoid_gof_scores_separate_injected_from_clean(synthetic_light_curve):
    time, flux, flux_err = synthetic_light_curve
    params = InjectionParams(
        period_days=4.2, rp_rs=0.03, t0_btjd=1.3, inclination_deg=89.5, a_rs=12.0
    )
    injected = inject_transit(time, flux, params)

    detector = TrapezoidGOFDetector()
    score_injected = detector.detect(time, injected, flux_err).candidates[0].score
    score_clean = detector.detect(time, flux, flux_err).candidates[0].score

    assert score_injected > 3.0 * score_clean


def test_trapezoid_gof_score_is_delta_chi2_statistic(synthetic_light_curve):
    """The detection statistic must be reported as delta-chi2 vs a flat null -- deliberately the
    shape-GOF technique this project's system prompt bans as a primary statistic at N>=2, built
    here only as a hand-written quarantined reference for measurement (see module docstring)."""
    time, flux, flux_err = synthetic_light_curve
    params = InjectionParams(
        period_days=3.5, rp_rs=0.1, t0_btjd=1.0, inclination_deg=89.0, a_rs=9.0
    )
    injected = inject_transit(time, flux, params)
    result = TrapezoidGOFDetector().detect(time, injected, flux_err)
    top = result.candidates[0]
    assert top.score > 1.0
    assert result.metadata["statistic"] == "delta_chi2_vs_flat_null"
    assert result.metadata["shape_bank_ingress_fractions"] == list(_INGRESS_FRACTIONS)


def test_trapezoid_gof_shape_bank_has_multiple_ingress_widths():
    """Pins the 'few trapezoid shapes with varying ingress/egress width' contract from
    llm/directions.py::DIRECTION_POOL's template-bank entry (mirrored, not imported, to keep this
    module fully independent of the LLM-facing text)."""
    assert len(_INGRESS_FRACTIONS) >= 3
    assert all(0.0 < f <= 1.0 for f in _INGRESS_FRACTIONS)
    assert len(set(_INGRESS_FRACTIONS)) == len(_INGRESS_FRACTIONS)


def test_trapezoid_gof_runtime_within_per_star_target(synthetic_light_curve):
    time, flux, flux_err = synthetic_light_curve
    result = TrapezoidGOFDetector().detect(time, flux, flux_err)
    assert result.runtime_seconds < 20.0

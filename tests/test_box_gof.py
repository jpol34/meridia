"""Tests for the box/top-hat reference detector (detectors/reference/box_gof.py) -- one half of
the shape-GOF ablation described in that module's docstring and docs/ROADMAP.md's Phase 5.5
entry."""

from __future__ import annotations

import numpy as np

from meridia.detectors.reference.box_gof import BoxGOFDetector
from meridia.injection.inject import InjectionParams, inject_transit


def test_box_gof_recovers_obvious_signal(synthetic_light_curve):
    time, flux, flux_err = synthetic_light_curve
    true_period = 3.5
    params = InjectionParams(
        period_days=true_period, rp_rs=0.08, t0_btjd=1.0, inclination_deg=89.0, a_rs=10.0
    )
    injected = inject_transit(time, flux, params)

    result = BoxGOFDetector().detect(time, injected, flux_err)

    assert len(result.candidates) > 0
    top = result.candidates[0]
    assert abs(top.period_days - true_period) / true_period < 0.01
    assert top.depth_ppm is not None and top.depth_ppm > 0
    assert np.isfinite(top.score)


def test_box_gof_scores_separate_injected_from_clean(synthetic_light_curve):
    time, flux, flux_err = synthetic_light_curve
    params = InjectionParams(
        period_days=4.2, rp_rs=0.03, t0_btjd=1.3, inclination_deg=89.5, a_rs=12.0
    )
    injected = inject_transit(time, flux, params)

    detector = BoxGOFDetector()
    score_injected = detector.detect(time, injected, flux_err).candidates[0].score
    score_clean = detector.detect(time, flux, flux_err).candidates[0].score

    assert score_injected > 3.0 * score_clean


def test_box_gof_score_is_snr_not_bls_power(synthetic_light_curve):
    """The detection statistic must be depth/depth_err (unbounded, scale-like an SNR), not raw
    BLS power (which is bounded roughly in [0, 1) for this normalization) -- the whole point of
    this detector's role in the ablation is that it is NOT a goodness-of-fit statistic."""
    time, flux, flux_err = synthetic_light_curve
    params = InjectionParams(
        period_days=3.5, rp_rs=0.1, t0_btjd=1.0, inclination_deg=89.0, a_rs=9.0
    )
    injected = inject_transit(time, flux, params)
    result = BoxGOFDetector().detect(time, injected, flux_err)
    top = result.candidates[0]
    # A clear injected transit's depth/depth_err SNR should be well above 1 (BLS power never is).
    assert top.score > 1.0
    assert result.metadata["statistic"] == "depth_over_depth_err_snr"


def test_box_gof_runtime_within_per_star_target(synthetic_light_curve):
    time, flux, flux_err = synthetic_light_curve
    result = BoxGOFDetector().detect(time, flux, flux_err)
    assert result.runtime_seconds < 20.0

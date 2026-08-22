"""Tests for the hand-written TLS-like reference detector (detectors/reference/tls_like.py).

These validate the detector as a DETECTOR (recovery, score separation, runtime). They are not
the positive control itself -- that verdict comes from `transitforge benchmark-reference` on
real photometry; a synthetic white-noise curve is deliberately kind to BLS, so the ranking test
below only asserts the reference is not WORSE under F(q), with pinned seeds."""

from __future__ import annotations

import numpy as np
import pytest

from transitforge.detectors.baseline.bls import BLSDetector
from transitforge.detectors.reference.tls_like import TLSLikeDetector
from transitforge.evaluation.recovery import RecoveryStatus, classify_recovery
from transitforge.evolution.fitness import fitness
from transitforge.injection.inject import InjectionParams, inject_transit


def test_tls_like_recovers_obvious_signal(synthetic_light_curve):
    time, flux, flux_err = synthetic_light_curve
    true_period = 3.5
    params = InjectionParams(
        period_days=true_period, rp_rs=0.06, t0_btjd=1.0, inclination_deg=89.0, a_rs=10.0
    )
    injected = inject_transit(time, flux, params)

    result = TLSLikeDetector().detect(time, injected, flux_err)

    assert len(result.candidates) > 0
    top = result.candidates[0]
    assert abs(top.period_days - true_period) / true_period < 0.01
    assert top.depth_ppm is not None and top.depth_ppm > 0


def test_tls_like_scores_separate_injected_from_clean(synthetic_light_curve):
    """The refit score must behave like a detection statistic: a weak injected transit scores
    far above the same star's transit-free curve (this separation is what matched-FPR
    thresholding rewards)."""
    time, flux, flux_err = synthetic_light_curve
    params = InjectionParams(
        period_days=4.2, rp_rs=0.025, t0_btjd=1.3, inclination_deg=89.5, a_rs=12.0
    )
    injected = inject_transit(time, flux, params)

    detector = TLSLikeDetector()
    score_injected = detector.detect(time, injected, flux_err).candidates[0].score
    score_clean = detector.detect(time, flux, flux_err).candidates[0].score

    assert score_injected > 3.0 * score_clean


def test_tls_like_runtime_within_per_star_target(synthetic_light_curve):
    """~19k-cadence sector must comfortably fit the funnel's 20s per-star target (the trusted
    in-process path has no hard enforcement, so this test is the guard)."""
    time, flux, flux_err = synthetic_light_curve
    result = TLSLikeDetector().detect(time, flux, flux_err)
    assert result.runtime_seconds < 20.0


@pytest.mark.slow
def test_tls_like_fitness_not_below_bls_on_synthetic_set():
    """F(q=0.1) for the TLS-like reference must be >= BLS's on a pinned synthetic multi-star
    set (weak + moderate injections, per-star controls). White Gaussian noise is BLS's best
    case, so equality is acceptable; a regression below BLS is not."""
    q = 0.1
    detectors = {"tls": TLSLikeDetector(), "bls": BLSDetector()}
    rows: dict[str, list[dict]] = {"tls": [], "bls": []}

    for star_idx in range(5):
        rng = np.random.default_rng(7000 + star_idx)
        time = np.arange(0.0, 27.0, 2.0 / 60.0 / 24.0)
        flux = np.ones_like(time) + rng.normal(0.0, 0.0005, size=time.size)
        flux_err = np.full_like(time, 0.0005)
        period = float(rng.uniform(2.5, 8.5))
        t0 = float(rng.uniform(0.5, 2.0))

        for name, det in detectors.items():
            for case, rp_rs in (("weak", 0.025), ("moderate", 0.06)):
                params = InjectionParams(
                    period_days=period, rp_rs=rp_rs, t0_btjd=t0, inclination_deg=89.5, a_rs=12.0
                )
                top = det.detect(time, inject_transit(time, flux, params), flux_err).candidates[0]
                status = classify_recovery(period, top.period_days)
                rows[name].append(
                    {
                        "tic_id": f"star{star_idx}",
                        "seed": 1,
                        "case": case,
                        "status": status.value
                        if status != RecoveryStatus.NOT_RECOVERED
                        else "not_recovered",
                        "top_score": top.score,
                    }
                )
            top_control = det.detect(time, flux, flux_err).candidates[0]
            rows[name].append(
                {
                    "tic_id": f"star{star_idx}",
                    "seed": 1,
                    "case": "control",
                    "status": None,
                    "top_score": top_control.score,
                }
            )

    f_tls = fitness(rows["tls"], q)
    f_bls = fitness(rows["bls"], q)
    assert f_tls is not None and f_bls is not None
    assert f_tls >= f_bls

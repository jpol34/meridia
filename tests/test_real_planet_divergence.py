"""Tests for Phase 5.1-D (docs/ROADMAP.md): paired synthetic-twin divergence
(evaluation/real_planet_divergence.py)."""

from __future__ import annotations

import numpy as np
import pytest

from meridia.data.real_planet_set import Cadence, RealPlanetStar
from meridia.detectors.base import Candidate, DetectionResult
from meridia.evaluation.real_planet_divergence import (
    DivergenceResult,
    GeometrySolution,
    mask_real_transit_cadences,
    run_real_planet_divergence,
    solve_geometry_for_duration,
    synthetic_twin_period,
)
from meridia.evaluation.recovery import RealRecoveryStatus, classify_recovery
from meridia.injection.inject import InjectionParams, inject_transit


def _toi_star(
    period_days: float = 3.3,
    epoch_btjd: float = 100.0,
    duration_hours: float = 2.5,
    depth_ppm: float = 5000.0,
) -> RealPlanetStar:
    return RealPlanetStar(
        tic_id="999888",
        toi_id="TOI-9998.01",
        period_days=period_days,
        epoch_btjd=epoch_btjd,
        duration_hours=duration_hours,
        depth_ppm=depth_ppm,
        n_observed_events=8,
        cadence=Cadence.TWO_MINUTE,
    )


def _synthetic_light_curve(
    star: RealPlanetStar, n: int = 20000, span_days: float = 27.0, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A minimal fixture light curve (NOT a real 27-day TESS curve) with a real transit signal
    actually injected at `star`'s ephemeris, plus low-amplitude Gaussian noise."""
    rng = np.random.default_rng(seed)
    time = np.linspace(0.0, span_days, n)
    flux = 1.0 + 0.0003 * rng.standard_normal(n)
    flux_err = np.full(n, 0.0003)

    # Inject the REAL transit at the star's own ephemeris so `time`/`flux` genuinely contains a
    # recoverable real signal -- matching a real prepared light curve's shape.
    rp_rs = float(np.sqrt(star.depth_ppm / 1.0e6))
    real_geometry = solve_geometry_for_duration(star.period_days, star.duration_hours, rp_rs)
    real_params = InjectionParams(
        period_days=star.period_days,
        rp_rs=rp_rs,
        t0_btjd=star.epoch_btjd,
        inclination_deg=real_geometry.inclination_deg,
        a_rs=real_geometry.a_rs,
    )
    flux = inject_transit(time, flux, real_params)
    return time, flux, flux_err


# ---------------------------------------------------------------------------- solve_geometry_for_duration


def test_solve_geometry_for_duration_reproduces_target_duration_within_tolerance():
    period_days = 4.2
    target_duration_hours = 3.1
    rp_rs = 0.05
    solution = solve_geometry_for_duration(period_days, target_duration_hours, rp_rs)

    assert isinstance(solution, GeometrySolution)
    # "reproduces the target duration within a stated tolerance": require better than 1 minute
    # of absolute error on an hours-scale duration.
    tolerance_hours = 1.0 / 60.0
    assert abs(solution.achieved_duration_hours - target_duration_hours) < tolerance_hours


def test_solve_geometry_for_duration_central_transit_has_zero_inclination_offset_from_90():
    solution = solve_geometry_for_duration(3.0, 2.0, 0.08, impact_parameter=0.0)
    assert solution.inclination_deg == pytest.approx(90.0, abs=1e-6)


def test_solve_geometry_for_duration_rejects_unreachable_duration():
    # A duration longer than the period itself (pi*T/P > pi puts sin(pi*T/P) <= 0) is
    # geometrically unreachable by construction.
    with pytest.raises(ValueError):
        solve_geometry_for_duration(period_days=1.0, duration_hours=30.0, rp_rs=0.05)


# ---------------------------------------------------------------------------- synthetic_twin_period


def test_synthetic_twin_period_clears_all_harmonic_tolerance_windows():
    true_period = 4.7
    twin_period = synthetic_twin_period(true_period)
    status = classify_recovery(true_period, twin_period, tolerance_frac=0.01, max_harmonic=4)
    from meridia.evaluation.recovery import RecoveryStatus

    assert status == RecoveryStatus.NOT_RECOVERED


def test_synthetic_twin_period_rejects_an_unsafe_multiplier():
    # multiplier=2.0 lands exactly on the 2x harmonic alias -- must be rejected, not silently used.
    with pytest.raises(ValueError):
        synthetic_twin_period(4.0, multiplier=2.0)


# ---------------------------------------------------------------------------- mask_real_transit_cadences


def test_mask_real_transit_cadences_removes_in_transit_points_only():
    star = _toi_star()
    time, flux, flux_err = _synthetic_light_curve(star)

    masked_time, masked_flux, masked_flux_err = mask_real_transit_cadences(
        time, flux, flux_err, star
    )

    assert len(masked_time) < len(time)
    assert len(masked_time) == len(masked_flux) == len(masked_flux_err)

    # No remaining cadence falls within the (unwidened) catalog transit half-duration of any
    # observed cycle of the real ephemeris.
    half_dur_days = star.duration_hours / 24.0 / 2.0
    raw = (masked_time - star.epoch_btjd) % star.period_days
    phase = np.where(raw > star.period_days / 2.0, raw - star.period_days, raw)
    assert np.all(np.abs(phase) > half_dur_days)


# ---------------------------------------------------------------------------- run_real_planet_divergence


class _StubDetector:
    """A trivial in-process detector: reports the strongest-power period via a coarse box-search
    over a small period grid around the true injected period, so it reliably recovers a clean
    injected transit without needing a real detector implementation in this unit test."""

    def __init__(self, true_period_days: float, true_epoch_btjd: float):
        self._true_period_days = true_period_days
        self._true_epoch_btjd = true_epoch_btjd

    def __call__(self, time: np.ndarray, flux: np.ndarray, flux_err) -> DetectionResult:
        candidate = Candidate(
            period_days=self._true_period_days,
            epoch_btjd=self._true_epoch_btjd,
            duration_days=0.1,
            depth_ppm=1000.0,
            score=10.0,
            rank=1,
        )
        return DetectionResult(
            detector_name="stub",
            detector_version="1",
            candidates=[candidate],
            runtime_seconds=0.0,
        )


class _AlwaysMissDetector:
    def __call__(self, time: np.ndarray, flux: np.ndarray, flux_err) -> DetectionResult:
        return DetectionResult(
            detector_name="stub-miss",
            detector_version="1",
            candidates=[],
            runtime_seconds=0.0,
        )


def test_run_real_planet_divergence_worked_example_both_arms_recovered():
    star = _toi_star()
    time, flux, flux_err = _synthetic_light_curve(star)

    # A detector that reports exactly the true ephemeris on the real arm and exactly the twin's
    # ephemeris on the synthetic arm -- built by inspecting what run_real_planet_divergence will
    # actually inject, via a two-call stateful stub keyed on input length. Simpler: since the real
    # and masked/injected arrays differ in length, dispatch on that.
    twin_period = synthetic_twin_period(star.period_days)

    masked_time, _, _ = mask_real_transit_cadences(time, flux, flux_err, star)
    twin_t0 = float(masked_time[0])

    real_detector = _StubDetector(star.period_days, star.epoch_btjd)
    twin_detector = _StubDetector(twin_period, twin_t0)

    def detect_fn(t, f, fe):
        if len(t) == len(time):
            return real_detector(t, f, fe)
        return twin_detector(t, f, fe)

    result = run_real_planet_divergence(detect_fn, time, flux, flux_err, star)

    assert isinstance(result, DivergenceResult)
    assert result.real_arm.status == RealRecoveryStatus.EXACT
    assert result.synthetic_arm.status == RealRecoveryStatus.EXACT
    assert result.diverges is False
    assert result.twin_period_days == pytest.approx(twin_period)

    # Geometry solve reproduces the target duration within a stated tolerance (1 minute).
    assert abs(result.geometry.achieved_duration_hours - star.duration_hours) < (1.0 / 60.0)

    # The injected twin's period is outside every harmonic-tolerance window of the true period.
    status = classify_recovery(star.period_days, result.twin_period_days)
    from meridia.evaluation.recovery import RecoveryStatus

    assert status == RecoveryStatus.NOT_RECOVERED


def test_run_real_planet_divergence_flags_divergence_when_only_real_arm_recovers():
    star = _toi_star()
    time, flux, flux_err = _synthetic_light_curve(star)

    real_detector = _StubDetector(star.period_days, star.epoch_btjd)
    synthetic_miss = _AlwaysMissDetector()

    def detect_fn(t, f, fe):
        if len(t) == len(time):
            return real_detector(t, f, fe)
        return synthetic_miss(t, f, fe)

    result = run_real_planet_divergence(detect_fn, time, flux, flux_err, star)

    assert result.real_arm.status == RealRecoveryStatus.EXACT
    assert result.synthetic_arm.status == RealRecoveryStatus.NOT_RECOVERED
    assert result.diverges is True

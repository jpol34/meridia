"""Phase 5.1-D (docs/ROADMAP.md): paired synthetic-twin divergence.

For one real, confirmed-TOI star, this module scores TWO arms with the same detector and the
same matcher (`evaluation/recovery.py::classify_real_recovery`, Phase 5.1-C):

  1. the REAL arm -- the detector's recovery status on the star's real, unmodified light curve
     against the star's real, known ephemeris.
  2. the SYNTHETIC-TWIN arm -- the same detector's recovery status on the SAME star with the real
     transit's cadences masked out and a geometry-matched synthetic twin injected at a period far
     enough from the true period that the matcher can never confuse the two signals.

A champion that recovers the real transit but not its synthetic twin (or vice versa) diverges --
exactly the "is this a real skill or a harness artifact" signal Phase 5.1 exists to measure, and
it is scored through the SAME matcher (5.1-C) on both arms specifically so the divergence isn't
partly just an artifact of using two different scoring rules.

Three explicit helpers, per the roadmap's own "write this down as an explicit helper function,
not inline math" instruction:
  - `mask_real_transit_cadences`: step 1, removing the real signal before injection.
  - `synthetic_twin_period`: step 2, choosing an unconfusable period.
  - `solve_geometry_for_duration`: step 3, the transit-geometry inversion (a_rs/inclination_deg
    that reproduce the TOI's real `duration_hours` at the twin's chosen period).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from meridia.data.real_planet_set import RealPlanetStar
from meridia.detectors.base import DetectionResult
from meridia.evaluation.recovery import (
    REAL_RECOVERED_STATUSES,
    RealRecoveryStatus,
    RecoveryStatus,
    classify_real_recovery,
    classify_recovery,
)
from meridia.injection.inject import InjectionParams, inject_transit
from meridia.injection.sampling import _inclination_from_impact_parameter, _transit_duration_days
from meridia.sandbox.runner import run_candidate_in_sandbox
from meridia.sandbox.validate import validate_candidate_source

# Multiplier applied to a real TOI's true period to choose the synthetic twin's injected period.
# Verified self-consistently by `synthetic_twin_period` (not just asserted here) to clear
# `classify_recovery`'s [2, max_harmonic] harmonic-alias tolerance window in both directions at
# the default tolerance_frac -- so the twin's injected signal and the real TOI's signal can never
# be confused by the matcher, per the 5.1-D requirement.
_SYNTHETIC_TWIN_PERIOD_MULTIPLIER = 1.5

DetectFn = Callable[[np.ndarray, np.ndarray, "np.ndarray | None"], "DetectionResult | None"]


# ---------------------------------------------------------------------------- step 3: geometry


@dataclass(frozen=True)
class GeometrySolution:
    a_rs: float
    inclination_deg: float
    impact_parameter: float
    # `_transit_duration_days` evaluated at the solved (a_rs, inclination_deg) -- a self-check
    # that the closed-form solve actually reproduces the requested target duration.
    achieved_duration_hours: float


def solve_geometry_for_duration(
    period_days: float,
    duration_hours: float,
    rp_rs: float,
    impact_parameter: float = 0.0,
) -> GeometrySolution:
    """Standard transit-geometry inversion (5.1-D step 3): given a target period/duration/
    planet-star radius ratio and a chosen impact parameter, solve for the (a_rs, inclination_deg)
    combination that reproduces that duration for a CIRCULAR orbit (ecc=0, w_deg=90 -- the twin
    injected by this module always uses a circular orbit, so the duration match is exact and
    predictable rather than approximate).

    `injection/sampling.py::sample_base_params` performs the algebraic INVERSE of this computation
    (samples b/a_rs, derives duration via `_transit_duration_days`); this function goes the other
    direction because here the target duration is already known (a real TOI's catalog
    `duration_hours`) and the geometry must be solved to match it, not sampled freely.

    Closed form (Winn 2010 eq. 14, solved for a_rs at ecc=0):
        T14 = (P / pi) * arcsin( sqrt((1 + Rp/Rs)^2 - b^2) / sqrt(a_rs^2 - b^2) )
        =>  a_rs = sqrt( b^2 + ((1 + Rp/Rs)^2 - b^2) / sin^2(pi * T14 / P) )
    A closed form exists and is exact at ecc=0, so this uses it directly instead of a numerical
    `scipy.optimize` root-find (the roadmap's sketch offered `scipy.optimize` as one example
    approach, "e.g.", not a hard requirement) -- see this session's report for that deviation and
    why an exact closed form was preferred over an iterative solve of the same equation.
    Inclination is then recovered via `injection/sampling.py::_inclination_from_impact_parameter`
    (reused, not reimplemented) at the solved a_rs.

    Raises ValueError if the requested duration is geometrically unreachable at this
    period/impact-parameter (arcsin argument would exceed 1, or the implied inclination is
    unphysical)."""
    target_duration_days = duration_hours / 24.0
    sin_arg = float(np.sin(np.pi * target_duration_days / period_days))
    if not (0.0 < sin_arg <= 1.0):
        raise ValueError(
            f"target duration {duration_hours}h is geometrically unreachable at period "
            f"{period_days}d (sin(pi*T/P)={sin_arg:.4g}, must be in (0, 1])."
        )

    b = impact_parameter
    a_rs_sq = b**2 + ((1.0 + rp_rs) ** 2 - b**2) / sin_arg**2
    if a_rs_sq <= b**2:
        raise ValueError(
            f"solved a_rs^2 ({a_rs_sq:.4g}) does not exceed impact_parameter^2 ({b**2:.4g}) -- "
            "unreachable geometry at this (period, duration, rp_rs, impact_parameter)."
        )
    a_rs = float(np.sqrt(a_rs_sq))

    inclination_deg = _inclination_from_impact_parameter(b, a_rs, ecc=0.0, w_deg=90.0)
    if inclination_deg is None:
        raise ValueError(
            f"impact_parameter={b}, solved a_rs={a_rs:.4g} implies an unphysical inclination "
            "(|cos(i)| > 1)."
        )

    achieved_duration_days = _transit_duration_days(
        period_days, a_rs, b, rp_rs, ecc=0.0, w_deg=90.0
    )
    return GeometrySolution(
        a_rs=a_rs,
        inclination_deg=inclination_deg,
        impact_parameter=b,
        achieved_duration_hours=achieved_duration_days * 24.0,
    )


# ---------------------------------------------------------------------------- step 2: unconfusable period


def synthetic_twin_period(
    true_period_days: float,
    tolerance_frac: float = 0.01,
    max_harmonic: int = 4,
    multiplier: float = _SYNTHETIC_TWIN_PERIOD_MULTIPLIER,
) -> float:
    """5.1-D step 2: the synthetic twin's injected period -- offset from `true_period_days` by
    more than `classify_recovery`'s [2, max_harmonic] harmonic-alias tolerance window in either
    direction, so the twin's injected signal and the real TOI's signal can never be confused by
    the matcher. Self-verifying: raises if `multiplier` ever fails to clear that window at the
    given `tolerance_frac`/`max_harmonic` (defends against a future tolerance/max_harmonic change
    silently making the default multiplier unsafe, rather than trusting the constant blindly)."""
    twin_period_days = true_period_days * multiplier
    status = classify_recovery(true_period_days, twin_period_days, tolerance_frac, max_harmonic)
    if status != RecoveryStatus.NOT_RECOVERED:
        raise ValueError(
            f"multiplier={multiplier} places the synthetic twin's period ({twin_period_days}d) "
            f"within classify_recovery's harmonic-tolerance window of the true period "
            f"({true_period_days}d, tolerance_frac={tolerance_frac}, max_harmonic={max_harmonic})"
            " -- choose a different multiplier."
        )
    return twin_period_days


# ---------------------------------------------------------------------------- step 1: mask the real signal


def mask_real_transit_cadences(
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray | None,
    star: RealPlanetStar,
    margin_frac: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """5.1-D step 1: remove cadences that fall in the real TOI's in-transit window (per its
    epoch/period/duration) from `time`/`flux`/`flux_err`, BEFORE the synthetic twin is injected --
    so the synthetic arm's light curve does not still carry the real transit signal underneath the
    injected one. `margin_frac` widens the masked half-window beyond the catalog duration by this
    fraction (default 0.5, a 50% margin each side) to absorb catalog-duration/ephemeris
    imprecision. Cadences are REMOVED (filtered out of the returned arrays), not zeroed/NaN'd --
    NaN'd or flat-lined segments don't behave like real out-of-transit baseline and would give a
    detector's own detrending an artifact to react to that a real light curve never has."""
    half_window_days = (star.duration_hours / 24.0 / 2.0) * (1.0 + margin_frac)
    raw = (time - star.epoch_btjd) % star.period_days
    phase = np.where(raw > star.period_days / 2.0, raw - star.period_days, raw)
    keep = np.abs(phase) > half_window_days
    masked_flux_err = flux_err[keep] if flux_err is not None else None
    return time[keep], flux[keep], masked_flux_err


# ---------------------------------------------------------------------------- orchestration


@dataclass(frozen=True)
class DivergenceArm:
    label: str  # "real" | "synthetic_twin"
    recovered_period_days: float | None
    recovered_epoch_btjd: float | None
    top_score: float | None
    status: RealRecoveryStatus


@dataclass(frozen=True)
class DivergenceResult:
    tic_id: str
    real_arm: DivergenceArm
    synthetic_arm: DivergenceArm
    geometry: GeometrySolution
    twin_period_days: float

    @property
    def diverges(self) -> bool:
        """True iff exactly one of the two arms counts as recovered
        (`evaluation/recovery.py::REAL_RECOVERED_STATUSES`) -- the real-vs-synthetic divergence
        signal 5.1-D exists to surface. Both-recovered and both-not-recovered are NOT divergence
        (the champion is behaving consistently across the paired arms either way)."""
        real_ok = self.real_arm.status in REAL_RECOVERED_STATUSES
        synthetic_ok = self.synthetic_arm.status in REAL_RECOVERED_STATUSES
        return real_ok != synthetic_ok


def _score_arm(
    label: str, detection_result: DetectionResult | None, ephemeris_star: RealPlanetStar
) -> DivergenceArm:
    candidates = detection_result.candidates if detection_result else []
    top = candidates[0] if candidates else None
    if top is None:
        return DivergenceArm(label, None, None, None, RealRecoveryStatus.NOT_RECOVERED)
    status = classify_real_recovery(ephemeris_star, top.period_days, top.epoch_btjd)
    return DivergenceArm(label, top.period_days, top.epoch_btjd, top.score, status)


def run_real_planet_divergence(
    detect_fn: DetectFn,
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray | None,
    star: RealPlanetStar,
    impact_parameter: float = 0.0,
    period_multiplier: float = _SYNTHETIC_TWIN_PERIOD_MULTIPLIER,
    mask_margin_frac: float = 0.5,
) -> DivergenceResult:
    """Full 5.1-D orchestration for one real TOI star: score the REAL arm (the detector's
    detection on the real, unmodified light curve) and the SYNTHETIC-TWIN arm (the detector's
    detection on the real light curve with the real transit masked out and a geometry-matched
    synthetic twin injected at an unconfusable period), both scored via `classify_real_recovery`
    (5.1-C) for matcher parity.

    `detect_fn` is an already-resolved detector call `(time, flux, flux_err) -> DetectionResult`
    -- a plain callable rather than a raw untrusted source string, so this function is directly
    unit-testable with an in-process stub/trusted detector with no sandbox involved.
    `run_real_planet_divergence_for_champion` below is the sandboxed wrapper real callers use for
    untrusted LLM-generated champion source."""
    real_result = detect_fn(time, flux, flux_err)
    real_arm = _score_arm("real", real_result, star)

    twin_period_days = synthetic_twin_period(star.period_days, multiplier=period_multiplier)
    rp_rs = float(np.sqrt(star.depth_ppm / 1.0e6))
    geometry = solve_geometry_for_duration(
        twin_period_days, star.duration_hours, rp_rs, impact_parameter=impact_parameter
    )

    masked_time, masked_flux, masked_flux_err = mask_real_transit_cadences(
        time, flux, flux_err, star, margin_frac=mask_margin_frac
    )
    if len(masked_time) == 0:
        raise ValueError(
            f"masking star {star.tic_id}'s real transit cadences left no data points -- cannot "
            "inject a synthetic twin."
        )
    twin_t0_btjd = float(masked_time[0])
    twin_params = InjectionParams(
        period_days=twin_period_days,
        rp_rs=rp_rs,
        t0_btjd=twin_t0_btjd,
        inclination_deg=geometry.inclination_deg,
        a_rs=geometry.a_rs,
    )
    twin_flux = inject_transit(masked_time, masked_flux, twin_params)

    # The ephemeris the synthetic arm is scored against -- same star identity/cadence, but the
    # twin's own (period, epoch, achieved duration), so `classify_real_recovery` (matcher parity
    # with the real arm) checks the synthetic signal against what was actually injected.
    twin_star = star.model_copy(
        update={
            "period_days": twin_period_days,
            "epoch_btjd": twin_t0_btjd,
            "duration_hours": geometry.achieved_duration_hours,
        }
    )
    synthetic_result = detect_fn(masked_time, twin_flux, masked_flux_err)
    synthetic_arm = _score_arm("synthetic_twin", synthetic_result, twin_star)

    return DivergenceResult(
        tic_id=star.tic_id,
        real_arm=real_arm,
        synthetic_arm=synthetic_arm,
        geometry=geometry,
        twin_period_days=twin_period_days,
    )


def run_real_planet_divergence_for_champion(
    champion_source: str,
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray | None,
    star: RealPlanetStar,
    timeout_seconds: float,
    tmp_dir_root: Path | None = None,
    impact_parameter: float = 0.0,
    period_multiplier: float = _SYNTHETIC_TWIN_PERIOD_MULTIPLIER,
    mask_margin_frac: float = 0.5,
) -> DivergenceResult:
    """Sandboxed wrapper for untrusted LLM-generated champion source, matching
    `reliability_check.py`'s trusted-vs-untrusted split: validates `champion_source` and builds a
    `detect_fn` that runs it via `run_candidate_in_sandbox`, then delegates to
    `run_real_planet_divergence`. A trusted, in-process detector (e.g. the BLS baseline) should
    call `run_real_planet_divergence` directly with a plain in-process `detect_fn` instead."""
    violations = validate_candidate_source(champion_source)
    if violations:
        raise ValueError(f"champion source failed static validation: {'; '.join(violations)}")

    def _detect_fn(t: np.ndarray, f: np.ndarray, fe: np.ndarray | None) -> DetectionResult | None:
        sandbox_result = run_candidate_in_sandbox(
            champion_source, t, f, fe, timeout_seconds, tmp_dir_root=tmp_dir_root
        )
        return sandbox_result.detection_result

    return run_real_planet_divergence(
        _detect_fn,
        time,
        flux,
        flux_err,
        star,
        impact_parameter=impact_parameter,
        period_multiplier=period_multiplier,
        mask_margin_frac=mask_margin_frac,
    )

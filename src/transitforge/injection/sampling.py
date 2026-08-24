from __future__ import annotations

import hashlib

import numpy as np

from transitforge.injection.inject import InjectionParams

# Solar radii per AU, used to convert Kepler's-third-law semi-major axis (in AU, for a
# solar-mass/solar-radius star) into a_rs (semi-major axis in stellar radii).
_AU_IN_SOLAR_RADII = 215.032

_PERIOD_MIN_DAYS = 2.0
_PERIOD_MAX_DAYS = 10.0
_IMPACT_PARAM_MAX = 0.5  # sampled in [0, this] -- safely non-grazing/central transits
_DURATION_MIN_DAYS = 0.04
_DURATION_MAX_DAYS = 0.35
_DURATION_CHECK_RP_RS = 0.12  # largest benchmark difficulty case -> conservative (longest) bound
_MAX_SAMPLE_ATTEMPTS = 200

_GRAZING_IMPACT_PARAM_MIN = 0.8
_GRAZING_IMPACT_PARAM_MAX = 0.95
# Same magnitude as the "easy" benchmark case -- combining grazing geometry with a weak/small
# signal wouldn't isolate the geometry-specific failure mode (near-total signal loss from either
# effect looks the same), so the grazing case always uses this rp_rs.
GRAZING_RP_RS = 0.12


def _stable_seed(tic_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{tic_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def _a_rs_from_period(period_days: float) -> float:
    """Semi-major axis in stellar radii, via Kepler's third law for a solar-mass,
    solar-radius star (a[AU] = P[years]^(2/3))."""
    period_years = period_days / 365.25
    a_au = period_years ** (2.0 / 3.0)
    return a_au * _AU_IN_SOLAR_RADII


def _transit_duration_days(period_days: float, a_rs: float, b: float, rp_rs: float) -> float:
    """Approximate total transit duration for a circular orbit, given impact parameter
    b = a_rs * cos(inclination)."""
    numerator = np.sqrt(max((1.0 + rp_rs) ** 2 - b**2, 0.0))
    denominator = np.sqrt(max(a_rs**2 - b**2, 1e-12))
    arg = min(numerator / denominator, 1.0)
    return (period_days / np.pi) * float(np.arcsin(arg))


def sample_base_params(tic_id: str, time: np.ndarray, seed: int) -> InjectionParams:
    """Deterministic per-star base injection parameters.

    Unlike a naive independent sample of period/a_rs/inclination (which can silently produce
    zero-depth/grazing or off-grid-duration transits), this enforces geometric validity by
    construction:
      - period is bounded strictly inside BLSDetector's default [0.5, 15] day grid, and well
        below a single TESS sector's ~27-day baseline (>=2 observed transits per star).
      - a_rs is derived from period via Kepler's third law (not independently sampled).
      - impact parameter b is sampled in [0, 0.5] (non-grazing) and inclination is derived from
        b and a_rs, so depth/existence are always physically consistent.
      - the resulting transit duration is checked against BLSDetector's default duration grid
        ([0.05, 0.3] days, with a small margin here) and resampled if outside it, using the
        largest benchmark rp_rs case (0.12) for a conservative (longest) duration estimate.
      - t0 is anchored to the star's actual observed time baseline, matching the working
        pattern already used by the `demo` CLI command.

    `rp_rs` on the returned params is a placeholder always overridden per difficulty case by
    `BenchmarkCase.rp_rs` in evaluation/benchmark.py.
    """
    rng = np.random.default_rng(_stable_seed(tic_id, seed))

    for _ in range(_MAX_SAMPLE_ATTEMPTS):
        period_days = float(rng.uniform(_PERIOD_MIN_DAYS, _PERIOD_MAX_DAYS))
        a_rs = _a_rs_from_period(period_days)
        b = float(rng.uniform(0.0, _IMPACT_PARAM_MAX))

        duration_days = _transit_duration_days(period_days, a_rs, b, _DURATION_CHECK_RP_RS)
        if not (_DURATION_MIN_DAYS <= duration_days <= _DURATION_MAX_DAYS):
            continue

        inclination_deg = float(np.degrees(np.arccos(b / a_rs)))
        t0_btjd = float(time[0]) + float(rng.uniform(0.0, period_days))

        return InjectionParams(
            period_days=period_days,
            rp_rs=0.1,
            t0_btjd=t0_btjd,
            inclination_deg=inclination_deg,
            a_rs=a_rs,
            seed=seed,
        )

    raise RuntimeError(
        f"Could not sample valid injection geometry for TIC {tic_id} after "
        f"{_MAX_SAMPLE_ATTEMPTS} attempts"
    )


def sample_grazing_impact_param(
    tic_id: str, seed: int, period_days: float, a_rs: float
) -> float | None:
    """Deterministic per-(star, seed) high-impact-parameter b for a grazing-transit difficulty
    case, in [_GRAZING_IMPACT_PARAM_MIN, _GRAZING_IMPACT_PARAM_MAX].

    Reuses the star's own `period_days`/`a_rs` from `sample_base_params` rather than sampling a
    fresh geometry -- only inclination (equivalently, b) differs from the star's other difficulty
    cases, so the grazing case still shares the same period/answer-key. Salted separately from
    `_stable_seed`'s normal (tic_id, seed) draw (via a "grazing:" prefix) so it is an independent
    sample, not a derived/correlated one.

    Unlike `sample_base_params`, a valid high-b geometry is not guaranteed for every (period,
    a_rs) pair -- returns None (rather than raising) when no sampled b keeps the resulting transit
    duration inside BLSDetector's default duration grid after `_MAX_SAMPLE_ATTEMPTS` tries, so
    callers can skip the grazing case for that star instead of treating it as a bug.
    """
    upper = min(_GRAZING_IMPACT_PARAM_MAX, a_rs * 0.999)
    if upper <= _GRAZING_IMPACT_PARAM_MIN:
        return None

    rng = np.random.default_rng(_stable_seed(f"grazing:{tic_id}", seed))
    for _ in range(_MAX_SAMPLE_ATTEMPTS):
        b = float(rng.uniform(_GRAZING_IMPACT_PARAM_MIN, upper))
        duration_days = _transit_duration_days(period_days, a_rs, b, GRAZING_RP_RS)
        if _DURATION_MIN_DAYS <= duration_days <= _DURATION_MAX_DAYS:
            return b

    return None

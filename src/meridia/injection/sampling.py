from __future__ import annotations

import hashlib

import numpy as np

from meridia.evaluation.benchmark import DEFAULT_CASES
from meridia.injection.inject import InjectionParams

# Solar radii per AU, used to convert Kepler's-third-law semi-major axis (in AU, for a
# solar-mass/solar-radius star) into a_rs (semi-major axis in stellar radii).
_AU_IN_SOLAR_RADII = 215.032

# Bumped when this module's sampling distribution (not just its RNG implementation) changes in a
# way that makes historical fitness/pAUC scores non-comparable to newly sampled ones -- e.g. v1
# -> v2 (2026-09) widened impact parameter to include grazing transits and gave limb-darkening/
# eccentricity real distributions instead of fixed constants; v2 -> v3 (2026-09) corrected the
# period bounds to the documented/intended [0.5, 15] day range (previously hardcoded to a wrong
# [2, 10], excluding the N=1-observed-transit tail from ever being sampled) and switched from
# pure-uniform to deterministic stratified period sampling so that tail gets proportional,
# reproducible representation regardless of manifest size. Folded into
# evolution/loop.py::_hash_funnel_config, which already scopes baseline-cache/reference-cache/
# archive-scope/champion-resume lookups -- so a resumed or cache-hit run under an unchanged
# funnel_config + a new INJECTION_SCHEME_VERSION correctly misses cache and starts fresh rather
# than silently mixing pre- and post-change injection realizations. Do not bump this for RNG-
# implementation-only changes that preserve the sampled distribution.
INJECTION_SCHEME_VERSION = 3

_PERIOD_MIN_DAYS = 0.5
_PERIOD_MAX_DAYS = 15.0

# Stratified period sampling: pure-uniform draw across [_PERIOD_MIN_DAYS, _PERIOD_MAX_DAYS] can
# under-represent the short-period, N=1-capable tail at small manifest sizes, whereas real
# completeness-curve studies (Christiansen et al., Burke et al.) use gridded/stratified sampling
# for exactly this reason. Bin edges are log-spaced (not linear) because the range spans a ~30x
# dynamic range and linear bins would swamp the short-period tail with wide low-period bins. Each
# star's bin is a deterministic hash of (tic_id, seed) -- reusing `_stable_seed`, so no new RNG
# dependency and no signature change to `sample_base_params` -- fixed once per star; the period
# itself is still drawn uniformly within that bin on every retry attempt.
_PERIOD_STRATA = 8
_PERIOD_BIN_EDGES = np.logspace(
    np.log10(_PERIOD_MIN_DAYS), np.log10(_PERIOD_MAX_DAYS), _PERIOD_STRATA + 1
)
# Pin the outer edges exactly -- np.log10/np.logspace round-trip can leave the endpoints off by a
# float ULP or two, which would otherwise let a period draw land fractionally outside
# [_PERIOD_MIN_DAYS, _PERIOD_MAX_DAYS].
_PERIOD_BIN_EDGES[0] = _PERIOD_MIN_DAYS
_PERIOD_BIN_EDGES[-1] = _PERIOD_MAX_DAYS
_IMPACT_PARAM_MAX = 1.0  # sampled in [0, this] -- includes grazing transits (b close to 1)
_DURATION_MIN_DAYS = 0.04
_DURATION_MAX_DAYS = 0.35
# Duration scales with rp_rs via the (1+rp_rs) term in _transit_duration_days's numerator, so the
# smallest/largest benchmark rp_rs give the shortest/longest possible duration for otherwise
# identical geometry -- checking both bounds against both extremes (not just the largest case
# against both, which only actually guards the upper bound) is required once b can approach 1.
_RP_RS_VALUES = tuple(case.rp_rs for case in DEFAULT_CASES if case.rp_rs is not None)
_DURATION_CHECK_RP_RS_MIN = min(_RP_RS_VALUES)  # "weak" (0.025) -- shortest-duration case
_DURATION_CHECK_RP_RS_MAX = max(_RP_RS_VALUES)  # "easy" (0.12) -- longest-duration case
# Kept as a public name for backwards compatibility with anything importing the old single
# "conservative" constant; equal to the max case, which was this constant's pre-0.3 value.
_DURATION_CHECK_RP_RS = _DURATION_CHECK_RP_RS_MAX
_MAX_SAMPLE_ATTEMPTS = 200
_MAX_ECCENTRICITY_ATTEMPTS = 100

# Eccentricity: Kipping (2013)'s overall-population Beta fit (a=0.867, b=3.03; mean e ~ 0.22),
# hard-capped at 0.4 and resampled above that. Chosen for ADVERSARIAL COVERAGE, not astrophysical
# realism: this project's search range is P in [0.5, 15] days, and real short-period ("hot")
# planets are typically far more circularized than Kipping's all-period population -- using the
# all-period fit here deliberately keeps e/duration decoupled from the exact circular Kepler-law
# period/duration relation a detector could otherwise learn to exploit as a fixed geometric
# shortcut, at the cost of somewhat overstating how eccentric a real short-period population is.
_ECC_BETA_A = 0.867
_ECC_BETA_B = 3.03
_ECC_MAX = 0.4

# Limb darkening: Kipping (2013)'s triangular (q1, q2) reparameterization of the quadratic law,
# sampled uniformly in a box approximating Claret (2017)-style TESS-band quadratic coefficients
# for FGK dwarfs, then converted to (u1, u2). Unlike sampling u1/u2 directly from independent
# boxes, this guarantees u1 > 0, u1 + u2 < 1, u1 + 2*u2 > 0 (a physically valid limb-darkening
# profile) by construction for any (q1, q2) in [0, 1]^2. No stellar Teff exists anywhere in this
# codebase to condition on, so this is one fixed (not Teff-dependent) box, not a per-star lookup.
_Q1_MIN, _Q1_MAX = 0.25, 0.55
_Q2_MIN, _Q2_MAX = 0.20, 0.45


def _stable_seed(tic_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{tic_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def _period_bin_bounds(tic_id: str, seed: int) -> tuple[float, float]:
    """Deterministically assign this star to one of `_PERIOD_STRATA` log-spaced period bins,
    independent of the RNG stream used for the actual period draw (a different hash salt than
    `_stable_seed`'s, so bin assignment and in-bin sampling don't correlate)."""
    digest = hashlib.sha256(f"period-bin:{seed}:{tic_id}".encode()).digest()
    bin_index = int.from_bytes(digest[:4], "big") % _PERIOD_STRATA
    return float(_PERIOD_BIN_EDGES[bin_index]), float(_PERIOD_BIN_EDGES[bin_index + 1])


def _a_rs_from_period(period_days: float) -> float:
    """Semi-major axis in stellar radii, via Kepler's third law for a solar-mass,
    solar-radius star (a[AU] = P[years]^(2/3))."""
    period_years = period_days / 365.25
    a_au = period_years ** (2.0 / 3.0)
    return a_au * _AU_IN_SOLAR_RADII


def _sample_limb_dark_coeffs(rng: np.random.Generator) -> tuple[float, float]:
    q1 = float(rng.uniform(_Q1_MIN, _Q1_MAX))
    q2 = float(rng.uniform(_Q2_MIN, _Q2_MAX))
    u1 = 2.0 * np.sqrt(q1) * q2
    u2 = np.sqrt(q1) * (1.0 - 2.0 * q2)
    return (float(u1), float(u2))


def _sample_eccentricity(rng: np.random.Generator) -> tuple[float, float]:
    """(ecc, w_deg). ecc is resampled (up to _MAX_ECCENTRICITY_ATTEMPTS times) until it clears the
    _ECC_MAX cap; falling through the loop without a value under the cap is astronomically
    unlikely (Beta(0.867, 3.03) puts only ~13% of its mass above 0.4, so ~100 failures in a row
    has probability ~1e-88) but is handled by simply taking the last (over-cap) draw rather than
    raising, since an unbounded lower-probability outcome should degrade gracefully, not crash a
    whole evolve run over one improbable draw."""
    ecc = 0.0
    for _ in range(_MAX_ECCENTRICITY_ATTEMPTS):
        ecc = float(rng.beta(_ECC_BETA_A, _ECC_BETA_B))
        if ecc <= _ECC_MAX:
            break
    w_deg = float(rng.uniform(0.0, 360.0))
    return ecc, w_deg


def _inclination_from_impact_parameter(
    b: float, a_rs: float, ecc: float, w_deg: float
) -> float | None:
    """Solve b = a_rs * cos(i) * (1 - e^2) / (1 + e * sin(w)) for inclination (degrees), the
    eccentric-orbit relation between impact parameter and inclination (Winn 2010 eq. 7); reduces
    to the circular b = a_rs * cos(i) at e=0 regardless of w, since (1-e^2)/(1+e*sin(w)) = 1
    there. Returns None if the implied cos(i) is unphysical (|cos(i)| > 1) -- given this project's
    a_rs range (~2.651 at P=0.5d to ~25.596 at P=15d per Kepler's third law) and e capped at 0.4,
    this is never actually triggered, but sampling code should not assume geometry it hasn't
    checked."""
    denom = a_rs * (1.0 - ecc**2)
    if denom <= 0.0:
        return None
    cos_i = b * (1.0 + ecc * np.sin(np.radians(w_deg))) / denom
    if abs(cos_i) > 1.0:
        return None
    return float(np.degrees(np.arccos(cos_i)))


def impact_parameter_from_inclination(
    a_rs: float, inclination_deg: float, ecc: float, w_deg: float
) -> float:
    """Inverse of `_inclination_from_impact_parameter`: b = a_rs * cos(i) * (1 - e^2) /
    (1 + e*sin(w)). Shared (not duplicated) between this module's own sampling loop -- which
    picks b then solves for inclination -- and evolution/funnel.py, which has inclination/a_rs/
    ecc/w_deg already fixed (from the sampled base params) and needs to recompute the SAME b for
    duration purposes when rp_rs is overridden per difficulty case; b itself doesn't depend on
    rp_rs, but funnel.py doesn't carry it explicitly, only the orbital elements it's derived
    from, so it must be recomputed the same way sampling did or the two would silently disagree
    on the effective transit geometry."""
    return (
        a_rs
        * np.cos(np.radians(inclination_deg))
        * (1.0 - ecc**2)
        / (1.0 + ecc * np.sin(np.radians(w_deg)))
    )


def _transit_duration_days(
    period_days: float,
    a_rs: float,
    b: float,
    rp_rs: float,
    ecc: float = 0.0,
    w_deg: float = 90.0,
) -> float:
    """Approximate total transit duration, given impact parameter b (see
    `impact_parameter_from_inclination`). The circular term is Winn (2010) eq. 14; the eccentric
    correction factor sqrt(1 - e^2) / (1 + e*sin(w)) (Winn 2010 eq. 16) speeds up (factor < 1) or
    slows down (factor > 1) the transit relative to the circular case depending on orbital phase
    at conjunction, and is exactly 1.0 at e=0 for any w, so this is a strict generalization of the
    pre-0.3 circular-only formula, not a behavior change for e=0 callers."""
    numerator = np.sqrt(max((1.0 + rp_rs) ** 2 - b**2, 0.0))
    denominator = np.sqrt(max(a_rs**2 - b**2, 1e-12))
    arg = min(numerator / denominator, 1.0)
    circular_days = (period_days / np.pi) * float(np.arcsin(arg))
    ecc_factor = float(np.sqrt(max(1.0 - ecc**2, 0.0)) / (1.0 + ecc * np.sin(np.radians(w_deg))))
    return circular_days * ecc_factor


def sample_base_params(tic_id: str, time: np.ndarray, seed: int) -> InjectionParams:
    """Deterministic per-star base injection parameters.

    Unlike a naive independent sample of period/a_rs/inclination (which can silently produce
    zero-depth/grazing or off-grid-duration transits), this enforces geometric validity by
    construction:
      - period matches BLSDetector's default [0.5, 15] day grid exactly (not strictly inside it),
        drawn via deterministic stratified sampling (see `_period_bin_bounds`) so every period
        regime gets proportional representation regardless of manifest size. Against a single
        TESS sector's ~27-day baseline this gives roughly 1 to 54 observed transits depending on
        period, and N=1 is a real, non-negligible outcome (not excluded): a 200-star simulation
        under this range shows ~10% of stars landing at floor(27/P) < 2.
      - a_rs is derived from period via Kepler's third law (not independently sampled).
      - impact parameter b is sampled in [0, 1.0] -- including grazing transits -- and, together
        with a freely sampled eccentricity/argument of periapsis, inclination is derived so
        depth/existence stay physically consistent (see `_inclination_from_impact_parameter`).
      - eccentricity/argument of periapsis get a real (Kipping 2013 Beta, capped at 0.4)
        distribution rather than always (0.0, 90.0) -- see the module-level comment for why this
        prior is chosen for adversarial coverage, not realism.
      - limb-darkening coefficients get a real (Kipping 2013 triangular-space) distribution
        rather than the fixed (0.3, 0.2) default -- see the module-level comment.
      - the resulting transit duration is checked against BLSDetector's default duration grid
        ([0.05, 0.3] days, with a small margin here) using BOTH extreme benchmark rp_rs cases
        (not just the largest), and resampled if either falls outside it.
      - t0 is anchored to the star's actual observed time baseline, matching the working
        pattern already used by the `demo` CLI command.

    `rp_rs` on the returned params is a placeholder always overridden per difficulty case by
    `BenchmarkCase.rp_rs` in evaluation/benchmark.py -- b/duration must be recomputed downstream
    (funnel.py) for that case's actual rp_rs using `impact_parameter_from_inclination` +
    `_transit_duration_days`, the same functions used here, so both sides agree.
    """
    rng = np.random.default_rng(_stable_seed(tic_id, seed))
    period_bin_lo, period_bin_hi = _period_bin_bounds(tic_id, seed)

    # Worst-bin (P in [0.5, 1.0)) acceptance is 84.0%, overall across all bins 97.3%, against
    # _MAX_SAMPLE_ATTEMPTS=200 (verified via a 200k-draw simulation under these bounds) -- roughly
    # a 10^15x margin against exhausting the retry loop. Stratification doesn't change this math:
    # the retry loop still draws freely within whatever bin was assigned to this star.
    for _ in range(_MAX_SAMPLE_ATTEMPTS):
        period_days = float(rng.uniform(period_bin_lo, period_bin_hi))
        a_rs = _a_rs_from_period(period_days)
        b = float(rng.uniform(0.0, _IMPACT_PARAM_MAX))
        ecc, w_deg = _sample_eccentricity(rng)
        limb_dark_coeffs = _sample_limb_dark_coeffs(rng)

        inclination_deg = _inclination_from_impact_parameter(b, a_rs, ecc, w_deg)
        if inclination_deg is None:
            continue

        duration_lo = _transit_duration_days(
            period_days, a_rs, b, _DURATION_CHECK_RP_RS_MIN, ecc, w_deg
        )
        duration_hi = _transit_duration_days(
            period_days, a_rs, b, _DURATION_CHECK_RP_RS_MAX, ecc, w_deg
        )
        if not (_DURATION_MIN_DAYS <= duration_lo and duration_hi <= _DURATION_MAX_DAYS):
            continue

        t0_btjd = float(time[0]) + float(rng.uniform(0.0, period_days))

        return InjectionParams(
            period_days=period_days,
            rp_rs=0.1,
            t0_btjd=t0_btjd,
            inclination_deg=inclination_deg,
            a_rs=a_rs,
            ecc=ecc,
            w_deg=w_deg,
            limb_dark_coeffs=limb_dark_coeffs,
            seed=seed,
        )

    raise RuntimeError(
        f"Could not sample valid injection geometry for TIC {tic_id} after "
        f"{_MAX_SAMPLE_ATTEMPTS} attempts"
    )

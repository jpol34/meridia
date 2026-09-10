"""FPP / NFPP false-positive-probability statistic for a single transit candidate.

TRICERATOPS-inspired (Giacalone & Dressing 2020, arXiv:2002.00691), scoped down deliberately and
disclosed loudly. Implements docs/ROADMAP.md Phase 6.0 item 6.0.1.

Why this and not `vespa` (Morton 2012/2016): vespa's likelihoods are built on a phase-folded,
period-consistent signal. This project's regime -- single-sector TESS baselines with 1-2 OBSERVED
transits (see Phase 6.0's preamble) -- routinely has no well-constrained period at all, so a
genuine N=1 monotransit cannot be folded. Everything below therefore works from SHAPE alone:
observed depth, observed duration, and the host stellar density. The candidate's `period_days`
enters only through weak geometric factors (a/Rs and the ~1/(a/Rs) transit probability), never
through a folded-consistency likelihood.

===============================================================================================
BIGGEST METHODOLOGICAL APPROXIMATION IN THIS MODULE -- READ THIS BEFORE QUOTING ANY NUMBER IT
RETURNS: the background/foreground eclipsing-binary (BEB) prior is derived from a
TIC-NEIGHBOUR-COUNT DENSITY PROXY, **NOT** from a TRILEGAL galactic-structure model as the real
TRICERATOPS uses. Counting catalogued TIC neighbours in a cone and extrapolating to the
unresolved faint population is an order-of-magnitude stand-in for a line-of-sight stellar-density
integral. It is systematically worst exactly where BEBs matter most (crowded galactic-plane
fields), and it carries no colour/magnitude information at all. FPP values from this module are a
TRIAGE RANKING, not a publishable validation statistic.

SECOND-BIGGEST: the blend flux fractions (X_s) come from a Gaussian PSF, integrated over the
aperture (see `stellar_params.aperture_flux_fraction`), where TRICERATOPS uses the measured TESS
PRF. A Gaussian's wings are far thinner than the real PRF's, so a distant neighbour's X_s is a
LOWER BOUND -- which makes NFPP OPTIMISTIC (biased toward "clean") for neighbours beyond a few
pixels. Do not read a low NFPP as clearing a neighbour at 5+ px.
===============================================================================================

Scenario set (4 families, 5 enum members -- NTP and NEB are per-nearby-star):

- TP  : genuine transiting planet around the target.
- EB  : eclipsing binary that IS the target.
- BEB : background/foreground EB blended into the aperture. This merges full TRICERATOPS'
        separate background (B) and companion-hierarchical (D-ish) blend families, since without
        colour information or a resolved companion constraint this implementation cannot
        distinguish them.
- NTP / NEB : a RESOLVED nearby TIC star hosting, respectively, a genuine transiting planet or an
        eclipsing binary whose signal bleeds into the target aperture. NFPP = sum(P_NTP + P_NEB),
        matching the paper -- NTP is NOT dropped, because a real planet on the wrong star is just
        as much a "this is not a planet around THIS star" outcome as an EB is.

EBx2P is deliberately ABSENT. TRICERATOPS carries a separate "EB at twice the assumed period"
scenario (alternating primary/secondary eclipses of comparable depth mimicking a single-period
signal at half the true period). That scenario exists purely to resolve a PHASE-FOLDING PERIOD
ALIAS: with no folding, there is no alias to resolve -- a single eclipse's shape is identical
whether the system's true period is P or 2P. Its probability mass is therefore treated as already
absorbed into the single shape-only EB (and NEB) scenario. To keep that absorption from biasing
FPP LOW, the EB occurrence prior below is deliberately NOT period-restricted (see
`EB_OCCURRENCE_PRIOR`) -- it is a whole-population EB rate, not the "EBs at exactly this period"
rate a folded analysis would use.

Likelihood model: a closed-form trapezoid shape+depth consistency score, not batman + MCMC. This
is an intentional, documented simplification of the same kind TRICERATOPS itself notes vespa
makes -- a trapezoidal model as a "computationally expedient" alternative to full transit-model
fitting. It captures the one discriminant that actually matters shape-side without folding: how
V-shaped (grazing/stellar-companion-like) versus U-shaped (flat-bottomed, small-planet-like) the
event is, given the depth-implied radius ratio and the density-implied impact parameter.

Thresholds: docs/ROADMAP.md Phase 6.0's 6.0.1 bullet states FPP < 0.5% / NFPP < 0.1%. The
published paper uses TWO looser bars: FPP < 1.5% for "validated planet" and FPP < 50% for "likely
planet". This module DEFAULTS TO THE ROADMAP'S LITERAL, STRICTER 0.5% BAR and exposes the paper's
bars as named constants for comparison only. That divergence was flagged by this task's
adversarial plan review; the resolution was to keep the project's own stated bar rather than
quietly loosen it to the published one, and to make both visible in code so the choice is
auditable.

Every prior constant below is a fixed, order-of-magnitude literature estimate with its source
stated inline. None of them are calibrated against this project's own data. No calibration run
against `data/real_planet_set.py`'s real confirmed planets has been performed, because that would
require live MAST access (this project's standing rule forbids agent-triggered live MAST calls).
Treat the absolute FPP scale as uncalibrated; relative ordering between candidates is the useful
output.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

from meridia.detectors.base import Candidate
from meridia.vetting.stellar_params import (
    SOLAR_MASS_MSUN,
    SOLAR_RADIUS_RSUN,
    TESS_APERTURE_RADIUS_PIXELS,
    NearbyStar,
    StellarParams,
    lookup_nearby_stars,
    lookup_stellar_params,
)

# --------------------------------------------------------------------------------------------
# Thresholds
# --------------------------------------------------------------------------------------------

FPP_THRESHOLD_ROADMAP = 0.005  # docs/ROADMAP.md Phase 6.0, 6.0.1 bullet -- this project's own bar
FPP_THRESHOLD_PAPER_VALIDATED = 0.015  # Giacalone & Dressing 2020 "validated planet"
FPP_THRESHOLD_PAPER_LIKELY = 0.5  # Giacalone & Dressing 2020 "likely planet"
NFPP_THRESHOLD = 1e-3  # roadmap's NFPP < 0.1%
DEFAULT_FPP_THRESHOLD = FPP_THRESHOLD_ROADMAP

# --------------------------------------------------------------------------------------------
# Unit constants. `_AU_IN_SOLAR_RADII` intentionally matches `injection/sampling.py`'s constant
# of the same name so that this module's Kepler's-third-law algebra agrees exactly with the
# algebra used to GENERATE this project's injected transits. Duplicated rather than imported to
# keep `meridia.vetting` free of the injection package's heavy (batman) import chain; if either
# value changes, change both.
# --------------------------------------------------------------------------------------------

_AU_IN_SOLAR_RADII = 215.032
_RSUN_IN_REARTH = 109.2  # solar radius in Earth radii

# --------------------------------------------------------------------------------------------
# Priors. All order-of-magnitude literature estimates; sources inline. Fixed constants, NOT fit.
# --------------------------------------------------------------------------------------------

# Occurrence of planets per star inside this project's search range (P ~ 0.5-15 d). Fressin et al.
# (2013) and Dressing & Charbonneau (2015) put small-planet occurrence at roughly 0.2-0.5 planets
# per star for periods below ~20 d, rising steeply toward M dwarfs. 0.25 is the round middle.
PLANET_OCCURRENCE_PRIOR = 0.25

# Whole-population eclipsing-binary occurrence -- deliberately NOT period-restricted, because
# this scenario also absorbs the EBx2P mass a folded analysis would model separately (see module
# docstring). Kirk et al. (2016)'s Kepler EB catalog contains ~2900 EBs among ~200k targets
# (~1.4%); short-period EB fractions quoted for FGK dwarfs are of the same ~1% order. Using the
# full-population ~1% rather than a narrower per-period-bin rate is the compensation for the
# absorbed scenario: halving it would bias FPP low by exactly the mass EBx2P is meant to carry.
EB_OCCURRENCE_PRIOR = 0.01

# Area of the photometric aperture, in square pixels. Derived from the SAME radius constant the
# blend flux-fraction model integrates over, so the two cannot drift apart.
APERTURE_AREA_PIXELS = math.pi * TESS_APERTURE_RADIUS_PIXELS**2

# The TIC is badly incomplete for the faint stars that make good BEBs (a Tmag ~ 18 background EB
# at 100% eclipse depth still produces a ~1000 ppm signal blended into a Tmag ~ 10 target). This
# multiplier extrapolates the catalogued-neighbour surface density to the TOTAL population; the
# UNRESOLVED excess is (multiplier - 1), which is what the BEB prior uses -- the catalogued
# neighbours themselves already get their own explicit NTP/NEB scenarios, so counting them in the
# BEB prior too would double-count them. Pure order-of-magnitude judgement -- the TRILEGAL model
# this replaces exists precisely because a single scalar cannot capture this. See the module
# docstring's boxed caveat.
UNRESOLVED_BACKGROUND_MULTIPLIER = 3.0

# Floor on the background surface density (stars per square pixel), so that a target with zero
# catalogued neighbours -- or a failed cone search -- does not silently drive the BEB prior to
# exactly zero and thereby manufacture a spuriously clean FPP. Roughly one faint background star
# per few hundred square pixels, the sparse-field end of TESS.
MIN_BACKGROUND_DENSITY_PER_PIXEL2 = 0.005

# Cone-search radius the `nearby_stars` list is assumed to have come from; must match
# `lookup_nearby_stars`'s default, since the BEB density proxy divides the neighbour count by
# this cone's area.
DEFAULT_NEARBY_SEARCH_RADIUS_PIXELS = 10.0

# --------------------------------------------------------------------------------------------
# Likelihood shape/radius constants.
# --------------------------------------------------------------------------------------------

# Log-normal radius prior for the planet-class scenarios (TP, NTP), in Earth radii. Median 2.5
# R_earth with sigma_ln = 1.0 spans the observed super-Earth/sub-Neptune peak while leaving real
# probability out at Jupiter size (11 R_earth is ~1.5 sigma).
_PLANET_RADIUS_MEDIAN_REARTH = 2.5
_PLANET_RADIUS_SIGMA_LN = 1.0

# Log-normal radius prior for the EB-class scenarios (EB, NEB, BEB), in solar radii, for the
# ECLIPSING companion. Median 0.35 Rsun with sigma_ln = 0.8 covers the M-dwarf-companion regime
# that dominates EB false positives while still admitting near-equal-mass binaries.
_EB_COMPANION_RADIUS_MEDIAN_RSUN = 0.35
_EB_COMPANION_RADIUS_SIGMA_LN = 0.8

# Ingress-fraction scale for the planet-class shape term. tau/T (ingress duration over total
# duration) runs from ~0 for a deeply flat-bottomed transit to 0.5 for a fully V-shaped one; a
# non-grazing planet with k <~ 0.1 sits near tau/T ~ k. 0.20 lets ordinary moderate-impact-
# parameter planets through while suppressing genuinely V-shaped events.
_PLANET_TAU_SCALE = 0.20

# EB-class shape term: rises quadratically toward V-shaped, with a floor so that a flat-bottomed
# event is disfavoured but never declared impossible (total eclipses of similar-size stars ARE
# flat-bottomed).
_EB_SHAPE_FLOOR = 0.05

# Tolerance on the duration/stellar-density mismatch, as a fraction of the maximum (b = 0)
# duration. An event materially longer than the host's density permits at ANY impact parameter is
# evidence against that host -- the same reasoning MonoTools/`rho_star` consistency checks use.
_DURATION_MISMATCH_SCALE = 0.5

# Number of blend-flux-fraction grid points used to marginalize the BEB scenario.
_BEB_GRID_POINTS = 16


class FppScenario(str, Enum):
    TP = "TP"
    EB = "EB"
    BEB = "BEB"
    NTP = "NTP"
    NEB = "NEB"


_PLANET_CLASS = frozenset({FppScenario.TP, FppScenario.NTP})
_NEARBY_SCENARIOS = frozenset({FppScenario.NTP, FppScenario.NEB})


@dataclass(frozen=True)
class ScenarioResult:
    scenario: FppScenario
    nearby_star_tic_id: str | None
    prior: float
    likelihood: float
    posterior_unnormalized: float


@dataclass(frozen=True)
class FppResult:
    fpp: float
    nfpp: float
    scenarios: list[ScenarioResult]
    stellar_params: StellarParams
    nearby_stars_considered: list[NearbyStar]
    is_credible_candidate: bool
    fpp_threshold: float
    nfpp_threshold: float
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------------------------
# Geometry / likelihood helpers (pure)
# --------------------------------------------------------------------------------------------


def implied_a_rs(period_days: float, mass_msun: float, radius_rsun: float) -> float:
    """Semi-major axis in units of the host's radius, from Kepler's third law.

    Same algebra as `injection/sampling.py::_a_rs_from_period` (a[AU] = (M[Msun] *
    P[yr]^2)^(1/3), then converted with `_AU_IN_SOLAR_RADII`), generalized off the solar-mass /
    solar-radius special case that module can assume. For M = R = 1 this reduces to exactly that
    function.
    """
    if period_days <= 0.0 or mass_msun <= 0.0 or radius_rsun <= 0.0:
        raise ValueError("period, mass and radius must all be positive")
    period_years = period_days / 365.25
    a_au = (mass_msun * period_years**2) ** (1.0 / 3.0)
    return a_au * _AU_IN_SOLAR_RADII / radius_rsun


def _log_normal_density_in_log_radius(value: float, median: float, sigma_ln: float) -> float:
    """Log-normal density evaluated as a density in LOG radius, i.e. the Gaussian factor without
    the 1/value Jacobian that would make it a density per unit radius.

    This measure choice is load-bearing and was a review finding. The planet-class prior is
    naturally quoted in Earth radii and the EB-class prior in solar radii; a density *per unit
    radius* therefore carries a units factor of 109.2 between the two classes, which silently
    suppressed every planet scenario by ~2 orders of magnitude and made the module's own default
    0.5% credibility bar effectively unreachable. Working in log radius removes that: the
    remaining Jacobian from log-radius to depth, d(ln r)/d(depth) = 1/(2 * depth), is IDENTICAL
    across every scenario (all of them map depth -> k = sqrt(depth) -> r = k * R_host) and so
    cancels exactly in the posterior normalization.
    """
    if value <= 0.0:
        return 0.0
    z = math.log(value / median) / sigma_ln
    return math.exp(-0.5 * z * z) / (sigma_ln * math.sqrt(2.0 * math.pi))


@dataclass(frozen=True)
class _TrapezoidGeometry:
    """Trapezoid shape summary implied by (depth, duration, host density, assumed period)."""

    impact_parameter: float
    ingress_fraction: float  # tau / T_total, in [0, 0.5]
    duration_consistency: float  # in (0, 1]; 1.0 when the duration is achievable at some b


def _trapezoid_geometry(
    period_days: float, duration_days: float, a_rs: float, k: float
) -> _TrapezoidGeometry:
    """Solve the observed duration for an impact parameter, then read off the trapezoid's
    ingress fraction.

    Inverts the same duration relation `injection/sampling.py::_transit_duration_days` uses
    (Winn 2010 eq. 14, circular case): T = (P/pi) * arcsin(sqrt((1+k)^2 - b^2) / a_rs), i.e.
    sqrt((1+k)^2 - b^2) = a_rs * sin(pi * T / P). Eccentricity is not solved for -- one unfolded
    event cannot separate eccentricity from stellar density -- so a long-duration event reads as
    a density mismatch rather than as a low-e/high-e distinction. That degeneracy is exactly the
    physical limit Phase 6.0's preamble describes, not an oversight.

    Ingress fraction for a trapezoid: the 1st-4th contact half-chord is sqrt((1+k)^2 - b^2) and
    the 2nd-3rd contact half-chord is sqrt((1-k)^2 - b^2) (zero once grazing, b > 1-k), so
    tau/T = (T_total - T_flat) / (2 * T_total).
    """
    # Phase is clamped at pi/2 so that a pathological duration >= P/2 (which would fold sin()
    # back down and read as a SHORTER chord) saturates at the maximum chord instead, i.e. reads
    # as maximally duration-inconsistent rather than as a suspiciously good fit.
    phase = min(math.pi * duration_days / period_days, math.pi / 2.0)
    chord_full_target = a_rs * math.sin(phase)
    max_chord = 1.0 + k

    if chord_full_target > max_chord:
        # Longer than a central transit of this host can produce: no real b exists. Score the
        # excess rather than rejecting outright (stellar params carry real uncertainty).
        excess = (chord_full_target - max_chord) / max_chord
        consistency = math.exp(-0.5 * (excess / _DURATION_MISMATCH_SCALE) ** 2)
        b = 0.0
    else:
        consistency = 1.0
        b = math.sqrt(max(max_chord**2 - chord_full_target**2, 0.0))

    chord_full = math.sqrt(max(max_chord**2 - b**2, 1e-12))
    chord_flat = math.sqrt(max((1.0 - k) ** 2 - b**2, 0.0))
    ingress_fraction = 0.5 * (1.0 - chord_flat / chord_full)

    return _TrapezoidGeometry(
        impact_parameter=b,
        ingress_fraction=ingress_fraction,
        duration_consistency=consistency,
    )


def _scenario_likelihood(
    scenario: FppScenario,
    *,
    depth_required: float,
    host_radius_rsun: float,
    host_mass_msun: float,
    period_days: float,
    duration_days: float,
) -> float:
    """Shape + depth consistency likelihood for one scenario.

    `depth_required` is the fractional depth the eclipse must have ON ITS OWN HOST -- already
    corrected for blend dilution by the caller. It is a hard physical bound: a depth above 1.0
    would need the eclipser to block more than all of its host's light, so this returns EXACTLY
    0.0 there (not a small number). That exclusion is what keeps `posterior_unnormalized` exactly
    0.0 for impossible scenarios, and is unit-tested for exact equality to catch an inverted
    inequality.
    """
    if not math.isfinite(depth_required) or depth_required <= 0.0 or depth_required > 1.0:
        return 0.0

    k = math.sqrt(depth_required)
    geometry = _trapezoid_geometry(
        period_days, duration_days, implied_a_rs(period_days, host_mass_msun, host_radius_rsun), k
    )

    if scenario in _PLANET_CLASS:
        radius_rearth = k * host_radius_rsun * _RSUN_IN_REARTH
        radius_term = _log_normal_density_in_log_radius(
            radius_rearth, _PLANET_RADIUS_MEDIAN_REARTH, _PLANET_RADIUS_SIGMA_LN
        )
        shape_term = math.exp(-0.5 * (geometry.ingress_fraction / _PLANET_TAU_SCALE) ** 2)
    else:
        companion_radius_rsun = k * host_radius_rsun
        radius_term = _log_normal_density_in_log_radius(
            companion_radius_rsun,
            _EB_COMPANION_RADIUS_MEDIAN_RSUN,
            _EB_COMPANION_RADIUS_SIGMA_LN,
        )
        shape_term = (
            _EB_SHAPE_FLOOR + (1.0 - _EB_SHAPE_FLOOR) * (geometry.ingress_fraction / 0.5) ** 2
        )

    return radius_term * shape_term * geometry.duration_consistency


def _transit_probability(period_days: float, mass_msun: float, radius_rsun: float) -> float:
    """Geometric probability that an orbit of this period around this host transits at all,
    ~ R_star / a = 1 / (a/Rs). Enters every scenario's prior; for the target-hosted scenarios
    (TP vs EB) it is identical and cancels in the normalization, but it does NOT cancel between
    the target and a differently-sized blend host, so it is applied explicitly rather than
    dropped."""
    return min(1.0, 1.0 / implied_a_rs(period_days, mass_msun, radius_rsun))


# --------------------------------------------------------------------------------------------
# Core
# --------------------------------------------------------------------------------------------


def compute_fpp(
    candidate: Candidate,
    stellar_params: StellarParams,
    nearby_stars: list[NearbyStar],
    *,
    fpp_threshold: float = DEFAULT_FPP_THRESHOLD,
    nfpp_threshold: float = NFPP_THRESHOLD,
    search_radius_pixels: float = DEFAULT_NEARBY_SEARCH_RADIUS_PIXELS,
) -> FppResult:
    """Pure (no I/O) FPP/NFPP evaluation for one candidate.

    PDCSAP DOUBLE-DILUTION CORRECTION. This project's light curves are SPOC PDCSAP flux (see
    `data/download.py`), which the pipeline has ALREADY crowding-corrected: it removes an
    estimated (1 - CROWDSAP) of contaminating flux, which inflates every measured depth by
    ~1/CROWDSAP relative to the raw aperture. Naively dividing that already-corrected depth by a
    blend's flux fraction X_s applies the crowding correction TWICE for the blend scenarios. The
    fix here is to undo the pipeline's correction before applying X_s:

        depth_aperture = depth_pdcsap * CROWDSAP        # back to raw-aperture depth
        depth_required = depth_aperture / X_s           # then the blend's own required depth

    (Multiplying, not dividing, by CROWDSAP is the direction that actually reverses the
    pipeline's operation; dividing would inflate depths a second time and systematically
    under-count blend scenarios.) The target-hosted scenarios TP and EB use the PDCSAP depth
    directly and unscaled -- correcting the target's own signal for crowding is precisely what
    PDCSAP is for. When `crowdsap is None` no re-inflation is possible; CROWDSAP = 1 is assumed
    and an explicit warning is attached, because the blend depths are then approximate.

    `is_credible_candidate` is FORCED FALSE whenever the host's radius/mass were GUESSED rather
    than measured -- either `stellar_params.source == "solar_default"`, or a record labelled
    `tic_catalog` whose radius/mass are missing or non-positive and therefore get solar values
    substituted here -- regardless of how low FPP/NFPP come out. See
    `stellar_params.lookup_stellar_params`.
    """
    if candidate.depth_ppm is None:
        raise ValueError("compute_fpp requires candidate.depth_ppm (the FPP model is depth-driven)")
    if candidate.period_days <= 0.0 or candidate.duration_days <= 0.0:
        raise ValueError("compute_fpp requires positive period_days and duration_days")

    warnings: list[str] = []

    depth_pdcsap = float(candidate.depth_ppm) * 1e-6
    if depth_pdcsap <= 0.0:
        raise ValueError("compute_fpp requires a positive depth_ppm")

    radius_rsun = stellar_params.radius_rsun
    mass_msun = stellar_params.mass_msun
    stellar_params_guessed = stellar_params.source == "solar_default"
    if radius_rsun is None or mass_msun is None or radius_rsun <= 0.0 or mass_msun <= 0.0:
        # Guessed just as much as a solar_default record is, so it gates credibility identically
        # -- a `tic_catalog` label on a record with no usable radius must not buy a credible
        # verdict the solar-default path is denied.
        stellar_params_guessed = True
        # A `tic_catalog`-sourced record should never land here (the lookup already falls back
        # when radius/mass are missing), but a hand-built record can -- and silently substituting
        # the Sun without saying so is exactly the failure mode the solar-default gate exists to
        # prevent, so warn loudly instead.
        warnings.append(
            f"stellar radius/mass unusable (radius_rsun={stellar_params.radius_rsun!r}, "
            f"mass_msun={stellar_params.mass_msun!r}); substituting solar values for the "
            "density-dependent geometry. Treat the result as order-of-magnitude only."
        )
        radius_rsun = SOLAR_RADIUS_RSUN
        mass_msun = SOLAR_MASS_MSUN
    if stellar_params_guessed:
        warnings.append(
            "stellar parameters are SOLAR DEFAULTS (TIC lookup failed, was incomplete, or the "
            "supplied radius/mass were unusable); is_credible_candidate is forced False -- a "
            "validation claim built on a guessed "
            "stellar radius is not defensible, especially for M-dwarf TESS hosts."
        )

    crowdsap = stellar_params.crowdsap
    if crowdsap is not None and not (0.0 < crowdsap <= 1.0):
        warnings.append(
            f"ignoring out-of-range CROWDSAP value {crowdsap!r} (must be in (0, 1]); treating it "
            "as unavailable."
        )
        crowdsap = None
    if crowdsap is None:
        crowdsap = 1.0
        warnings.append(
            "CROWDSAP unavailable: cannot undo the SPOC pipeline's crowding correction, so the "
            "blend scenarios (BEB/NTP/NEB) use the PDCSAP depth as if it were the raw aperture "
            "depth. Their required depths are therefore approximate (biased high, i.e. those "
            "scenarios are somewhat under-weighted). See compute_fpp's docstring."
        )
    else:
        # CROWDSAP IS itself a statement about aperture contamination: 1 - CROWDSAP is the
        # fraction of aperture flux that is NOT the target, which is the same quantity the
        # Gaussian-PSF model estimates as sum(X_s) over catalogued neighbours. The two come from
        # independent models and can disagree badly. A large shortfall means real contaminating
        # flux exists that no catalogued neighbour accounts for -- unresolved blends the NFPP
        # scenarios cannot see -- so it is surfaced rather than reconciled by fiat: renormalizing
        # X_s up to match would attribute that flux to the WRONG (catalogued) stars.
        catalogued_contamination = sum(star.flux_fraction for star in nearby_stars)
        implied_contamination = 1.0 - crowdsap
        if implied_contamination > 10.0 * max(catalogued_contamination, 1e-12):
            warnings.append(
                f"CROWDSAP implies {implied_contamination:.3g} of the aperture flux is "
                f"contamination, but catalogued neighbours account for only "
                f"{catalogued_contamination:.3g} of it. Most of the contaminating flux is "
                "unresolved, so NFPP (which only covers resolved neighbours) understates the "
                "blend risk here; the BEB scenario is the only thing carrying it."
            )
    depth_aperture = depth_pdcsap * crowdsap

    if not nearby_stars:
        warnings.append(
            "no nearby stars supplied: NFPP is 0.0 BY CONSTRUCTION, which is NOT evidence that "
            "the target has no contaminating neighbours -- the TIC cone search may have failed "
            "(lookup_nearby_stars returns [] on any error) or simply returned nothing."
        )

    scenarios: list[ScenarioResult] = []
    target_transit_prob = _transit_probability(candidate.period_days, mass_msun, radius_rsun)

    # --- TP: planet on the target. PDCSAP depth is the target's own depth; no X_s scaling. ---
    scenarios.append(
        _scenario(
            FppScenario.TP,
            None,
            prior=PLANET_OCCURRENCE_PRIOR * target_transit_prob,
            depth_required=depth_pdcsap,
            host_radius_rsun=radius_rsun,
            host_mass_msun=mass_msun,
            candidate=candidate,
        )
    )

    # --- EB: the target IS an eclipsing binary. Non-period-restricted prior (absorbs EBx2P). ---
    scenarios.append(
        _scenario(
            FppScenario.EB,
            None,
            prior=EB_OCCURRENCE_PRIOR * target_transit_prob,
            depth_required=depth_pdcsap,
            host_radius_rsun=radius_rsun,
            host_mass_msun=mass_msun,
            candidate=candidate,
        )
    )

    # --- BEB: unresolved blended EB. Blend flux fraction is unknown, so marginalize over it. ---
    blend_transit_prob = _transit_probability(
        candidate.period_days, SOLAR_MASS_MSUN, SOLAR_RADIUS_RSUN
    )
    n_background = _expected_background_stars(len(nearby_stars), search_radius_pixels)
    beb_prior = EB_OCCURRENCE_PRIOR * n_background * blend_transit_prob
    beb_likelihood = _beb_marginal_likelihood(depth_aperture, candidate)
    scenarios.append(
        ScenarioResult(
            scenario=FppScenario.BEB,
            nearby_star_tic_id=None,
            prior=beb_prior,
            likelihood=beb_likelihood,
            posterior_unnormalized=beb_prior * beb_likelihood,
        )
    )

    # --- NTP / NEB: per resolved neighbour. Both are false positives for THIS target. ---
    for star in nearby_stars:
        if star.flux_fraction <= 0.0:
            continue
        depth_required = depth_aperture / star.flux_fraction
        for scenario, occurrence in (
            (FppScenario.NTP, PLANET_OCCURRENCE_PRIOR),
            (FppScenario.NEB, EB_OCCURRENCE_PRIOR),
        ):
            scenarios.append(
                _scenario(
                    scenario,
                    star.tic_id,
                    # Neighbour radii/masses are not fetched (the cone search returns Tmag and
                    # position only), so blend hosts are assumed solar. Documented approximation.
                    prior=occurrence * blend_transit_prob,
                    depth_required=depth_required,
                    host_radius_rsun=SOLAR_RADIUS_RSUN,
                    host_mass_msun=SOLAR_MASS_MSUN,
                    candidate=candidate,
                )
            )

    total = sum(s.posterior_unnormalized for s in scenarios)
    if total <= 0.0:
        # Every scenario is physically excluded (e.g. a depth > 100%). Nothing here is a planet.
        warnings.append(
            "every scenario was physically excluded (all posteriors exactly 0) -- the observed "
            "depth/duration cannot be produced by any modelled configuration; FPP reported as 1.0."
        )
        fpp = 1.0
        nfpp = 0.0
    else:
        tp_posterior = sum(
            s.posterior_unnormalized for s in scenarios if s.scenario is FppScenario.TP
        )
        fpp = 1.0 - tp_posterior / total
        nfpp = (
            sum(s.posterior_unnormalized for s in scenarios if s.scenario in _NEARBY_SCENARIOS)
            / total
        )

    is_credible = fpp < fpp_threshold and nfpp < nfpp_threshold and not stellar_params_guessed

    return FppResult(
        fpp=fpp,
        nfpp=nfpp,
        scenarios=scenarios,
        stellar_params=stellar_params,
        nearby_stars_considered=list(nearby_stars),
        is_credible_candidate=is_credible,
        fpp_threshold=fpp_threshold,
        nfpp_threshold=nfpp_threshold,
        warnings=warnings,
    )


def _scenario(
    scenario: FppScenario,
    nearby_star_tic_id: str | None,
    *,
    prior: float,
    depth_required: float,
    host_radius_rsun: float,
    host_mass_msun: float,
    candidate: Candidate,
) -> ScenarioResult:
    likelihood = _scenario_likelihood(
        scenario,
        depth_required=depth_required,
        host_radius_rsun=host_radius_rsun,
        host_mass_msun=host_mass_msun,
        period_days=candidate.period_days,
        duration_days=candidate.duration_days,
    )
    return ScenarioResult(
        scenario=scenario,
        nearby_star_tic_id=nearby_star_tic_id,
        prior=prior,
        likelihood=likelihood,
        posterior_unnormalized=prior * likelihood,
    )


def _expected_background_stars(n_neighbours: int, search_radius_pixels: float) -> float:
    """Expected number of UNRESOLVED background/foreground stars inside the aperture.

    The TIC-neighbour-count density proxy flagged in the module docstring: catalogued neighbours
    per unit cone area, floored, scaled up for catalog incompleteness, times the aperture area.
    """
    if search_radius_pixels <= 0.0:
        raise ValueError("search_radius_pixels must be positive")
    cone_area = math.pi * search_radius_pixels**2
    density = max(n_neighbours / cone_area, MIN_BACKGROUND_DENSITY_PER_PIXEL2)
    # (multiplier - 1): the UNRESOLVED excess only. The catalogued neighbours this density is
    # measured from already get their own NTP/NEB scenarios, so including them here too would
    # count them twice -- worst in exactly the crowded fields the boxed caveat calls weakest.
    unresolved_excess = max(UNRESOLVED_BACKGROUND_MULTIPLIER - 1.0, 0.0)
    return density * unresolved_excess * APERTURE_AREA_PIXELS


def _beb_marginal_likelihood(depth_aperture: float, candidate: Candidate) -> float:
    """Marginalize the BEB likelihood over the unknown blend flux fraction X_b.

    A blend can only produce the signal if X_b >= depth_aperture (otherwise the required eclipse
    depth exceeds 100%), so the grid runs from that hard floor up to 1.0, log-spaced. The implied
    weighting -- uniform in log X_b -- stands in for a background-star luminosity function, and
    is the crudest part of the crudest scenario in this module.
    """
    if depth_aperture > 1.0:
        # Matches `_scenario_likelihood`'s exclusion boundary exactly: a depth of exactly 1.0 is
        # admissible (a total eclipse of an equal-size star), > 1.0 is not.
        return 0.0
    lo = max(depth_aperture, 1e-6)
    log_lo, log_hi = math.log(lo), math.log(1.0)
    values = []
    for i in range(_BEB_GRID_POINTS):
        frac = i / (_BEB_GRID_POINTS - 1)
        x_b = math.exp(log_lo + frac * (log_hi - log_lo))
        values.append(
            _scenario_likelihood(
                FppScenario.BEB,
                depth_required=min(depth_aperture / x_b, 1.0),
                host_radius_rsun=SOLAR_RADIUS_RSUN,
                host_mass_msun=SOLAR_MASS_MSUN,
                period_days=candidate.period_days,
                duration_days=candidate.duration_days,
            )
        )
    # Trapezoid rule over the log-spaced grid (half-weighted endpoints), which is the consistent
    # quadrature for a grid that includes both endpoints -- a plain mean over N points spaced by
    # 1/(N-1) is neither a mean nor a quadrature rule.
    interior = sum(values[1:-1])
    return (0.5 * values[0] + interior + 0.5 * values[-1]) / (_BEB_GRID_POINTS - 1)


def vet_candidate(
    candidate: Candidate,
    tic_id: str,
    *,
    fpp_threshold: float = DEFAULT_FPP_THRESHOLD,
    nfpp_threshold: float = NFPP_THRESHOLD,
    crowdsap: float | None = None,
    search_radius_pixels: float = DEFAULT_NEARBY_SEARCH_RADIUS_PIXELS,
    timeout_seconds: float = 30.0,
) -> FppResult:
    """I/O wrapper: perform the TIC and nearby-star lookups, then call `compute_fpp`.

    Neither lookup raises (both fail open -- see `stellar_params`), so this function does not
    either; a total network outage yields solar-default stellar params, no neighbours, a forced
    `is_credible_candidate=False`, and warnings describing both degradations.

    `crowdsap` should be passed by callers that have the light-curve FITS header in hand -- it is
    not a TIC column, and without it the blend scenarios are only approximate (see `compute_fpp`).
    """
    stellar = lookup_stellar_params(tic_id, timeout_seconds=timeout_seconds, crowdsap=crowdsap)
    nearby = lookup_nearby_stars(
        tic_id, radius_pixels=search_radius_pixels, timeout_seconds=timeout_seconds
    )
    return compute_fpp(
        candidate,
        stellar,
        nearby,
        fpp_threshold=fpp_threshold,
        nfpp_threshold=nfpp_threshold,
        search_radius_pixels=search_radius_pixels,
    )

"""Per-candidate, real-star vetting (docs/ROADMAP.md Phase 6.0).

Deliberately NOT wired into the evolutionary loop or the promotion gate: those run on
synthetic injected signals around stars chosen for benchmarking, where a "false positive
probability given the real sky" question is meaningless. This package is standalone library
code for a future real-target triage workflow (Phase 6.1/6.2).
"""

from meridia.vetting.fpp import (
    DEFAULT_FPP_THRESHOLD,
    FPP_THRESHOLD_PAPER_LIKELY,
    FPP_THRESHOLD_PAPER_VALIDATED,
    FPP_THRESHOLD_ROADMAP,
    NFPP_THRESHOLD,
    FppResult,
    FppScenario,
    ScenarioResult,
    compute_fpp,
    vet_candidate,
)
from meridia.vetting.period_posterior import (
    DEFAULT_DENSITY_PRIOR_SOLAR_RANGE,
    RHO_SUN_SI,
    PeriodPosteriorResult,
    circular_period_days,
    eccentricity_bias_factor_range,
    period_posterior_from_shape,
    rp_rs_from_depth_ppm,
    transit_speed_per_second,
)

# Roadmap item 6.0.3 is only HALF covered by `spot_crossing` below. Its other half -- the
# pixel-level centroid / difference-imaging offset check -- was deliberately not built (not even
# stubbed): an adversarial plan-critic review found a cache-key collision that would have
# corrupted the existing light-curve cache, a centroid-shift formula off by ~2 orders of
# magnitude, and that TPF/pixel data is not "data already on hand" in this repo at all. The full
# rationale and the recommended resequencing live in `spot_crossing.py`'s module docstring.
from meridia.vetting.spot_crossing import (
    BUMP_SIGMA,
    MAX_DEPTH_AMPLITUDE_RATIO,
    MAX_PERIOD_CEILING_FRACTION,
    MAX_PHASE_OFFSET_FROM_MINIMUM,
    MIN_AMPLITUDE_NOISE_RATIO,
    MIN_DIP_ROTATION_DUTY,
    MIN_PEAK_CONTRAST,
    MIN_SIDE_COVERAGE_FRACTION,
    SINGLE_BAND_CAVEAT,
    RotationCharacterization,
    SpotCrossingCheckResult,
    characterize_rotation,
    check_spot_crossing_consistency,
    rotation_is_usable,
    rotation_peak_contrast,
)
from meridia.vetting.stellar_params import (
    SOLAR_MASS_MSUN,
    SOLAR_RADIUS_RSUN,
    SOLAR_TEFF_K,
    TESS_APERTURE_RADIUS_PIXELS,
    TESS_PSF_SIGMA_PIXELS,
    NearbyStar,
    StellarParams,
    aperture_flux_fraction,
    compute_flux_fractions,
    lookup_nearby_stars,
    lookup_stellar_params,
    normalize_tic_id,
    psf_flux_weight,
    solar_default_params,
)

__all__ = [
    "BUMP_SIGMA",
    "DEFAULT_DENSITY_PRIOR_SOLAR_RANGE",
    "DEFAULT_FPP_THRESHOLD",
    "FPP_THRESHOLD_PAPER_LIKELY",
    "FPP_THRESHOLD_PAPER_VALIDATED",
    "FPP_THRESHOLD_ROADMAP",
    "MAX_DEPTH_AMPLITUDE_RATIO",
    "MAX_PERIOD_CEILING_FRACTION",
    "MAX_PHASE_OFFSET_FROM_MINIMUM",
    "MIN_AMPLITUDE_NOISE_RATIO",
    "MIN_DIP_ROTATION_DUTY",
    "MIN_PEAK_CONTRAST",
    "MIN_SIDE_COVERAGE_FRACTION",
    "NFPP_THRESHOLD",
    "RHO_SUN_SI",
    "SINGLE_BAND_CAVEAT",
    "SOLAR_MASS_MSUN",
    "SOLAR_RADIUS_RSUN",
    "SOLAR_TEFF_K",
    "TESS_APERTURE_RADIUS_PIXELS",
    "TESS_PSF_SIGMA_PIXELS",
    "FppResult",
    "FppScenario",
    "NearbyStar",
    "PeriodPosteriorResult",
    "RotationCharacterization",
    "ScenarioResult",
    "SpotCrossingCheckResult",
    "StellarParams",
    "aperture_flux_fraction",
    "characterize_rotation",
    "check_spot_crossing_consistency",
    "circular_period_days",
    "compute_flux_fractions",
    "compute_fpp",
    "eccentricity_bias_factor_range",
    "lookup_nearby_stars",
    "lookup_stellar_params",
    "normalize_tic_id",
    "period_posterior_from_shape",
    "psf_flux_weight",
    "rotation_is_usable",
    "rotation_peak_contrast",
    "rp_rs_from_depth_ppm",
    "solar_default_params",
    "transit_speed_per_second",
    "vet_candidate",
]

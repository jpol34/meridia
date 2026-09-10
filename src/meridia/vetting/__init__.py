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
    "DEFAULT_FPP_THRESHOLD",
    "FPP_THRESHOLD_PAPER_LIKELY",
    "FPP_THRESHOLD_PAPER_VALIDATED",
    "FPP_THRESHOLD_ROADMAP",
    "NFPP_THRESHOLD",
    "SOLAR_MASS_MSUN",
    "SOLAR_RADIUS_RSUN",
    "SOLAR_TEFF_K",
    "TESS_APERTURE_RADIUS_PIXELS",
    "TESS_PSF_SIGMA_PIXELS",
    "FppResult",
    "FppScenario",
    "NearbyStar",
    "ScenarioResult",
    "StellarParams",
    "aperture_flux_fraction",
    "compute_flux_fractions",
    "compute_fpp",
    "lookup_nearby_stars",
    "lookup_stellar_params",
    "normalize_tic_id",
    "psf_flux_weight",
    "solar_default_params",
    "vet_candidate",
]

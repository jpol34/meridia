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
    NearbyStar,
    StellarParams,
    lookup_nearby_stars,
    lookup_stellar_params,
)

__all__ = [
    "DEFAULT_FPP_THRESHOLD",
    "FPP_THRESHOLD_PAPER_LIKELY",
    "FPP_THRESHOLD_PAPER_VALIDATED",
    "FPP_THRESHOLD_ROADMAP",
    "NFPP_THRESHOLD",
    "FppResult",
    "FppScenario",
    "NearbyStar",
    "ScenarioResult",
    "StellarParams",
    "compute_fpp",
    "lookup_nearby_stars",
    "lookup_stellar_params",
    "vet_candidate",
]

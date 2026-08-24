from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from transitforge.detectors.base import TransitDetector
from transitforge.evaluation.recovery import RecoveryStatus, classify_recovery
from transitforge.injection.inject import InjectionParams, inject_transit


@dataclass
class BenchmarkCase:
    label: str
    rp_rs: float | None  # None = no-injection control
    # None = use base_params' own (non-grazing, b<=0.5) impact parameter/inclination, as every
    # DEFAULT_CASES entry does. Set (in stellar radii) to override just the geometry's inclination
    # for this case -- e.g. a grazing-transit case built per-star via
    # `injection.sampling.sample_grazing_impact_param`, which needs a materially higher b than the
    # shared base geometry provides. Must be < base_params.a_rs (see run_benchmark).
    impact_param: float | None = None


DEFAULT_CASES: tuple[BenchmarkCase, ...] = (
    BenchmarkCase("easy", rp_rs=0.12),
    BenchmarkCase("moderate", rp_rs=0.06),
    BenchmarkCase("weak", rp_rs=0.025),
    BenchmarkCase("control", rp_rs=None),
)


def run_benchmark(
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray | None,
    base_params: InjectionParams,
    detector: TransitDetector,
    cases: tuple[BenchmarkCase, ...] = DEFAULT_CASES,
) -> pd.DataFrame:
    """Run `detector` against a handful of injection difficulty levels (plus a
    no-injection control) and report top-candidate recovery per case."""
    rows = []
    for case in cases:
        if case.rp_rs is None:
            case_flux = flux
            true_period = None
        else:
            params = replace(base_params, rp_rs=case.rp_rs)
            if case.impact_param is not None:
                if not (0.0 <= case.impact_param < params.a_rs):
                    raise ValueError(
                        f"case {case.label!r} impact_param={case.impact_param} must be in "
                        f"[0, a_rs={params.a_rs})"
                    )
                inclination_deg = float(np.degrees(np.arccos(case.impact_param / params.a_rs)))
                params = replace(params, inclination_deg=inclination_deg)
            case_flux = inject_transit(time, flux, params)
            true_period = params.period_days

        result = detector.detect(time, case_flux, flux_err)
        top = result.candidates[0] if result.candidates else None

        if true_period is None:
            status = None
        elif top is None:
            status = RecoveryStatus.NOT_RECOVERED
        else:
            status = classify_recovery(true_period, top.period_days)

        rows.append(
            {
                "case": case.label,
                "injected_rp_rs": case.rp_rs,
                "true_period_days": true_period,
                "recovered_period_days": top.period_days if top else None,
                "status": status.value if status else None,
                "top_score": top.score if top else None,
            }
        )

    return pd.DataFrame(rows)

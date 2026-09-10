from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum

import numpy as np
import pandas as pd

from meridia.detectors.base import TransitDetector
from meridia.evaluation.recovery import RecoveryStatus, classify_recovery
from meridia.injection.inject import InjectionParams, inject_transit


class CaseKind(StrEnum):
    """What KIND of flux a benchmark case feeds the detector -- the field the pipeline dispatches
    on, replacing the old `rp_rs is None` test (Phase 5.5-F, docs/ROADMAP.md).

    `rp_rs is None` was an adequate proxy for "control" only while control was the sole
    non-injected case. It is a genuine LANDMINE the moment a second one exists: a `real_far` case
    also carries `rp_rs=None`, so every `if case.rp_rs is None` branch in the pipeline would have
    silently routed it down the CONTROL path and handed it identity/scrambled flux instead of
    INVERTED flux. That fails quietly -- no crash, no error, just a "real-noise false-alarm rate"
    measured against the wrong flux -- which is the same class of silent-miscalibration bug the
    whole of Phase 5.5 exists to prevent. Dispatching on an explicit, exhaustive enum makes the
    three paths distinguishable by construction.

    `StrEnum` (not a bare Enum) so a kind still compares and serializes as its plain string, and
    so persisted `case_label`s and dict keys keep working unchanged."""

    INJECTED = "injected"
    CONTROL = "control"
    REAL_FAR = "real_far"


@dataclass(frozen=True)
class BenchmarkCase:
    label: str
    rp_rs: float | None  # None for CONTROL and REAL_FAR alike -- never dispatch on this
    # No default, deliberately: every construction site must state its kind explicitly. A default
    # would silently re-create the exact ambiguity this enum exists to remove.
    kind: CaseKind


DEFAULT_CASES: tuple[BenchmarkCase, ...] = (
    BenchmarkCase("easy", rp_rs=0.12, kind=CaseKind.INJECTED),
    BenchmarkCase("moderate", rp_rs=0.06, kind=CaseKind.INJECTED),
    BenchmarkCase("weak", rp_rs=0.025, kind=CaseKind.INJECTED),
    BenchmarkCase("control", rp_rs=None, kind=CaseKind.CONTROL),
)

# The Phase 5.5-F real-noise false-alarm case. Deliberately NOT a member of `DEFAULT_CASES`: it is
# sourced from a different split (DEV, not VALIDATION) over a different star list, so it is run by
# its own dedicated `_run_stage` pass rather than being enumerated alongside the injected battery.
REAL_FAR_CASE = BenchmarkCase("real_far", rp_rs=None, kind=CaseKind.REAL_FAR)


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
        if case.kind is CaseKind.REAL_FAR:
            # `run_benchmark` has no tic_id/seed to derive a deterministic inverted-scrambled
            # realization from (evaluation/reliability_transforms.py::real_far_realizations needs
            # both), so this entry point cannot serve the real_far axis. Refuse loudly rather
            # than fall through to the control branch and silently score the WRONG flux -- the
            # precise failure CaseKind exists to make impossible.
            raise ValueError(
                "run_benchmark cannot evaluate a REAL_FAR case: it needs per-star "
                "(tic_id, seed) realizations. Use evolution/funnel.py's real_far stage3 pass."
            )
        if case.kind is CaseKind.CONTROL:
            case_flux = flux
            true_period = None
        else:
            params = replace(base_params, rp_rs=case.rp_rs)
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

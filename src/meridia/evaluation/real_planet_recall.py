"""Phase 5.2 (docs/ROADMAP.md): event-count-aware real-planet-recall milestone report.

Loads the real-planet set (Phase 5.1-A/B, `data/real_planet_set.py`), scores the resolved
champion against each star via `evaluation/recovery.py::classify_real_recovery` (Phase 5.1-C) --
routed here through `evaluation/real_planet_divergence.py::run_real_planet_divergence` (Phase
5.1-D) so this SAME report also surfaces each star's real-vs-synthetic-twin divergence, per the
roadmap's own instruction that 5.1's divergence tracking and this report should not be separate,
redundant work -- and stratifies by observed-event-count:

  - **5.2-A**: the 1-2-event stratum's recall point estimate is compared against the field's own
    ~50-60% completeness ceiling band (docs/ROADMAP.md Phase 1.5: "the literature's own
    completeness ceiling for 1-2 observed transits at typical planet sizes is ~50-60%"). Below the
    band is a real gap; inside the band is a pass; ABOVE the band is flagged
    "check for overfitting" (not a pure win) -- see `StratumBandStatus`. The 3+-event stratum gets
    no such band (the existing many-transit target, unchanged by this work).
  - **5.2-B**: each stratum's recall is reported with a Wilson score interval (`wilson_interval`)
    around the point estimate, not just the point estimate alone.

Champion resolution mirrors `evaluation/reliability_check.py`: the promotion-gate-verified
champion (`evolution/store.py::resolve_verified_champion`, built on `get_resumable_champion`),
never a caller's own locals and never `Archive(...).best()` (Phase 5.5-A3, docs/ROADMAP.md --
`Archive.best()` is plain fitness-argmax over sampleable archive rows and ignores
`promotion_attempts` entirely, which let a candidate the promotion gate had explicitly rejected
be treated as "the champion" by this report). `evaluation/holdout.py::select_entrant` is the one
deliberate exception -- see that resolution helper's own docstring for why.

6.0.4 FINDING (docs/ROADMAP.md Phase 6.0 closeout -- read before trusting the band verdict below):
this banding machinery currently has ZERO usable data to fire against. `datasets/real_planets.json`
holds 100 stars, of which exactly two (TIC 320411045, TIC 332558858) have `n_observed_events <= 2`
-- both at N=2, with no true N=1 monotransits anywhere in the set -- and BOTH sit in the `sealed`
block. The default `meridia real-planet-recall` invocation scores `open_stars()` only, whose
minimum `n_observed_events` is 3, so the few-event stratum gets `n_stars=0 -> recall=None ->
StratumBandStatus.UNDEFINED` every time. `_format_stratum`/`format_real_planet_recall_report`
print that explicitly rather than letting an empty stratum read as a quiet pass. Deliberately NOT
fixed by adding N<=2 stars to the dataset: flagging the emptiness is the honest deliverable;
fabricating or hastily sourcing entries to make a band light up green is not."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from meridia.data.real_planet_set import RealPlanetSet, RealPlanetStar

# 6.0.4 (docs/ROADMAP.md): the completeness-regime constants, the band enum, the Wilson helper and
# `stratum_label_for` now live in `evaluation/completeness_regimes.py` -- a module whose only
# import is `enum`, so a Streamlit caption or any other light consumer can read them without
# dragging in Archive/EvolutionStore/sandbox/batman through THIS module (measured ~2.8s, ~860
# modules). They are re-exported here unchanged so every pre-6.0.4 import site and test keeps
# working verbatim; this module is still their documented home for reading purposes.
from meridia.evaluation.completeness_regimes import (  # noqa: F401 -- re-export for back-compat
    _WILSON_Z_95,
    FEW_EVENT_CEILING_HIGH,
    FEW_EVENT_CEILING_LOW,
    FEW_EVENT_LABEL,
    FEW_EVENT_MAX_N,
    MANY_EVENT_LABEL,
    MANY_EVENT_REFERENCE_COMPLETENESS,
    StratumBandStatus,
    regime_caveat_text,
    stratum_label_for,
    wilson_interval,
)
from meridia.evaluation.real_planet_divergence import (
    DivergenceResult,
    run_real_planet_divergence,
)
from meridia.evaluation.recovery import REAL_RECOVERED_STATUSES
from meridia.evolution.archive import Archive, SelectionConfig
from meridia.evolution.store import EvolutionStore, resolve_verified_champion
from meridia.sandbox.runner import run_candidate_in_sandbox
from meridia.sandbox.validate import validate_candidate_source

LightCurveProvider = Callable[
    ["RealPlanetStar"], tuple[np.ndarray, np.ndarray, "np.ndarray | None"]
]


@dataclass
class StarRecallRow:
    """One star's contribution to the milestone report -- both 5.1-C's real-arm recovery status
    (what stratified recall is computed from) and 5.1-D's synthetic-twin divergence, together, per
    the roadmap's "should not be separate/redundant work" instruction."""

    tic_id: str
    n_observed_events: int
    stratum_label: str
    real_status: str  # RealRecoveryStatus value
    synthetic_status: str  # RealRecoveryStatus value
    diverges: bool
    error: str | None = None


@dataclass
class StratumReport:
    label: str
    n_stars: int
    n_recovered: int
    recall: float | None
    ci_lower: float | None
    ci_upper: float | None
    band_status: StratumBandStatus


@dataclass
class RealPlanetRecallReport:
    scope_key: str
    champion_candidate_id: int | None
    champion_is_baseline: bool
    n_stars_total: int
    n_stars_scored: int
    few_event_stratum: StratumReport
    many_event_stratum: StratumReport
    stars: list[StarRecallRow]
    errors: list[str] = field(default_factory=list)


def _band_status(label: str, recall: float | None) -> StratumBandStatus:
    if recall is None:
        return StratumBandStatus.UNDEFINED
    if label != FEW_EVENT_LABEL:
        return StratumBandStatus.NOT_BANDED
    if recall < FEW_EVENT_CEILING_LOW:
        return StratumBandStatus.BELOW_BAND
    if recall > FEW_EVENT_CEILING_HIGH:
        return StratumBandStatus.ABOVE_BAND
    return StratumBandStatus.PASS


_REAL_RECOVERED_VALUES = {status.value for status in REAL_RECOVERED_STATUSES}


def _build_stratum(label: str, rows: list[StarRecallRow]) -> StratumReport:
    n_stars = len(rows)
    n_recovered = sum(1 for r in rows if r.real_status in _REAL_RECOVERED_VALUES)
    recall = (n_recovered / n_stars) if n_stars else None
    ci = wilson_interval(n_recovered, n_stars) if n_stars else None
    ci_lower, ci_upper = ci if ci else (None, None)
    return StratumReport(
        label=label,
        n_stars=n_stars,
        n_recovered=n_recovered,
        recall=recall,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        band_status=_band_status(label, recall),
    )


def build_real_planet_recall_report(
    scope_key: str,
    champion_candidate_id: int | None,
    champion_is_baseline: bool,
    n_stars_total: int,
    rows: list[StarRecallRow],
    errors: list[str] | None = None,
) -> RealPlanetRecallReport:
    """Pure report assembly from already-scored per-star rows -- no I/O, no champion resolution.
    Split out from `run_real_planet_recall` so stratification/banding/CI logic is directly
    unit-testable against hand-built rows, matching `run_health.py::build_run_health_report`'s
    split between orchestration and report assembly."""
    few = [r for r in rows if r.stratum_label == FEW_EVENT_LABEL]
    many = [r for r in rows if r.stratum_label == MANY_EVENT_LABEL]
    return RealPlanetRecallReport(
        scope_key=scope_key,
        champion_candidate_id=champion_candidate_id,
        champion_is_baseline=champion_is_baseline,
        n_stars_total=n_stars_total,
        n_stars_scored=len(rows),
        few_event_stratum=_build_stratum(FEW_EVENT_LABEL, few),
        many_event_stratum=_build_stratum(MANY_EVENT_LABEL, many),
        stars=rows,
        errors=list(errors) if errors else [],
    )


def _row_from_divergence(star: RealPlanetStar, result: DivergenceResult) -> StarRecallRow:
    return StarRecallRow(
        tic_id=star.tic_id,
        n_observed_events=star.n_observed_events,
        stratum_label=stratum_label_for(star.n_observed_events),
        real_status=result.real_arm.status.value,
        synthetic_status=result.synthetic_arm.status.value,
        diverges=result.diverges,
    )


def run_real_planet_recall(
    store: EvolutionStore,
    scope_key: str,
    selection_config: SelectionConfig,
    seed: int,
    real_planet_set: RealPlanetSet,
    light_curve_provider: LightCurveProvider,
    timeout_seconds: float,
    allow_sealed: bool = False,
    tmp_dir_root: Path | None = None,
) -> RealPlanetRecallReport | None:
    """Full 5.2 orchestration: resolve the champion the SAME promotion-gate-verified way
    `evaluation/reliability_check.py::run_reliability_check` does
    (`evolution/store.py::resolve_verified_champion`, built on `get_resumable_champion` --
    never `Archive(...).best()`, see that helper's docstring and Phase 5.5-A3,
    docs/ROADMAP.md), score it against every star in `real_planet_set` (open by default;
    `allow_sealed=True` required to include the sealed majority, mirroring
    `RealPlanetSet.sealed_stars`'s own gate) via 5.1-D's paired divergence check (which itself
    scores both arms via 5.1-C for matcher parity), and assemble the stratified/banded/CI'd
    report.

    `light_curve_provider` decouples this function from any specific data-fetch mechanism (real
    callers pass something backed by `evolution/funnel.py::_PreparedStarCache`/MAST; tests pass a
    synthetic in-memory fixture) -- this function never downloads anything itself.

    Returns None if the archive has no sampleable entries at all (nothing has ever been seeded
    into this scope) -- distinct from the champion still being the baseline itself, which is
    scored normally. A per-star failure (light-curve prep, sandbox crash, unreachable synthetic-
    twin geometry) is recorded in `errors` and that star is excluded from both strata rather than
    aborting the whole report."""
    archive = Archive(store, scope_key, universe=[], config=selection_config, run_seed=seed)
    if not archive.sampleable():
        return None
    champion = resolve_verified_champion(store, scope_key, seed)
    champion_is_baseline = champion.is_baseline
    champion_candidate_id = champion.candidate_id
    champion_source = champion.source_code

    errors: list[str] = []
    if not champion_is_baseline:
        if not champion_source:
            errors.append("champion archive entry has no source_code -- degrading to baseline")
            champion_is_baseline = True
            champion_candidate_id = None
            champion_source = None
        else:
            violations = validate_candidate_source(champion_source)
            if violations:
                errors.append(f"champion source failed static validation: {'; '.join(violations)}")
                champion_is_baseline = True
                champion_candidate_id = None
                champion_source = None

    if champion_is_baseline:
        from meridia.detectors.baseline.bls import BLSDetector

        bls_detector = BLSDetector()

        def detect_fn(t: np.ndarray, f: np.ndarray, fe: np.ndarray | None):
            return bls_detector.detect(t, f, fe)
    else:

        def detect_fn(t: np.ndarray, f: np.ndarray, fe: np.ndarray | None):
            sandbox_result = run_candidate_in_sandbox(
                champion_source, t, f, fe, timeout_seconds, tmp_dir_root=tmp_dir_root
            )
            return sandbox_result.detection_result

    # Deliberately NOT `real_planet_set.all_stars(allow_sealed=allow_sealed)`: that helper calls
    # `sealed_stars(allow_sealed=allow_sealed)` unconditionally, which raises PermissionError even
    # when `sealed` is empty and `allow_sealed=False` -- the wrong shape for "open by default,
    # sealed only with --allow-sealed" (5.2's actual requirement is to include the sealed stars
    # only when explicitly asked, not to error out otherwise).
    stars = real_planet_set.open_stars()
    if allow_sealed:
        stars = stars + real_planet_set.sealed_stars(allow_sealed=True)
    rows: list[StarRecallRow] = []
    for star in stars:
        try:
            time_arr, flux_arr, flux_err = light_curve_provider(star)
            result = run_real_planet_divergence(detect_fn, time_arr, flux_arr, flux_err, star)
            rows.append(_row_from_divergence(star, result))
        except Exception as exc:  # noqa: BLE001 -- one star's failure must not sink the report
            errors.append(f"{star.tic_id}: {exc}")
            rows.append(
                StarRecallRow(
                    tic_id=star.tic_id,
                    n_observed_events=star.n_observed_events,
                    stratum_label=stratum_label_for(star.n_observed_events),
                    real_status="not_recovered",
                    synthetic_status="not_recovered",
                    diverges=False,
                    error=str(exc),
                )
            )

    return build_real_planet_recall_report(
        scope_key, champion_candidate_id, champion_is_baseline, len(stars), rows, errors
    )


def _format_stratum(stratum: StratumReport) -> str:
    if stratum.recall is None:
        if stratum.label == FEW_EVENT_LABEL:
            # 6.0.4: an empty few-event stratum must never read as a quiet pass. Say what it is --
            # but say it about THIS run only. `--real-planet-set` can point at any set, so this
            # message must not assert facts about the shipped datasets/real_planets.json that were
            # never read here (the shipped-set specifics live in README/ROADMAP instead).
            return (
                f"  {stratum.label}: NO STARS SCORED -- band status "
                f"{StratumBandStatus.UNDEFINED.value.upper()}, NOT a pass. The "
                f"~{FEW_EVENT_CEILING_LOW:.0%}-{FEW_EVENT_CEILING_HIGH:.0%} few-transit "
                "completeness ceiling is UNMEASURED by this run: none of the stars scored here "
                f"had n_observed_events <= {FEW_EVENT_MAX_N}, so there was nothing to calibrate "
                "against. If this is the shipped real-planet set, that is the expected outcome -- "
                "see README's Limitations and docs/ROADMAP.md 6.0.4 for why."
            )
        return f"  {stratum.label}: no stars scored"
    ci = (
        f"[{stratum.ci_lower:.3f}, {stratum.ci_upper:.3f}] 95% Wilson CI"
        if stratum.ci_lower is not None
        else "no CI"
    )
    band_note = {
        StratumBandStatus.PASS: (
            f"PASS -- within the ~{FEW_EVENT_CEILING_LOW:.0%}-{FEW_EVENT_CEILING_HIGH:.0%} "
            "literature completeness ceiling band"
        ),
        StratumBandStatus.BELOW_BAND: (
            f"BELOW BAND (< {FEW_EVENT_CEILING_LOW:.0%}) -- a real gap against the literature "
            "ceiling"
        ),
        StratumBandStatus.ABOVE_BAND: (
            f"ABOVE BAND (> {FEW_EVENT_CEILING_HIGH:.0%}) -- check for overfitting (see 5.1-D "
            "divergence numbers below), not treated as a pure win"
        ),
        StratumBandStatus.NOT_BANDED: "no band applies (many-transit target, unchanged)",
        StratumBandStatus.UNDEFINED: "undefined",
    }[stratum.band_status]
    return (
        f"  {stratum.label}: recall={stratum.recall:.3f} ({stratum.n_recovered}/{stratum.n_stars}) "
        f"{ci} -- {band_note}"
    )


def format_real_planet_recall_report(report: RealPlanetRecallReport) -> str:
    lines = [
        f"Real-planet recall (scope {report.scope_key}): "
        f"{report.n_stars_scored}/{report.n_stars_total} stars scored, "
        f"champion_candidate_id={report.champion_candidate_id} "
        f"(is_baseline={report.champion_is_baseline})",
        _format_stratum(report.few_event_stratum),
        _format_stratum(report.many_event_stratum),
    ]
    n_diverging = sum(1 for s in report.stars if s.diverges)
    lines.append(
        f"  Real-vs-synthetic-twin divergence (5.1-D): {n_diverging}/{len(report.stars)} stars "
        "diverge (champion recovers exactly one of the paired real/synthetic-twin arms)"
    )
    if n_diverging:
        diverging_ids = [s.tic_id for s in report.stars if s.diverges]
        lines.append(f"    diverging TIC IDs: {diverging_ids[:20]}")
    if report.errors:
        lines.append(f"  {len(report.errors)} non-fatal error(s), see stored report for detail")
    return "\n".join(lines)

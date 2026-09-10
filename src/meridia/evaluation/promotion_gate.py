"""Phase 5.5-B (docs/ROADMAP.md): a pre-promotion real-data sanity gate.

Runs `reliability_check.py`'s already-hardened, already-hang-guarded VALIDATION-split machinery
against a Holm-accepted CHALLENGER (not yet promoted) instead of the resolved champion, on a cheap
star subsample with the BLS-baseline pass skipped (see `run_reliability_check`'s
`champion_override`/`include_baseline`/`max_stars` params). Reports a simple pass/fail against the
already-calibrated `FunnelConfig.real_far_cap` (Phase 5.5-F) -- deliberately not a new, uncalibrated
threshold -- on `inverted_far`/`inverted_scrambled_far` only; `scr_variant_far` stays a sanity-only
axis that never gates.

See `evolution/loop.py`'s promotion block (between the racing-near-tie veto and promotion
finalization) for the call site, and `SelectionConfig.promotion_reliability_gate_enabled`'s
docstring for why this is off by default.

FAIL-OPEN vs. FAIL-CLOSED, precisely (`PromotionGateResult.ran`/`passed`):

- `ran=False, passed=None`: an INFRA/INCONCLUSIVE outcome -- an exception, a `None` report, the
  requested candidate degraded to baseline-only reporting (empty/invalid source -- see
  `reliability_check.py`'s `champion_is_baseline` degrade path), an identity mismatch, a
  budget-exhausted or too-few-stars result, or no derivable threshold. The caller MUST NOT veto on
  this -- a MAST outage or a slow network must not be able to permanently stall every future
  promotion for the rest of a run. `infra_error` carries the reason; Phase 5.5-F's DEV-side
  `far_cap` fitness penalty remains the backstop against a genuinely bad candidate regardless.
- `ran=True, passed=True/False`: a real, scoreable VALIDATION-split result. This is the ONLY case
  that may veto a promotion (`passed=False`).
"""

from __future__ import annotations

import time as time_module
from dataclasses import dataclass
from pathlib import Path

from meridia.data.dataset_manifest import DatasetManifest
from meridia.evaluation.reliability_check import run_reliability_check
from meridia.evolution.archive import SelectionConfig
from meridia.evolution.funnel import _PreparedStarCache
from meridia.evolution.store import EvolutionStore, VerifiedChampion


@dataclass
class PromotionGateResult:
    ran: bool  # True only for a real, scoreable detection outcome -- see module docstring
    passed: bool | None  # None iff not `ran` (infra/inconclusive)
    inverted_far: float | None
    inverted_scrambled_far: float | None
    n_stars_evaluated: int
    wall_clock_seconds: float
    infra_error: str | None  # non-None iff not `ran` -- reason promotion was allowed anyway


def check_promotion_candidate(
    store: EvolutionStore,
    scope_key: str,
    selection_config: SelectionConfig,
    manifest: DatasetManifest,
    cache_dir: Path,
    seed: int,
    q: float,
    per_star_timeout_seconds: float,
    max_wall_clock_seconds: float,
    far_cap: float,
    candidate_id: int | None,
    source_code: str,
    star_cache: _PreparedStarCache,
    max_stars: int,
    workers: int = 1,
) -> PromotionGateResult:
    """Score `(candidate_id, source_code)` -- the Holm-accepted challenger about to become
    champion -- against a cheap VALIDATION-split real-data battery, and classify the result into
    the infra/inconclusive vs. detection-outcome buckets described in this module's docstring.
    Never raises: any exception from `run_reliability_check` itself is caught here and reported as
    an infra/inconclusive result, exactly like every other infra failure this function handles."""
    start = time_module.perf_counter()

    def _infra(error: str, n_stars_evaluated: int = 0) -> PromotionGateResult:
        return PromotionGateResult(
            ran=False,
            passed=None,
            inverted_far=None,
            inverted_scrambled_far=None,
            n_stars_evaluated=n_stars_evaluated,
            wall_clock_seconds=time_module.perf_counter() - start,
            infra_error=error,
        )

    try:
        report = run_reliability_check(
            store,
            scope_key,
            selection_config,
            manifest,
            cache_dir,
            seed,
            q,
            per_star_timeout_seconds,
            max_wall_clock_seconds,
            star_cache=star_cache,
            workers=workers,
            champion_override=VerifiedChampion(
                candidate_id=candidate_id, source_code=source_code, is_baseline=False
            ),
            include_baseline=False,
            max_stars=max_stars,
        )
    except Exception as exc:  # noqa: BLE001 -- fail-open: an infra crash must not veto a promotion
        return _infra(f"reliability check raised: {exc}")

    if report is None:
        return _infra("reliability check produced no report")

    if report.champion_is_baseline:
        # The requested candidate's source was empty or failed static validation and the check
        # silently degraded to reporting the BLS baseline's own scores (see
        # reliability_check.py's champion_is_baseline degrade path) -- treating that as a "pass"
        # would let a validation hiccup wave a real challenger through unscored.
        return _infra(
            "candidate degraded to baseline-only reporting (missing/invalid source)",
            report.n_stars_evaluated,
        )

    champ = report.champion
    if champ is None or champ.candidate_id != candidate_id:
        return _infra(
            f"reported champion identity mismatch (expected candidate_id={candidate_id}, "
            f"got {champ.candidate_id if champ is not None else None})",
            report.n_stars_evaluated,
        )

    # UNCALIBRATED PLACEHOLDER, same status as `Budgets.promotion_reliability_gate_max_seconds`:
    # "half of the requested subsample" is a round, defensible-but-not-measured floor -- half a
    # handful of MAST timeouts on an already-small (default 15-star) sample is enough to make the
    # resulting scr1/2/3-derived threshold too noisy to trust, but no live run has yet measured
    # where that noise actually becomes a problem for this specific star count. Retune from the
    # same live verification run that retunes `promotion_reliability_gate_max_seconds` (see
    # docs/ROADMAP.md's Phase 5.5-B entry), not in isolation.
    min_stars_required = max(1, max_stars // 2)
    if report.budget_exhausted or report.n_stars_evaluated < min_stars_required:
        return _infra(
            f"too few stars evaluated ({report.n_stars_evaluated}/{report.n_stars_total}, "
            f"budget_exhausted={report.budget_exhausted})",
            report.n_stars_evaluated,
        )

    if (
        champ.threshold is None
        or champ.inverted_far is None
        or champ.inverted_scrambled_far is None
    ):
        return _infra("no scoreable threshold/FAR values", report.n_stars_evaluated)

    passed = champ.inverted_far <= far_cap and champ.inverted_scrambled_far <= far_cap
    return PromotionGateResult(
        ran=True,
        passed=passed,
        inverted_far=champ.inverted_far,
        inverted_scrambled_far=champ.inverted_scrambled_far,
        n_stars_evaluated=report.n_stars_evaluated,
        wall_clock_seconds=time_module.perf_counter() - start,
        infra_error=None,
    )

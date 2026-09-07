"""Racing/Hoeffding extra-seed spending on promotion near-ties (Phase 2.4 / B4c).

Why this exists: the paired bootstrap test (statistics.py::paired_bootstrap_delta) is run once,
at the standard eval-seed budget, and its decision is trusted as final -- but a delta that lands
close to zero relative to its own bootstrap uncertainty is exactly the case where a single
fixed-budget draw is least trustworthy (the promote/reject call is most sensitive to which
particular seeds happened to be evaluated). Spending a bounded amount of ADDITIONAL evaluation
seeds specifically in that near-tie band -- and only there -- buys real additional certainty
without paying the cost on every promotion decision, most of which are not close calls.

Budget discipline: `max_extra_seed_fraction` (SelectionConfig.racing_max_extra_seed_fraction)
hard-caps total extra spend as a fraction of the standard per-candidate eval-seed count, so a
genuinely-tied pair (which no amount of bounded extra evaluation will resolve, by definition of
being genuinely tied) cannot spiral cost unboundedly. If the tie is still unresolved after the cap
is exhausted, the caller's contract is explicit: REJECT conservatively -- do not fall back to
whatever the last (still-uncertain) p-value happened to say, which would silently reintroduce the
single-draw fragility this feature exists to remove."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from meridia.data.dataset_manifest import DatasetManifest
from meridia.evolution.funnel import FunnelConfig, _PreparedStarCache, run_funnel
from meridia.evolution.statistics import PairedBootstrapResult, paired_bootstrap_delta

# Standard normal 97.5th percentile -- converts a 95% percentile bootstrap CI's half-width into
# an approximate standard error (the usual percentile-CI-to-SE approximation, since
# paired_bootstrap_delta's default alpha=0.05 already returns exactly that CI).
_Z_975 = 1.959964


def approximate_standard_error(bootstrap: PairedBootstrapResult) -> float:
    return (bootstrap.ci_upper - bootstrap.ci_lower) / (2 * _Z_975)


def is_near_tie(bootstrap: PairedBootstrapResult, se_multiple: float) -> bool:
    """True iff `|delta_observed|` is within `se_multiple` bootstrap standard errors of zero.
    A zero-width CI (SE == 0, e.g. two candidates with byte-identical resampled behavior) is a
    degenerate case of the same inequality's limit: it counts as a tie iff the observed delta is
    ALSO exactly zero (0 <= se_multiple * 0), not universally excluded by a zero denominator."""
    se = approximate_standard_error(bootstrap)
    if se <= 0:
        return bootstrap.delta_observed == 0.0
    return abs(bootstrap.delta_observed) <= se_multiple * se


@dataclass
class RacingResult:
    outcome: str  # "not_near_tie" | "resolved" | "cap_exhausted_still_tied"
    bootstrap: PairedBootstrapResult | None
    extra_rounds_spent: int
    champion_rows: list[dict]
    challenger_rows: list[dict]
    # Populated whenever an extra round's champion/challenger `run_funnel` call reports `.error`
    # (sandbox crash, timeout) instead of usable rows -- that round contributes zero new data
    # toward resolving the tie, so a `cap_exhausted_still_tied` outcome reached with round_errors
    # non-empty may reflect infra failure eating the round budget, not a genuine near-tie the extra
    # seeds couldn't resolve. The caller should log these distinctly rather than let both causes
    # collapse into the same "still a near-tie after the racing budget cap" message.
    round_errors: list[str] = field(default_factory=list)

    @property
    def must_reject_conservatively(self) -> bool:
        """The B4c fallback contract: if extra spend hit the hard cap and the pair is STILL a
        near-tie, the caller must reject regardless of whatever the final (still-uncertain)
        p-value/delta happens to say -- never silently promote on an unresolved close call."""
        return self.outcome == "cap_exhausted_still_tied"


def resolve_near_tie(
    champion_source: str,
    challenger_source: str,
    champion_rows: list[dict],
    challenger_rows: list[dict],
    manifest: DatasetManifest,
    cache_dir: Path,
    base_seed: int,
    funnel_config: FunnelConfig,
    q: float,
    star_cache: _PreparedStarCache,
    max_candidate_runtime_seconds: float,
    max_concurrent_evaluations: int,
    baseline_dev_score: float | None,
    standard_eval_seed_count: int,
    max_extra_seed_fraction: float,
    se_multiple: float,
    bootstrap_seed: int,
    n_resamples: int = 4000,
    initial_bootstrap: PairedBootstrapResult | None = None,
) -> RacingResult:
    """If the champion/challenger pair's CURRENT bootstrap delta is a near-tie (within
    `se_multiple` bootstrap SEs of zero), spend up to
    `ceil(standard_eval_seed_count * max_extra_seed_fraction)` additional evaluation rounds --
    each round runs both candidates' stored source against ONE fresh seed (disjoint from every
    seed used so far, deterministically derived from `base_seed` + the round index) and appends
    the resulting rows to each candidate's row set -- recomputing the paired bootstrap after each
    round, stopping as soon as the pair is no longer a near-tie.

    `initial_bootstrap`: pass the promotion loop's ALREADY-COMPUTED
    `paired_bootstrap_delta(challenger_rows, champion_rows, q, bootstrap_seed, n_resamples)` (the
    same Holm-test bootstrap that decided this candidate is even a promotion winner) to skip
    redoing that exact 4000-resample computation here -- `loop.py` calls this with the identical
    `(rows, q, bootstrap_seed, n_resamples)` it already has a result for. Omitted (the default)
    for callers -- e.g. tests -- that don't already have one; recomputed in that case.

    Builds on the same `run_funnel`-against-stored-source pattern as `carry_over.py`/
    `champion_reeval.py` rather than any resume/replay path -- this is fresh, additional
    measurement of already-evaluated candidates, not continuing an interrupted one."""
    bootstrap = initial_bootstrap or paired_bootstrap_delta(
        challenger_rows, champion_rows, q, bootstrap_seed, n_resamples=n_resamples
    )
    if bootstrap is None or not is_near_tie(bootstrap, se_multiple):
        return RacingResult("not_near_tie", bootstrap, 0, champion_rows, challenger_rows)

    max_extra_rounds = max(1, math.ceil(standard_eval_seed_count * max_extra_seed_fraction))
    cur_champion_rows = list(champion_rows)
    cur_challenger_rows = list(challenger_rows)
    round_errors: list[str] = []

    for round_idx in range(1, max_extra_rounds + 1):
        # Deterministic, disjoint from every seed convention already in use in this codebase
        # (candidate injection seeds, control realization seeds, champion_reeval's fresh seeds --
        # see those modules' own offset choices) via a large, round-specific offset.
        fresh_seed = base_seed + 30_000_000 + round_idx

        def _run(source: str, fresh_seed: int = fresh_seed) -> object:
            return run_funnel(
                source,
                manifest,
                cache_dir,
                fresh_seed,
                funnel_config,
                max_candidate_runtime_seconds,
                baseline_dev_score,
                star_cache=star_cache,
                max_concurrent_evaluations=max_concurrent_evaluations,
            )

        # Champion and challenger evaluations are independent (same fresh seed, different
        # source) -- run them concurrently rather than back-to-back, same pattern loop.py already
        # uses for its own per-candidate ThreadPoolExecutor fan-out, to roughly halve this round's
        # added wall-clock cost at no extra evaluation-seed spend.
        with ThreadPoolExecutor(max_workers=2) as executor:
            champ_future = executor.submit(_run, champion_source)
            chall_future = executor.submit(_run, challenger_source)
            champ_funnel = champ_future.result()
            chall_funnel = chall_future.result()

        if champ_funnel.error:
            round_errors.append(f"round {round_idx} champion: {champ_funnel.error}")
        if chall_funnel.error:
            round_errors.append(f"round {round_idx} challenger: {chall_funnel.error}")
        if champ_funnel.stage3_raw_rows:
            cur_champion_rows = cur_champion_rows + champ_funnel.stage3_raw_rows
        if chall_funnel.stage3_raw_rows:
            cur_challenger_rows = cur_challenger_rows + chall_funnel.stage3_raw_rows

        bootstrap = paired_bootstrap_delta(
            cur_challenger_rows, cur_champion_rows, q, bootstrap_seed, n_resamples=n_resamples
        )
        if bootstrap is not None and not is_near_tie(bootstrap, se_multiple):
            return RacingResult(
                "resolved",
                bootstrap,
                round_idx,
                cur_champion_rows,
                cur_challenger_rows,
                round_errors=round_errors,
            )

    return RacingResult(
        "cap_exhausted_still_tied",
        bootstrap,
        max_extra_rounds,
        cur_champion_rows,
        cur_challenger_rows,
        round_errors=round_errors,
    )

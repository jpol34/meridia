"""De-biased champion re-evaluation (Phase 2.4 / B4b).

Why this exists: a promoted champion's stored `fitness` is the MAX of several noisy per-seed
estimates that beat the previous champion -- biased upward by construction
(regression-to-the-mean applies to any max-of-noisy-samples selection procedure, and promotion
IS such a selection). Trusting that promotion-time score indefinitely means every future
challenger is compared against an optimistic number it never had a fair chance to beat. This
module re-scores the champion's stored `source_code` against FRESH injection seeds -- seeds that
had no chance to be selected FOR by the promotion decision -- and persists the de-biased result
so it survives process restarts.

Built on `carry_over.py`'s pattern (calls `run_funnel` directly against a stored `source_code`
under a different seed) rather than `replay.py`/`_resume_one_candidate` (`loop.py`'s crash-resume
path): that path continues an INTERRUPTED candidate at the SAME stage3 seeds
(`funnel.py`'s `seed + 1000*i`), which is exactly the WRONG precedent here -- see
docs/phase2_plan.md's B4b "Revised per plan-critic" note.

Item-universe mismatch (explicitly handled, not left implicit): `Archive.scope_key` bakes `seed`
into item-universe identity (archive.py) -- a champion re-evaluated on a fresh seed produces rows
over a DIFFERENT item universe than the run's own stage3 rows (different injection realizations
for the same stars, same tic_ids). This module deliberately never calls
`fitness.score_rows`/computes a behavioral signature for the re-eval rows -- there is no valid
signature to compute against this scope's universe, and none is needed:
`statistics.py::fitness`/`paired_bootstrap_delta` operate directly on raw rows and pair by
`tic_id` ONLY, never by `(tic_id, seed)` -- so a re-eval row set is mechanically safe to pair
against a same-seed challenger's rows.

That mechanical safety is verified, not just asserted from the pairing key alone (the plan's
"Sharpened per second review pass" finding): `fitness()` pools rows across seeds and computes
recall as a raw fraction specifically because one seed's injection realization (depth/phase) has
real per-star difficulty variance -- comparing a fresh-seed re-eval against a challenger's
original-seed rows compares two candidates under different, non-identically-distributed
injection realizations for the same star, a genuine statistical confound if the realizations
differ systematically in difficulty. `tests/test_champion_reeval.py`'s required test scores two
BEHAVIORALLY IDENTICAL candidates under DISJOINT seed sets and asserts the resulting bootstrap CI
covers 0 -- i.e. the seed-set mismatch alone must never manufacture a spurious delta, not merely
that the pairing key resolves without erroring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from meridia.data.dataset_manifest import DatasetManifest
from meridia.evolution.fitness import far_penalty, partial_auc, real_far_rate, recall_fitness
from meridia.evolution.fitness import fitness as compute_fitness
from meridia.evolution.funnel import (
    FunnelConfig,
    _PreparedStarCache,
    recall_score_from_recall_by_case,
    run_funnel,
)
from meridia.evolution.store import EvolutionStore

_OUTCOMES = (
    "reevaluated",
    "gate_rejected",  # run_funnel didn't reach/survive stage3 on the fresh seed
    "error",  # run_funnel reported an error (crash/timeout)
    "no_signature",  # stage3 ran but no control rows to threshold F(q) against
)


@dataclass
class ChampionReevalResult:
    outcome: str  # see _OUTCOMES above
    candidate_id: int | None = None
    fitness: float | None = None
    pauc: float | None = None
    stage3_raw_rows: list[dict] | None = None


def reevaluate_champion(
    store: EvolutionStore,
    archive_id: int,
    source_code: str,
    manifest: DatasetManifest,
    cache_dir: Path,
    fresh_seed: int,
    funnel_config: FunnelConfig,
    q: float,
    run_id: str,
    generation: int,
    star_cache: _PreparedStarCache,
    max_candidate_runtime_seconds: float,
    max_concurrent_evaluations: int,
    baseline_dev_score: float | None = None,
) -> ChampionReevalResult:
    """Re-score `source_code` (the champion's stored representative code) under `fresh_seed` --
    a seed distinct from the seeds that won this champion its promotion -- and persist the
    de-biased fitness onto `archive_id`'s row (`archive.reeval_fitness`/`reeval_pauc`/
    `reeval_candidate_id`/`reeval_at`) so it survives process restarts and stays visible to
    future promotion decisions/dashboards, not just logged once and forgotten.

    A synthetic candidate row is created for the re-eval (same `store.insert_candidate`/
    `insert_metrics` path every real candidate uses) so its `stage3_raw_rows` are queryable and
    pairable via `candidate_metrics` exactly like any other candidate's -- `paired_bootstrap_delta`
    needs those raw rows, not just the summary fitness float, to compare a re-eval against a
    future challenger.

    Phase 5.5-F interaction, worth stating explicitly because it is easy to misread: running
    under `fresh_seed` re-draws the real_far axis too. `funnel.real_far_stars` is a pure function
    of `(run_seed, manifest)`, so a different seed selects a DIFFERENT set of K DEV stars (and
    different realization seeds). That is FIXED WITHIN a run -- which is what makes `far_penalty`
    comparable across generations and constant across the promotion gate's bootstrap resamples --
    but this function deliberately steps outside the run's seed, so its `reeval_fitness` reflects
    a different real-noise sample than the archived `fitness` it is compared against.

    That is consistent with what a de-biasing re-eval is FOR (re-drawing the answer key to see
    whether a result survives), and it makes the real_far term a genuine held-out generalization
    check rather than a re-measurement of the same 20 stars. But it does mean the two numbers
    differ on two axes now (injection seeds AND real-noise stars), so a gap between them is not
    attributable to either one alone. Safe because reeval output is display/diagnostic only --
    never fed back into fitness, eviction, admission or sampling (see archive.py::ArchiveEntry's
    reeval_* fields)."""
    funnel_result = run_funnel(
        source_code,
        manifest,
        cache_dir,
        fresh_seed,
        funnel_config,
        max_candidate_runtime_seconds,
        baseline_dev_score,
        star_cache=star_cache,
        max_concurrent_evaluations=max_concurrent_evaluations,
    )
    # `error` checked FIRST: funnel.py's stage1/stage2 crash and runtime-exceeded early-exit
    # paths set `error` while leaving `stage3_raw_rows=None` -- checking rows-is-None first would
    # mislabel a genuine sandbox crash/timeout on the fresh re-eval seed as the benign
    # "gate_rejected" outcome (didn't clear stage2's gate) and silently discard the error message.
    if funnel_result.error:
        store.update_archive_reeval_status(archive_id, "error")
        return ChampionReevalResult(outcome="error")
    if funnel_result.stage3_raw_rows is None:
        store.update_archive_reeval_status(archive_id, "gate_rejected")
        return ChampionReevalResult(outcome="gate_rejected")

    reeval_fitness = compute_fitness(funnel_result.stage3_raw_rows, q)
    if reeval_fitness is None:
        store.update_archive_reeval_status(archive_id, "no_signature")
        return ChampionReevalResult(outcome="no_signature")
    reeval_pauc = partial_auc(funnel_result.stage3_raw_rows, q)

    candidate_id = store.insert_candidate(
        generation=generation,
        parent_id=None,
        hypothesis="champion re-evaluation (fresh seed, Phase 2.4 / B4b)",
        source_code=source_code,
        status="stage3",
        run_id=run_id,
    )
    stage3_records = funnel_result.recall_by_case.get("stage3")
    stage_score = (
        recall_score_from_recall_by_case(pd.DataFrame(stage3_records)) if stage3_records else None
    )
    store.insert_metrics(
        candidate_id,
        "stage3",
        stage3_records,
        stage_score,
        funnel_result.stage_runtimes.get("stage3", 0.0),
        len(funnel_result.stage3_raw_rows),
        stage3_raw_rows=funnel_result.stage3_raw_rows,
    )
    # Phase 5.5-F: persist the re-eval's own factors too, not just the product. Without these a
    # reeval that dropped purely because the champion fires on a DIFFERENT draw of real stars
    # would be indistinguishable from one that lost synthetic recall -- and telling those two
    # apart is the entire point of the re-eval.
    reeval_far_real = real_far_rate(funnel_result.stage3_raw_rows, q)
    store.update_stage3_fitness(
        candidate_id,
        reeval_fitness,
        q,
        None,
        None,
        pauc=reeval_pauc,
        f_recall=recall_fitness(funnel_result.stage3_raw_rows, q),
        far_real=reeval_far_real,
        far_penalty=None if reeval_far_real is None else far_penalty(reeval_far_real, q),
    )
    store.update_archive_reeval(archive_id, reeval_fitness, candidate_id, reeval_pauc=reeval_pauc)

    return ChampionReevalResult(
        outcome="reevaluated",
        candidate_id=candidate_id,
        fitness=reeval_fitness,
        pauc=reeval_pauc,
        stage3_raw_rows=funnel_result.stage3_raw_rows,
    )


_FAILURE_STATUSES = ("error", "gate_rejected", "no_signature")


@dataclass
class ReevalGapStatus:
    """The result of `classify_reeval_gap` -- how a single archive row's reeval state should be
    reported, computed defensively rather than trusting `reeval_fitness`/`fitness` at face value.
    `state` is one of: 'never_attempted', 'failed', 'stale', 'ok'."""

    state: str
    gap: float | None = None  # only set when state == 'ok' and both fitness values are known
    detail: str | None = None  # the persisted reeval_status, only set when state == 'failed'


def classify_reeval_gap(row: dict) -> ReevalGapStatus:
    """Phase 5.0 (docs/ROADMAP.md): the single source of truth for turning one archive row's raw
    `fitness`/`reeval_fitness`/`reeval_candidate_id`/`candidate_id`/`reeval_status` columns into a
    reportable state -- shared by `run_health.py`'s `analyze-run` reeval section so the CLI and any
    future caller never independently reimplement (and drift on) this logic.

    Required fix 1 (this PR's own review, see store.py's `update_archive_representative`
    docstring): under `novelty_mode: grid`, a representative swap can overwrite `fitness` with a
    NEW representative's value while `reeval_fitness`/`reeval_candidate_id` still point at the OLD
    representative's re-evaluation. Computing `reeval_fitness - fitness` in that state would
    silently manufacture a meaningless number (comparing two different candidates' scores). This
    function refuses to compute a gap unless `reeval_candidate_id == candidate_id` -- i.e. the
    reeval on file is still for the row's CURRENT representative -- reporting 'stale' instead.

    Required fix 2: `reeval_status` (added alongside this function) makes an ATTEMPTED-but-FAILED
    reeval ('error'/'gate_rejected'/'no_signature') a distinct, visible state from
    'never_attempted' -- both previously read as a bare NULL `reeval_fitness`, indistinguishable
    without this column.

    Priority order (checked in this sequence): 'never_attempted' first (nothing to say about a
    row that was never touched), then 'failed' (the most recent attempt's outcome takes priority
    over reporting stale/gap numbers from a possibly-older successful attempt), then 'stale'
    (only meaningful once we know the last attempt actually succeeded), then 'ok'.

    Backward compatible with rows written before the `reeval_status` column existed: a legacy row
    with `reeval_status IS NULL` but `reeval_fitness IS NOT NULL` (a real prior successful reeval)
    is treated as if `reeval_status == 'ok'`, not as 'never_attempted' -- NULL status alone is only
    'never_attempted' when there is also no reeval_fitness/reeval_candidate_id on file."""
    reeval_status = row.get("reeval_status")
    reeval_fitness = row.get("reeval_fitness")
    reeval_candidate_id = row.get("reeval_candidate_id")
    candidate_id = row.get("candidate_id")
    fitness = row.get("fitness")

    if reeval_status is None and reeval_fitness is None and reeval_candidate_id is None:
        return ReevalGapStatus(state="never_attempted")

    if reeval_status in _FAILURE_STATUSES:
        return ReevalGapStatus(state="failed", detail=reeval_status)

    # reeval_status == 'ok', or a legacy pre-migration row (NULL status, but a real reeval_fitness
    # on file) -- either way, the most recent attempt (if we know its outcome) succeeded.
    if reeval_candidate_id != candidate_id:
        return ReevalGapStatus(state="stale")

    gap = None
    if reeval_fitness is not None and fitness is not None:
        gap = reeval_fitness - fitness
    return ReevalGapStatus(state="ok", gap=gap)

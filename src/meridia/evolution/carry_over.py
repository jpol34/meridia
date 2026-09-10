"""Carry an old scope's surviving archive representatives forward into a new scope, instead of
discarding them the moment `manifest_hash`/`funnel_config_hash`/`seed` changes.

Why this exists: the archive is keyed by `scope_key = manifest_hash:funnel_config_hash:seed`
(archive.py) -- signatures from different item universes are never comparable. Growing the star
dataset from 100 to 150 stars (commit 99cc77f) silently reset the champion lineage as a side
effect of that scoping: candidate 52's ~26-generation history was abandoned for a fresh candidate
166 lineage in the new scope, and nobody decided that on purpose. See docs/ROADMAP.md's "Scope
stability" note.

A behavioral signature is only defined over the universe it was scored against (fitness.py), and
there is no cached per-star result independent of which detector produced it -- so "carrying
forward" a candidate necessarily means re-running its stored `source_code` through the real
funnel against the NEW universe's stars to get a fresh, valid signature. This is not optional and
not cheap: it is the same per-candidate compute any newly-generated candidate pays. Only archive
REPRESENTATIVES (the deduplicated cluster survivors, `store.get_active_archive`) are carried, not
every candidate ever tried, and re-evaluation is capacity- and wall-clock-bounded (see
`carry_over_archive`'s `top_k`/`max_wall_seconds`) so this step cannot silently balloon into hours
of compute ahead of generation 1 -- `BudgetTracker` does not account for it at all, since it makes
no LLM calls and runs before the generation loop starts.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from meridia.data.dataset_manifest import DatasetManifest
from meridia.evolution.archive import ACTIVE_STATUS, BASELINE_STATUS, Archive
from meridia.evolution.fitness import partial_auc, score_rows
from meridia.evolution.funnel import (
    FunnelConfig,
    _PreparedStarCache,
    recall_score_from_recall_by_case,
    run_funnel,
)
from meridia.evolution.store import EvolutionStore

# Generous but bounded default -- large enough for a handful of full stage1-3 funnel passes, small
# enough that an unattended `evolve` invocation (e.g. the Railway evolve-job) cannot silently burn
# many hours on carry-over alone before generation 1 even starts. Callers that know their own
# budget characteristics (the standalone CLI command) can override it explicitly.
DEFAULT_CARRY_OVER_WALL_SECONDS = 3600.0


@dataclass
class CarryOverEntryResult:
    old_candidate_id: int
    old_fitness: float
    outcome: str  # see _OUTCOMES below
    new_candidate_id: int | None = None
    new_fitness: float | None = None


_OUTCOMES = (
    "admitted",
    "skipped_capacity",  # ranked below the top_k/available cut -- never re-evaluated
    "skipped_wall_clock_ceiling",  # would have pushed cumulative eval time past max_wall_seconds
    "skipped_gate_rejected",  # run_funnel didn't reach/survive stage3 on the new universe
    "skipped_error",  # run_funnel reported an error (crash/timeout) on the new universe
    "skipped_no_signature",  # stage3 ran but score_rows found no control rows to threshold against
    "dry_run",  # would have been selected and evaluated, but dry_run=True stopped before that
)


@dataclass
class CarryOverReport:
    from_scope_key: str
    to_scope_key: str
    entries_considered: int
    available_slots: int
    dry_run: bool
    results: list[CarryOverEntryResult] = field(default_factory=list)
    total_wall_seconds: float = 0.0

    @property
    def admitted(self) -> list[CarryOverEntryResult]:
        return [r for r in self.results if r.outcome == "admitted"]

    def summary_lines(self) -> list[str]:
        counts: dict[str, int] = {}
        for r in self.results:
            counts[r.outcome] = counts.get(r.outcome, 0) + 1
        lines = [
            f"Carry-over: {self.from_scope_key} -> {self.to_scope_key}",
            f"  {self.entries_considered} active representative(s) in source scope, "
            f"{self.available_slots} slot(s) available in target scope",
        ]
        for outcome in _OUTCOMES:
            if counts.get(outcome):
                lines.append(f"  {outcome}: {counts[outcome]}")
        for r in self.admitted:
            old = f"{r.old_fitness:.3f}"
            new = f"{r.new_fitness:.3f}" if r.new_fitness is not None else "n/a"
            lines.append(
                f"    candidate {r.old_candidate_id} -> {r.new_candidate_id}: "
                f"fitness {old} -> {new}"
            )
        if not self.dry_run:
            lines.append(f"  wall-clock spent: {self.total_wall_seconds:.1f}s")
        return lines


def carry_over_archive(
    store: EvolutionStore,
    from_scope_key: str,
    target_archive: Archive,
    funnel_config: FunnelConfig,
    manifest: DatasetManifest,
    cache_dir: Path,
    seed: int,
    run_id: str,
    baseline_dev_score: float | None,
    star_cache: _PreparedStarCache,
    max_candidate_runtime_seconds: float,
    max_concurrent_evaluations: int,
    top_k: int | None = None,
    dry_run: bool = False,
    max_wall_seconds: float = DEFAULT_CARRY_OVER_WALL_SECONDS,
    log: Callable[[str], None] | None = None,
) -> CarryOverReport:
    """Re-seed `target_archive` (an already-constructed `Archive` for the new scope -- reuse the
    caller's own instance, don't build a throwaway one; see the note below) from `from_scope_key`'s
    active representatives (highest fitness first), re-evaluating each one's stored `source_code`
    against `target_archive.universe` via the real funnel (the same path `replay-candidate` uses:
    `run_funnel` -> `score_rows`) rather than reusing its old-universe signature, which would not
    be valid here.

    IMPORTANT: takes `target_archive` by reference and mutates it in place via `.insert(...)`,
    exactly like the generation loop's own candidate admission -- a caller (e.g. `evolve`'s
    auto-trigger) that already holds a live `Archive` object for this scope MUST pass that same
    object, not a fresh one it discards afterward, or the caller's in-memory view (and therefore
    every subsequent parent-sampling draw) will silently miss the carried-over candidates even
    though they're correctly persisted to the store.

    Takes no lock: safe when called from inside `_run_evolution_locked`'s own already-locked
    section (writing only to that run's own scope) -- see loop.py and archive.py's `_run_lock`
    docstring for why re-acquiring that lock here would self-deadlock, and why a per-run_id lock
    could not serialize concurrent writers to the same scope anyway. The standalone
    `carry-over-archive` CLI command has no equivalent protection against a concurrent `evolve`
    targeting the same scope; that is a known, undocumented-elsewhere limitation, not something
    this function attempts to solve."""
    to_scope_key = target_archive.scope_key
    universe = target_archive.universe
    selection_config = target_archive.config

    raw_entries = sorted(
        (e for e in store.get_active_archive(from_scope_key) if e["status"] == ACTIVE_STATUS),
        key=lambda e: e["fitness"],
        reverse=True,
    )

    occupied = sum(
        1 for e in target_archive.entries if e.status in (ACTIVE_STATUS, BASELINE_STATUS)
    )
    available = max(0, selection_config.archive_capacity - occupied)
    limit = min(top_k, available) if top_k is not None else available
    limit = max(0, limit)

    selected = raw_entries[:limit]
    report = CarryOverReport(
        from_scope_key=from_scope_key,
        to_scope_key=to_scope_key,
        entries_considered=len(raw_entries),
        available_slots=available,
        dry_run=dry_run,
    )
    for e in raw_entries[limit:]:
        report.results.append(
            CarryOverEntryResult(e["candidate_id"], e["fitness"], "skipped_capacity")
        )
    if dry_run:
        for e in selected:
            report.results.append(CarryOverEntryResult(e["candidate_id"], e["fitness"], "dry_run"))
        return report

    start = time.perf_counter()
    for e in selected:
        if time.perf_counter() - start >= max_wall_seconds:
            report.results.append(
                CarryOverEntryResult(e["candidate_id"], e["fitness"], "skipped_wall_clock_ceiling")
            )
            continue

        if log:
            log(
                f"carry-over: re-evaluating candidate {e['candidate_id']} "
                f"(old fitness {e['fitness']:.3f}) against the new scope ..."
            )
        funnel_result = run_funnel(
            e["source_code"],
            manifest,
            cache_dir,
            seed,
            funnel_config,
            max_candidate_runtime_seconds,
            baseline_dev_score,
            star_cache=star_cache,
            max_concurrent_evaluations=max_concurrent_evaluations,
        )
        if funnel_result.stage3_raw_rows is None:
            report.results.append(
                CarryOverEntryResult(e["candidate_id"], e["fitness"], "skipped_gate_rejected")
            )
            continue
        if funnel_result.error:
            report.results.append(
                CarryOverEntryResult(e["candidate_id"], e["fitness"], "skipped_error")
            )
            continue

        scored = score_rows(
            funnel_result.stage3_raw_rows,
            selection_config.q,
            universe,
            # Must inherit target_archive's setting: every OTHER candidate entering this archive
            # goes through Archive.score(), which defaults require_real_far to
            # target_archive.require_real_far. Scoring carried-over candidates with the bare
            # config default (False) would let a real_far-incomplete carry-over slip in as a
            # recall-only fitness where a freshly-evaluated candidate with the same gap would
            # score None (excluded) -- see fitness.py's require_real_far docstring.
            require_real_far=target_archive.require_real_far,
        )
        if scored.signature is None:
            report.results.append(
                CarryOverEntryResult(e["candidate_id"], e["fitness"], "skipped_no_signature")
            )
            continue

        new_candidate_id = store.insert_candidate(
            generation=0,
            parent_id=None,
            hypothesis=e["hypothesis"],
            source_code=e["source_code"],
            status="stage3",
            run_id=run_id,
        )
        stage3_records = funnel_result.recall_by_case.get("stage3")
        stage_score = (
            recall_score_from_recall_by_case(pd.DataFrame(stage3_records))
            if stage3_records
            else None
        )
        store.insert_metrics(
            new_candidate_id,
            "stage3",
            stage3_records,
            stage_score,
            funnel_result.stage_runtimes.get("stage3", 0.0),
            len(funnel_result.stage3_raw_rows),
            stage3_raw_rows=funnel_result.stage3_raw_rows,
        )
        target_archive.insert(
            new_candidate_id,
            scored,
            e["source_code"],
            e["hypothesis"],
            generation=0,
            run_id=run_id,
            status=ACTIVE_STATUS,
            # Without this, grid-mode novelty admission (SelectionConfig.novelty_mode == "grid")
            # silently falls back to signature_exact for every carried-over candidate (Archive.
            # insert's `use_grid = novelty_mode == "grid" and pauc is not None`) and the entry's
            # `pauc` stays None forever, collapsing it into pauc_bin 0 in all future grid-cell
            # comparisons regardless of its real score -- exactly the scope/run boundary carry-over
            # exists to cross cleanly.
            pauc=partial_auc(funnel_result.stage3_raw_rows, selection_config.q),
        )
        store.update_stage3_fitness(
            new_candidate_id, scored.fitness, scored.q, scored.threshold, scored.signature
        )
        report.results.append(
            CarryOverEntryResult(
                e["candidate_id"],
                e["fitness"],
                "admitted",
                new_candidate_id=new_candidate_id,
                new_fitness=scored.fitness,
            )
        )

    report.total_wall_seconds = time.perf_counter() - start
    return report

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from meridia.evolution.state import (
    CandidateState,
    assert_valid_transition,
    derive_state_from_status,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    generation INTEGER NOT NULL,
    parent_id INTEGER,
    hypothesis TEXT,
    source_code TEXT,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS candidate_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL,
    stage TEXT NOT NULL,
    recall_by_case TEXT,
    recall_score REAL,
    runtime_seconds REAL,
    n_evaluations INTEGER,
    error TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (candidate_id) REFERENCES candidates (id)
);

CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER,
    generation INTEGER NOT NULL,
    model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    estimated_cost_usd REAL NOT NULL,
    created_at TEXT NOT NULL,
    run_id TEXT,
    FOREIGN KEY (candidate_id) REFERENCES candidates (id)
);

-- Dashboard entities (Milestone 4). One row per `evolve` invocation -- previously only captured
-- in output/evolve/evolve_summary.json, which is overwritten by the next invocation and unjoinable
-- against candidates/llm_calls.
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    generations_requested INTEGER,
    population INTEGER,
    model TEXT,
    dataset_name TEXT,
    seed INTEGER,
    generations_run INTEGER,
    total_cost_usd REAL,
    total_llm_calls INTEGER,
    stop_reason TEXT,
    final_champion_recall_score REAL
);

-- Persists GenerationRecord (previously only in-memory in loop.py's EvolutionSummary, lost on
-- process exit). champion_raw_rows is only populated when the champion actually changes
-- (promoted=True) or at generation 0 -- NOT on every row -- to avoid rewriting an unchanged
-- ~200-row JSON blob every generation; readers forward-fill from the most recent non-null row for
-- the same champion_candidate_id.
CREATE TABLE IF NOT EXISTS generations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    generation INTEGER NOT NULL,
    champion_candidate_id INTEGER,
    champion_recall_score REAL,
    champion_fpr REAL,
    promoted INTEGER NOT NULL,
    candidates_tried INTEGER NOT NULL,
    champion_raw_rows TEXT,
    created_at TEXT NOT NULL
);

-- Persists statistics.py::paired_bootstrap_delta + holm_reject results for every promotion
-- attempt, including near-misses (margin met but not significant, or margin not even met) --
-- previously only a log line in loop.py, unrecoverable after the fact. (context.py's older
-- paired_significance_test is dead code, superseded by the bootstrap+Holm procedure below.)
CREATE TABLE IF NOT EXISTS promotion_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    generation INTEGER NOT NULL,
    candidate_id INTEGER,
    champion_candidate_id_before INTEGER,
    candidate_score REAL,
    champion_score_before REAL,
    margin REAL,
    margin_required REAL,
    margin_met INTEGER NOT NULL,
    significant INTEGER,
    p_value REAL,
    n_discordant INTEGER,
    promoted INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

-- Caches run_baseline_benchmark's DEV + per-seed VALIDATION output, keyed by content hashes of
-- the exact inputs that determine its (deterministic) result: dataset manifest content, ambient
-- seed, and funnel-config-derived state (stage3_injection_seeds + BLSDetector's own params --
-- see loop.py::_hash_funnel_config). Same real TESS light curves + deterministic injection
-- seeding every time for a fixed key, so re-running run_baseline_benchmark for an unchanged key
-- is pure wasted multi-minute compute. val_raw_rows stores the raw (not aggregated) validation
-- rows since paired_significance_test needs row-level (tic_id, seed, case) pairing, not just the
-- aggregated recall_score.
-- Behavioral-signature archive (evolution/archive.py): one row per cluster, scoped by
-- scope_key = manifest_hash:funnel_config_hash:seed (signatures from different item universes
-- are never comparable -- and the universe is itself seed-derived, see funnel.py's stage3
-- injection realizations). status: 'active' | 'baseline' (never evicted, never undercut) |
-- 'reference' (displayed, never sampled as a parent) | 'evicted'. candidate_id NULL = the BLS
-- baseline. Cluster MEMBERSHIP beyond the representative is reconstructible from
-- candidate_metrics.signature -- not duplicated here.
CREATE TABLE IF NOT EXISTS archive (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_key TEXT NOT NULL,
    cluster_signature TEXT NOT NULL,
    candidate_id INTEGER,
    fitness REAL NOT NULL,
    q REAL NOT NULL,
    threshold REAL,
    recall_weak REAL,
    recall_moderate REAL,
    recall_easy REAL,
    source_len INTEGER NOT NULL,
    status TEXT NOT NULL,
    inserted_generation INTEGER,
    run_id TEXT,
    created_at TEXT NOT NULL,
    evicted_at TEXT
);

-- Audit trail for deterministic parent sampling (evolution/archive.py::sample_parents): which
-- cluster representatives seeded each (generation, slot)'s prompt, at what temperature, under
-- which rng key. The determinism acceptance test compares this table across replayed runs.
CREATE TABLE IF NOT EXISTS parent_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    generation INTEGER NOT NULL,
    slot INTEGER NOT NULL,
    parent_candidate_id INTEGER,
    inspiration_candidate_id INTEGER,
    temperature REAL,
    rng_key TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS baseline_cache (
    cache_key TEXT PRIMARY KEY,
    manifest_hash TEXT NOT NULL,
    seed INTEGER NOT NULL,
    funnel_config_hash TEXT NOT NULL,
    dev_score REAL,
    val_score REAL,
    val_raw_rows TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reference_cache (
    -- Stage3-equivalent rows for a trusted REFERENCE detector (e.g. the hand-written TLS-like
    -- control). Deliberately a separate table from baseline_cache: get_baseline_row_sets reads
    -- that table unfiltered and replay labels every row set "BLS baseline" -- a reference row
    -- set there would render as a phantom second baseline cluster.
    cache_key TEXT PRIMARY KEY,
    manifest_hash TEXT NOT NULL,
    seed INTEGER NOT NULL,
    funnel_config_hash TEXT NOT NULL,
    detector_name TEXT NOT NULL,
    val_raw_rows TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- Structured per-evaluation event stream (funnel.py::EvaluationEvent): one row per (star, case,
-- seed) work item a candidate's stage1/2/3 funnel run produces, emitted live via `run_funnel`'s
-- `on_evaluation` callback -- unlike `candidate_metrics` (one row per STAGE, written once the
-- whole stage finishes), this gives the dashboard visibility into a candidate mid-evaluation.
-- Retained PERMANENTLY by explicit design decision: this data has standalone
-- historical/educational value beyond live monitoring, so nothing here is pruned automatically
-- (see EvolutionStore.prune_evaluation_events -- defined but never called).
CREATE TABLE IF NOT EXISTS evaluation_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    generation INTEGER NOT NULL,
    candidate_id INTEGER NOT NULL,
    tic_id TEXT NOT NULL,
    case_label TEXT NOT NULL,
    seed INTEGER NOT NULL,
    stage TEXT NOT NULL,
    status TEXT,
    score REAL,
    elapsed_seconds REAL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (candidate_id) REFERENCES candidates (id)
);
CREATE INDEX IF NOT EXISTS idx_evaluation_events_run_id ON evaluation_events (run_id, id);

-- Append-only candidate/generation/promotion lifecycle log (evolution/state.py::CandidateState),
-- appended in the SAME lock/commit as the write it accompanies (see
-- `_append_state_event_locked`) -- gives a `meridia serve` tailer a single ordered,
-- replay-by-id stream to poll instead of re-deriving lifecycle transitions from `candidates.status`
-- (which was already shown to lose information -- see run-health-audit's Generations-table bug).
-- Deliberately does NOT get a row from insert_evaluation_event -- that stays the hot,
-- per-evaluation-fidelity stream a consumer reads directly; duplicating it here would just be a
-- second, driftable copy of the same data.
CREATE TABLE IF NOT EXISTS state_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    entity_type TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    generation INTEGER,
    from_state TEXT,
    to_state TEXT NOT NULL,
    stage TEXT,
    payload_json TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_state_events_run_id ON state_events (run_id, id);

-- Phase 4.3 (docs/ROADMAP.md): the held-out DR25-style reliability check (evaluation/
-- reliability_check.py) -- inverted/scrambled REAL (non-injected) VALIDATION-star light curves,
-- scored only at milestones (end of an `evolve` run, or on demand via `meridia
-- reliability-check`), never per-generation. WHOLLY SEPARATE from every prompt-facing table:
-- NEVER JOINED by `get_active_archive` or anything else that feeds `archive.py`'s
-- `_archive_digest`/prompt content -- a future editor adding a join from this table into that
-- path would leak held-out reliability information into the LLM's own prompt, defeating the
-- entire point of the check (see archive.py's ArchiveEntry docstring for the same warning from
-- the other side). champion_candidate_id NULL means the champion was still the BLS baseline
-- itself at check time (champion_is_baseline=1), in which case champion_* columns mirror bls_*
-- by construction. threshold/*_far columns are this check's OWN locally-derived numbers (see
-- reliability_check.py::_threshold_and_fars) -- never the archive's stored `archive.threshold`,
-- which can be stale or belong to a different candidate's source under grid-mode representative
-- replacement.
CREATE TABLE IF NOT EXISTS reliability_checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    scope_key TEXT NOT NULL,
    q REAL NOT NULL,
    champion_candidate_id INTEGER,
    champion_is_baseline INTEGER NOT NULL,
    n_stars_total INTEGER NOT NULL,
    n_stars_evaluated INTEGER NOT NULL,
    budget_exhausted INTEGER NOT NULL,
    champion_threshold REAL,
    champion_scr_variant_far REAL,
    champion_identity_far REAL,
    champion_inverted_far REAL,
    champion_inverted_scrambled_far REAL,
    bls_threshold REAL,
    bls_scr_variant_far REAL,
    bls_identity_far REAL,
    bls_inverted_far REAL,
    bls_inverted_scrambled_far REAL,
    errors TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_reliability_checks_scope_key ON reliability_checks (scope_key, id);

-- Phase A (docs/ROADMAP.md): BLS<->TLS rank-correlation diagnostic
-- (evolution/tls_correlation.py::compute_tls_correlation, evolution/loop.py::
-- ensure_tls_correlation_check). A join-and-correlate over the SAME two already-cache-shaped row
-- sets `baseline_cache`/`reference_cache` independently produce -- NOT a new per-candidate TLS
-- evaluation path. `generation` is NULL for a standalone/offline Phase A run and set only for a
-- future Phase B periodic re-anchoring check (not built by this change). `n_items` covers the
-- FULL joined stage3 row universe (difficulty tiers + control + real_far rows, when present), not
-- just weak+moderate+easy -- see tls_correlation.py's module docstring. WHOLLY OPERATOR-FACING,
-- same treatment as `reliability_checks` above: never joined by `get_active_archive` or anything
-- else that feeds `archive.py`'s prompt-facing digest/sampling path -- unlike `reliability_checks`
-- this table's NUMBERS are allowed to reach a human directly (run_health.py, the CLI, the
-- dashboard), just never the LLM prompt (see tls_correlation.py's quarantine-invariant docstring
-- and tests/test_llm_prompts.py's AST import-check).
CREATE TABLE IF NOT EXISTS tls_correlation_checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    scope_key TEXT NOT NULL,
    generation INTEGER,
    n_items INTEGER NOT NULL,
    n_items_weak INTEGER,
    n_items_moderate INTEGER,
    n_items_easy INTEGER,
    spearman_rho REAL,
    spearman_pvalue REAL,
    kendall_tau REAL,
    kendall_pvalue REAL,
    weak_case_spearman_rho REAL,
    recovery_concordance REAL,
    bls_reference_cache_key TEXT NOT NULL,
    tls_reference_cache_key TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tls_correlation_checks_scope_key ON tls_correlation_checks (scope_key, id);

-- Quality-gap diagnostic (`data/quality_gaps.py`, `meridia quality-gap-check`). Deliberately NOT
-- scope-keyed, unlike `tls_correlation_checks`/`reliability_checks` above: this table is a pure
-- function of (the cached raw FITS file's quality column, the injection seed, and the
-- DEFAULT_CASES tier) -- it does not depend on `funnel_config_hash`, a `manifest_hash`, or any
-- `evolve` run at all, since it measures the pipeline's cadence-exclusion behavior against a
-- star's raw data, not anything about a specific evolved detector or archive. Keyed instead by
-- (tic_id, resolved_sector, seed, case_label) -- `seed`/`case_label` are nullable because the
-- gap-interval computation itself (n_cadences_total/n_cadences_excluded/gap intervals) is
-- meaningful with no injection at all; a row with `seed`/`case_label` both NULL carries only the
-- gap-interval fields, and `n_transits_observed`/`rp_rs`/`duration_days`/etc. are NULL on it.
-- `preprocessing_version` (clean.py's PREPROCESSING_VERSION) and `cache_dir` are stored alongside
-- `local_path` so a future read can detect/warn on staleness if the underlying cache_dir or
-- preprocessing version changes since this row was computed -- `sample_base_params` is a pure
-- function of `(tic_id, time, seed)` where `time` comes from `clean_light_curve`'s output, so a
-- PREPROCESSING_VERSION bump can silently change the sampled injection params for the same
-- (tic_id, seed) without this row's stored numbers reflecting it. WHOLLY OPERATOR-FACING, same
-- treatment as `tls_correlation_checks`/`reliability_checks`: never joined by `get_active_archive`
-- or anything else on the prompt-facing path -- see `data/quality_gaps.py`'s quarantine-invariant
-- module docstring and `tests/test_llm_prompts.py`'s AST import-check.
CREATE TABLE IF NOT EXISTS quality_gap_checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tic_id TEXT NOT NULL,
    resolved_sector INTEGER,
    seed INTEGER,
    case_label TEXT,
    bitmask INTEGER NOT NULL,
    n_cadences_total INTEGER NOT NULL,
    n_cadences_excluded INTEGER NOT NULL,
    n_gap_intervals INTEGER NOT NULL,
    total_gap_days REAL NOT NULL,
    n_transits_observed INTEGER,
    n_transits_overlapping_gap INTEGER,
    fraction_transits_affected REAL,
    overlap_threshold_transit_durations REAL,
    rp_rs REAL,
    duration_days REAL,
    preprocessing_version TEXT,
    cache_dir TEXT,
    local_path TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_quality_gap_checks_star ON quality_gap_checks
    (tic_id, resolved_sector, seed, case_label, id);

-- Gap-recall-impact diagnostic (`evolution/gap_recall_impact.py`, `meridia gap-recall-impact`).
-- Analysis-only, follow-up to PR #110's quality-gap diagnostic: joins an already-computed BLS/TLS
-- reference row set (baseline_cache/reference_cache) against quality_gap_checks and measures how
-- much recall shifts if gap-affected injected items were excluded/down-weighted. No dedup guard,
-- deliberately (same reasoning as tls_correlation_checks/quality_gap_checks): freely re-runnable,
-- each call a fresh set of rows -- history read via iter_gap_recall_impact_checks, not overwritten
-- in place. One row per DISPLAY_CASES tier per invocation (mirrors quality_gap_checks having one
-- row per star per case, not one giant JSON blob).
CREATE TABLE IF NOT EXISTS gap_recall_impact_checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    detector_name TEXT NOT NULL,
    seed INTEGER NOT NULL,
    min_fraction_to_exclude REAL NOT NULL,
    manifest_hash TEXT,
    funnel_config_hash TEXT,
    "case" TEXT NOT NULL,
    n_baseline INTEGER NOT NULL,
    n_excluded INTEGER NOT NULL,
    n_no_gap_data INTEGER NOT NULL,
    n_zero_transits_observed INTEGER NOT NULL,
    recall_baseline REAL,
    recall_excluded REAL,
    recall_downweighted REAL,
    delta REAL,
    n_unique_stars_baseline INTEGER NOT NULL,
    n_unique_stars_excluded INTEGER NOT NULL,
    bootstrap_viable INTEGER NOT NULL,
    bootstrap_ci_low REAL,
    bootstrap_ci_high REAL,
    verdict TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_gap_recall_impact_checks_scope
    ON gap_recall_impact_checks (detector_name, seed, id);
"""
# NOTE: the recovery-rate-by-gap-affectedness columns (n_affected, n_unaffected, ...,
# significant) below are added via _MIGRATIONS, not here in the bare CREATE TABLE DDL -- the live
# Railway evolve.db already has rows in gap_recall_impact_checks (a real, non-hypothetical
# production table), so a DDL-only edit would only ever apply to a brand-new DB file, never to
# that existing one. See _MIGRATIONS below for the actual ALTER TABLE entries.

# `run_id` was added after the original schema shipped -- CREATE TABLE IF NOT EXISTS above does
# nothing for a DB file that already has an `llm_calls` table without the column, so it's added
# via an idempotent ALTER TABLE instead. Needed because the DB is intentionally shared/persistent
# across separate `evolve` invocations (dedup and lineage want that continuity) -- but
# `max_llm_calls_per_generation` is a PER-RUN budget, and without `run_id` to scope it, a fresh
# invocation would inherit generation-1's already-exhausted call count from any prior invocation
# that happened to share this DB file and immediately refuse to make any new LLM calls at all
# (found via two separate live runs both mysteriously reporting zero evaluated candidates).
_MIGRATIONS = [
    "ALTER TABLE llm_calls ADD COLUMN run_id TEXT",
    # A candidate that fails to parse (status "llm_invalid_output") previously left NO trace of
    # what the LLM actually returned -- hypothesis/source_code are both NULL for that status, and
    # insert_llm_call only records token counts/cost, not text. Diagnosing a live run's repeated
    # parse failures required re-running to see the same failure again, or guessing. Same "persist
    # the actual reason, not just the fact of failure" fix already applied to stage0 rejections and
    # crash errors.
    "ALTER TABLE candidates ADD COLUMN raw_response_text TEXT",
    # FPR (false_positive_rate, context.py) needs the raw stage3 control-case rows, but
    # candidate_metrics.recall_by_case explicitly excludes control rows (it's the aggregated,
    # promotion-relevant recall only) -- so FPR is not recoverable from what's already stored.
    "ALTER TABLE candidate_metrics ADD COLUMN control_rows TEXT",
    # `candidates` had no run_id at all -- with more than one `evolve` run ever recorded against
    # the same DB file, dashboard queries that read every row in this table (e.g. `load_candidates`,
    # the Overview page's "experiments run" tile) silently mixed candidates from unrelated runs
    # together. Discovered live: a second run against an existing evolve.db showed the FIRST run's
    # candidate count/leftover metrics instead of the current run's.
    "ALTER TABLE candidates ADD COLUMN run_id TEXT",
    # Superseded control_rows: false_positive_rate (context.py) was rewritten to compare a control
    # row's top_score against this SAME candidate's own recovery floor (the lowest top_score among
    # its genuinely-recovered injected rows) instead of a raw existence check -- the old
    # control-only-filtered column no longer has enough information (needs injected rows too).
    # control_rows is left in place unused rather than dropped -- no live DB needs it preserved,
    # but SQLite's DROP COLUMN support is version-gated and not worth the risk for a column simply
    # going quiet.
    "ALTER TABLE candidate_metrics ADD COLUMN stage3_raw_rows TEXT",
    # champion_dev_score (the Stage-2 dev-promotion-fraction gate's comparison baseline) was
    # previously a plain local variable in run_evolution, never persisted -- resuming a champion
    # across invocations needs it, since Stage 2 candidates are compared against the CURRENT
    # champion's dev score, not the raw BLS baseline's, once any candidate has been promoted.
    "ALTER TABLE generations ADD COLUMN champion_dev_score REAL",
    # dataset_name alone is not a safe resume/cache key -- nothing prevents pointing a DIFFERENT
    # --dataset-manifest file (different stars, different split assignment) at an existing
    # evolve.db under the same dataset_name string, which would otherwise let a stale/mismatched
    # champion or baseline-cache row be silently reused. manifest_hash is a content hash of the
    # manifest (see loop.py::_hash_manifest); pre-existing rows get NULL here, which correctly
    # never matches any real hash, so old runs are safely invisible to resume/cache rather than
    # wrongly matched.
    "ALTER TABLE runs ADD COLUMN manifest_hash TEXT",
    # funnel_config_hash guards the same failure mode for configs/funnel.yaml plus BLSDetector's
    # own params (see loop.py::_hash_funnel_config) -- a config change must not silently reuse a
    # champion or baseline benchmarked under different funnel/baseline-detector settings.
    "ALTER TABLE runs ADD COLUMN funnel_config_hash TEXT",
    # Archive-selection redesign: parent_id's semantics changed from "incumbent champion at
    # proposal time" (always the same id within a generation) to "the sampled parent cluster's
    # representative" -- true genealogy. inspiration_ids is the JSON list of additional archive
    # candidates whose code/metrics seeded the prompt (currently one inspiration, kept as a list
    # so multi-inspiration prompting needs no further migration). Legacy rows are
    # distinguishable by run_id.
    "ALTER TABLE candidates ADD COLUMN inspiration_ids TEXT",
    # Per-candidate threshold-matched fitness (evolution/fitness.py), persisted on the stage3
    # metrics row: F(q), the q used, the tau_q control quantile, and the behavioral signature
    # (cluster identity; also how full cluster membership is reconstructed).
    "ALTER TABLE candidate_metrics ADD COLUMN fitness REAL",
    "ALTER TABLE candidate_metrics ADD COLUMN fitness_q REAL",
    "ALTER TABLE candidate_metrics ADD COLUMN fitness_threshold REAL",
    "ALTER TABLE candidate_metrics ADD COLUMN signature TEXT",
    # Tier-2 promotion moved from argmax-McNemar to paired star bootstrap + Holm: p_value keeps
    # the raw (unadjusted) bootstrap p; p_value_adjusted carries the Holm-adjusted decision
    # value; test_kind labels which procedure produced the row ('mcnemar' rows predate the
    # change and have NULL here).
    "ALTER TABLE promotion_attempts ADD COLUMN p_value_adjusted REAL",
    "ALTER TABLE promotion_attempts ADD COLUMN test_kind TEXT",
    # Bounded (see sandbox/runner.py::_MAX_CAPTURED_OUTPUT_BYTES) stdout/stderr from the ONE
    # sandbox invocation that produced this row's `error`, when `error` came from a crash/timeout
    # -- previously discarded entirely (see funnel.py::StageOutcome / CandidateFunnelResult.
    # error_stdout/error_stderr), even though it's exactly the diagnostic a crash investigation
    # needs. NULL for non-crash rows and for legacy rows predating this column.
    "ALTER TABLE candidate_metrics ADD COLUMN stdout TEXT",
    "ALTER TABLE candidate_metrics ADD COLUMN stderr TEXT",
    # Legacy FPR (context.py::false_positive_rate) is a second, different axis from F(q) -- it can
    # regress even when F(q) improves (confirmed live: a promoted candidate's legacy FPR went
    # 78.2% -> 96.3% while F(q) improved 0.199 -> 0.463). Nothing gates on it; these columns make
    # it visible for every promotion attempt instead of requiring a by-hand re-derivation from
    # stage3_raw_rows. fpr_regression_flagged never blocks promotion -- see SelectionConfig.
    # fpr_regression_tolerance (archive.py) and loop.py's promotion block.
    "ALTER TABLE promotion_attempts ADD COLUMN fpr REAL",
    "ALTER TABLE promotion_attempts ADD COLUMN champion_fpr_before REAL",
    "ALTER TABLE promotion_attempts ADD COLUMN fpr_regression_flagged INTEGER",
    # Mirrors manifest_hash/funnel_config_hash: guards against silently reusing a champion/archive
    # state across a SelectionConfig change (q, temperature schedule, fpr_regression_tolerance,
    # ...) that would make prior fitness/threshold values not comparable. See
    # loop.py::_hash_selection_config.
    "ALTER TABLE runs ADD COLUMN selection_config_hash TEXT",
    # Per-evaluation idempotent resume (evolution/loop.py::_resume_one_candidate): evaluation_events
    # previously only stored the OUTPUT of an evaluation (status/score), not enough to reconstruct
    # a full recall_by_case-shaped row for a resumed candidate -- injected_rp_rs/true_period_days
    # were computed by _eval_one but discarded, and recovered_period_days was never captured at
    # all. Needed so a resumed stage's merged row set (already-recorded + freshly-computed) is
    # shape-identical to a fully-fresh run's, not a degraded reconstruction. NULL for all
    # pre-migration rows -- see scripts/backfill_evaluation_event_periods.py, and
    # get_completed_evaluation_rows' explicit exclusion of injected-case rows that a backfill
    # couldn't reconstruct (falls back to a live re-run for just that item, which is safe).
    "ALTER TABLE evaluation_events ADD COLUMN injected_rp_rs REAL",
    "ALTER TABLE evaluation_events ADD COLUMN true_period_days REAL",
    "ALTER TABLE evaluation_events ADD COLUMN recovered_period_days REAL",
    # Live particle-viewer PoC: a browser-side Three.js view of an in-progress `evolve` run wants
    # to animate the actual injected star+planet orbit for a clicked evaluation, not just its
    # period/radius-ratio. inclination_deg/a_rs (semi-major axis) are computed by
    # _PreparedStarCache.get_or_prepare_case_flux (funnel.py) as part of building the injected
    # InjectionParams, but were previously discarded once the flux array was produced --
    # duration_days is derived from them (+ rp_rs) at that same call site rather than recomputed
    # per viewer request. NULL for pre-migration rows and for control-case rows (no injection ->
    # no orbit), same convention as injected_rp_rs/true_period_days above.
    "ALTER TABLE evaluation_events ADD COLUMN inclination_deg REAL",
    "ALTER TABLE evaluation_events ADD COLUMN a_rs REAL",
    "ALTER TABLE evaluation_events ADD COLUMN duration_days REAL",
    # Same feature: a resumed generation must not let a freshly-dispatched candidate draw the same
    # archive.sample_parents(gen, slot) slot an orphaned pending candidate (or any past crashed
    # attempt) already used -- that would silently reproduce that draw's exact parent/inspiration
    # pair. NULL for legacy rows; get_next_available_slot only reasons about parent_samples (which
    # always has slot), not this column, so a NULL here never causes a wrong answer -- it just
    # means a legacy candidate's original slot can't be recovered if it's ever orphaned.
    "ALTER TABLE candidates ADD COLUMN slot INTEGER",
    # Prompt caching (anthropic_provider.py) was already enabled on the static system prompt, but
    # cache effectiveness/cost was invisible -- response.usage's cache_creation_input_tokens/
    # cache_read_input_tokens were never captured. NULL for all pre-migration llm_calls rows
    # (forward-only, matches this file's established convention for new fields).
    "ALTER TABLE llm_calls ADD COLUMN cache_creation_input_tokens INTEGER",
    "ALTER TABLE llm_calls ADD COLUMN cache_read_input_tokens INTEGER",
    # A live run (2026-08-24) showed FPR-gated candidates (promotion_attempts.fpr_regression_flagged
    # -- see that column's own comment) still get archived as normal sampleable cluster
    # representatives, since archive insertion happens before the FPR gate runs each generation.
    # One gated candidate got resampled as parent/inspiration 3 times across 3 generations,
    # re-deriving the same already-known-bad scoring trick each time. These columns let archive.py
    # tag a challenger entry with its own FPR-gate outcome (computed the same way
    # promotion_attempts' columns are, against the champion at insertion time) so loop.py/prompts.py
    # can surface a warning when such an entry is sampled -- entries stay fully sampleable
    # (unchanged softmax weight; see archive.py::Archive.sampleable's docstring for why exclusion
    # was deliberately rejected), this is an annotation, not a selection-pressure change. NULL for
    # non-challenger entries (never gate-eligible) and all legacy rows predating this column.
    "ALTER TABLE archive ADD COLUMN fpr REAL",
    "ALTER TABLE archive ADD COLUMN fpr_gated_vs_champion_fpr REAL",
    "ALTER TABLE archive ADD COLUMN fpr_gated INTEGER",
    # insert_llm_call only ever recorded token counts/cost, never the actual prompt/response text
    # (candidates.raw_response_text captures the FINAL attempt's output, but not the prompt sent,
    # and not any earlier repair-retry attempt within the same candidate). Needed to inspect what's
    # actually being sent to the model and judge whether it matches the project's stated goals,
    # not just its cost. NULL for all pre-migration rows.
    "ALTER TABLE llm_calls ADD COLUMN prompt_text TEXT",
    "ALTER TABLE llm_calls ADD COLUMN response_text TEXT",
    # fitness.py::thresholded_recall_by_case has always computed an "easy" recall alongside
    # weak/moderate (loop.py used it transiently for the "vs baseline: easy X%..." log line and
    # monotonicity_warning), but archive.py never persisted it -- only recall_weak/recall_moderate
    # were archived, so build_program_block's per-case breakdown in the LLM prompt could only ever
    # show "moderate recall X%, weak recall Y%", never the easy number. That meant a real,
    # already-computed "recall gets worse on easier signals" signal (visible in every deploy log's
    # non-monotonic-recall warning) was structurally invisible to the model. NULL for all
    # pre-migration rows and for any row where thresholded_recall_by_case had no easy-case rows.
    "ALTER TABLE archive ADD COLUMN recall_easy REAL",
    # Phase 0.1 (docs/ROADMAP.md): replaces the legacy min-statistic false-positive-rate metric
    # (context.py::false_positive_rate, deleted) with normalized partial AUC over FPR in [0, q]
    # (fitness.py::partial_auc) -- a real score-contrast metric instead of a near-vacuous
    # existence check. Renamed rather than redefined in place: FPR and pAUC have OPPOSITE
    # polarity (lower FPR is good; higher pAUC is good), so overwriting the old fpr/fpr_gated*
    # columns' meaning in place would put values with flipped sign under an unchanged name. The
    # legacy fpr/fpr_gated_vs_champion_fpr/fpr_gated/champion_fpr columns above are left in place
    # as historical, never written or read again -- no backfill, no rescoring (see RESEARCH_LOG.md
    # for why: champion-at-insertion-time isn't recoverable for the *_gated_vs_champion field, and
    # Phase 0.3's injection diversification makes old rows incomparable to new ones regardless).
    "ALTER TABLE archive ADD COLUMN pauc REAL",
    "ALTER TABLE archive ADD COLUMN pauc_gated_vs_champion_pauc REAL",
    "ALTER TABLE archive ADD COLUMN pauc_gated INTEGER",
    "ALTER TABLE promotion_attempts ADD COLUMN pauc REAL",
    "ALTER TABLE promotion_attempts ADD COLUMN champion_pauc_before REAL",
    "ALTER TABLE promotion_attempts ADD COLUMN pauc_regression_flagged INTEGER",
    "ALTER TABLE generations ADD COLUMN champion_pauc REAL",
    # Phase 1 (docs/ROADMAP.md, docs/phase1_plan_draft.md): content hash of the run's
    # PromptingConfig (llm/prompt_config.py), alongside manifest_hash/funnel_config_hash/
    # selection_config_hash -- lets --resume detect a prompting-config change mid-run (loop.py's
    # resume mismatch check) and gives the measurement gate's compare_runs.py a run-level
    # attribution key. NULL for every run started before this column existed; loop.py's resume
    # check treats a NULL stored hash as "unknown, allow" rather than a hard mismatch, since
    # raising for every in-flight pre-migration run would break resume the day this merges.
    "ALTER TABLE runs ADD COLUMN prompting_config_hash TEXT",
    # Phase 1.2 (docs/phase1_plan_draft.md section 1.2): the candidate's own pAUC(q)
    # (fitness.py::partial_auc), computed unconditionally for every archived candidate (not just
    # challengers, unlike archive.pauc's challenger-only history) -- see loop.py's archive-
    # insertion loop and update_stage3_fitness's `pauc` param below. Makes "median pauc over
    # stage3-passing candidates" (the Phase 1 primary metric) a one-line SQL query instead of a
    # rows re-parse. NULL for every candidate scored before this column existed.
    "ALTER TABLE candidate_metrics ADD COLUMN pauc REAL",
    # Phase 2.1/2.2 (docs/ROADMAP.md; llm/directions.py, archive.py::Archive.digest_sample):
    # per-(generation, slot) audit trail for the two new Phase 2 determinism-contract choices,
    # alongside parent_candidate_id/inspiration_candidate_id/temperature/rng_key above. `direction`
    # is the resolved instruction text (llm/directions.py::direction_for's return value) shown to
    # this slot; NULL when direction_assignment_enabled is off (unchanged behavior).
    # `digest_sample_ids` is a JSON list of the archive candidate_ids (None entries -- the
    # baseline -- are stored as JSON null) actually rendered in this slot's digest; NULL when
    # digest_sample_k is off (the full sampleable() digest was shown, same as every prior run).
    # Both NULL for every parent_samples row inserted before this migration.
    "ALTER TABLE parent_samples ADD COLUMN direction TEXT",
    "ALTER TABLE parent_samples ADD COLUMN digest_sample_ids TEXT",
    # Phase 2.4 (B4b): optimizer's-curse re-evaluation. A promoted champion's stored `fitness` is
    # the MAX of several noisy per-seed estimates -- biased upward by construction
    # (regression-to-the-mean applies to any max-of-noisy-samples selection). These columns hold
    # a de-biased re-score of the champion's own representative `source_code` against FRESH
    # injection seeds (seeds that had no chance to be selected FOR by the promotion decision) --
    # see evolution/champion_reeval.py for the function that populates them and why it builds on
    # carry_over.py's pattern (run_funnel against stored source under a different seed) rather
    # than replay.py's crash-resume path (continues at the SAME seeds -- wrong precedent here).
    # NULL until a champion has actually been re-evaluated at least once; never backfilled for
    # legacy rows. `reeval_candidate_id` points at the synthetic candidate row the re-eval
    # created (same store.insert_candidate/insert_metrics path every real candidate uses), so its
    # stage3_raw_rows are queryable/pairable via candidate_metrics like any other candidate's.
    "ALTER TABLE archive ADD COLUMN reeval_fitness REAL",
    "ALTER TABLE archive ADD COLUMN reeval_pauc REAL",
    "ALTER TABLE archive ADD COLUMN reeval_candidate_id INTEGER",
    "ALTER TABLE archive ADD COLUMN reeval_at TEXT",
    # Phase 2.4 (B3 prerequisite): a graded difficulty/SNR axis for a future isotonic
    # completeness-curve fitness aggregation (B3 itself, deferred -- see docs/phase2_plan.md and
    # this PR's final report) needs a per-star noise scale, which nothing in this codebase
    # computed before this PR (confirmed via full-file grep -- genuinely new, unlike
    # inclination_deg/a_rs/duration_days above, which were already computed and just not threaded
    # through). funnel.py::_estimate_star_noise_ppm computes it once per (star, seed); populated
    # for control evaluations too (noise is a property of the star, not of injection). NULL for
    # all pre-migration rows.
    "ALTER TABLE evaluation_events ADD COLUMN star_noise_ppm REAL",
    # Wall-clock duration of the LLM call itself. loop.py has ALWAYS computed this (it logs
    # `returned in {...}s` / `FAILED after {...}s` around every generate() call) but only ever
    # emitted it to stdout, so the only record of how long calls take lives in Railway deploy logs
    # that scroll away -- there was no queryable duration anywhere in the DB. That gap is what
    # blocks any evidence-based tuning of anthropic_provider.py's derived per-attempt timeout and
    # `max_retries` (see ~/.claude/plans/meridia-gate-perf.md P4-3, which is hard-gated on having
    # this column populated): the current 1350s timeout was derived from a scaling argument, not
    # from a measured distribution of successful call durations.
    #
    # Purely additive instrumentation -- nothing in the evolution loop reads this column, so it
    # cannot affect which candidates are proposed, scored or promoted. Successful calls only (a
    # failed attempt raises before insert_llm_call is reached, exactly as before). NULL for all
    # pre-migration rows.
    #
    # NOT added here: `ttft_seconds` (time to first token). It is only populatable once the
    # provider streams -- a blocking `messages.create` has no first-token event to time -- so
    # adding it now would ship a permanently-NULL column. It belongs with the change that can
    # actually write it.
    "ALTER TABLE llm_calls ADD COLUMN duration_seconds REAL",
    # Phase 3.1 (docs/ROADMAP.md): the candidate's own <approach> self-declaration -- one of
    # llm/directions.py::APPROACH_AXES (detrend/search/combine/veto/calibrate), normalized via
    # normalize_approach_axis at parse time so an absent/garbled tag stores NULL rather than free
    # text. This is the signal archive.py::Archive._approach_axis has returned "unspecified" for
    # since Phase 2.4/B1 shipped: the novelty grid's first descriptor dimension, previously
    # nonexistent (every candidate fell into one bucket). Deliberately NOT duplicated onto the
    # `archive` table -- get_active_archive's existing LEFT JOIN on candidates reads it directly,
    # so a replaced representative's axis follows its new representative automatically. NULL for
    # every candidate generated before this column existed.
    "ALTER TABLE candidates ADD COLUMN approach_axis TEXT",
    # Phase 3.2: JSON list of PropertyCheckKind strings (evolution/property_checks.py) for a
    # candidate rejected by a stage1 property/invariant check (constant score, time-shift
    # variance, nondeterminism) rather than by a crash -- a typed "broken code" outcome distinct
    # from a bare error string. Written on the terminal-stage metrics row only, alongside
    # error/stdout/stderr (Phase 1.3's columns, same convention). NULL for every non-property
    # rejection and every legacy row.
    "ALTER TABLE candidate_metrics ADD COLUMN property_violations TEXT",
    # Phase 3.2: content fingerprint of the run's PropertyCheckConfig, alongside
    # prompting_config_hash -- lets --resume detect a property-check config change mid-run.
    # Deliberately NOT part of scope_key/funnel_config_hash (loop.py::_hash_funnel_config): a
    # property-check dial change must not invalidate the baseline cache or the archive scope, only
    # which candidates get admitted past stage1. NULL for every pre-migration run; a NULL stored
    # hash is treated as "unknown, allow" by the resume check, same rule as prompting_config_hash.
    "ALTER TABLE runs ADD COLUMN property_check_config_hash TEXT",
    # Phase 5.0 (docs/ROADMAP.md): `reevaluate_champion` (evolution/champion_reeval.py) previously
    # persisted NOTHING for its `error`/`gate_rejected`/`no_signature` outcomes -- only a genuinely
    # successful reeval ever wrote `reeval_fitness`, so "attempted and failed" was indistinguishable
    # from "never attempted" (both read as NULL reeval_fitness). This column makes the most recent
    # reeval ATTEMPT's outcome itself a distinct, visible state: 'ok' (success, reeval_fitness/
    # reeval_pauc/reeval_candidate_id updated alongside), or one of champion_reeval.py's other
    # _OUTCOMES ('error'/'gate_rejected'/'no_signature') persisted via the new
    # update_archive_reeval_status, which touches ONLY this column (leaves reeval_fitness/
    # reeval_candidate_id/reeval_pauc from any earlier successful reeval untouched -- a failed
    # re-attempt must not erase a prior real result). NULL means "never attempted" (both for
    # legacy pre-migration rows and for a row that has simply never had a reeval attempt) -- see
    # champion_reeval.py::classify_reeval_gap, which treats NULL status + NULL reeval_fitness as
    # 'never_attempted'. Deliberately does NOT get cleared/reconciled against a representative swap
    # (`update_archive_representative`, grid novelty mode) -- see that method's own docstring and
    # `classify_reeval_gap`'s staleness check (`reeval_candidate_id != candidate_id`), which is the
    # actual fix for that gap, applied at report time rather than by mutating history here.
    "ALTER TABLE archive ADD COLUMN reeval_status TEXT",
    # Phase 5.5-F (docs/ROADMAP.md): the three factors behind the threshold-matched fitness, now
    # that F'(q) = f_recall(q) * far_penalty(far_real) rather than recall alone.
    #
    # Stored as three columns, not just the product, because the product alone cannot distinguish
    # three failures that need three different fixes: `f_recall == 0` (found nothing -- a
    # capability problem), `far_penalty == 0` (found things but fires on real transit-free noise
    # -- a reliability problem), and `far_real == 1.0` with every real_far row crashed (cannot
    # even execute on inverted real flux -- a robustness problem). Candidate 245 was promoted
    # precisely because only the recall half of this was ever visible to selection.
    #
    # `far_real` is the fraction of the candidate's real_far rows (K DEV stars x 2
    # signal-destroying realizations) that clear its OWN control-derived tau, with CRASHED rows
    # counted as alarms in both numerator and denominator. NULL for every legacy row, for runs
    # with funnel_config.real_far_enabled off, and for any candidate whose real_far sub-pass never
    # produced rows.
    "ALTER TABLE candidate_metrics ADD COLUMN f_recall REAL",
    "ALTER TABLE candidate_metrics ADD COLUMN far_real REAL",
    "ALTER TABLE candidate_metrics ADD COLUMN far_penalty REAL",
    # Mirrored onto the archive row so the digest/prompt layer and `analyze-run` can render the
    # breakdown without re-joining candidate_metrics for every entry (and so baseline/reference
    # entries, which have no candidate row at all, can still carry theirs).
    "ALTER TABLE archive ADD COLUMN f_recall REAL",
    "ALTER TABLE archive ADD COLUMN far_real REAL",
    "ALTER TABLE archive ADD COLUMN far_penalty REAL",
    # Phase 5.5-B (docs/ROADMAP.md): the pre-promotion real-data sanity gate
    # (evaluation/promotion_gate.py) result, recorded on whichever `promotion_attempts` row
    # belongs to the Holm-accepted challenger the gate actually evaluated -- every other
    # challenger's row in the same generation keeps all six of these NULL, meaning "the gate never
    # evaluated this row", not "ran and passed trivially". `gate_ran=0` (with `gate_passed` NULL)
    # means the gate was enabled but produced an infra/inconclusive result (MAST outage, timeout,
    # too few stars, or a validation hiccup that degraded to baseline-only reporting) -- promotion
    # was allowed to proceed regardless (fail-open on infra, per check_promotion_candidate's
    # docstring); `gate_infra_error` carries the reason. `gate_ran=1, gate_passed=0` means a real,
    # scoreable VALIDATION-split result exceeded `FunnelConfig.real_far_cap` and the promotion was
    # actually vetoed.
    "ALTER TABLE promotion_attempts ADD COLUMN gate_ran INTEGER",
    "ALTER TABLE promotion_attempts ADD COLUMN gate_passed INTEGER",
    "ALTER TABLE promotion_attempts ADD COLUMN gate_inverted_far REAL",
    "ALTER TABLE promotion_attempts ADD COLUMN gate_inverted_scrambled_far REAL",
    "ALTER TABLE promotion_attempts ADD COLUMN gate_wall_clock_seconds REAL",
    "ALTER TABLE promotion_attempts ADD COLUMN gate_infra_error TEXT",
    # Direct recovery-rate-by-gap-affectedness comparison (evolution/gap_recall_impact.py follow-
    # up to PR #112/#114): the existing recall_baseline/recall_excluded/delta columns only let a
    # reader INFER whether gap-affected items are disproportionately missed, by reasoning through
    # the delta's sign/algebra. These columns add the DIRECT statistic -- recovery rate computed
    # separately on the gap-affected vs. unaffected item groups, plus a star-resampled bootstrap
    # significance test of the difference (NOT a per-row Fisher's exact test: rows from the same
    # star are correlated, not independent trials -- see
    # gap_recall_impact.py::bootstrap_recovery_rate_difference's docstring for why star-resampling,
    # mirroring statistics.py::paired_bootstrap_delta's own resampling design, is the correct
    # approach here). All nullable: some detector/tier/seed combinations legitimately have
    # n_affected == 0 (e.g. the "easy" tier rarely overlaps a gap), in which case
    # recovery_rate_affected/rate_difference/significant are NULL rather than a divide-by-zero.
    # `significant` stores SQLite's 0/1/NULL in place of a native bool: 1 means the bootstrap CI
    # excludes 0, 0 means it does not, NULL means the CI itself is undefined (e.g. fewer than 2
    # unique stars in one of the two groups).
    "ALTER TABLE gap_recall_impact_checks ADD COLUMN n_affected INTEGER",
    "ALTER TABLE gap_recall_impact_checks ADD COLUMN n_unaffected INTEGER",
    "ALTER TABLE gap_recall_impact_checks ADD COLUMN n_recovered_affected INTEGER",
    "ALTER TABLE gap_recall_impact_checks ADD COLUMN n_recovered_unaffected INTEGER",
    "ALTER TABLE gap_recall_impact_checks ADD COLUMN recovery_rate_affected REAL",
    "ALTER TABLE gap_recall_impact_checks ADD COLUMN recovery_rate_unaffected REAL",
    "ALTER TABLE gap_recall_impact_checks ADD COLUMN rate_difference REAL",
    "ALTER TABLE gap_recall_impact_checks ADD COLUMN rate_difference_ci_low REAL",
    "ALTER TABLE gap_recall_impact_checks ADD COLUMN rate_difference_ci_high REAL",
    "ALTER TABLE gap_recall_impact_checks ADD COLUMN significant INTEGER",
    # Roadmap 6.0.8 (duty-cycle/fractional transit-coverage model): `recall_downweighted_ci_low/
    # high` -- the star-resampled bootstrap CI for `recall_downweighted`
    # (`gap_recall_impact.py::bootstrap_weighted_recall_ci`), which previously had no CI at all.
    # `mean_coverage_fraction`/`n_rows_coverage_measured` -- the NEW fine-grained coverage measure
    # (`quality_gaps.py::compute_transit_coverage`'s `mean_coverage_fraction`, averaged over rows
    # with a measurable entry), a DIFFERENT, more granular quantity from `min_fraction_to_exclude`'s
    # retained gap-touching fraction above -- see `gap_recall_impact.py`'s module docstring for why
    # the two must never be conflated. No column is renamed or dropped: `min_fraction_to_exclude`
    # keeps its name and (under 6.0.8's retained-gap-touching-fraction definition) its meaning
    # unchanged; SQLite can't cleanly drop a NOT NULL column and live Railway `evolve.db` has real
    # rows. Pre-6.0.8 rows simply read NULL for these three new columns -- not comparable to a
    # 6.0.8-or-later row (different weight basis for `recall_downweighted_ci_low/high`, no coverage
    # measure computed at all for the older rows), no backfill attempted.
    "ALTER TABLE gap_recall_impact_checks ADD COLUMN recall_downweighted_ci_low REAL",
    "ALTER TABLE gap_recall_impact_checks ADD COLUMN recall_downweighted_ci_high REAL",
    "ALTER TABLE gap_recall_impact_checks ADD COLUMN mean_coverage_fraction REAL",
    "ALTER TABLE gap_recall_impact_checks ADD COLUMN n_rows_coverage_measured INTEGER",
]

# evaluation_events' natural identity is (candidate_id, stage, tic_id, case_label, seed) -- one row
# per (star, case, seed) work item a candidate's funnel evaluates. By construction (the run
# advisory lock guarantees no concurrent duplicate attempt, and _run_stage's resume path filters
# already-recorded keys out of its work list before dispatch -- see funnel.py) a second insert for
# the same key should never happen; this unique index + insert_evaluation_event's INSERT OR IGNORE
# is defense-in-depth against a future bug reintroducing a double-write, not load-bearing for
# resume correctness itself. Applied as a guarded migration (dedup pass first, in case some DB
# somewhere already has a duplicate key from before this index existed) rather than a bare
# `_SCHEMA` statement, because `_SCHEMA`'s executescript is NOT wrapped in the try/except that
# guards `_MIGRATIONS` below -- an un-guarded CREATE UNIQUE INDEX would hard-fail init_schema (and
# every future `evolve` invocation) on any DB with even one pre-existing duplicate.
_DEDUP_INDEX_MIGRATIONS = [
    "DELETE FROM evaluation_events WHERE rowid NOT IN "
    "(SELECT MIN(rowid) FROM evaluation_events "
    " GROUP BY candidate_id, stage, tic_id, case_label, seed)",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_evaluation_events_dedup_key "
    "ON evaluation_events (candidate_id, stage, tic_id, case_label, seed)",
    "CREATE INDEX IF NOT EXISTS idx_evaluation_events_candidate_stage "
    "ON evaluation_events (candidate_id, stage)",
]

# `archive.scope_key` used to be `f"{manifest_hash}:{funnel_config_hash}"` -- it omitted `seed`,
# even though the behavioral-signature "universe" candidates are clustered/compared over
# (fitness.py::item_universe_from_rows) is itself seed-derived: stage3 injection realizations are
# `seed + 1000*i` (funnel.py::run_funnel). Two `evolve` runs launched with different `--seed`
# (same manifest+funnel config) were therefore pooled into one archive scope despite having
# computed signatures over different, non-comparable item universes -- an apples-to-oranges
# comparison that could corrupt novelty detection, cluster membership, and parent sampling. Fixed
# by folding `seed` into the key everywhere it's constructed (loop.py, cli/main.py,
# selection_simulation.py, pilot_criteria.py, replay.py), matching the convention
# get_resumable_champion already used. This is a one-time DATA rewrite (not just a new column), so
# it follows the `_DEDUP_INDEX_MIGRATIONS` pattern -- guarded by the existence of a new index
# rather than living in the unconditionally-reapplied `_MIGRATIONS` list above, since an UPDATE
# touching every archive row must run exactly once, not on every init_schema() call.
#
# `archive.run_id` (set at insertion time, independent of `candidate_id`) resolves each row's
# seed directly via `runs.seed` -- no need to go through `candidate_id`. Rows whose `run_id` isn't
# present in `runs` (e.g. `run_reference_benchmark`'s synthetic `run_id = "reference-benchmark"`)
# can't be resolved from stored data. For those: a 'baseline'/'reference' row is left COMPLETELY
# UNTOUCHED (old scope_key, original status) rather than evicted -- archive.py's own docstring
# states the baseline cluster must never be evicted ("so parent sampling always has a floor to
# fall back to"), and flipping one to 'evicted' would both violate that invariant and misrepresent
# *why* it left the live pool (ordinary fitness-pressure churn vs. an irreconcilable migration
# artifact). Left alone, it simply becomes inert under a scope_key no future Archive instance will
# ever construct again -- Archive.seed_baseline is already idempotent per-scope (first insert
# wins), so the next real invocation against that manifest+funnel+seed correctly reseeds a fresh
# baseline/reference entry under the new 3-part key. Any other unresolvable row (no invariant
# protects it) is evicted as usual.
_ARCHIVE_SCOPE_KEY_SEED_MIGRATIONS = [
    # `NOT LIKE '%:%:%'` = exactly one colon = still the old 2-part format (safe: manifest_hash/
    # funnel_config_hash are pure lowercase sha256 hex digests, structurally incapable of
    # containing a colon, per loop.py::_hash_manifest/_hash_funnel_config) -- guards against
    # double-applying if this migration is ever re-triggered. The trailing `IS NOT NULL` guard is
    # defensive: `runs.seed` is nullable in the schema and SQLite's `||` propagates NULL, which
    # would otherwise silently corrupt a matched row's scope_key to NULL; no current insert_run
    # caller ever passes a NULL seed, but this makes that failure mode structurally impossible.
    "UPDATE archive "
    "SET scope_key = scope_key || ':' || (SELECT seed FROM runs WHERE runs.run_id = archive.run_id) "
    "WHERE scope_key NOT LIKE '%:%:%' "
    "AND run_id IN (SELECT run_id FROM runs) "
    "AND (SELECT seed FROM runs WHERE runs.run_id = archive.run_id) IS NOT NULL",
    "UPDATE archive "
    "SET status = 'evicted', evicted_at = datetime('now') "
    "WHERE scope_key NOT LIKE '%:%:%' "
    "AND run_id NOT IN (SELECT run_id FROM runs) "
    "AND status NOT IN ('baseline', 'reference')",
    "CREATE INDEX IF NOT EXISTS idx_archive_scope_key ON archive (scope_key)",
]


# Phase 5.5 (docs/ROADMAP.md): the promotion-gate-verified champion, as distinct from
# `archive.py::Archive.best()` (plain fitness-argmax over sampleable archive rows, which ignores
# `promotion_attempts` entirely -- correct and intentional for PARENT SAMPLING, where exploring
# from the fittest-known cluster regardless of promotion outcome is a reasonable choice, but wrong
# for any real-data validation/reporting entry point that means to check "the champion" in the
# sense a human or a downstream report would mean it). Found live: a candidate whose promotion
# attempt was explicitly rejected (`promotion_attempts.promoted=0`,
# `fpr_regression_flagged=1`) still had the highest archive fitness, so every real-data
# validation entry point that resolved "the champion" via `Archive.best()` was silently
# validating a candidate the promotion gate had rejected, not the actual champion.
#
# `evaluation/holdout.py::select_entrant` is a DELIBERATE, DOCUMENTED EXCEPTION -- do not
# "fix" it to use this resolution. `docs/ENDPOINT.md`'s preregistered entrant-selection rule is
# explicitly "the highest-F(q) active archive representative ... whether or not it was ever
# Tier-2 promoted" -- that IS `Archive(...).best()`, by design, for the sealed holdout
# comparison, and changing it after the fact would violate the preregistration itself.
def resolve_champion_candidate_id_readonly(
    conn: sqlite3.Connection, manifest_hash: str, seed: int, funnel_config_hash: str
) -> int | None:
    """Read-only core of `EvolutionStore.get_resumable_champion`, usable against ANY sqlite3
    connection -- not just this store's own locked write connection -- for callers that
    deliberately avoid opening a write-capable `EvolutionStore` against a possibly-live
    `evolve.db` (see `evolution/run_health.py`'s `_total_cost_usd` docstring for why). Returns
    the most recent non-null `generations.champion_candidate_id` recorded under this exact
    (manifest_hash, seed, funnel_config_hash) identity, or `None` if no candidate has ever been
    promoted under it (the champion is still the baseline) -- same convention as
    `get_resumable_champion`."""
    rows = conn.execute(
        "SELECT g.champion_candidate_id "
        "FROM generations g "
        "JOIN runs r ON g.run_id = r.run_id "
        "WHERE r.manifest_hash = ? AND r.seed = ? AND r.funnel_config_hash = ? "
        "ORDER BY g.id ASC",
        (manifest_hash, seed, funnel_config_hash),
    ).fetchall()
    last_candidate_id: int | None = None
    for row in rows:
        if row["champion_candidate_id"] is not None:
            last_candidate_id = row["champion_candidate_id"]
    return last_candidate_id


@dataclass
class VerifiedChampion:
    """The promotion-gate-verified champion for one archive scope, in the (candidate_id,
    source_code, is_baseline) shape a real-data validation entry point needs to either sandbox
    the champion's own source or degrade to the trusted baseline. `is_baseline=True` means no
    candidate has EVER been promoted under this exact scope identity -- the promotion-gate
    analogue of `ArchiveEntry.is_baseline`, NOT "the fittest archive cluster happens to be the
    baseline" (which is what `Archive.best().is_baseline` means, and why that method must not be
    reused for this -- see the module-level note above `resolve_champion_candidate_id_readonly`)."""

    candidate_id: int | None
    source_code: str | None
    is_baseline: bool


def resolve_verified_champion(store: EvolutionStore, scope_key: str, seed: int) -> VerifiedChampion:
    """Shared resolve-and-handle-None helper for the real-data validation entry points that need
    the promotion-gate-verified champion (evaluation/real_planet_recall.py,
    evaluation/reliability_check.py) -- never `Archive.best()`. `manifest_hash`/
    `funnel_config_hash` are parsed off `scope_key`'s own leading two segments; `seed` is taken
    from the caller's own parameter, not `scope_key`'s trailing segment, matching the existing
    `cli/main.py::to_scope_key.split(":", 2)` convention (a caller-synthesized scope_key's
    trailing segment is not guaranteed to be the literal seed)."""
    manifest_hash, funnel_config_hash, _ = scope_key.split(":", 2)
    resumed = store.get_resumable_champion(manifest_hash, seed, funnel_config_hash)
    if resumed is None:
        return VerifiedChampion(candidate_id=None, source_code=None, is_baseline=True)
    return VerifiedChampion(
        candidate_id=resumed["candidate_id"],
        source_code=resumed["source_code"],
        is_baseline=False,
    )


class EvolutionStore:
    """Thin sqlite3 wrapper for candidate lineage, per-stage metrics, LLM call cost/token
    accounting, and (Milestone 4) run/generation/promotion-attempt records for dashboard
    consumption. Deliberately does NOT include dataset/star/injection state -- that stays in the
    existing JSON dataset manifest + cache. Read queries shaped for dashboard rendering (joins,
    DataFrames) belong in `dashboard/queries.py`'s own read-only connection, not here -- this
    class's own read methods serve the evolution loop itself (prompt-building, budget checks).

    Thread-safe: `evolve` runs `population` candidates concurrently within a generation (see
    evolution/loop.py), and sqlite3 connections are not safe for concurrent use across threads by
    default. Opened with `check_same_thread=False` plus WAL mode, and every public method holds
    an internal lock for its full read-modify-write -- a single writer at a time, but callable
    from any thread."""

    # See __init__'s periodic-checkpoint comment. 50 evaluation events is a few seconds to low
    # tens-of-seconds of wall clock at typical per-star timeouts -- frequent enough that the WAL
    # never gets far from empty, cheap enough (PASSIVE, on an already-small WAL) to not matter.
    _CHECKPOINT_EVERY_N_WRITES = 50

    # See `_reopen_connection_locked`'s docstring: how long a single write is allowed to block
    # before this store gives up on the current connection and opens a fresh one.
    _WRITE_TIMEOUT_SECONDS = 15.0

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = self._open_connection()
        # Periodic in-run checkpoint (2026-08-23, part 2 of the WAL investigation): the startup
        # TRUNCATE above only ever runs once, at process open -- it cleans up whatever a PRIOR
        # instance left behind, but does nothing for a long-lived `evolve` process's own WAL,
        # which otherwise grows unboundedly for the entire run (nothing else ever checkpoints it).
        # A live run stalled again tonight with the exact same signature PR #28 diagnosed --
        # sandbox subprocesses spawning fine, zero new `evaluation_events` rows landing for 5+
        # hours -- despite starting AFTER #28's startup fix, proving the startup-only checkpoint
        # doesn't prevent the WAL from reaching the same bad state mid-run. `insert_evaluation_event`
        # (this store's highest-frequency write by two orders of magnitude) now triggers a PASSIVE
        # checkpoint every `_CHECKPOINT_EVERY_N_WRITES` calls. TRUNCATE (not PASSIVE): a PASSIVE
        # checkpoint merges WAL frames into the main db file but leaves the WAL file's ON-DISK SIZE
        # at its high-water mark forever (SQLite reuses the space internally, it just never shrinks
        # the file) -- useless for keeping the file itself small, which is what the failure mode
        # this is guarding against is keyed on. TRUNCATE actually shrinks the file back down. Like
        # PASSIVE, it never blocks waiting on readers/writers -- it does as much as it safely can
        # right now (a still-open reader snapshot just means a partial, non-erroring checkpoint,
        # same as the readers already routinely opened/closed by dashboard/queries.py) and returns,
        # so this can't reintroduce the kind of indefinite hang it exists to prevent.
        self._writes_since_checkpoint = 0

    def _open_connection(self) -> sqlite3.Connection:
        """Open (or re-open) the store's connection with its standard pragmas, including the
        self-healing startup checkpoint. Shared by `__init__` and `_reopen_connection_locked` --
        a reopen after a wedge deserves exactly the same fresh-start treatment as a cold process
        start, for the same reason (see the checkpoint's own comment below)."""
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        # busy_timeout before the checkpoint below, so the checkpoint itself gets the same
        # retry-instead-of-immediate-fail behavior against any transient contention.
        conn.execute("PRAGMA busy_timeout = 30000")
        # Self-healing startup checkpoint (2026-08-23): the only way to stop `evolve` today is a
        # hard kill (Windows TerminateProcess via Stop-Process -Force or equivalent) -- that gives
        # zero chance for any in-process cleanup to run; no signal handler can intercept it, so a
        # graceful-shutdown handler would not have prevented what this fixes. Live investigation
        # traced a stalled `evolve --resume` to exactly this: several ungraceful kills across one
        # session left the WAL bloated and never checkpointed, and the live writer connection
        # could no longer commit (a checkpoint attempt against it failed with "disk I/O error" --
        # Windows' signature for file-lock contention -- while a fresh connection opened right
        # after killing that process succeeded instantly and truncated cleanly). TRUNCATE mode
        # merges the WAL back into the main file and shrinks it to empty on every open, regardless
        # of how the previous instance of this process died -- every restart now converges to a
        # known-clean state instead of compounding whatever the last one left behind. Deliberately
        # NOT wrapped in try/except: this is meant to turn what was previously a silent multi-hour
        # in-flight hang into, worst case, an immediate and legible startup failure instead.
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return conn

    def _reopen_connection_locked(self) -> None:
        """Abandon `self._conn` and replace it with a fresh one. Caller must already hold
        `self._lock`.

        Live investigation (2026-08-23, part 3): a run restarted minutes after the periodic
        in-run checkpoint above landed stalled again with the identical signature -- sandbox
        subprocesses spawning and completing continuously, zero new `evaluation_events` rows for
        6+ minutes -- which rules out WAL bloat as the cause here (a connection this young can't
        have grown a checkpoint-defeating WAL). Direct A/B proof while the stalled process was
        still live: a brand new `sqlite3.connect()` against the exact same `evolve.db` path wrote
        and committed in 6ms, while the running process's own long-lived connection had not
        committed anything in minutes despite continuous sandbox throughput on other threads.
        That rules out the file/OS lock being the blocker (a fresh handle bypasses it trivially)
        and points at the live connection itself getting wedged -- consistent with the "disk I/O
        error on the live connection, instant success on a fresh one" pattern PR #28 already
        documented once, just triggered here without needing hours of WAL growth first, so a
        periodic checkpoint on the SAME wedged connection can't help (the checkpoint call is
        queued behind the exact same stuck lock as every other write).

        `insert_evaluation_event` bounds its write with a daemon thread + `join(timeout)` -- same
        shape as `_PreparedStarCache.get_or_prepare`'s MAST-download bound and
        `sandbox/runner.py`'s process timeout, both already trusted for exactly this "no
        caller-side timeout exists on the underlying blocking call" situation. On timeout, this
        method replaces `self._conn` wholesale rather than trying to recover the wedged one --
        sqlite3 gives no API to abort an in-flight native call, so the stuck thread is abandoned
        (daemon, dies with the process) and left to finish or not on its own; nothing else ever
        touches that old connection object again once this method returns."""
        try:
            self._conn.close()
        except Exception:  # noqa: BLE001 -- best-effort; a wedged connection may not close cleanly
            pass
        self._conn = self._open_connection()
        self._writes_since_checkpoint = 0

    def _execute_commit_bounded_locked(self, sql: str, params: tuple) -> bool:
        """Run one `execute` + `commit` against `self._conn`, bounded by `_WRITE_TIMEOUT_SECONDS`.
        Caller must already hold `self._lock`. Returns True on success; False on timeout (the
        underlying call is still blocked with no way to abort it -- see
        `_reopen_connection_locked`'s docstring -- so the daemon thread is simply abandoned to
        finish or not on its own). A non-timeout exception (a real sqlite error, not a hang) is
        re-raised on the caller's thread immediately, same as if the call had been made inline."""
        outcome: dict[str, object] = {}

        def _write() -> None:
            try:
                self._conn.execute(sql, params)
                self._conn.commit()
                outcome["ok"] = True
            except Exception as exc:  # noqa: BLE001 -- re-raised on the caller's thread below
                outcome["error"] = exc

        thread = threading.Thread(target=_write, daemon=True)
        thread.start()
        thread.join(timeout=self._WRITE_TIMEOUT_SECONDS)
        if thread.is_alive():
            return False
        if "error" in outcome:
            raise outcome["error"]
        return True

    def init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(_SCHEMA)
            for migration in _MIGRATIONS:
                try:
                    self._conn.execute(migration)
                except sqlite3.OperationalError:
                    pass  # column already exists (DB predates this migration, or already migrated)
            index_exists = self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'index' "
                "AND name = 'idx_evaluation_events_dedup_key'"
            ).fetchone()
            if not index_exists:
                # The DELETE dedup pass is only meaningful (and only cheap) the first time this
                # index is created -- once it exists, INSERT OR IGNORE + the index itself prevent
                # any new duplicates, so re-scanning the whole table on every future init_schema()
                # call (i.e. every `evolve`/`benchmark`/`replay` invocation, for the life of the DB)
                # would be pure wasted I/O for no benefit.
                for migration in _DEDUP_INDEX_MIGRATIONS:
                    try:
                        self._conn.execute(migration)
                    except sqlite3.OperationalError:
                        pass  # index/dedup already applied
            scope_key_index_exists = self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'index' "
                "AND name = 'idx_archive_scope_key'"
            ).fetchone()
            if not scope_key_index_exists:
                # One-time rewrite of old-format (manifest_hash:funnel_config_hash) scope_key
                # values to the new (manifest_hash:funnel_config_hash:seed) format -- see
                # _ARCHIVE_SCOPE_KEY_SEED_MIGRATIONS' comment. Only meaningful the first time this
                # index is created; every producer writes 3-part keys from here on, so re-scanning
                # the whole table on every future init_schema() call would be pure wasted I/O.
                for migration in _ARCHIVE_SCOPE_KEY_SEED_MIGRATIONS:
                    try:
                        self._conn.execute(migration)
                    except sqlite3.OperationalError:
                        pass  # already applied, or index already exists
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _append_state_event_locked(
        self,
        run_id: str | None,
        entity_type: str,
        entity_id: str,
        generation: int | None,
        from_state: CandidateState | str | None,
        to_state: CandidateState | str,
        stage: str | None,
        payload: dict | None = None,
    ) -> None:
        """Append one row to `state_events`. Caller MUST already hold `self._lock` and be inside
        the same transaction as the write this event describes -- this method does not commit.
        `from_state`/`to_state` accept a raw string for non-candidate entities (generation,
        promotion), which have no formal CandidateState transition table."""
        self._conn.execute(
            "INSERT INTO state_events "
            "(run_id, entity_type, entity_id, generation, from_state, to_state, stage, payload_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                entity_type,
                entity_id,
                generation,
                from_state.value if isinstance(from_state, CandidateState) else from_state,
                to_state.value if isinstance(to_state, CandidateState) else to_state,
                stage,
                json.dumps(payload) if payload is not None else None,
                datetime.now().isoformat(),
            ),
        )

    def insert_candidate(
        self,
        generation: int,
        parent_id: int | None,
        hypothesis: str | None,
        source_code: str | None,
        status: str,
        raw_response_text: str | None = None,
        run_id: str | None = None,
        inspiration_ids: list[int] | None = None,
        slot: int | None = None,
        approach_axis: str | None = None,
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO candidates (generation, parent_id, hypothesis, source_code, status, created_at, raw_response_text, run_id, "
                " inspiration_ids, slot, approach_axis) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    generation,
                    parent_id,
                    hypothesis,
                    source_code,
                    status,
                    datetime.now().isoformat(),
                    raw_response_text,
                    run_id,
                    json.dumps(inspiration_ids) if inspiration_ids else None,
                    slot,
                    approach_axis,
                ),
            )
            candidate_id = int(cur.lastrowid)
            try:
                to_state, stage = derive_state_from_status(status)
            except ValueError:
                pass  # unrecognized status (e.g. a test fixture value) -- no state_events row
            else:
                self._append_state_event_locked(
                    run_id, "candidate", str(candidate_id), generation, None, to_state, stage
                )
            self._conn.commit()
            return candidate_id

    def update_candidate_status(self, candidate_id: int, status: str) -> None:
        with self._lock:
            row = self._conn.execute(
                "SELECT status, generation, run_id FROM candidates WHERE id = ?", (candidate_id,)
            ).fetchone()
            self._conn.execute(
                "UPDATE candidates SET status = ? WHERE id = ?", (status, candidate_id)
            )
            if row is not None:
                old_status, generation, run_id = row
                try:
                    from_state, _ = derive_state_from_status(old_status)
                    to_state, stage = derive_state_from_status(status)
                except ValueError:
                    pass  # unrecognized status on either side -- no state_events row
                else:
                    assert_valid_transition(from_state, to_state)
                    self._append_state_event_locked(
                        run_id,
                        "candidate",
                        str(candidate_id),
                        generation,
                        from_state,
                        to_state,
                        stage,
                    )
            self._conn.commit()

    def insert_metrics(
        self,
        candidate_id: int,
        stage: str,
        recall_by_case: dict | None,
        recall_score: float | None,
        runtime_seconds: float,
        n_evaluations: int,
        error: str | None = None,
        stage3_raw_rows: list[dict] | None = None,
        stdout: str | None = None,
        stderr: str | None = None,
        property_violations: list[str] | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO candidate_metrics "
                "(candidate_id, stage, recall_by_case, recall_score, runtime_seconds, n_evaluations, error, created_at, "
                " stage3_raw_rows, stdout, stderr, property_violations) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    candidate_id,
                    stage,
                    json.dumps(recall_by_case) if recall_by_case is not None else None,
                    recall_score,
                    runtime_seconds,
                    n_evaluations,
                    error,
                    datetime.now().isoformat(),
                    json.dumps(stage3_raw_rows) if stage3_raw_rows is not None else None,
                    stdout,
                    stderr,
                    json.dumps(property_violations) if property_violations is not None else None,
                ),
            )
            self._conn.commit()

    def insert_llm_call(
        self,
        candidate_id: int | None,
        generation: int,
        model: str,
        input_tokens: int,
        output_tokens: int,
        estimated_cost_usd: float,
        run_id: str | None = None,
        cache_creation_input_tokens: int | None = None,
        cache_read_input_tokens: int | None = None,
        prompt_text: str | None = None,
        response_text: str | None = None,
        duration_seconds: float | None = None,
    ) -> None:
        """`duration_seconds`: wall clock around the provider's generate() call, which loop.py
        already measures for its own log line. Trailing and optional so every existing call site
        (and every test) keeps working unchanged; NULL when not supplied. Instrumentation only --
        no read path consumes it yet, see the migration's comment."""
        with self._lock:
            self._conn.execute(
                "INSERT INTO llm_calls "
                "(candidate_id, generation, model, input_tokens, output_tokens, estimated_cost_usd, created_at, run_id, "
                " cache_creation_input_tokens, cache_read_input_tokens, prompt_text, response_text, duration_seconds) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    candidate_id,
                    generation,
                    model,
                    input_tokens,
                    output_tokens,
                    estimated_cost_usd,
                    datetime.now().isoformat(),
                    run_id,
                    cache_creation_input_tokens,
                    cache_read_input_tokens,
                    prompt_text,
                    response_text,
                    duration_seconds,
                ),
            )
            self._conn.commit()

    def insert_run(
        self,
        run_id: str,
        started_at: str,
        generations_requested: int,
        population: int,
        model: str,
        dataset_name: str,
        seed: int,
        manifest_hash: str | None = None,
        funnel_config_hash: str | None = None,
        selection_config_hash: str | None = None,
        prompting_config_hash: str | None = None,
        property_check_config_hash: str | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO runs "
                "(run_id, started_at, generations_requested, population, model, dataset_name, seed, "
                " manifest_hash, funnel_config_hash, selection_config_hash, prompting_config_hash, "
                " property_check_config_hash) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    started_at,
                    generations_requested,
                    population,
                    model,
                    dataset_name,
                    seed,
                    manifest_hash,
                    funnel_config_hash,
                    selection_config_hash,
                    prompting_config_hash,
                    property_check_config_hash,
                ),
            )
            self._conn.commit()

    def finish_run(
        self,
        run_id: str,
        finished_at: str,
        generations_run: int,
        total_cost_usd: float,
        total_llm_calls: int,
        stop_reason: str,
        final_champion_recall_score: float | None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE runs SET finished_at = ?, generations_run = ?, total_cost_usd = ?, total_llm_calls = ?, "
                "stop_reason = ?, final_champion_recall_score = ? WHERE run_id = ?",
                (
                    finished_at,
                    generations_run,
                    total_cost_usd,
                    total_llm_calls,
                    stop_reason,
                    final_champion_recall_score,
                    run_id,
                ),
            )
            self._conn.commit()

    def insert_generation(
        self,
        run_id: str,
        generation: int,
        champion_candidate_id: int | None,
        champion_recall_score: float | None,
        champion_pauc: float | None,
        promoted: bool,
        candidates_tried: int,
        champion_raw_rows: list[dict] | None,
        champion_dev_score: float | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO generations "
                "(run_id, generation, champion_candidate_id, champion_recall_score, champion_pauc, promoted, "
                " candidates_tried, champion_raw_rows, champion_dev_score, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    generation,
                    champion_candidate_id,
                    champion_recall_score,
                    champion_pauc,
                    int(promoted),
                    candidates_tried,
                    json.dumps(champion_raw_rows) if champion_raw_rows is not None else None,
                    champion_dev_score,
                    datetime.now().isoformat(),
                ),
            )
            self._append_state_event_locked(
                run_id,
                "generation",
                str(generation),
                generation,
                None,
                "promoted" if promoted else "not_promoted",
                None,
                payload={
                    "champion_candidate_id": champion_candidate_id,
                    "promoted": promoted,
                    "candidates_tried": candidates_tried,
                },
            )
            self._conn.commit()

    def insert_promotion_attempt(
        self,
        run_id: str,
        generation: int,
        candidate_id: int | None,
        champion_candidate_id_before: int | None,
        candidate_score: float | None,
        champion_score_before: float | None,
        margin: float | None,
        margin_required: float | None,
        margin_met: bool,
        significant: bool | None,
        p_value: float | None,
        n_discordant: int | None,
        promoted: bool,
        p_value_adjusted: float | None = None,
        test_kind: str | None = None,
        pauc: float | None = None,
        champion_pauc_before: float | None = None,
        pauc_regression_flagged: bool | None = None,
        gate_ran: bool | None = None,
        gate_passed: bool | None = None,
        gate_inverted_far: float | None = None,
        gate_inverted_scrambled_far: float | None = None,
        gate_wall_clock_seconds: float | None = None,
        gate_infra_error: str | None = None,
    ) -> None:
        """`gate_*` params (Phase 5.5-B): the pre-promotion reliability-gate outcome, if any --
        the caller (loop.py) passes these only for the row belonging to whichever candidate the
        gate actually evaluated (the Holm-accepted challenger, win or lose the gate itself); every
        other challenger's row this generation gets all six as None/NULL, meaning "not evaluated",
        not "passed trivially". See the `_MIGRATIONS` comment above these columns' `ALTER TABLE`
        statements for the full None-vs-0-vs-1 semantics."""
        with self._lock:
            self._conn.execute(
                "INSERT INTO promotion_attempts "
                "(run_id, generation, candidate_id, champion_candidate_id_before, candidate_score, champion_score_before, "
                " margin, margin_required, margin_met, significant, p_value, n_discordant, promoted, created_at, "
                " p_value_adjusted, test_kind, pauc, champion_pauc_before, pauc_regression_flagged, "
                " gate_ran, gate_passed, gate_inverted_far, gate_inverted_scrambled_far, "
                " gate_wall_clock_seconds, gate_infra_error) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    generation,
                    candidate_id,
                    champion_candidate_id_before,
                    candidate_score,
                    champion_score_before,
                    margin,
                    margin_required,
                    int(margin_met),
                    None if significant is None else int(significant),
                    p_value,
                    n_discordant,
                    int(promoted),
                    datetime.now().isoformat(),
                    p_value_adjusted,
                    test_kind,
                    pauc,
                    champion_pauc_before,
                    None if pauc_regression_flagged is None else int(pauc_regression_flagged),
                    None if gate_ran is None else int(gate_ran),
                    None if gate_passed is None else int(gate_passed),
                    gate_inverted_far,
                    gate_inverted_scrambled_far,
                    gate_wall_clock_seconds,
                    gate_infra_error,
                ),
            )
            self._append_state_event_locked(
                run_id,
                "promotion",
                str(candidate_id) if candidate_id is not None else f"gen{generation}",
                generation,
                None,
                "promoted" if promoted else "not_promoted",
                None,
                payload={
                    "candidate_id": candidate_id,
                    "margin": margin,
                    "margin_met": margin_met,
                    "significant": significant,
                    "p_value": p_value,
                },
            )
            self._conn.commit()

    def insert_evaluation_event(
        self,
        run_id: str,
        generation: int,
        candidate_id: int,
        tic_id: str,
        case_label: str,
        seed: int,
        stage: str,
        status: str | None,
        score: float | None,
        elapsed_seconds: float,
        injected_rp_rs: float | None = None,
        true_period_days: float | None = None,
        recovered_period_days: float | None = None,
        inclination_deg: float | None = None,
        a_rs: float | None = None,
        duration_days: float | None = None,
        star_noise_ppm: float | None = None,
    ) -> None:
        """INSERT OR IGNORE: see the `_DEDUP_INDEX_MIGRATIONS` comment -- a second insert for the
        same (candidate_id, stage, tic_id, case_label, seed) should never happen by construction,
        this is defense-in-depth, not load-bearing.

        Bounded by `_WRITE_TIMEOUT_SECONDS` per attempt, with one retry against a freshly-opened
        connection if the first attempt's connection turns out to be wedged -- see
        `_reopen_connection_locked`'s docstring for the live evidence this is responding to. A
        second timeout in a row (a fresh connection failing too) means something deeper than a
        one-off wedge, so that one is allowed to raise and surface loudly rather than retry
        forever."""
        sql = (
            "INSERT OR IGNORE INTO evaluation_events "
            "(run_id, generation, candidate_id, tic_id, case_label, seed, stage, status, score, "
            " elapsed_seconds, created_at, injected_rp_rs, true_period_days, recovered_period_days, "
            " inclination_deg, a_rs, duration_days, star_noise_ppm) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        params = (
            run_id,
            generation,
            candidate_id,
            tic_id,
            case_label,
            seed,
            stage,
            status,
            score,
            elapsed_seconds,
            datetime.now().isoformat(),
            injected_rp_rs,
            true_period_days,
            recovered_period_days,
            inclination_deg,
            a_rs,
            duration_days,
            star_noise_ppm,
        )
        with self._lock:
            if not self._execute_commit_bounded_locked(sql, params):
                self._reopen_connection_locked()
                if not self._execute_commit_bounded_locked(sql, params):
                    raise TimeoutError(
                        "insert_evaluation_event: write timed out twice in a row "
                        f"(>{self._WRITE_TIMEOUT_SECONDS}s each), including against a freshly "
                        "reopened connection -- see _reopen_connection_locked's docstring"
                    )
            self._writes_since_checkpoint += 1
            if self._writes_since_checkpoint >= self._CHECKPOINT_EVERY_N_WRITES:
                self._writes_since_checkpoint = 0
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def prune_evaluation_events(self, keep_last_n_runs: int | None = None) -> None:
        """Defined-but-unwired retention seam for `evaluation_events` -- per explicit user
        decision, this data is retained permanently for now (standalone historical/educational
        value, not just an operational nice-to-have to bound), so nothing calls this yet: not
        `run_evolution()`, not the CLI, not a schedule. `keep_last_n_runs=None` is the only
        behavior exercised/tested in this PR (a no-op); any other value raises explicitly rather
        than silently no-op'ing in a way that could be mistaken for working retention. Future
        retention policy fills in the delete logic here without touching call sites, schema, or
        the dashboard."""
        if keep_last_n_runs is None:
            return
        raise NotImplementedError("evaluation_events retention policy is not implemented yet")

    def get_recent_candidates(self, n: int) -> list[dict]:
        """Test-only accessor; no production caller (its former caller,
        context.py::summarize_recent_candidates, was dead code and removed)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT c.id, c.generation, c.hypothesis, c.status, "
                "  (SELECT m.stage FROM candidate_metrics m WHERE m.candidate_id = c.id "
                "   ORDER BY m.id DESC LIMIT 1) AS last_stage, "
                "  (SELECT m.recall_score FROM candidate_metrics m WHERE m.candidate_id = c.id "
                "   ORDER BY m.id DESC LIMIT 1) AS last_recall_score "
                "FROM candidates c ORDER BY c.id DESC LIMIT ?",
                (n,),
            ).fetchall()
            return [dict(row) for row in rows]

    def total_cost_usd(self, run_id: str | None = None) -> float:
        """Scoped to `run_id` when given -- the DB is shared/persistent across every `evolve`
        invocation, so the unscoped total silently aggregates every past run/resume sharing this
        DB file. Omit run_id only for legacy/introspection queries across the whole DB."""
        with self._lock:
            if run_id is None:
                row = self._conn.execute(
                    "SELECT COALESCE(SUM(estimated_cost_usd), 0.0) AS total FROM llm_calls"
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COALESCE(SUM(estimated_cost_usd), 0.0) AS total FROM llm_calls "
                    "WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
            return float(row["total"])

    def total_llm_calls_this_generation(self, generation: int, run_id: str | None = None) -> int:
        """Scoped to `run_id` when given -- `max_llm_calls_per_generation` is a per-INVOCATION
        budget, but generation numbers restart at 1 every invocation while the DB itself is
        shared/persistent across invocations (dedup and lineage want that continuity). Without
        run_id scoping, a fresh `evolve` call would inherit generation-1's already-exhausted call
        count from any earlier invocation against the same DB file and refuse to make any new LLM
        calls at all -- omit run_id only for legacy/introspection queries across the whole DB."""
        with self._lock:
            if run_id is None:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS n FROM llm_calls WHERE generation = ?", (generation,)
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS n FROM llm_calls WHERE generation = ? AND run_id = ?",
                    (generation, run_id),
                ).fetchone()
            return int(row["n"])

    def total_llm_calls(self, run_id: str | None = None) -> int:
        """Scoped to `run_id` when given -- see `total_cost_usd` for why the unscoped default is
        legacy/introspection-only, not what a per-run summary should call."""
        with self._lock:
            if run_id is None:
                row = self._conn.execute("SELECT COUNT(*) AS n FROM llm_calls").fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS n FROM llm_calls WHERE run_id = ?", (run_id,)
                ).fetchone()
            return int(row["n"])

    def get_all_source_code(self) -> list[str]:
        """All non-null candidate source, across every generation/run sharing this DB file --
        used to seed duplicate-candidate detection so it also catches a repeat proposal against a
        prior run's history, not just the current process's in-memory state."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT source_code FROM candidates WHERE source_code IS NOT NULL"
            ).fetchall()
            return [row["source_code"] for row in rows]

    def insert_archive_entry(
        self,
        scope_key: str,
        cluster_signature: str,
        candidate_id: int | None,
        fitness: float | None,
        q: float,
        threshold: float | None,
        recall_weak: float | None,
        recall_moderate: float | None,
        source_len: int,
        status: str,
        generation: int | None,
        run_id: str | None,
        pauc: float | None = None,
        pauc_gated_vs_champion_pauc: float | None = None,
        pauc_gated: bool | None = None,
        recall_easy: float | None = None,
        # Phase 5.5-F: the factors behind `fitness` -- see the migration comment for why the
        # product alone is not enough. None whenever the real_far axis produced no rows.
        f_recall: float | None = None,
        far_real: float | None = None,
        far_penalty: float | None = None,
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO archive (scope_key, cluster_signature, candidate_id, fitness, q, threshold, "
                " recall_weak, recall_moderate, source_len, status, inserted_generation, run_id, created_at, "
                " pauc, pauc_gated_vs_champion_pauc, pauc_gated, recall_easy, "
                " f_recall, far_real, far_penalty) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    scope_key,
                    cluster_signature,
                    candidate_id,
                    fitness,
                    q,
                    threshold,
                    recall_weak,
                    recall_moderate,
                    source_len,
                    status,
                    generation,
                    run_id,
                    datetime.now().isoformat(),
                    pauc,
                    pauc_gated_vs_champion_pauc,
                    None if pauc_gated is None else int(pauc_gated),
                    recall_easy,
                    f_recall,
                    far_real,
                    far_penalty,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def update_archive_representative(
        self,
        archive_id: int,
        candidate_id: int,
        source_len: int,
        pauc: float | None = None,
        pauc_gated_vs_champion_pauc: float | None = None,
        pauc_gated: bool | None = None,
        signature: str | None = None,
        fitness: float | None = None,
        threshold: float | None = None,
        recall_weak: float | None = None,
        recall_moderate: float | None = None,
        recall_easy: float | None = None,
    ) -> None:
        """Same behavior, shorter program -- fitness/signature are identical by construction, so
        only the representative pointer and its length change. Builds a genuinely partial SET
        clause from what's supplied, independently along two axes (Phase 1.2 refinement of Phase
        0.2's already-correct guard -- see below):

        - `candidate_id`/`source_len` are always written.
        - `pauc` (the new representative's own pAUC(q), unconditional per Phase 1.2 -- every
          archived candidate has one now, not just challengers) is written whenever it is not
          None, REGARDLESS of whether the gate triple is present.
        - `pauc_gated_vs_champion_pauc`/`pauc_gated` (the gate triple) are written ONLY together,
          keyed on `pauc_gated is not None` -- this is Phase 0.2's original guard, UNCHANGED:
          matching `Archive.insert`'s in-memory guard exactly (see that method's docstring)
          rather than "all three of pauc/pauc_gated_vs_champion_pauc/pauc_gated are None" (the
          old, wrong guard, which could silently null out a previously-set pauc_gated=True flag
          in the DB while memory still held it -- the PR #43 regression Phase 0.2 fixed). After
          Phase 0.1, fitness.py::partial_auc returns 0.0 (never None) for a challenger that
          recovers nothing, so for any real challenger call `pauc_gated_vs_champion_pauc` and
          `pauc_gated` are non-None together -- that pair is genuinely atomic under one flag, but
          `pauc` itself is no longer tied to it: a non-challenger replace supplies `pauc` alone
          and must NOT touch (and must not clear) an existing `pauc_gated=True` flag.

        - `signature`/`fitness`/`threshold`/`recall_weak`/`recall_moderate`/`recall_easy` (Phase
          2.4 / B1, grid novelty mode ONLY): under `SelectionConfig.novelty_mode == "signature_exact"`
          these are never passed (None, the default) -- a signature-exact cluster's representative
          is replaced only by another candidate with the IDENTICAL signature, so fitness/threshold/
          recall are identical by construction and there is nothing to update. Under grid mode a
          cell can hold candidates with genuinely different signatures/fitness (see
          `Archive.insert`'s grid-replace branch), so replacing the representative must also
          refresh these columns or the archive row would keep showing the OLD representative's
          scores next to the NEW representative's code/id -- each written independently
          (whenever not None), same partial-SET-clause pattern as the rest of this method."""
        set_clauses = ["candidate_id = ?", "source_len = ?"]
        params: list = [candidate_id, source_len]
        if pauc is not None:
            set_clauses.append("pauc = ?")
            params.append(pauc)
        if pauc_gated is not None:
            set_clauses.append("pauc_gated_vs_champion_pauc = ?")
            set_clauses.append("pauc_gated = ?")
            params.append(pauc_gated_vs_champion_pauc)
            params.append(int(pauc_gated))
        if signature is not None:
            set_clauses.append("cluster_signature = ?")
            params.append(signature)
        if fitness is not None:
            set_clauses.append("fitness = ?")
            params.append(fitness)
        if threshold is not None:
            set_clauses.append("threshold = ?")
            params.append(threshold)
        if recall_weak is not None:
            set_clauses.append("recall_weak = ?")
            params.append(recall_weak)
        if recall_moderate is not None:
            set_clauses.append("recall_moderate = ?")
            params.append(recall_moderate)
        if recall_easy is not None:
            set_clauses.append("recall_easy = ?")
            params.append(recall_easy)
        params.append(archive_id)
        with self._lock:
            self._conn.execute(
                f"UPDATE archive SET {', '.join(set_clauses)} WHERE id = ?",
                params,
            )
            self._conn.commit()

    def update_archive_pauc(self, archive_id: int, pauc: float) -> None:
        """Phase 1.2 backfill: set `pauc` on an existing archive row (typically the baseline
        cluster) whose `pauc` is currently NULL -- a resumed/legacy scope whose baseline entry
        was inserted before `seed_baseline` started computing pauc. Unconditional write (no
        guard on the gate triple, which this never touches): `seed_baseline` is the only caller,
        and only when it finds `pauc is None` on the existing baseline entry."""
        with self._lock:
            self._conn.execute(
                "UPDATE archive SET pauc = ? WHERE id = ?",
                (pauc, archive_id),
            )
            self._conn.commit()

    def update_archive_reeval(
        self,
        archive_id: int,
        reeval_fitness: float,
        reeval_candidate_id: int,
        reeval_pauc: float | None = None,
    ) -> None:
        """Phase 2.4 (B4b): record a fresh-seed de-biased re-evaluation of an archive entry's
        (typically the champion's) representative source. Unconditional overwrite -- a later
        re-evaluation always supersedes an earlier one, there is no "keep the best of several
        re-evals" semantics here (each re-eval is a fresh, independent estimate, not a candidate
        being selected for; averaging or max-ing across re-evals would reintroduce exactly the
        optimizer's-curse bias this feature exists to remove).

        Phase 5.0: also sets `reeval_status = 'ok'` -- this is the ONLY path that writes 'ok';
        see `update_archive_reeval_status` for the failure-outcome counterpart and
        `champion_reeval.py::classify_reeval_gap` for how the two are read back together."""
        with self._lock:
            self._conn.execute(
                "UPDATE archive SET reeval_fitness = ?, reeval_pauc = ?, reeval_candidate_id = ?, "
                "reeval_at = ?, reeval_status = 'ok' WHERE id = ?",
                (
                    reeval_fitness,
                    reeval_pauc,
                    reeval_candidate_id,
                    datetime.now().isoformat(),
                    archive_id,
                ),
            )
            self._conn.commit()

    def update_archive_reeval_status(self, archive_id: int, status: str) -> None:
        """Phase 5.0 (docs/ROADMAP.md): persist a champion re-evaluation ATTEMPT's outcome when it
        did NOT produce a fresh fitness value -- `champion_reeval.py::reevaluate_champion`'s
        `error`/`gate_rejected`/`no_signature` outcomes. Deliberately touches ONLY `reeval_status`
        (+ `reeval_at`, so "when did we last try" stays accurate even for a failed attempt) --
        never `reeval_fitness`/`reeval_pauc`/`reeval_candidate_id`, so a failed re-attempt can
        never erase a genuinely earlier successful reeval's numbers. This is what makes "attempted
        and failed" a distinct, visible state from "never attempted" (both previously read as a
        bare NULL reeval_fitness) -- see `classify_reeval_gap`."""
        with self._lock:
            self._conn.execute(
                "UPDATE archive SET reeval_status = ?, reeval_at = ? WHERE id = ?",
                (status, datetime.now().isoformat(), archive_id),
            )
            self._conn.commit()

    def evict_archive_entry(self, archive_id: int) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE archive SET status = 'evicted', evicted_at = ? WHERE id = ?",
                (datetime.now().isoformat(), archive_id),
            )
            self._conn.commit()

    def insert_reliability_check(
        self,
        run_id: str | None,
        scope_key: str,
        q: float,
        champion_candidate_id: int | None,
        champion_is_baseline: bool,
        n_stars_total: int,
        n_stars_evaluated: int,
        budget_exhausted: bool,
        champion_threshold: float | None,
        champion_scr_variant_far: float | None,
        champion_identity_far: float | None,
        champion_inverted_far: float | None,
        champion_inverted_scrambled_far: float | None,
        bls_threshold: float | None,
        bls_scr_variant_far: float | None,
        bls_identity_far: float | None,
        bls_inverted_far: float | None,
        bls_inverted_scrambled_far: float | None,
        errors: list[str] | None = None,
    ) -> int:
        """Insert one Phase 4.3 reliability-check report row. No dedup guard, deliberately (see
        evaluation/reliability_check.py's module docstring, design deviation 4): the automatic
        loop-completion call site runs exactly once per `run_id` by construction, and the manual
        `meridia reliability-check` CLI command is explicitly meant to be freely re-runnable --
        every call is a fresh, independent row."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO reliability_checks (run_id, scope_key, q, champion_candidate_id, "
                " champion_is_baseline, n_stars_total, n_stars_evaluated, budget_exhausted, "
                " champion_threshold, champion_scr_variant_far, champion_identity_far, "
                " champion_inverted_far, champion_inverted_scrambled_far, bls_threshold, "
                " bls_scr_variant_far, bls_identity_far, bls_inverted_far, "
                " bls_inverted_scrambled_far, errors, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    scope_key,
                    q,
                    champion_candidate_id,
                    int(champion_is_baseline),
                    n_stars_total,
                    n_stars_evaluated,
                    int(budget_exhausted),
                    champion_threshold,
                    champion_scr_variant_far,
                    champion_identity_far,
                    champion_inverted_far,
                    champion_inverted_scrambled_far,
                    bls_threshold,
                    bls_scr_variant_far,
                    bls_identity_far,
                    bls_inverted_far,
                    bls_inverted_scrambled_far,
                    json.dumps(errors) if errors else None,
                    datetime.now().isoformat(),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def get_reliability_checks(self, scope_key: str) -> list[dict]:
        """All stored reliability-check reports for one scope, newest first -- display/debug only,
        never read by anything prompt-facing (see `reliability_checks`'s table comment)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM reliability_checks WHERE scope_key = ? ORDER BY id DESC",
                (scope_key,),
            ).fetchall()
        results = []
        for row in rows:
            d = dict(row)
            d["champion_is_baseline"] = bool(d["champion_is_baseline"])
            d["budget_exhausted"] = bool(d["budget_exhausted"])
            d["errors"] = json.loads(d["errors"]) if d["errors"] else []
            results.append(d)
        return results

    def insert_tls_correlation_check(
        self,
        run_id: str | None,
        scope_key: str,
        generation: int | None,
        n_items: int,
        n_items_weak: int | None,
        n_items_moderate: int | None,
        n_items_easy: int | None,
        spearman_rho: float | None,
        spearman_pvalue: float | None,
        kendall_tau: float | None,
        kendall_pvalue: float | None,
        weak_case_spearman_rho: float | None,
        recovery_concordance: float | None,
        bls_reference_cache_key: str,
        tls_reference_cache_key: str,
    ) -> int:
        """Insert one Phase A BLS<->TLS correlation report row. No dedup guard, deliberately (same
        reasoning as `insert_reliability_check`): both the offline `meridia tls-correlation-check`
        CLI command and a future Phase B periodic caller are meant to be freely re-runnable, and
        each call is a fresh, independent row -- history is read via
        `get_tls_correlation_history`, not overwritten in place."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO tls_correlation_checks (run_id, scope_key, generation, n_items, "
                " n_items_weak, n_items_moderate, n_items_easy, spearman_rho, spearman_pvalue, "
                " kendall_tau, kendall_pvalue, weak_case_spearman_rho, recovery_concordance, "
                " bls_reference_cache_key, tls_reference_cache_key, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    scope_key,
                    generation,
                    n_items,
                    n_items_weak,
                    n_items_moderate,
                    n_items_easy,
                    spearman_rho,
                    spearman_pvalue,
                    kendall_tau,
                    kendall_pvalue,
                    weak_case_spearman_rho,
                    recovery_concordance,
                    bls_reference_cache_key,
                    tls_reference_cache_key,
                    datetime.now().isoformat(),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def get_latest_tls_correlation_check(self, scope_key: str) -> dict | None:
        """Most recent Phase A/B correlation check for one scope, or None if the scope has never
        had one run -- `run_health.py`'s "never run" informational line depends on this
        distinction, not a flag or silence."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM tls_correlation_checks WHERE scope_key = ? ORDER BY id DESC LIMIT 1",
                (scope_key,),
            ).fetchone()
        return dict(row) if row is not None else None

    def get_tls_correlation_history(self, scope_key: str) -> list[dict]:
        """All stored correlation-check reports for one scope, newest first -- display/debug only,
        same treatment as `get_reliability_checks`."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM tls_correlation_checks WHERE scope_key = ? ORDER BY id DESC",
                (scope_key,),
            ).fetchall()
        return [dict(row) for row in rows]

    def insert_quality_gap_check(
        self,
        tic_id: str,
        resolved_sector: int | None,
        seed: int | None,
        case_label: str | None,
        bitmask: int,
        n_cadences_total: int,
        n_cadences_excluded: int,
        n_gap_intervals: int,
        total_gap_days: float,
        n_transits_observed: int | None,
        n_transits_overlapping_gap: int | None,
        fraction_transits_affected: float | None,
        overlap_threshold_transit_durations: float | None,
        rp_rs: float | None,
        duration_days: float | None,
        preprocessing_version: str | None,
        cache_dir: str | None,
        local_path: str | None,
    ) -> int:
        """Insert one quality-gap diagnostic row (`data/quality_gaps.py`). No dedup guard,
        deliberately (same reasoning as `insert_tls_correlation_check`/`insert_reliability_check`):
        `meridia quality-gap-check`/`scripts/quality_gap_check.py` are meant to be freely
        re-runnable, and each call is a fresh, independent row -- history is read via
        `iter_quality_gap_checks`, not overwritten in place."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO quality_gap_checks (tic_id, resolved_sector, seed, case_label, "
                " bitmask, n_cadences_total, n_cadences_excluded, n_gap_intervals, "
                " total_gap_days, n_transits_observed, n_transits_overlapping_gap, "
                " fraction_transits_affected, overlap_threshold_transit_durations, rp_rs, "
                " duration_days, preprocessing_version, cache_dir, local_path, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    tic_id,
                    resolved_sector,
                    seed,
                    case_label,
                    bitmask,
                    n_cadences_total,
                    n_cadences_excluded,
                    n_gap_intervals,
                    total_gap_days,
                    n_transits_observed,
                    n_transits_overlapping_gap,
                    fraction_transits_affected,
                    overlap_threshold_transit_durations,
                    rp_rs,
                    duration_days,
                    preprocessing_version,
                    cache_dir,
                    local_path,
                    datetime.now().isoformat(),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def get_latest_quality_gap_check(
        self,
        tic_id: str,
        resolved_sector: int | None,
        seed: int | None,
        case_label: str | None,
    ) -> dict | None:
        """Most recent quality-gap check row for one (tic_id, resolved_sector, seed, case_label)
        key, or None if that exact key has never been checked. NOT scope-keyed (see the schema
        comment above `quality_gap_checks`'s CREATE TABLE) -- callers needing a specific star's
        gap-interval-only row (no injection) should pass seed=None, case_label=None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM quality_gap_checks WHERE tic_id = ? "
                "AND resolved_sector IS ? AND seed IS ? AND case_label IS ? "
                "ORDER BY id DESC LIMIT 1",
                (tic_id, resolved_sector, seed, case_label),
            ).fetchone()
        return dict(row) if row is not None else None

    def iter_quality_gap_checks(self, *, seed: int | None = None) -> list[dict]:
        """All quality-gap check rows, newest first, optionally filtered to one seed -- display/
        debug/aggregation use (e.g. `scripts/quality_gap_check.py`'s summary, `run_health.py`'s
        informational line), same treatment as `get_tls_correlation_history`."""
        with self._lock:
            if seed is None:
                rows = self._conn.execute(
                    "SELECT * FROM quality_gap_checks ORDER BY id DESC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM quality_gap_checks WHERE seed = ? ORDER BY id DESC", (seed,)
                ).fetchall()
        return [dict(row) for row in rows]

    def insert_gap_recall_impact_check(
        self,
        detector_name: str,
        seed: int,
        min_fraction_to_exclude: float,
        manifest_hash: str | None,
        funnel_config_hash: str | None,
        case: str,
        n_baseline: int,
        n_excluded: int,
        n_no_gap_data: int,
        n_zero_transits_observed: int,
        recall_baseline: float | None,
        recall_excluded: float | None,
        recall_downweighted: float | None,
        delta: float | None,
        n_unique_stars_baseline: int,
        n_unique_stars_excluded: int,
        bootstrap_viable: bool,
        bootstrap_ci_low: float | None,
        bootstrap_ci_high: float | None,
        verdict: str,
        n_affected: int | None = None,
        n_unaffected: int | None = None,
        n_recovered_affected: int | None = None,
        n_recovered_unaffected: int | None = None,
        recovery_rate_affected: float | None = None,
        recovery_rate_unaffected: float | None = None,
        rate_difference: float | None = None,
        rate_difference_ci_low: float | None = None,
        rate_difference_ci_high: float | None = None,
        significant: bool | None = None,
        recall_downweighted_ci_low: float | None = None,
        recall_downweighted_ci_high: float | None = None,
        mean_coverage_fraction: float | None = None,
        n_rows_coverage_measured: int | None = None,
    ) -> int:
        """Insert one gap-recall-impact diagnostic row (`evolution/gap_recall_impact.py`,
        `meridia gap-recall-impact`), one row per `DISPLAY_CASES` tier per invocation. No dedup
        guard, deliberately (same reasoning as `insert_tls_correlation_check`/
        `insert_quality_gap_check`): this diagnostic is meant to be freely re-runnable, and each
        call is a fresh, independent set of rows -- history is read via
        `iter_gap_recall_impact_checks`, not overwritten in place.

        `n_affected`/.../`significant` (all keyword-only-by-convention, all defaulting to None):
        the direct recovery-rate-by-gap-affectedness comparison and its star-resampled bootstrap
        significance test (`gap_recall_impact.py::bootstrap_recovery_rate_difference`) -- see that
        module's `CaseTierImpact` fields of the same names. Defaulting to None keeps any existing
        caller that predates these fields working unchanged. `significant` is stored as SQLite
        0/1/NULL (`int(significant)` when not None) -- None round-trips as NULL, not as 0/False.

        `recall_downweighted_ci_low/high`/`mean_coverage_fraction`/`n_rows_coverage_measured`
        (roadmap 6.0.8, also defaulting to None): the star-resampled bootstrap CI for
        `recall_downweighted` (`bootstrap_weighted_recall_ci`) and the NEW fine-grained coverage
        measure -- a DIFFERENT, more granular quantity from `min_fraction_to_exclude`'s retained
        gap-touching fraction, never conflated with it (see `gap_recall_impact.py`'s module
        docstring)."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO gap_recall_impact_checks (detector_name, seed, "
                ' min_fraction_to_exclude, manifest_hash, funnel_config_hash, "case", n_baseline, '
                " n_excluded, n_no_gap_data, n_zero_transits_observed, recall_baseline, "
                " recall_excluded, recall_downweighted, delta, n_unique_stars_baseline, "
                " n_unique_stars_excluded, bootstrap_viable, bootstrap_ci_low, "
                " bootstrap_ci_high, verdict, n_affected, n_unaffected, n_recovered_affected, "
                " n_recovered_unaffected, recovery_rate_affected, recovery_rate_unaffected, "
                " rate_difference, rate_difference_ci_low, rate_difference_ci_high, significant, "
                " recall_downweighted_ci_low, recall_downweighted_ci_high, mean_coverage_fraction, "
                " n_rows_coverage_measured, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
                "?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    detector_name,
                    seed,
                    min_fraction_to_exclude,
                    manifest_hash,
                    funnel_config_hash,
                    case,
                    n_baseline,
                    n_excluded,
                    n_no_gap_data,
                    n_zero_transits_observed,
                    recall_baseline,
                    recall_excluded,
                    recall_downweighted,
                    delta,
                    n_unique_stars_baseline,
                    n_unique_stars_excluded,
                    int(bootstrap_viable),
                    bootstrap_ci_low,
                    bootstrap_ci_high,
                    verdict,
                    n_affected,
                    n_unaffected,
                    n_recovered_affected,
                    n_recovered_unaffected,
                    recovery_rate_affected,
                    recovery_rate_unaffected,
                    rate_difference,
                    rate_difference_ci_low,
                    rate_difference_ci_high,
                    None if significant is None else int(significant),
                    recall_downweighted_ci_low,
                    recall_downweighted_ci_high,
                    mean_coverage_fraction,
                    n_rows_coverage_measured,
                    datetime.now().isoformat(),
                ),
            )
            self._conn.commit()
        return cur.lastrowid

    def iter_gap_recall_impact_checks(
        self, *, seed: int | None = None, detector_name: str | None = None
    ) -> list[dict]:
        """All gap-recall-impact check rows, newest first, optionally filtered to one seed and/or
        one detector_name -- display/debug/aggregation use (e.g. `run_health.py`'s informational
        line), same treatment as `iter_quality_gap_checks`/`get_tls_correlation_history`."""
        clauses = []
        params: list = []
        if seed is not None:
            clauses.append("seed = ?")
            params.append(seed)
        if detector_name is not None:
            clauses.append("detector_name = ?")
            params.append(detector_name)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM gap_recall_impact_checks{where} ORDER BY id DESC", params
            ).fetchall()
        results = []
        for row in rows:
            d = dict(row)
            # `significant` is stored as SQLite 0/1/NULL -- convert back to bool/None on read
            # (same pattern as `get_active_archive`'s `pauc_gated` conversion) so callers get a
            # real tri-state (True/False/None), not an int a caller might mistake for a count.
            if "significant" in d and d["significant"] is not None:
                d["significant"] = bool(d["significant"])
            results.append(d)
        return results

    def get_active_archive(self, scope_key: str) -> list[dict]:
        """Non-evicted archive rows for one scope, joined with the representative candidate's
        hypothesis/source (needed for prompt building), shaped for archive.py::ArchiveEntry.

        WARNING (Phase 4.3): this feeds `archive.py`'s `Archive.entries` directly, which feeds
        every prompt-facing digest/sampling path. Do NOT join in `reliability_checks`
        (evaluation/reliability_check.py) here or anywhere else on this path -- that table is the
        held-out reliability check and must never leak into LLM-visible content. See
        `reliability_checks`'s own table comment above for the same warning from the other
        side."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT a.id AS archive_id, a.cluster_signature AS signature, a.candidate_id, "
                "       a.fitness, a.threshold, a.recall_weak, a.recall_moderate, a.recall_easy, "
                "       a.source_len, a.status, c.hypothesis, c.source_code, c.approach_axis, "
                "       a.pauc, a.pauc_gated_vs_champion_pauc, a.pauc_gated, "
                "       a.reeval_fitness, a.reeval_pauc, a.reeval_candidate_id, a.reeval_at, "
                "       a.reeval_status, "
                # Phase 5.5-F: the fitness factors, so the digest note and analyze-run can tell a
                # real-noise-reliability zero from a found-nothing zero without a second query.
                "       a.f_recall, a.far_real, a.far_penalty "
                "FROM archive a LEFT JOIN candidates c ON c.id = a.candidate_id "
                "WHERE a.scope_key = ? AND a.status != 'evicted' "
                "ORDER BY a.id ASC",
                (scope_key,),
            ).fetchall()
            results = []
            for row in rows:
                d = dict(row)
                d["pauc_gated"] = None if d["pauc_gated"] is None else bool(d["pauc_gated"])
                results.append(d)
            return results

    def insert_parent_sample(
        self,
        run_id: str,
        generation: int,
        slot: int,
        parent_candidate_id: int | None,
        inspiration_candidate_id: int | None,
        temperature: float,
        rng_key: str,
        direction: str | None = None,
        digest_sample_ids: list[int | None] | None = None,
    ) -> None:
        """`direction`/`digest_sample_ids` (Phase 2.1/2.2): keyword-only-by-convention, both
        default None so every pre-Phase-2 call site (and every test constructing a parent sample
        without them) is unaffected. `digest_sample_ids` is JSON-encoded like
        `insert_candidate`'s `inspiration_ids` -- `json.dumps(None-inclusive list)` rather than the
        `if x else None` short-circuit used elsewhere in this file, because an empty OR
        all-baseline (`[None]`) digest sample is a meaningful "digest_sample_k=0 rendered nothing"
        or "only the baseline was shown" result, not the same as "no sampling happened" (which is
        `digest_sample_ids=None` itself, the parameter default)."""
        with self._lock:
            self._conn.execute(
                "INSERT INTO parent_samples "
                "(run_id, generation, slot, parent_candidate_id, inspiration_candidate_id, "
                " temperature, rng_key, direction, digest_sample_ids, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    generation,
                    slot,
                    parent_candidate_id,
                    inspiration_candidate_id,
                    temperature,
                    rng_key,
                    direction,
                    json.dumps(digest_sample_ids) if digest_sample_ids is not None else None,
                    datetime.now().isoformat(),
                ),
            )
            self._conn.commit()

    def update_stage3_fitness(
        self,
        candidate_id: int,
        fitness: float | None,
        fitness_q: float,
        fitness_threshold: float | None,
        signature: str | None,
        pauc: float | None = None,
        f_recall: float | None = None,
        far_real: float | None = None,
        far_penalty: float | None = None,
    ) -> None:
        """Attach the threshold-matched fitness to a candidate's stage3 metrics row (written by
        the worker before scoring happens in the slot-ordered reduction, hence an update).

        `pauc` (Phase 1.2): the candidate's own pAUC(q) (fitness.py::partial_auc), computed
        unconditionally for every archived candidate -- unlike archive.pauc (challenger-only,
        gate-triple semantics), this is a plain per-candidate metric column with no gating
        involved. Defaults to None so a caller that hasn't computed it yet (there shouldn't be
        one after Phase 1.2, but existing call sites/tests predating this param stay valid)
        leaves the column untouched rather than nulling out a previously-written value.

        `f_recall`/`far_real`/`far_penalty` (Phase 5.5-F): the three factors behind `fitness`,
        stored as their own columns rather than only the product F' = f_recall * far_penalty. A
        zero fitness is otherwise ambiguous between "found nothing", "fires on real noise", and
        "crashed on every real-noise curve" -- three different diagnoses needing three different
        fixes, and collapsing them is what made the candidate-245 failure invisible for weeks.
        All three default to None (column untouched) so callers predating this feature, and runs
        with the real_far axis disabled, behave exactly as before."""
        sets = ["fitness = ?", "fitness_q = ?", "fitness_threshold = ?", "signature = ?"]
        params: list = [fitness, fitness_q, fitness_threshold, signature]
        for column, value in (
            ("pauc", pauc),
            ("f_recall", f_recall),
            ("far_real", far_real),
            ("far_penalty", far_penalty),
        ):
            if value is not None:
                sets.append(f"{column} = ?")
                params.append(value)
        params.append(candidate_id)
        with self._lock:
            self._conn.execute(
                f"UPDATE candidate_metrics SET {', '.join(sets)} "
                "WHERE candidate_id = ? AND stage = 'stage3'",
                tuple(params),
            )
            self._conn.commit()

    def get_stage3_candidates(self) -> list[dict]:
        """Every candidate that ever produced stage3 raw rows, joined with its run's scope hashes
        -- the input to evolution/replay.py's counterfactual re-scoring. Includes stage3-rejected
        candidates (their rows are real data; see loop.py's insert_metrics call on the rejection
        path). `stage3_raw_rows` is returned parsed, not as JSON text. Rows from legacy runs whose
        runs row predates the hash migrations carry None hashes -- replay scopes them under a
        'legacy' key rather than mixing them with hash-identified scopes."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT c.id AS candidate_id, c.generation, c.run_id, c.status, c.hypothesis, "
                "       c.source_code, m.stage3_raw_rows, r.manifest_hash, r.funnel_config_hash, "
                "       r.seed "
                "FROM candidates c "
                "JOIN candidate_metrics m ON m.candidate_id = c.id AND m.stage = 'stage3' "
                "LEFT JOIN runs r ON r.run_id = c.run_id "
                "WHERE m.stage3_raw_rows IS NOT NULL "
                "ORDER BY c.id ASC",
            ).fetchall()
        return [
            {
                "candidate_id": row["candidate_id"],
                "generation": row["generation"],
                "run_id": row["run_id"],
                "status": row["status"],
                "hypothesis": row["hypothesis"],
                "source_code": row["source_code"],
                "stage3_raw_rows": json.loads(row["stage3_raw_rows"]),
                "manifest_hash": row["manifest_hash"],
                "funnel_config_hash": row["funnel_config_hash"],
                "seed": row["seed"],
            }
            for row in rows
        ]

    def get_stage3_raw_rows_for_candidate_ids(
        self, candidate_ids: list[int]
    ) -> dict[int, list[dict]]:
        """Batch stage3_raw_rows lookup for a specific set of candidate ids -- unlike
        `get_stage3_candidates` (whole-DB, built for replay.py's counterfactual re-scoring), this
        is the narrow accessor Phase 1.1's per-generation prompt snapshot needs: only the
        parent/inspiration candidate ids actually being shown to slots THIS generation
        (evolution/loop.py::run_evolution), never all sampleable archive entries.

        `WHERE candidate_id IN (...) AND stage = 'stage3' AND stage3_raw_rows IS NOT NULL`. An id
        with no matching row (no stage3 row yet, or its stage3_raw_rows is NULL) is simply absent
        from the returned dict -- callers degrade gracefully via `.get(id)`. `candidate_ids` is
        chunked at 500 per query to stay under SQLite's default bound-parameter limit."""
        if not candidate_ids:
            return {}
        result: dict[int, list[dict]] = {}
        chunk_size = 500
        with self._lock:
            for start in range(0, len(candidate_ids), chunk_size):
                chunk = candidate_ids[start : start + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                rows = self._conn.execute(
                    "SELECT candidate_id, stage3_raw_rows FROM candidate_metrics "
                    f"WHERE candidate_id IN ({placeholders}) AND stage = 'stage3' "
                    "AND stage3_raw_rows IS NOT NULL",
                    chunk,
                ).fetchall()
                for row in rows:
                    result[row["candidate_id"]] = json.loads(row["stage3_raw_rows"])
        return result

    def get_recent_rejected_candidates(
        self, run_id: str, before_generation: int, lookback_generations: int
    ) -> list[dict]:
        """Phase 1.3 (docs/phase1_plan_draft.md section 1.3, docs/phase1_plan_review.md B):
        rejected candidates from the previous `lookback_generations` generations of `run_id` --
        the raw material for `evolution/failure_artifacts.py::artifacts_from_rows`. Scoped to
        `[before_generation - lookback_generations, before_generation)` so a generation-N caller
        never sees its own not-yet-decided generation.

        For each qualifying candidate, joins its TERMINAL `candidate_metrics` row (highest `id`,
        i.e. the last stage it reached before rejection -- a candidate can have one row per stage
        it passed through) rather than every row, since only the terminal row carries the actual
        rejection reason. `status LIKE 'rejected_at_%'` naturally excludes `pending`,
        `llm_invalid_output`, `skipped_duplicate`, and any passing/terminal-stage status (e.g.
        `stage3`) -- none of those are a rejection. Baseline-parented candidates (`parent_id IS
        NULL`) are included like any other row -- the caller groups by `parent_id`, and `None` is
        a valid group key there too.

        Returns dicts with keys `id, generation, parent_id, hypothesis, status, stage, error,
        stderr, recall_score`, ordered newest-first (`generation DESC, id DESC`)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT c.id, c.generation, c.parent_id, c.hypothesis, c.status, "
                "  (SELECT m.stage FROM candidate_metrics m WHERE m.candidate_id = c.id "
                "   ORDER BY m.id DESC LIMIT 1) AS stage, "
                "  (SELECT m.error FROM candidate_metrics m WHERE m.candidate_id = c.id "
                "   ORDER BY m.id DESC LIMIT 1) AS error, "
                "  (SELECT m.stderr FROM candidate_metrics m WHERE m.candidate_id = c.id "
                "   ORDER BY m.id DESC LIMIT 1) AS stderr, "
                "  (SELECT m.recall_score FROM candidate_metrics m WHERE m.candidate_id = c.id "
                "   ORDER BY m.id DESC LIMIT 1) AS recall_score "
                "FROM candidates c "
                "WHERE c.run_id = ? AND c.generation >= ? AND c.generation < ? "
                "  AND c.status LIKE 'rejected_at_%' "
                "ORDER BY c.generation DESC, c.id DESC",
                (run_id, before_generation - lookback_generations, before_generation),
            ).fetchall()
            return [dict(row) for row in rows]

    def get_baseline_row_sets(self) -> list[dict]:
        """All cached baseline validation row sets with their scope hashes -- replay seeds each
        scope's counterfactual archive with the BLS baseline's own rows, exactly as the live loop
        seeds the archive at generation 0."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT cache_key, manifest_hash, funnel_config_hash, seed, val_raw_rows "
                "FROM baseline_cache",
            ).fetchall()
        return [
            {
                "cache_key": row["cache_key"],
                "manifest_hash": row["manifest_hash"],
                "funnel_config_hash": row["funnel_config_hash"],
                "seed": row["seed"],
                "val_raw_rows": json.loads(row["val_raw_rows"]),
            }
            for row in rows
        ]

    def get_cached_baseline(self, cache_key: str) -> dict | None:
        """Look up a previously computed run_baseline_benchmark result by content-based
        cache_key (see loop.py::_hash_manifest/_hash_funnel_config). Returns None on a cache
        miss (key never computed, or computed against a DB that predates this table -- a legacy
        row's manifest_hash/funnel_config_hash are NULL, which can never equal a real hash, so old
        runs are safely invisible here rather than wrongly matched)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT dev_score, val_score, val_raw_rows FROM baseline_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return {
            "dev_score": row["dev_score"],
            "val_score": row["val_score"],
            "val_raw_rows": json.loads(row["val_raw_rows"]),
        }

    def insert_baseline_cache(
        self,
        cache_key: str,
        manifest_hash: str,
        seed: int,
        funnel_config_hash: str,
        dev_score: float | None,
        val_score: float | None,
        val_raw_rows: list[dict],
    ) -> None:
        """INSERT OR IGNORE rather than a plain INSERT: a genuine TOCTOU race is possible here
        (two `evolve` processes sharing this DB, both computing the same cold cache_key
        concurrently -- EvolutionStore's lock is per-call, not held across the read-then-write
        pair spanning this method and a caller's earlier get_cached_baseline miss). The loser's
        freshly-computed result is simply discarded, which is safe since the result is a pure
        function of cache_key's inputs -- both writers would have computed the same value."""
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO baseline_cache "
                "(cache_key, manifest_hash, seed, funnel_config_hash, dev_score, val_score, val_raw_rows, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    cache_key,
                    manifest_hash,
                    seed,
                    funnel_config_hash,
                    dev_score,
                    val_score,
                    json.dumps(val_raw_rows),
                    datetime.now().isoformat(),
                ),
            )
            self._conn.commit()

    def get_cached_reference_rows(self, cache_key: str) -> list[dict] | None:
        """Reference-detector analogue of get_cached_baseline (rows only -- a reference has no
        dev/champion role). None on a miss."""
        with self._lock:
            row = self._conn.execute(
                "SELECT val_raw_rows FROM reference_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        return None if row is None else json.loads(row["val_raw_rows"])

    def insert_reference_cache(
        self,
        cache_key: str,
        manifest_hash: str,
        seed: int,
        funnel_config_hash: str,
        detector_name: str,
        val_raw_rows: list[dict],
    ) -> None:
        """INSERT OR IGNORE for the same TOCTOU reason as insert_baseline_cache."""
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO reference_cache "
                "(cache_key, manifest_hash, seed, funnel_config_hash, detector_name, val_raw_rows, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    cache_key,
                    manifest_hash,
                    seed,
                    funnel_config_hash,
                    detector_name,
                    json.dumps(val_raw_rows),
                    datetime.now().isoformat(),
                ),
            )
            self._conn.commit()

    def get_resumable_champion(
        self, manifest_hash: str, seed: int, funnel_config_hash: str
    ) -> dict | None:
        """Look up the most recent PROMOTED champion from a prior `evolve` invocation whose
        (manifest_hash, seed, funnel_config_hash) identity matches exactly -- so switching
        --dataset-manifest, --seed, or the funnel/baseline-detector config never silently
        inherits an unrelated invocation's champion. Scoped via `runs` (which carries these
        hashes) joined through `generations.run_id`. Forward-fills champion_raw_rows/
        champion_dev_score across the whole matching history (same pattern as
        dashboard/queries.py::_forward_fill_champion_raw_rows), since those columns are sparse --
        only written on promotion or gen 0, not every row.

        Returns None if no candidate was ever promoted under this exact identity (a run that
        never promoted anything, or a legacy pre-migration run with NULL hashes that can never
        match here)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT g.champion_candidate_id, g.champion_recall_score, g.champion_dev_score, "
                "       g.champion_raw_rows "
                "FROM generations g "
                "JOIN runs r ON g.run_id = r.run_id "
                "WHERE r.manifest_hash = ? AND r.seed = ? AND r.funnel_config_hash = ? "
                "ORDER BY g.id ASC",
                (manifest_hash, seed, funnel_config_hash),
            ).fetchall()
        if not rows:
            return None

        last_candidate_id = None
        last_score = None
        last_dev_score = None
        last_raw_rows = None
        for row in rows:
            if row["champion_candidate_id"] is not None:
                last_candidate_id = row["champion_candidate_id"]
                last_score = row["champion_recall_score"]
            if row["champion_raw_rows"] is not None:
                last_raw_rows = json.loads(row["champion_raw_rows"])
            if row["champion_dev_score"] is not None:
                last_dev_score = row["champion_dev_score"]

        if last_candidate_id is None:
            return None  # every matching run's champion was always just the baseline

        with self._lock:
            source_row = self._conn.execute(
                "SELECT source_code FROM candidates WHERE id = ?", (last_candidate_id,)
            ).fetchone()

        return {
            "candidate_id": last_candidate_id,
            "source_code": source_row["source_code"] if source_row else None,
            "recall_score": last_score,
            "dev_score": last_dev_score,
            "val_raw_rows": last_raw_rows,
        }

    def get_run_scope(self, run_id: str) -> tuple[str, str, int] | None:
        """(manifest_hash, funnel_config_hash, seed) for `run_id`, or None if the run doesn't
        exist or predates the hash migration (either hash NULL) -- a legacy run's scope_key can't
        be reconstructed this way; callers needing one must use the `--from-scope-key` escape
        hatch instead."""
        with self._lock:
            row = self._conn.execute(
                "SELECT manifest_hash, funnel_config_hash, seed FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if row is None or row["manifest_hash"] is None or row["funnel_config_hash"] is None:
                return None
            return (row["manifest_hash"], row["funnel_config_hash"], row["seed"])

    def get_run_config(
        self, run_id: str
    ) -> tuple[int, str, str | None, str | None, str | None] | None:
        """(population, model, prompting_config_hash, property_check_config_hash,
        selection_config_hash) as recorded for `run_id` at `insert_run` time -- used by
        `run_evolution`'s resume path to reject a `--resume` invocation whose `population`/`model`
        don't match the original run (silently proceeding would shift archive-sampling and
        per-generation LLM-call semantics mid-run while this row keeps reporting the ORIGINAL
        config, since resume never re-calls `insert_run`), and to detect a prompting-config/
        property-check-config/selection-config change mid-run (all three hash columns are NULL for
        any run started before the respective column existed -- callers must treat NULL as
        'unknown, allow', not a mismatch). Returns `None` if `run_id` doesn't exist.

        `selection_config_hash` was added to this tuple by Phase 5.5-B (docs/ROADMAP.md): it was
        previously computed and stored on `runs.selection_config_hash` at `insert_run` time but
        never actually read back or compared here -- `SelectionConfig`'s own
        `reliability_check_enabled` docstring claimed it was "naturally covered ... for the
        --resume mismatch guard, same as every other field in this class", which was false (see
        `tests/test_evolution_loop.py`'s regression test, now updated to assert the fixed
        behavior). Closed here rather than left flagged because `promotion_reliability_gate_enabled`
        -- a new, specifically promotion-blocking field on the same config class -- makes silently
        flipping this config mid-run via `--resume` a real safety gap, not just a stale docstring."""
        with self._lock:
            row = self._conn.execute(
                "SELECT population, model, prompting_config_hash, property_check_config_hash, "
                "selection_config_hash FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            return (
                (
                    row["population"],
                    row["model"],
                    row["prompting_config_hash"],
                    row["property_check_config_hash"],
                    row["selection_config_hash"],
                )
                if row
                else None
            )

    def most_recent_different_scope_run(
        self, manifest_hash: str, funnel_config_hash: str, seed: int, exclude_run_id: str
    ) -> dict | None:
        """The most recently-started run whose (manifest_hash, funnel_config_hash, seed) differs
        from the given scope, excluding `exclude_run_id` and any run with a NULL hash (predates
        the hash migration -- not a comparable scope). Used by `evolve`'s carry-over auto-trigger
        (see evolution/carry_over.py) to find what to carry FROM when the current run's own scope
        is cold; returns None if no such run exists (e.g. the very first run ever, or every other
        run shares this exact scope)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT run_id, manifest_hash, funnel_config_hash, seed FROM runs "
                "WHERE run_id != ? AND manifest_hash IS NOT NULL AND funnel_config_hash IS NOT NULL "
                "AND NOT (manifest_hash = ? AND funnel_config_hash = ? AND seed = ?) "
                "ORDER BY started_at DESC LIMIT 1",
                (exclude_run_id, manifest_hash, funnel_config_hash, seed),
            ).fetchone()
            return dict(row) if row else None

    def has_prior_carry_over(self, manifest_hash: str, funnel_config_hash: str, seed: int) -> bool:
        """True if a standalone `carry-over-archive` run (dataset_name='carry-over', see
        cli/main.py) already targeted this exact scope -- re-running the command is safe
        (signatures are deterministic, so re-inserted candidates land as `cluster_member` dupes)
        but wasteful, so the CLI warns rather than silently repeating the compute."""
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM runs WHERE dataset_name = 'carry-over' "
                "AND manifest_hash = ? AND funnel_config_hash = ? AND seed = ? LIMIT 1",
                (manifest_hash, funnel_config_hash, seed),
            ).fetchone()
            return row is not None

    def get_completed_evaluation_rows(
        self, candidate_id: int, stage: str
    ) -> dict[tuple[str, str, int], dict]:
        """Every `evaluation_events` row already recorded for (candidate_id, stage), keyed by
        (tic_id, case_label, seed) -- the natural work-item identity `_run_stage` (funnel.py) uses
        to decide what's already done vs. still missing when resuming an orphaned candidate.
        Regardless of `status`: a crash-tolerant crash is a legitimate completed outcome (counted
        in scoring), not a "needs retry" signal -- only the ABSENCE of a row means the process died
        before that work item's sandbox call returned.

        Excludes rows for an injected case with NULL `true_period_days` -- either a
        pre-migration row this candidate's evaluation predates (see the `evaluation_events`
        migration comment and `scripts/backfill_evaluation_event_periods.py`) or one the backfill
        couldn't reconstruct. Treating those as "not resumable" and letting `_run_stage` re-run
        them live is safe (a small amount of redone work); silently using a NULL true_period_days
        would misclassify a genuinely-recovered injected case as a control row downstream."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT tic_id, case_label, seed, status, score, elapsed_seconds, "
                "       injected_rp_rs, true_period_days, recovered_period_days, "
                "       inclination_deg, a_rs, duration_days, star_noise_ppm "
                "FROM evaluation_events WHERE candidate_id = ? AND stage = ? "
                # Phase 5.5-F: an explicit NON-INJECTED-CASE ALLOWLIST, not a hardcoded
                # 'control'. A real_far row has case_label='real_far' AND a NULL
                # true_period_days, so the old two-armed condition matched neither arm and
                # silently dropped every real_far row on --resume -- which would have re-run the
                # whole sub-stage while the crash-fraction/budget bookkeeping still counted the
                # originals. Keep this list in sync with evaluation/benchmark.py::CaseKind's
                # non-INJECTED members.
                "AND (case_label IN ('control', 'real_far') OR true_period_days IS NOT NULL)",
                (candidate_id, stage),
            ).fetchall()
            return {(r["tic_id"], r["case_label"], r["seed"]): dict(r) for r in rows}

    def get_orphaned_pending_candidates(self, run_id: str, generation: int) -> list[dict]:
        """Every `status='pending'` candidate row for (run_id, generation) -- candidates a prior
        crashed attempt started (LLM mutation call succeeded, candidate row inserted) but never
        finished (`run_funnel` never returned, so `update_candidate_status` never fired). Safe to
        call at resume-start: `run_evolution` can only proceed once `_run_lock` (loop.py) confirms
        the prior holder's PID is dead, so any 'pending' row found here is guaranteed orphaned, not
        concurrently in-flight in another process. Returns ALL matches, not just the most recent
        attempt's -- a generation can accumulate orphans from multiple distinct historical crash
        attempts, and every one represents sunk sandbox-evaluation work worth finishing. Ordered by
        `id ASC` purely for deterministic iteration in callers."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, hypothesis, source_code, parent_id, inspiration_ids, slot, approach_axis "
                "FROM candidates WHERE run_id = ? AND generation = ? AND status = 'pending' "
                "ORDER BY id ASC",
                (run_id, generation),
            ).fetchall()
            return [dict(row) for row in rows]

    def get_terminal_candidate_count_for_generation(self, run_id: str, generation: int) -> int:
        """Count of candidates for (run_id, generation) that are NOT status='pending' -- already
        reached a terminal outcome (passed/rejected at some stage, llm_invalid_output,
        skipped_duplicate). Used alongside `get_orphaned_pending_candidates` to compute how many
        `population` slots are already spoken for before generating fresh LLM candidates."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM candidates "
                "WHERE run_id = ? AND generation = ? AND status != 'pending'",
                (run_id, generation),
            ).fetchone()
            return int(row["n"])

    def get_next_available_slot(self, run_id: str, generation: int) -> int:
        """`COALESCE(MAX(slot), -1) + 1` over `parent_samples` for (run_id, generation).
        Guarantees a newly-dispatched fresh candidate during a resume gets a slot number that has
        never been drawn before for this generation in ANY past attempt, so
        `archive.sample_parents(gen, slot)` never reproduces a draw an orphan (or a lost/abandoned
        past candidate) already used -- which would otherwise silently duplicate that draw's exact
        parent/inspiration pair. Does not retroactively deduplicate `parent_samples` rows from past
        non-idempotent crash-resume cycles -- only guarantees no NEW collisions going forward."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(slot), -1) AS max_slot FROM parent_samples "
                "WHERE run_id = ? AND generation = ?",
                (run_id, generation),
            ).fetchone()
            return int(row["max_slot"]) + 1

    def get_last_completed_generation(
        self, manifest_hash: str, seed: int, funnel_config_hash: str
    ) -> tuple[str, int] | None:
        """Resume target lookup: the most-recently-started UNFINISHED run (`finished_at IS NULL`)
        whose (manifest_hash, seed, funnel_config_hash) identity matches exactly -- same scoping
        as `get_resumable_champion`. Only an unfinished run is a valid resume target: a run that
        already reached `finish_run` must not silently get extra generations bolted onto it.
        Returns `None` if no unfinished run exists in scope (covers both "no runs at all" and
        "runs exist but all finished normally") -- distinct from "found run_id, 0 completed
        generations" (returns (`run_id`, 0) for that case, since `generations` only ever gains a
        row once a whole generation completes -- see `run_evolution`'s resume branch)."""
        with self._lock:
            run_row = self._conn.execute(
                "SELECT run_id FROM runs "
                "WHERE manifest_hash = ? AND seed = ? AND funnel_config_hash = ? "
                "AND finished_at IS NULL "
                "ORDER BY started_at DESC LIMIT 1",
                (manifest_hash, seed, funnel_config_hash),
            ).fetchone()
            if run_row is None:
                return None
            run_id = run_row["run_id"]

            gen_row = self._conn.execute(
                "SELECT COALESCE(MAX(generation), 0) AS last_gen FROM generations WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            return run_id, int(gen_row["last_gen"])

    def get_champion_state_as_of(self, run_id: str, generation: int) -> dict | None:
        """Reconstruct champion state from ONE `run_id`'s `generations` rows with
        `generation <= ?`, forward-filling sparse champion_raw_rows/champion_dev_score like
        `get_resumable_champion` does. Deliberately scoped to a single `run_id` rather than reused
        from `get_resumable_champion` -- that method's cross-run_id walk could pick a DIFFERENT
        run's later champion than the one actually being resumed.

        Returns `None` if the run never promoted a candidate at or before `generation` (still
        running on the BLS baseline)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT champion_candidate_id, champion_recall_score, champion_dev_score, "
                "       champion_raw_rows "
                "FROM generations WHERE run_id = ? AND generation <= ? ORDER BY id ASC",
                (run_id, generation),
            ).fetchall()
        if not rows:
            return None

        last_candidate_id = None
        last_score = None
        last_dev_score = None
        last_raw_rows = None
        for row in rows:
            if row["champion_candidate_id"] is not None:
                last_candidate_id = row["champion_candidate_id"]
                last_score = row["champion_recall_score"]
            if row["champion_raw_rows"] is not None:
                last_raw_rows = json.loads(row["champion_raw_rows"])
            if row["champion_dev_score"] is not None:
                last_dev_score = row["champion_dev_score"]

        if last_candidate_id is None:
            return None  # champion was always just the baseline through `generation`

        with self._lock:
            source_row = self._conn.execute(
                "SELECT source_code FROM candidates WHERE id = ?", (last_candidate_id,)
            ).fetchone()

        return {
            "candidate_id": last_candidate_id,
            "source_code": source_row["source_code"] if source_row else None,
            "recall_score": last_score,
            "dev_score": last_dev_score,
            "val_raw_rows": last_raw_rows,
        }

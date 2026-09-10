from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from meridia.dashboard.queries import _connect, load_promotion_attempts
from meridia.evolution.archive import ACTIVE_STATUS, BASELINE_STATUS
from meridia.evolution.champion_reeval import ReevalGapStatus, classify_reeval_gap
from meridia.evolution.store import resolve_champion_candidate_id_readonly
from meridia.llm.provider import estimate_cost_usd

# Read-only queries computing deterministic run-health signals from the evolution DB, shared by
# `meridia analyze-run` and the `watch` TUI so both report the same numbers from one
# implementation rather than two independently-drifting reimplementations. Grew out of a 5-agent
# manual SQL audit of run 7341a59e758b4522878fcc80cf9b0a9d (2026-08-23) -- see RESEARCH_LOG.md --
# meant to make that same review a one-command, near-zero-cost operation on every future run.
#
# `_connect` (read-only sqlite connection) is reused from dashboard/queries.py rather than
# reimplemented here -- a future change to that connection setup (busy_timeout, an added PRAGMA)
# only has to happen in one place.

# Hardcoded, documented thresholds -- deliberately not config, since these are review-quality
# tripwires, not tunable run behavior.
# Phase A (docs/ROADMAP.md): below this Kendall's tau, the stage-2 gate's BLS-relative selection
# pressure may be diverging from the endpoint's TLS-relative confirmatory metric -- a flag for
# human review, not an automatic gate change (see `_tls_correlation_flag_message`).
TLS_CORRELATION_LOW_FLAG = 0.3
TRUNCATION_RATE_FLAG = 0.15
TOP2_PARENT_SHARE_FLAG = 0.40
DUPLICATE_EVAL_EVENTS_FLAG = 0  # any > 0 flags -- the unique index should make this impossible
CACHE_HIT_RATE_FLAG = 0.05
CACHE_FLAG_MIN_CALLS = 5  # below this, one or two cold calls can swing the rate wildly
# Same ASCII-whitespace class Python's str.strip() trims -- see
# intra_generation_source_distinctness's docstring for why the SQL TRIM needs this explicit
# character set rather than its one-argument (space-only) default.
_TRIM_WHITESPACE_CHARS = " \t\n\r\v\f"


def count_anomalous_null_status(
    conn: sqlite3.Connection, run_id: str, generation: int | None = None
) -> int:
    """Count `evaluation_events` rows with `status IS NULL` on an INJECTED case
    (`injected_rp_rs IS NOT NULL`) -- a genuinely-anomalous unclassified row.

    Deliberately NOT bare `status IS NULL`: a control/no-injection case (`injected_rp_rs IS
    NULL`) has nothing to classify, so `funnel.py::_emit_event` intentionally leaves its status
    NULL while still recording score/elapsed_seconds. Verified against the real production DB
    (run 7341a59e758b4522878fcc80cf9b0a9d, 2026-08-23, see RESEARCH_LOG.md): 9,542 stage-3 rows
    match the control-case NULL shape and zero match this function's predicate. Using bare
    `status IS NULL` here would spuriously flag every one of those 9,542 legitimate rows."""
    query = (
        "SELECT COUNT(*) AS n FROM evaluation_events "
        "WHERE run_id = ? AND status IS NULL AND injected_rp_rs IS NOT NULL"
    )
    params: list = [run_id]
    if generation is not None:
        query += " AND generation = ?"
        params.append(generation)
    row = conn.execute(query, params).fetchone()
    return int(row["n"])


def count_duplicate_evaluation_events(conn: sqlite3.Connection, run_id: str) -> int:
    """Sanity check on the (candidate_id, stage, tic_id, case_label, seed) unique index --
    should always be 0 by construction (INSERT OR IGNORE + the unique index itself), so a
    nonzero result means the index is missing/broken on this DB, not that duplicates are normal."""
    row = conn.execute(
        "SELECT COUNT(*) AS n FROM ("
        "  SELECT candidate_id, stage, tic_id, case_label, seed, COUNT(*) AS c"
        "  FROM evaluation_events WHERE run_id = ?"
        "  GROUP BY candidate_id, stage, tic_id, case_label, seed"
        "  HAVING c > 1"
        ")",
        (run_id,),
    ).fetchone()
    return int(row["n"])


def truncation_rate(conn: sqlite3.Connection, run_id: str, llm_max_output_tokens: int) -> float:
    """Fraction of this run's llm_calls whose output_tokens hit `llm_max_output_tokens` exactly --
    a live/retrospective proxy for truncation-driven repair/retry calls. Public (not
    module-private) so both `analyze-run` and the `watch` TUI call the same implementation.

    IMPORTANT: `llm_max_output_tokens` is the cap PASSED IN, not the cap that was actually in
    effect when each historical llm_calls row was written -- `evolve` doesn't persist the cap it
    ran under per-call. If `configs/budgets.yaml`'s cap has since changed (as it did in the same
    change that added this function, 8000 -> 12000), calling this with the CURRENT config's cap
    against an OLDER run understates or hides its true truncation rate. `analyze-run`'s CLI
    caller always uses the current config by default; pass the historical cap explicitly (as this
    module's own tests do) to analyze an older run correctly."""
    row = conn.execute(
        "SELECT COUNT(*) AS total, "
        "SUM(CASE WHEN output_tokens >= ? THEN 1 ELSE 0 END) AS truncated "
        "FROM llm_calls WHERE run_id = ?",
        (llm_max_output_tokens, run_id),
    ).fetchone()
    if not row["total"]:
        return 0.0
    return float(row["truncated"] or 0) / float(row["total"])


def _cache_hit_rate(conn: sqlite3.Connection, run_id: str) -> float | None:
    """None if PR4's cache-token columns are all-NULL for this run (pre-migration data, or a
    provider that never populated them) -- distinguishes "no caching happened" from "caching
    happened but hit 0% of the time", which a 0.0 default would conflate."""
    row = conn.execute(
        "SELECT SUM(cache_read_input_tokens) AS reads, SUM(input_tokens) AS inputs, "
        "COUNT(cache_read_input_tokens) AS n_non_null "
        "FROM llm_calls WHERE run_id = ?",
        (run_id,),
    ).fetchone()
    if not row["n_non_null"]:
        return None
    total = float(row["inputs"] or 0) + float(row["reads"] or 0)
    if total == 0:
        return 0.0
    return float(row["reads"] or 0) / total


def _top2_parent_share(conn: sqlite3.Connection, run_id: str) -> float:
    rows = conn.execute(
        "SELECT parent_candidate_id, COUNT(*) AS n FROM parent_samples "
        "WHERE run_id = ? AND parent_candidate_id IS NOT NULL "
        "GROUP BY parent_candidate_id ORDER BY n DESC",
        (run_id,),
    ).fetchall()
    total = sum(r["n"] for r in rows)
    if total == 0:
        return 0.0
    top2 = sum(r["n"] for r in rows[:2])
    return top2 / total


def _runtime_percentiles(conn: sqlite3.Connection, run_id: str) -> dict[str, float]:
    rows = conn.execute(
        "SELECT elapsed_seconds FROM evaluation_events "
        "WHERE run_id = ? AND elapsed_seconds IS NOT NULL",
        (run_id,),
    ).fetchall()
    if not rows:
        return {}
    values = np.array([r["elapsed_seconds"] for r in rows], dtype=float)
    return {
        "p50": float(np.percentile(values, 50)),
        "p90": float(np.percentile(values, 90)),
        "p99": float(np.percentile(values, 99)),
    }


def median_pauc_stage3_passing(conn: sqlite3.Connection, run_id: str) -> float | None:
    """Phase 1 primary metric input (docs/phase1_plan_draft.md section 4.4): median
    `candidate_metrics.pauc` over stage3-PASSING candidates (`candidates.status = 'stage3'`,
    joined to the candidate's stage3 metrics row, which is the one Phase 1.2 writes `pauc` onto
    unconditionally for every archived candidate -- see `evolution/loop.py`). None if no
    stage3-passing candidate exists for this run, or none of them carry a non-NULL pauc (e.g. a
    pre-Phase-1.2 run)."""
    rows = conn.execute(
        "SELECT m.pauc AS pauc FROM candidates c "
        "JOIN candidate_metrics m ON m.candidate_id = c.id AND m.stage = 'stage3' "
        "WHERE c.run_id = ? AND c.status = 'stage3' AND m.pauc IS NOT NULL",
        (run_id,),
    ).fetchall()
    if not rows:
        return None
    return float(np.median(np.array([r["pauc"] for r in rows], dtype=float)))


def mean_pauc_stage3_passing(conn: sqlite3.Connection, run_id: str) -> float | None:
    """Mean of the same set `median_pauc_stage3_passing` computes over -- the plan's secondary
    "mean stage3 pauc" metric (section 4.4)."""
    rows = conn.execute(
        "SELECT m.pauc AS pauc FROM candidates c "
        "JOIN candidate_metrics m ON m.candidate_id = c.id AND m.stage = 'stage3' "
        "WHERE c.run_id = ? AND c.status = 'stage3' AND m.pauc IS NOT NULL",
        (run_id,),
    ).fetchall()
    if not rows:
        return None
    return float(np.mean(np.array([r["pauc"] for r in rows], dtype=float)))


def distinct_signatures_admitted(conn: sqlite3.Connection, run_id: str) -> int:
    """Count of distinct behavioral signatures (`candidate_metrics.signature`, written by
    `store.update_stage3_fitness` for every stage3-scored candidate, see loop.py) among this
    run's stage3-PASSING candidates -- a proxy for the plan's "distinct signatures admitted
    (new_cluster count)" secondary metric (section 4.4). `archive.insert`'s own "new_cluster" /
    "replaced_representative" / "cluster_member" outcome is a live return value, never persisted,
    so this counts unique signature VALUES actually produced instead of replaying that decision;
    the two agree on which signatures exist, just not on eviction history (an evicted cluster's
    signature still counts here, since it WAS admitted at some point)."""
    row = conn.execute(
        "SELECT COUNT(DISTINCT m.signature) AS n FROM candidates c "
        "JOIN candidate_metrics m ON m.candidate_id = c.id AND m.stage = 'stage3' "
        "WHERE c.run_id = ? AND c.status = 'stage3' AND m.signature IS NOT NULL",
        (run_id,),
    ).fetchone()
    return int(row["n"])


def intra_generation_source_distinctness(conn: sqlite3.Connection, run_id: str) -> float | None:
    """Phase 2 primary metric input (docs/ROADMAP.md Track A -- direction assignment /
    llm/directions.py; the linked plan's Phase 2 measurement gate names "intra-generation
    diversity (distinct _hash_source, distinct signatures, ...)" as the primary metric this
    computes). Mean, across this run's generations, of (distinct candidate `source_code` /
    candidates WITH source_code) within that generation -- 1.0 means every sibling in every
    generation wrote genuinely different code, 1/population means every generation collapsed onto
    one program. Averaging per-generation ratios (rather than one global distinct-count) keeps the
    metric comparable across runs with different population sizes and generation counts.

    Distinctness here uses `TRIM(source_code, <whitespace chars>)` (SQL, two-argument form) as the
    exact-match, whitespace-normalized notion of "distinct" -- the same idea as
    `evolution/loop.py::_hash_source`'s `source_code.strip()`. Deliberately NOT the one-argument
    `TRIM(source_code)`: SQLite's default only strips literal ASCII space (0x20), not tabs/
    newlines, so an LLM response's trailing `\n` (routine -- fenced code blocks almost always end
    with one) would NOT be normalized away and two otherwise-identical sources would wrongly count
    as distinct. `_TRIM_WHITESPACE_CHARS` covers the same character class Python's `str.strip()`
    treats as ASCII whitespace. No AST-level canonicalization here either, consistent with
    `_hash_source`'s own documented choice not to build one. `llm_invalid_output`/budget-stopped
    candidates (`source_code IS NULL`) are excluded -- there's no source to compare. A generation
    with zero candidates carrying source is excluded from the mean entirely (not counted as a 0),
    since it has nothing to measure. None if this run has no generation with any source-bearing
    candidate at all."""
    rows = conn.execute(
        "SELECT generation, COUNT(*) AS n, "
        "       COUNT(DISTINCT TRIM(source_code, ?)) AS n_distinct "
        "FROM candidates WHERE run_id = ? AND source_code IS NOT NULL GROUP BY generation",
        (_TRIM_WHITESPACE_CHARS, run_id),
    ).fetchall()
    ratios = [float(r["n_distinct"]) / float(r["n"]) for r in rows if r["n"]]
    if not ratios:
        return None
    return float(np.mean(np.array(ratios, dtype=float)))


def intra_generation_signature_distinctness(conn: sqlite3.Connection, run_id: str) -> float | None:
    """Signature-based sibling to `intra_generation_source_distinctness`: same per-generation-
    ratio-averaged shape, but over behavioral signatures (`candidate_metrics.signature`, written
    by `store.update_stage3_fitness` for every stage3-scored candidate -- see loop.py) rather than
    raw source text. Restricted to stage3-scored candidates (the only ones with a signature at
    all), so this measures a stricter, later-stage notion of diversity than the source metric
    (which counts every candidate that produced parseable code, whether or not it ever reached
    stage3).

    Two siblings with DIFFERENT source that happen to behave identically share one signature here
    but count as distinct in the source metric -- deterministic evaluation means the reverse can
    never happen (identical source always produces the identical signature), so for the same
    generation, signature-distinctness can never exceed source-distinctness; the gap between the
    two is exactly "different code, indistinguishable measured behavior." None if this run has no
    stage3-scored candidate at all."""
    rows = conn.execute(
        "SELECT c.generation AS generation, COUNT(*) AS n, "
        "       COUNT(DISTINCT m.signature) AS n_distinct "
        "FROM candidates c "
        "JOIN candidate_metrics m ON m.candidate_id = c.id AND m.stage = 'stage3' "
        "WHERE c.run_id = ? AND m.signature IS NOT NULL "
        "GROUP BY c.generation",
        (run_id,),
    ).fetchall()
    ratios = [float(r["n_distinct"]) / float(r["n"]) for r in rows if r["n"]]
    if not ratios:
        return None
    return float(np.mean(np.array(ratios, dtype=float)))


def stage3_reach_rate(conn: sqlite3.Connection, run_id: str) -> float | None:
    """stage3-passing candidates / candidates that reached the LLM successfully enough to have
    real source code (`candidates.source_code IS NOT NULL` -- excludes `llm_invalid_output` and
    the pre-funnel budget-stop cases, but includes `skipped_duplicate`, which did receive real
    source). None if this run has no such candidates (avoids a 0/0 division)."""
    row = conn.execute(
        "SELECT "
        "  SUM(CASE WHEN status = 'stage3' THEN 1 ELSE 0 END) AS passing, "
        "  COUNT(*) AS with_source "
        "FROM candidates WHERE run_id = ? AND source_code IS NOT NULL",
        (run_id,),
    ).fetchone()
    if not row["with_source"]:
        return None
    return float(row["passing"] or 0) / float(row["with_source"])


def mean_output_tokens_per_call(conn: sqlite3.Connection, run_id: str) -> float | None:
    """Guardrail metric (docs/phase1_plan_draft.md section 4.3): output is priced ~5x input, so a
    prompt-content change that makes the model write more/longer code is a real cost lever this
    guardrail exists to catch. None if this run made no LLM calls."""
    row = conn.execute(
        "SELECT AVG(output_tokens) AS avg_out, COUNT(*) AS n FROM llm_calls WHERE run_id = ?",
        (run_id,),
    ).fetchone()
    if not row["n"]:
        return None
    return float(row["avg_out"])


def mean_input_cost_per_call(conn: sqlite3.Connection, run_id: str, pricing: dict) -> float | None:
    """Guardrail metric (section 4.3): mean per-call cost restricted to the INPUT side (base
    input + cache write + cache read; excludes output tokens, which `mean_output_tokens_per_call`
    guards separately) -- isolates the guardrail from an output-length change inflating the
    number this checks. Recomputed per-row via `llm/provider.py::estimate_cost_usd` with
    `output_tokens=0` (rather than read from the persisted `estimated_cost_usd`, which mixes
    input+output) using each row's own `model`; a row with no pricing entry for its model is
    skipped (KeyError), not fatal, since a live DB can carry rows from an unpriced/retired model.
    `cache_creation_1h_input_tokens` isn't persisted per-call in this schema (only baked into the
    live `estimated_cost_usd` at call time), so this treats the full `cache_creation_input_tokens`
    as 5-minute-TTL-priced -- a documented, slightly-conservative-on-1h-writes simplification, not
    a schema change. None if this run made no LLM calls."""
    rows = conn.execute(
        "SELECT model, input_tokens, cache_creation_input_tokens, cache_read_input_tokens "
        "FROM llm_calls WHERE run_id = ?",
        (run_id,),
    ).fetchall()
    if not rows:
        return None
    costs = []
    for r in rows:
        try:
            costs.append(
                estimate_cost_usd(
                    r["model"],
                    r["input_tokens"] or 0,
                    0,
                    pricing,
                    r["cache_creation_input_tokens"] or 0,
                    r["cache_read_input_tokens"] or 0,
                    0,
                )
            )
        except KeyError:
            continue
    if not costs:
        return None
    return float(np.mean(np.array(costs, dtype=float)))


def parse_failure_rate(conn: sqlite3.Connection, run_id: str) -> float | None:
    """`llm_invalid_output` candidates / all candidates for this run (section 4.3) -- the model's
    output didn't parse into <hypothesis>/code even after repair retries. None if this run has no
    candidates at all."""
    row = conn.execute(
        "SELECT "
        "  SUM(CASE WHEN status = 'llm_invalid_output' THEN 1 ELSE 0 END) AS failed, "
        "  COUNT(*) AS total "
        "FROM candidates WHERE run_id = ?",
        (run_id,),
    ).fetchone()
    if not row["total"]:
        return None
    return float(row["failed"] or 0) / float(row["total"])


def stage0_rejection_rate(conn: sqlite3.Connection, run_id: str) -> float | None:
    """`rejected_at_stage0` candidates / all candidates for this run (section 4.3) -- static
    safety-validation failures. None if this run has no candidates at all."""
    row = conn.execute(
        "SELECT "
        "  SUM(CASE WHEN status = 'rejected_at_stage0' THEN 1 ELSE 0 END) AS rejected, "
        "  COUNT(*) AS total "
        "FROM candidates WHERE run_id = ?",
        (run_id,),
    ).fetchone()
    if not row["total"]:
        return None
    return float(row["rejected"] or 0) / float(row["total"])


@dataclass
class RunHealthReport:
    run_id: str
    scope_key: str | None
    total_cost_usd: float
    total_llm_calls: int
    truncation_rate: float
    cache_hit_rate: float | None
    anomalous_null_status_count: int
    duplicate_evaluation_events: int
    top2_parent_share: float
    promotion_attempts: list[dict] = field(default_factory=list)
    runtime_percentiles: dict[str, float] = field(default_factory=dict)
    budget_proximity_warnings: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    # Phase 5.0 (docs/ROADMAP.md): the current champion archive entry's reeval gap/status -- see
    # `_champion_reeval_status`/`champion_reeval.py::classify_reeval_gap`. Defaults to the
    # never_attempted-shaped ReevalGapStatus so any pre-Phase-5.0 construction site (tests
    # included) building a bare RunHealthReport keeps working unchanged.
    champion_reeval: ReevalGapStatus = field(
        default_factory=lambda: ReevalGapStatus(state="never_attempted")
    )
    # Phase A (docs/ROADMAP.md): the latest BLS<->TLS rank-correlation diagnostic
    # (`tls_correlation.py`/`ensure_tls_correlation_check`) for this run's scope. `checked=False`
    # (the default) means no check has EVER run for this scope -- distinct from a check having run
    # but `kendall_tau` being None (fewer than 2 scoreable joined items), which `checked=True`
    # with `kendall_tau=None` represents. `check_age_generations` is None whenever either the
    # check's own `generation` is NULL (every Phase A run: standalone, not tied to a live
    # generation) or this run has no recorded generation yet -- an age is only meaningful once
    # Phase B (gated, not built by this change) starts tagging checks with a generation.
    tls_correlation_checked: bool = False
    tls_correlation_kendall_tau: float | None = None
    tls_correlation_spearman_rho: float | None = None
    tls_correlation_n_items: int | None = None
    tls_correlation_check_age_generations: int | None = None
    # Quality-gap diagnostic (`data/quality_gaps.py`, `meridia quality-gap-check`). Purely
    # informational -- NEVER contributes to `flags` (see this module's TLS-correlation precedent
    # comment at its own flag-construction site for why: a diagnostic tool surfacing a concerning
    # number is a prompt for human review, not grounds for an automatic pass/fail signal). NOT
    # scoped to this run or its scope_key -- `quality_gap_checks` is deliberately not scope-keyed
    # (see store.py's schema comment), so this is a DB-wide summary, not something specific to
    # `run_id`. `checked=False` means the diagnostic has never been run against this DB at all.
    quality_gap_checked: bool = False
    quality_gap_n_stars_checked: int | None = None
    quality_gap_n_stars_over_aggregate_threshold: int | None = None
    quality_gap_last_checked_at: str | None = None
    # The exact overlap-threshold/seed `quality_gap_n_stars_over_aggregate_threshold` was filtered
    # to (see `_quality_gap_summary`'s docstring) -- surfaced explicitly so `format_report`'s
    # printed line states what was actually measured, rather than leaving a reader to assume it
    # covers every sweep ever run against this DB.
    quality_gap_over_threshold_overlap_threshold: float | None = None
    quality_gap_over_threshold_seed: int | None = None


def _total_cost_usd(conn: sqlite3.Connection, run_id: str) -> float:
    """Same query as EvolutionStore.total_cost_usd(run_id=...) -- deliberately reimplemented
    against a read-only connection rather than opening a write-capable EvolutionStore, whose
    __init__ unconditionally runs a WAL truncate-checkpoint on open (see store.py) and would
    contend with a live `evolve` process's own connection when this runs against its evolve.db,
    not just a snapshot_once() copy."""
    row = conn.execute(
        "SELECT COALESCE(SUM(estimated_cost_usd), 0.0) AS total FROM llm_calls WHERE run_id = ?",
        (run_id,),
    ).fetchone()
    return float(row["total"])


def _total_llm_calls(conn: sqlite3.Connection, run_id: str) -> int:
    row = conn.execute("SELECT COUNT(*) AS n FROM llm_calls WHERE run_id = ?", (run_id,)).fetchone()
    return int(row["n"])


def _scope_key(conn: sqlite3.Connection, run_id: str) -> str | None:
    """f"{manifest_hash}:{funnel_config_hash}:{seed}" -- see archive.py's module docstring for why
    this identifies the (non-)comparable universe a run's archive/champion lives in. None when the
    run predates the hash migration (manifest_hash/funnel_config_hash NULL)."""
    row = conn.execute(
        "SELECT manifest_hash, funnel_config_hash, seed FROM runs WHERE run_id = ?", (run_id,)
    ).fetchone()
    if row is None or row["manifest_hash"] is None or row["funnel_config_hash"] is None:
        return None
    return f"{row['manifest_hash']}:{row['funnel_config_hash']}:{row['seed']}"


def _champion_reeval_status(conn: sqlite3.Connection, run_id: str) -> ReevalGapStatus:
    """Phase 5.0 (docs/ROADMAP.md): the champion re-evaluation gap/status for `analyze-run`.

    Phase 5.5-A3 (docs/ROADMAP.md): resolves "the champion" via the SAME promotion-gate-verified
    rule `evolution/store.py::get_resumable_champion` uses (the most recent
    `generations.champion_candidate_id` ever recorded for this exact scope identity) -- NOT
    `archive.py::Archive.best()`'s fitness-argmax (the sampleable entry with the highest
    fitness), which ignores `promotion_attempts` entirely and can surface a candidate the
    promotion gate explicitly rejected. Reimplemented against this read-only connection via
    `resolve_champion_candidate_id_readonly` rather than opening a write-capable
    EvolutionStore/Archive against a potentially-live evolve.db (same reasoning as
    `_total_cost_usd`'s docstring). Returns `ReevalGapStatus(state='never_attempted')` if the run
    predates the hash migration (no manifest_hash/funnel_config_hash to scope by) or there is no
    archive row for the resolved champion (baseline champion with no seeded baseline row, or a
    resolved candidate_id whose archive row was since evicted) -- distinct from a real archive
    row that has simply never been re-evaluated, but reported identically since there is nothing
    more to say in either case."""
    run_row = conn.execute(
        "SELECT manifest_hash, funnel_config_hash, seed FROM runs WHERE run_id = ?", (run_id,)
    ).fetchone()
    if run_row is None or run_row["manifest_hash"] is None or run_row["funnel_config_hash"] is None:
        return ReevalGapStatus(state="never_attempted")
    manifest_hash = run_row["manifest_hash"]
    funnel_config_hash = run_row["funnel_config_hash"]
    seed = run_row["seed"]
    scope_key = f"{manifest_hash}:{funnel_config_hash}:{seed}"
    champion_candidate_id = resolve_champion_candidate_id_readonly(
        conn, manifest_hash, seed, funnel_config_hash
    )
    row = conn.execute(
        "SELECT candidate_id, fitness, reeval_fitness, reeval_pauc, reeval_candidate_id, "
        "       reeval_status "
        "FROM archive WHERE scope_key = ? AND status IN (?, ?) AND candidate_id IS ? "
        "ORDER BY fitness DESC, cluster_signature ASC LIMIT 1",
        (scope_key, ACTIVE_STATUS, BASELINE_STATUS, champion_candidate_id),
    ).fetchone()
    if row is None:
        return ReevalGapStatus(state="never_attempted")
    return classify_reeval_gap(dict(row))


def _tls_correlation_check(conn: sqlite3.Connection, scope_key: str | None) -> dict | None:
    """Latest `tls_correlation_checks` row for this run's scope (Phase A, docs/ROADMAP.md), or
    None if no check has ever run for this scope -- including when the run predates the hash
    migration and has no scope_key at all. `build_run_health_report`'s "never run" treatment
    depends on this distinction, not a flag or silence."""
    if scope_key is None:
        return None
    row = conn.execute(
        "SELECT generation, n_items, kendall_tau, spearman_rho "
        "FROM tls_correlation_checks WHERE scope_key = ? ORDER BY id DESC LIMIT 1",
        (scope_key,),
    ).fetchone()
    return dict(row) if row is not None else None


def _quality_gap_summary(conn: sqlite3.Connection) -> dict | None:
    """Global summary of `quality_gap_checks` -- NOT scope-keyed, NOT run-keyed (see that table's
    schema comment in `store.py`: it's a pure function of the cached raw FITS + injection seed +
    case, independent of `funnel_config_hash` or any `evolve` run). None if the diagnostic has
    never been run against this DB at all. Purely informational -- see `format_report`'s printed
    line -- never contributes to `flags`.

    `n_stars_over_threshold` is filtered to rows matching the DEFAULT `overlap_threshold_transit_
    durations` and `seed` (`DEFAULT_OVERLAP_THRESHOLD_TRANSIT_DURATIONS`/`DEFAULT_SWEEP_SEED`,
    `data/quality_gaps.py`), NOT a bare DB-wide count across every invocation. `insert_quality_gap_
    check` has no dedup guard and every sweep's rows persist forever, so an exploratory sweep run
    with a non-default `--overlap-threshold` (a wider window flags more transits as "overlapping")
    or a different `--seed` (a different injection-parameter realization) would otherwise mix
    indistinguishably into this count, permanently inflating it with no way to retract short of
    manual DB deletion -- and a reader would have no way to tell an inflated exploratory number
    from a real one. `n_stars` (the total-checked count) is intentionally left unfiltered, since it
    is just "has this diagnostic ever run", not a threshold-sensitive aggregate."""
    from meridia.data.quality_gaps import (
        DEFAULT_AGGREGATE_FLAG_FRACTION,
        DEFAULT_OVERLAP_THRESHOLD_TRANSIT_DURATIONS,
        DEFAULT_SWEEP_SEED,
    )

    try:
        row = conn.execute(
            "SELECT COUNT(DISTINCT tic_id) AS n_stars, MAX(created_at) AS last_checked_at "
            "FROM quality_gap_checks"
        ).fetchone()
    except sqlite3.OperationalError:
        # DB predates this table (init_schema not yet re-run against it) -- same as "never run".
        return None
    if row is None or not row["n_stars"]:
        return None
    over_threshold_row = conn.execute(
        "SELECT COUNT(DISTINCT tic_id) AS n FROM quality_gap_checks "
        "WHERE case_label IS NOT NULL AND fraction_transits_affected >= ? "
        "AND overlap_threshold_transit_durations = ? AND seed = ?",
        (
            DEFAULT_AGGREGATE_FLAG_FRACTION,
            DEFAULT_OVERLAP_THRESHOLD_TRANSIT_DURATIONS,
            DEFAULT_SWEEP_SEED,
        ),
    ).fetchone()
    return {
        "n_stars": row["n_stars"],
        "last_checked_at": row["last_checked_at"],
        "n_stars_over_threshold": over_threshold_row["n"] if over_threshold_row is not None else 0,
        "over_threshold_overlap_threshold": DEFAULT_OVERLAP_THRESHOLD_TRANSIT_DURATIONS,
        "over_threshold_seed": DEFAULT_SWEEP_SEED,
    }


def _current_generation(conn: sqlite3.Connection, run_id: str) -> int | None:
    row = conn.execute(
        "SELECT MAX(generation) AS g FROM generations WHERE run_id = ?", (run_id,)
    ).fetchone()
    return row["g"] if row is not None else None


def build_run_health_report(
    db_path: Path,
    run_id: str,
    llm_max_output_tokens: int,
    max_external_spend_usd: float | None = None,
) -> RunHealthReport:
    """Pure read-only report -- opens its own read-only connection (never EvolutionStore's write
    connection), safe to run against a live-writing `evolve.db` or a `snapshot_once()` copy."""
    conn = _connect(db_path)
    try:
        scope_key = _scope_key(conn, run_id)
        total_cost_usd = _total_cost_usd(conn, run_id)
        total_llm_calls = _total_llm_calls(conn, run_id)
        truncation_rate_value = truncation_rate(conn, run_id, llm_max_output_tokens)
        cache_hit_rate = _cache_hit_rate(conn, run_id)
        anomalous_null_status_count = count_anomalous_null_status(conn, run_id)
        duplicate_evaluation_events = count_duplicate_evaluation_events(conn, run_id)
        top2_parent_share = _top2_parent_share(conn, run_id)
        runtime_percentiles = _runtime_percentiles(conn, run_id)
        champion_reeval = _champion_reeval_status(conn, run_id)
        tls_check = _tls_correlation_check(conn, scope_key)
        quality_gap_summary = _quality_gap_summary(conn)
        current_generation = _current_generation(conn, run_id)
    finally:
        conn.close()

    promotion_attempts = load_promotion_attempts(db_path, run_id=run_id).to_dict("records")

    flags = []
    if truncation_rate_value > TRUNCATION_RATE_FLAG:
        flags.append(
            f"truncation_rate {truncation_rate_value:.1%} exceeds {TRUNCATION_RATE_FLAG:.0%} -- "
            "many LLM calls are hitting llm_max_output_tokens"
        )
    if top2_parent_share > TOP2_PARENT_SHARE_FLAG:
        flags.append(
            f"top2_parent_share {top2_parent_share:.1%} exceeds {TOP2_PARENT_SHARE_FLAG:.0%} -- "
            "archive parent sampling may be over-exploiting a small set of candidates"
        )
    if duplicate_evaluation_events > DUPLICATE_EVAL_EVENTS_FLAG:
        flags.append(
            f"{duplicate_evaluation_events} duplicate evaluation_events rows -- the "
            "(candidate_id, stage, tic_id, case_label, seed) unique index may be missing"
        )
    if (
        cache_hit_rate is not None
        and cache_hit_rate < CACHE_HIT_RATE_FLAG
        and total_llm_calls >= CACHE_FLAG_MIN_CALLS
    ):
        flags.append(
            f"cache_hit_rate {cache_hit_rate:.1%} below {CACHE_HIT_RATE_FLAG:.0%} across "
            f"{total_llm_calls} calls -- prompt caching may have silently regressed"
        )

    budget_proximity_warnings = []
    if max_external_spend_usd is not None and max_external_spend_usd > 0:
        proximity = total_cost_usd / max_external_spend_usd
        if proximity >= 0.8:
            budget_proximity_warnings.append(
                f"total_cost_usd ${total_cost_usd:.2f} is {proximity:.0%} of "
                f"max_external_spend_usd ${max_external_spend_usd:.2f}"
            )

    # Phase 5.0: surface a non-nominal champion reeval state as a flag (visible under "Flags:"),
    # same treatment as every other tripwire above -- 'never_attempted' and a non-regressive 'ok'
    # gap are left as plain informational lines in format_report, not flagged.
    if champion_reeval.state == "stale":
        flags.append(
            "REEVAL STALE: the archived champion's representative changed since its last "
            "re-evaluation (novelty_mode=grid representative swap) -- the stored reeval_fitness "
            "no longer corresponds to the current representative candidate; re-run the reeval "
            "before trusting any gap number"
        )
    elif champion_reeval.state == "failed":
        flags.append(
            f"REEVAL FAILED: the champion's most recent re-evaluation attempt did not complete "
            f"(reeval_status={champion_reeval.detail}) -- reeval_fitness reflects an earlier "
            "attempt (if any), not this one"
        )
    elif (
        champion_reeval.state == "ok"
        and champion_reeval.gap is not None
        and champion_reeval.gap < 0
    ):
        flags.append(
            f"REEVAL GAP: champion's fresh-seed re-evaluation scored {champion_reeval.gap:+.4f} "
            "below its stored (promotion-time) fitness -- optimizer's-curse overstatement of the "
            "promoted score"
        )

    # Phase 5.5-B (docs/ROADMAP.md): surface the pre-promotion reliability gate's outcome without
    # requiring a manual DB query, same "must be visible, not just logged" goal Phase 5.0 stated
    # for champion_reeval above. `gate_ran=1, gate_passed=0` rows are genuine, real-data-backed
    # vetoes -- distinct from and more severe than `gate_ran=0` rows (infra/inconclusive results
    # the gate allowed through anyway, per check_promotion_candidate's fail-open policy) -- the two
    # are reported as separate flags so a real veto is never buried among routine infra noise.
    gate_failures = [
        a for a in promotion_attempts if a.get("gate_ran") and not a.get("gate_passed")
    ]
    gate_inconclusive = [
        a for a in promotion_attempts if a.get("gate_ran") == 0 and a.get("gate_infra_error")
    ]
    if gate_failures:
        flags.append(
            f"PROMOTION GATE FAILED: {len(gate_failures)} promotion attempt(s) this run were "
            "vetoed by the pre-promotion real-data reliability gate (5.5-B) -- see "
            "promotion_attempts.gate_infra_error/gate_inverted_far/gate_inverted_scrambled_far "
            "for detail"
        )
    if gate_inconclusive:
        flags.append(
            f"promotion gate inconclusive {len(gate_inconclusive)} time(s) this run (MAST/timeout/"
            "too-few-stars) -- promotion was allowed to proceed each time (fail-open policy); see "
            "promotion_attempts.gate_infra_error for detail"
        )

    # Phase A (docs/ROADMAP.md): surface the BLS<->TLS rank-correlation diagnostic the same way
    # champion_reeval and the promotion gate are surfaced above -- must be visible, not just
    # queryable by hand. A low tau is a flag for human review, not an automatic gate change (the
    # stage-2 gate/generation-0 seeding stay BLS-relative regardless -- see this plan's explicit
    # non-goals).
    if tls_check is not None and tls_check["kendall_tau"] is not None:
        tau = tls_check["kendall_tau"]
        if tau < TLS_CORRELATION_LOW_FLAG:
            flags.append(
                f"TLS CORRELATION LOW: BLS-vs-TLS Kendall's tau {tau:.3f} is below "
                f"{TLS_CORRELATION_LOW_FLAG:.1f} on this scope's validation universe -- the "
                "stage-2 gate's BLS-relative selection pressure may be diverging from the "
                "endpoint's TLS-relative confirmatory metric. This is a flag for human review, "
                "not an automatic gate change."
            )

    tls_correlation_check_age_generations = None
    if (
        tls_check is not None
        and tls_check["generation"] is not None
        and current_generation is not None
    ):
        tls_correlation_check_age_generations = current_generation - tls_check["generation"]

    return RunHealthReport(
        run_id=run_id,
        scope_key=scope_key,
        total_cost_usd=total_cost_usd,
        total_llm_calls=total_llm_calls,
        truncation_rate=truncation_rate_value,
        cache_hit_rate=cache_hit_rate,
        anomalous_null_status_count=anomalous_null_status_count,
        duplicate_evaluation_events=duplicate_evaluation_events,
        top2_parent_share=top2_parent_share,
        promotion_attempts=promotion_attempts,
        runtime_percentiles=runtime_percentiles,
        budget_proximity_warnings=budget_proximity_warnings,
        flags=flags,
        champion_reeval=champion_reeval,
        tls_correlation_checked=tls_check is not None,
        tls_correlation_kendall_tau=tls_check["kendall_tau"] if tls_check is not None else None,
        tls_correlation_spearman_rho=tls_check["spearman_rho"] if tls_check is not None else None,
        tls_correlation_n_items=tls_check["n_items"] if tls_check is not None else None,
        tls_correlation_check_age_generations=tls_correlation_check_age_generations,
        quality_gap_checked=quality_gap_summary is not None,
        quality_gap_n_stars_checked=(
            quality_gap_summary["n_stars"] if quality_gap_summary is not None else None
        ),
        quality_gap_n_stars_over_aggregate_threshold=(
            quality_gap_summary["n_stars_over_threshold"]
            if quality_gap_summary is not None
            else None
        ),
        quality_gap_last_checked_at=(
            quality_gap_summary["last_checked_at"] if quality_gap_summary is not None else None
        ),
        quality_gap_over_threshold_overlap_threshold=(
            quality_gap_summary["over_threshold_overlap_threshold"]
            if quality_gap_summary is not None
            else None
        ),
        quality_gap_over_threshold_seed=(
            quality_gap_summary["over_threshold_seed"] if quality_gap_summary is not None else None
        ),
    )


def most_recent_run_id(db_path: Path) -> str | None:
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT run_id FROM runs ORDER BY started_at DESC LIMIT 1").fetchone()
        return row["run_id"] if row else None
    finally:
        conn.close()


def format_report(report: RunHealthReport) -> str:
    lines = [
        f"Run health report: {report.run_id}",
        f"  Scope: {report.scope_key or '(unknown -- run predates the hash migration)'}",
        f"  Total cost: ${report.total_cost_usd:.4f} ({report.total_llm_calls} LLM calls)",
        f"  Truncation rate: {report.truncation_rate:.1%} "
        "(against the currently-configured cap -- pass the historical cap explicitly for an "
        "older run if llm_max_output_tokens has since changed)",
        "  Cache hit rate: "
        + (f"{report.cache_hit_rate:.1%}" if report.cache_hit_rate is not None else "n/a"),
        f"  Anomalous NULL-status rows: {report.anomalous_null_status_count}",
        f"  Duplicate evaluation_events: {report.duplicate_evaluation_events}",
        f"  Top-2 parent share: {report.top2_parent_share:.1%}",
        f"  Promotion attempts: {len(report.promotion_attempts)}",
    ]
    cr = report.champion_reeval
    if cr.state == "never_attempted":
        lines.append("  Champion reeval: never attempted")
    elif cr.state == "stale":
        lines.append("  Champion reeval: STALE (representative changed since last re-evaluation)")
    elif cr.state == "failed":
        lines.append(f"  Champion reeval: FAILED (reeval_status={cr.detail})")
    elif cr.gap is not None:
        lines.append(f"  Champion reeval gap: {cr.gap:+.4f} (reeval_fitness - fitness)")
    else:
        lines.append("  Champion reeval: ok (no gap computed)")
    if not report.tls_correlation_checked:
        lines.append("  TLS correlation check: never run")
    else:
        tau_text = (
            f"{report.tls_correlation_kendall_tau:.4f}"
            if report.tls_correlation_kendall_tau is not None
            else "n/a"
        )
        rho_text = (
            f"{report.tls_correlation_spearman_rho:.4f}"
            if report.tls_correlation_spearman_rho is not None
            else "n/a"
        )
        age_text = (
            f", generation {report.tls_correlation_check_age_generations:+d} vs current"
            if report.tls_correlation_check_age_generations is not None
            else ""
        )
        lines.append(
            f"  TLS correlation check: Kendall's tau={tau_text}, Spearman's rho={rho_text}, "
            f"n_items={report.tls_correlation_n_items}{age_text}"
        )
    if not report.quality_gap_checked:
        lines.append("  Quality-gap check: never run (diagnostic only, not a gate)")
    else:
        from meridia.data.quality_gaps import DEFAULT_AGGREGATE_FLAG_FRACTION

        lines.append(
            f"  Quality-gap check (diagnostic only, not a gate): "
            f"{report.quality_gap_n_stars_checked} star(s) checked across this DB (not "
            f"scope-keyed), {report.quality_gap_n_stars_over_aggregate_threshold} at/above the "
            f"{DEFAULT_AGGREGATE_FLAG_FRACTION:.0%} aggregate transit-overlap threshold on some "
            f"case (measured at overlap_threshold="
            f"{report.quality_gap_over_threshold_overlap_threshold}, seed="
            f"{report.quality_gap_over_threshold_seed} -- other --overlap-threshold/--seed sweeps "
            f"are excluded from this count), last checked {report.quality_gap_last_checked_at}"
        )
    if report.runtime_percentiles:
        p = report.runtime_percentiles
        lines.append(
            f"  Eval runtime (s): p50={p['p50']:.3f} p90={p['p90']:.3f} p99={p['p99']:.3f}"
        )
    if report.budget_proximity_warnings:
        lines.append("  Budget warnings:")
        lines.extend(f"    - {w}" for w in report.budget_proximity_warnings)
    if report.flags:
        lines.append("  Flags:")
        lines.extend(f"    - {f}" for f in report.flags)
    else:
        lines.append("  Flags: none")
    return "\n".join(lines)

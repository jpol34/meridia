from __future__ import annotations

import contextlib
import hashlib
import os
import threading
import time as time_module
import uuid
import warnings
from collections.abc import Callable
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from meridia.data.dataset_manifest import DatasetManifest
from meridia.data.splits import SplitName
from meridia.detectors.base import TransitDetector
from meridia.detectors.baseline.bls import BLSDetector
from meridia.evaluation.baseline_benchmark import recall_by_case, run_baseline_benchmark
from meridia.evaluation.benchmark import REAL_FAR_CASE
from meridia.evaluation.controls import (
    control_realization_seeds,
    real_far_realization_seeds,
    scramble_control_flux,
)
from meridia.evaluation.promotion_gate import PromotionGateResult, check_promotion_candidate
from meridia.evaluation.reliability_check import (
    format_reliability_report,
    persist_reliability_check,
    run_reliability_check,
)
from meridia.evaluation.reliability_transforms import real_far_realizations
from meridia.evolution.archive import (
    ACTIVE_STATUS,
    REFERENCE_STATUS,
    Archive,
    ArchiveEntry,
    SelectionConfig,
    _hash64,
)
from meridia.evolution.budgets import Budgets, BudgetTracker
from meridia.evolution.carry_over import carry_over_archive
from meridia.evolution.champion_reeval import reevaluate_champion
from meridia.evolution.concurrency import CPU_SCALING_ENV_VAR, resolve_concurrency
from meridia.evolution.context import (
    format_recall_delta,
    monotonicity_warning,
    recall_delta_vs_baseline,
)
from meridia.evolution.failure_artifacts import FailureArtifact, artifacts_from_rows
from meridia.evolution.fitness import (
    concrete_misses,
    item_universe_from_rows,
    matched_fpr_threshold,
    partial_auc,
    unique_failures,
)
from meridia.evolution.funnel import (
    CandidateFunnelResult,
    EvaluationEvent,
    FunnelConfig,
    _PreparedStarCache,
    real_far_stars,
    recall_score_from_recall_by_case,
    run_funnel,
)
from meridia.evolution.property_checks import PropertyCheckConfig
from meridia.evolution.racing import resolve_near_tie
from meridia.evolution.statistics import (
    PairedBootstrapResult,
    holm_reject,
    paired_bootstrap_delta,
)
from meridia.evolution.store import EvolutionStore
from meridia.evolution.tls_correlation import TlsCorrelationStats, compute_tls_correlation
from meridia.injection.sampling import INJECTION_SCHEME_VERSION
from meridia.llm.directions import UNSPECIFIED_AXIS, direction_for, normalize_approach_axis
from meridia.llm.prompt_config import PromptingConfig
from meridia.llm.prompts import (
    _REPAIR_SUFFIX,
    SYSTEM_PROMPT,
    build_generation_prompt,
    build_program_block,
    build_system_prompt,
    build_validation_repair_message,
    extract_approach,
    extract_hypothesis_and_code,
)
from meridia.llm.provider import LLMProvider, estimate_cost_usd
from meridia.sandbox.pool import CandidateWorkerPool
from meridia.sandbox.validate import validate_candidate_source
from meridia.utils.cpu import CPU_BUDGET_ENV_VAR, detect_cpu_budget
from meridia.utils.filelock import lock_is_stale

BASELINE_SOURCE_DESCRIPTION = (
    "BLS baseline (astropy.timeseries.BoxLeastSquares) -- see src/meridia/detectors/baseline/bls.py"
)

_RUN_LOCK_POLL_SECONDS = 0.05
# Short on purpose, unlike cache.py's manifest lock -- this lock is held for a WHOLE run
# (potentially hours), so a second invocation racing the same run_id should fail fast rather than
# block. The timeout only bridges a genuinely transient race at startup.
_RUN_LOCK_ACQUIRE_TIMEOUT_SECONDS = 2.0


class ResumeTargetNotFoundError(RuntimeError):
    """Raised when `resume=True` but no unfinished prior run matches
    (manifest_hash, seed, funnel_config_hash) -- either no run exists in scope at all, or the
    most recent one in scope already finished normally."""


class RunAlreadyInProgressError(RuntimeError):
    """Raised when `run_evolution` can't acquire the lock for `run_id` -- another invocation
    (a still-running original process, or a racing concurrent resume) already holds it."""


class ResumeConfigMismatchError(RuntimeError):
    """Raised when `--resume` targets a run whose stored `population`/`model` don't match this
    invocation's -- resuming with different values would silently shift archive-sampling dynamics
    and per-generation LLM-call semantics mid-run while the `runs` row (never updated on resume)
    keeps reporting the ORIGINAL invocation's config."""


@contextlib.contextmanager
def _run_lock(cache_dir: Path, run_id: str):
    """Cross-process advisory lock (same `O_CREAT | O_EXCL` pattern as
    `data/cache.py::CacheManifest._locked`) preventing two `run_evolution` invocations from
    racing on the same `run_id`. Fresh runs get a new `uuid4()` `run_id` per invocation, which
    made this practically impossible before resume was added -- resume deliberately reuses
    `run_id`, and `generations` has no uniqueness constraint on `(run_id, generation)`, so two
    concurrent invocations against the same `run_id` could otherwise both compute the same
    `start_generation` and insert conflicting rows. The lock file records the holder's PID so a
    process that was hard-killed (not a normal Python exception, which `finally` already handles)
    doesn't block every future resume attempt forever -- `_lock_is_stale` detects that case and
    the lock is reclaimed."""
    lock_path = Path(cache_dir) / f"run_{run_id}.lock"
    deadline = time_module.monotonic() + _RUN_LOCK_ACQUIRE_TIMEOUT_SECONDS
    fd = None
    while fd is None:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            if lock_is_stale(lock_path):
                lock_path.unlink(missing_ok=True)
                continue
            if time_module.monotonic() >= deadline:
                raise RunAlreadyInProgressError(
                    f"run {run_id} already in progress (lock held at {lock_path})"
                ) from exc
            time_module.sleep(_RUN_LOCK_POLL_SECONDS)
    os.write(fd, str(os.getpid()).encode("utf-8"))
    try:
        yield
    finally:
        os.close(fd)
        lock_path.unlink(missing_ok=True)


def _hash_source(source_code: str) -> str:
    """Exact-match (not fuzzy) fingerprint for duplicate-candidate detection -- whitespace at the
    ends of the whole module is normalized away, but no AST-level canonicalization, since a looser
    similarity notion would need its own tuning and risks misclassifying genuinely different
    candidates as duplicates."""
    return hashlib.sha256(source_code.strip().encode("utf-8")).hexdigest()


def _joined(messages: list[dict]) -> str:
    """Flattens a conversation into one string for the budget tracker's length-based worst-case
    cost estimate -- it only needs "roughly how much text," not the real wire format. `content`
    is usually a plain string, but the first user message uses a list of content blocks (to place
    `cache_control` breakpoints on the shared archive-digest prefix and on the remaining
    parent/inspiration text -- see `build_generation_prompt`), so both shapes need handling here."""
    parts = []
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            parts.append(content)
        else:
            parts.append("\n".join(block["text"] for block in content))
    return "\n".join(parts)


def _hash_manifest(manifest: DatasetManifest) -> str:
    """Content fingerprint of a dataset manifest, used to scope baseline-cache and
    champion-resume lookups to the EXACT manifest that produced them -- not just `dataset_name`,
    which is a user-chosen string with no uniqueness guarantee (nothing stops pointing a
    different --dataset-manifest file with a different star list/split assignment at an existing
    evolve.db under the same dataset_name). Excludes `created_at`, which changes on every
    re-save of an otherwise-identical manifest and would defeat caching for no reason. Exact-match
    only (not fuzzy), same reasoning as _hash_source: a looser "close enough" notion would need
    its own tuning and risks silently reusing a stale result."""
    payload = manifest.model_dump_json(exclude={"created_at"})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _hash_funnel_config(funnel_config: FunnelConfig) -> str:
    """Content fingerprint of the funnel config PLUS the baseline BLSDetector's own constructor
    defaults PLUS the injection sampler's own scheme version, used alongside _hash_manifest to
    scope baseline-cache/reference-cache/archive-scope/champion-resume lookups. Must include
    stage3_injection_seeds in particular -- it determines how many/which seeded VALIDATION
    baseline runs get computed (see run_evolution's stage3_seeds derivation) -- but hashing the
    whole config is simpler and no less correct than cherry-picking fields, and stays correct if
    a future field is added that also affects baseline computation. BLSDetector's params (min/
    max_period_days, n_periods, duration_days, n_top_candidates) aren't part of FunnelConfig but
    DO affect run_baseline_benchmark's output -- they're currently hardcoded (not
    user-configurable), so this is latent today, but a future BLS-tuning change reused against an
    old evolve.db should bust the cache rather than silently serve a stale baseline.
    INJECTION_SCHEME_VERSION (injection/sampling.py) is included for the same reason: it isn't
    part of FunnelConfig either, but a change to the injection distribution itself (impact
    parameter range, eccentricity/limb-darkening priors, ...) makes every cached baseline/
    reference row, archive scope, and resumable champion computed under the old distribution
    non-comparable to freshly sampled ones -- this must bust the cache, not silently mix them."""
    detector = BLSDetector()
    detector_payload = repr(
        (
            detector.min_period_days,
            detector.max_period_days,
            detector.n_periods,
            tuple(detector.duration_days),
            detector.n_top_candidates,
            INJECTION_SCHEME_VERSION,
        )
    )
    payload = funnel_config.model_dump_json() + detector_payload
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def scope_key_for(manifest: DatasetManifest, funnel_config: FunnelConfig, seed: int) -> str:
    """Public wrapper around the archive scope_key formula (see archive.py's module docstring) --
    callers outside this module (CLI printing, carry-over) should compute it this way rather than
    duplicating `_hash_manifest`/`_hash_funnel_config` calls inline."""
    return f"{_hash_manifest(manifest)}:{_hash_funnel_config(funnel_config)}:{seed}"


def _hash_selection_config(selection: SelectionConfig) -> str:
    """Content fingerprint of the archive-selection config (q, temperature schedule,
    pauc_regression_tolerance, ...), alongside _hash_manifest/_hash_funnel_config -- a change here
    (e.g. q) makes prior fitness/threshold values not directly comparable, so resume/cache lookups
    should not silently span a config change. SelectionConfig is already a pydantic BaseModel, so
    (unlike _hash_funnel_config) no extra payload beyond model_dump_json is needed."""
    return hashlib.sha256(selection.model_dump_json().encode("utf-8")).hexdigest()


def _hash_prompting_config(prompting: PromptingConfig) -> str:
    """Content fingerprint of Phase 1's PromptingConfig, alongside _hash_manifest/
    _hash_funnel_config/_hash_selection_config -- persisted on `runs.prompting_config_hash` so
    --resume can detect (and refuse) a mid-run prompt-content change instead of silently mixing
    prompt regimes within one run's archive/promotion history. Deliberately NOT part of
    scope_key_for/_hash_manifest/_hash_funnel_config: prompt content doesn't change the
    signature/fitness universe those hash the archive by (see
    test_prompting_config_does_not_affect_scope_key)."""
    return hashlib.sha256(prompting.model_dump_json().encode("utf-8")).hexdigest()


def _hash_property_check_config(property_check: PropertyCheckConfig) -> str:
    """Content fingerprint of Phase 3.2's PropertyCheckConfig, alongside _hash_prompting_config --
    persisted on `runs.property_check_config_hash` so --resume can detect a mid-run property-check
    config change. Deliberately NOT part of scope_key_for/_hash_funnel_config: a property-check
    dial only changes which candidates get admitted past stage1, never the signature/fitness
    universe the archive scope hashes by, and it must not invalidate baseline_cache/reference_cache
    or bust an in-flight champion-resume the way a FunnelConfig field would."""
    return hashlib.sha256(property_check.model_dump_json().encode("utf-8")).hexdigest()


@dataclass
class GenerationRecord:
    generation: int
    champion_candidate_id: int | None  # None = still the BLS baseline
    champion_recall_score: float | None
    promoted: bool
    candidates_tried: int


@dataclass
class EvolutionSummary:
    generations_run: int
    champion_history: list[GenerationRecord] = field(default_factory=list)
    total_cost_usd: float = 0.0
    total_llm_calls: int = 0
    stop_reason: str | None = None
    final_champion_source: str = BASELINE_SOURCE_DESCRIPTION
    final_champion_recall_score: float | None = None


@dataclass
class _CandidateEvalResult:
    candidate_id: int | None
    passed: bool
    recall_score: float | None
    source_code: str | None
    stage3_records: list[dict] | None
    stage2_records: list[dict] | None
    dev_score: float | None
    stop_reason: str | None
    stage3_raw_rows: list[dict] | None = None
    hypothesis: str | None = None
    # Phase 3 (docs/ROADMAP.md 3.1): this candidate's normalized `<approach>` self-declaration
    # (llm/prompts.py::extract_approach + llm/directions.py::normalize_approach_axis), or None for
    # every result shape that predates a real LLM reply (a stop-reason abort, an unparseable reply,
    # a `future.exception()` fallback). TRAILING field, deliberately: every construction site below
    # builds this dataclass POSITIONALLY, so inserting a field anywhere else would silently
    # misalign the fields after it.
    approach_axis: str | None = None


def _pauc_gate_note_for(entry: ArchiveEntry) -> str | None:
    """None unless this archive representative was blocked from champion promotion for a
    pAUC(q) regression beyond tolerance (loop.py's promotion gate, formerly the FPR gate from
    PR #43, renamed in Phase 0.1 -- see fitness.py::partial_auc) -- see
    llm/prompts.py::build_program_block's pauc_gate_note param.

    Phase 1.2: `entry.pauc` is now computed unconditionally for every archived candidate and can
    be OVERWRITTEN by a later `replaced_representative` insert (a shorter program with the same
    behavioral signature) -- so it no longer necessarily reflects the value that was gated at
    insertion time. The note therefore cites `pauc_gated_vs_champion_pauc` (the historical,
    point-in-time comparison value, never overwritten independently of the gate flag -- see
    `store.py::update_archive_representative`'s docstring) as "at the time", rather than implying
    `entry.pauc` itself is that historical value."""
    real_far_note = _real_far_note_for(entry)
    if not entry.pauc_gated:
        # A real_far penalty is worth surfacing on its own, even for an entry that was never
        # pAUC-gated -- it is a different and (for Phase 5.5's purposes) more important failure.
        return real_far_note
    current_pauc_text = f"{entry.pauc:.0%}" if entry.pauc is not None else "an unknown value"
    champion_pauc_text = (
        f"{entry.pauc_gated_vs_champion_pauc:.0%}"
        if entry.pauc_gated_vs_champion_pauc is not None
        else "an unknown value"
    )
    return (
        f"was gated at insertion: its pAUC(q) was {current_pauc_text} vs champion "
        f"{champion_pauc_text} at the time, beyond the regression tolerance. If you build on it, "
        "fix the scoring/threshold change that caused this, don't carry it forward unchanged."
        + (f" Also, {real_far_note}" if real_far_note else "")
    )


def _real_far_note_for(entry: ArchiveEntry) -> str | None:
    """Phase 5.5-F: a one-line archive-digest note whenever this entry's fitness was actually
    REDUCED by the held-out real-noise false-alarm penalty (`far_penalty < 1`).

    Rendered through the existing `pauc_gate_note` channel rather than a new prompt parameter, so
    llm/prompts.py needs no change. Deliberately states the penalized fitness alongside the
    unpenalized recall, because seeing only the product is exactly what makes a reliability
    failure look like a capability failure -- the ambiguity Phase 5.5 exists to remove."""
    if entry.far_penalty is None or entry.far_penalty >= 1.0 or entry.far_real is None:
        return None
    recall_text = f"{entry.f_recall:.3f}" if entry.f_recall is not None else "an unknown value"
    return (
        f"its real-noise false-alarm rate on held-out DEV stars was {entry.far_real:.0%}, "
        f"which scaled its fitness by {entry.far_penalty:.2f} (recall alone was {recall_text}, "
        f"scored {entry.fitness:.3f}). It fires on real, transit-free light curves. Fix that "
        "before chasing more recall -- a detector that flags inverted real noise has not found "
        "anything."
    )


@dataclass(frozen=True)
class _GenerationPromptContext:
    """Everything a generation's slots need to build their prompts, computed ONCE in the main
    thread before the ThreadPoolExecutor fan-out (see run_evolution) -- the load-bearing piece of
    Phase 1's determinism contract (docs/phase1_plan_draft.md D6): every worker thread reads this
    object read-only and performs NO store reads of its own for prompt construction, closing the
    budget_summary race this type was introduced to fix (see _budget_summary).

    `stage3_rows_by_candidate` and `failure_artifacts_by_parent` are placeholders for Phase 1.1
    and 1.3 respectively -- PR-1 declares the field (empty dict) so those PRs only need to
    populate it, never touch this dataclass's shape or _evaluate_one_candidate's signature again.
    Key `None` in `stage3_rows_by_candidate` is reserved for the baseline's rows."""

    digest: str
    best_entry: ArchiveEntry
    budget_summary: str
    prompting: PromptingConfig
    stage3_rows_by_candidate: dict[int | None, list[dict]] = field(default_factory=dict)
    # Phase 1.3: populated once per generation (main thread, pre-fan-out) by
    # `store.get_recent_rejected_candidates` -> `artifacts_from_rows`, grouped by `parent_id`
    # (key `None` = children of the baseline) and truncated to `prompting.failure_artifacts_per_parent`
    # per parent. See `_program_block_for`'s `is_parent` gate for the show-once (D8) wiring.
    failure_artifacts_by_parent: dict[int | None, list[FailureArtifact]] = field(
        default_factory=dict
    )
    # Phase 1.2: SelectionConfig.q, needed by _program_block_for to label the pAUC(q) line and
    # its chance-floor/perfect anchors. Defaulted to SelectionConfig's own default (0.10) so
    # existing test-only construction sites predating this field keep working unchanged.
    selection_q: float = 0.10
    # 1.5: `build_system_prompt(prompting.include_domain_science_block)`, computed ONCE per run
    # (not per call) in `run_evolution` -- see `_evaluate_one_candidate`, which uses this instead
    # of the bare `SYSTEM_PROMPT` import for both the live call and the persisted `prompt_text`.
    # Defaults to `SYSTEM_PROMPT` so existing tests that build a bare `_GenerationPromptContext`
    # (without this field) still see today's behavior.
    system_prompt: str = SYSTEM_PROMPT
    # Phase 2.1/2.2: per-slot overrides of `direction`/`digest`, keyed by slot index, computed
    # ONCE in the main thread pre-fan-out alongside everything else on this dataclass (same
    # determinism contract). Empty dict (the default) means "no per-slot override for any slot" --
    # `_evaluate_one_candidate` falls back to `ctx.digest` (today's shared-across-the-generation
    # string) and `None` (no direction paragraph rendered) respectively, so every existing test
    # that constructs a bare `_GenerationPromptContext` without these fields is unaffected.
    # `digest_by_slot` is only populated when `PromptingConfig.digest_sample_k` is set;
    # `direction_by_slot` only when `PromptingConfig.direction_assignment_enabled` is True.
    digest_by_slot: dict[int, str] = field(default_factory=dict)
    direction_by_slot: dict[int, str] = field(default_factory=dict)


def _budget_summary(store: EvolutionStore, run_id: str, gen: int, budgets: Budgets) -> str:
    """Computed ONCE in the main thread, pre-fan-out (see _GenerationPromptContext) -- NOT inside
    each worker thread as before Phase 1.4. The old in-worker version read
    `store.total_cost_usd`/`store.total_llm_calls_this_generation` live from each of a
    generation's concurrently-dispatched sibling threads: those calls race each other (and
    BudgetTracker's own reservations) and a candidate's own repair-retry continuations could see
    a DIFFERENT number than attempt 0 mid-conversation, violating the 'identical seed -> identical
    persisted prompt' determinism contract. Reporting 'as of generation start' instead of live is
    a deliberate, documented semantics change: the number is 0 for a fresh generation and non-zero
    only when resuming orphaned candidates from a crashed prior attempt at this same generation."""
    return (
        f"${store.total_cost_usd(run_id=run_id):.4f} spent of ${budgets.max_external_spend_usd:.2f} total; "
        f"{store.total_llm_calls_this_generation(gen, run_id)}/{budgets.max_llm_calls_per_generation} "
        f"calls used this generation (as of generation start)"
    )


# Phase 5.5-A (docs/ROADMAP.md): a candidate's stage3 rows may carry per-item detector metadata
# (`evolution/funnel.py`'s `"metadata"` row key -- e.g. a `fallback` flag some detectors set when
# they silently degrade to a default/backup code path) that was previously computed and threaded
# all the way to the row dict but never rendered anywhere a human or the LLM could see it. Capped
# independently of `concrete_misses_limit` (a small fixed cap, not a config knob) -- this is a
# rare, small-payload diagnostic, not a routine per-generation reporting surface worth its own
# tunable.
_DIAGNOSTIC_METADATA_NOTES_LIMIT = 5


# QUARANTINE INVARIANT (Phase A, docs/ROADMAP.md; see tls_correlation.py's module docstring for
# the full statement and its known residual gap): the strings this function returns end up in
# `diagnostic_metadata_notes`, a prompt-facing string list -- no value from
# `evolution/tls_correlation.py` (a TlsCorrelationStats field, a bare tau/rho, anything derived
# from `ensure_tls_correlation_check`) may EVER be formatted into a row's `metadata` dict that
# reaches this function, or into these notes directly. This is not enforceable by the AST
# import-check in tests/test_llm_prompts.py (a pre-formatted string crosses this boundary as inert
# data, not an import) -- it is a documented convention, not a mechanically-checked one.
def _diagnostic_metadata_notes(
    rows: list[dict] | None, limit: int = _DIAGNOSTIC_METADATA_NOTES_LIMIT
) -> list[str] | None:
    """One short line per stage3 row that carries non-empty detector metadata (see
    `funnel.py::_capped_row_metadata`), most-diagnostic-first: rows whose metadata sets a truthy
    `fallback` key sort before everything else, matching docs/ROADMAP.md 5.5-A's ask to surface
    that flag "prominently when present" -- this specific bug (a detector silently falling back)
    would have been visible immediately had this reached the prompt. `None` (not `[]`) when there
    is nothing to show, matching `concrete_misses`'/`failure_artifacts`' own "omit the whole
    section" convention in `llm/prompts.py::build_program_block`."""
    if not rows:
        return None
    with_metadata = [r for r in rows if r.get("metadata")]
    if not with_metadata:
        return None
    with_metadata.sort(key=lambda r: not bool(r["metadata"].get("fallback")))
    notes = []
    for row in with_metadata[:limit]:
        metadata = row["metadata"]
        case_text = f"TIC {row.get('tic_id')} {row.get('case')} seed {row.get('seed')}"
        if metadata.get("_truncated"):
            notes.append(f"{case_text}: metadata present but too large to render (truncated)")
            continue
        fallback = metadata.get("fallback")
        rest = {k: v for k, v in metadata.items() if k != "fallback"}
        parts = []
        if fallback:
            parts.append(f"FALLBACK={fallback!r}")
        if rest:
            parts.append(", ".join(f"{k}={v!r}" for k, v in sorted(rest.items())))
        notes.append(f"{case_text}: {'; '.join(parts)}")
    return notes or None


def _program_block_for(
    entry: ArchiveEntry,
    label: str,
    ctx: _GenerationPromptContext,
    universe: list,
    *,
    is_parent: bool = False,
) -> str:
    """Prompt block for one archive representative. The baseline cluster has no candidate module
    -- its 'source' is the standing description of the BLS baseline, same as the old
    champion-summary behavior.

    `is_parent` (Phase 1.1/1.3, docs/phase1_plan_draft.md D8 "show-once" rule): concrete misses
    (Phase 1.1) and failure artifacts (Phase 1.3, recent rejected siblings of THIS entry) are only
    ever computed/rendered for the PARENT block, never the inspiration block -- an inspiration is
    shown for its own code/fitness, not as a mutation target either feature speaks to, and
    rendering them twice would double-bill the token cost for the same information. Defaults to
    False so existing/test call sites that predate this param see no behavior change."""
    best = ctx.best_entry
    failures = None
    if entry.signature != best.signature:
        failures = unique_failures(entry.signature, best.signature, universe)
    recall_by_case_view = {}
    if entry.recall_weak is not None:
        recall_by_case_view["weak"] = {"recall": entry.recall_weak}
    if entry.recall_moderate is not None:
        recall_by_case_view["moderate"] = {"recall": entry.recall_moderate}
    if entry.recall_easy is not None:
        recall_by_case_view["easy"] = {"recall": entry.recall_easy}
    show_pauc = ctx.prompting.show_pauc_and_tau
    misses = None
    diagnostic_metadata_notes = None
    if is_parent:
        rows = ctx.stage3_rows_by_candidate.get(entry.candidate_id)
        if rows:
            if ctx.prompting.concrete_misses_limit > 0:
                misses = (
                    concrete_misses(
                        rows, q=ctx.selection_q, limit=ctx.prompting.concrete_misses_limit
                    )
                    or None
                )
            # QUARANTINE INVARIANT (Phase A, docs/ROADMAP.md): `rows` here is a candidate's own
            # stage3 rows, never BLS/TLS reference rows -- must stay that way. See the invariant
            # comment on `_diagnostic_metadata_notes`'s definition above.
            diagnostic_metadata_notes = _diagnostic_metadata_notes(rows)
    failure_artifacts = (
        ctx.failure_artifacts_by_parent.get(entry.candidate_id) if is_parent else None
    )
    return build_program_block(
        label,
        entry.source_code or BASELINE_SOURCE_DESCRIPTION,
        entry.hypothesis,
        entry.fitness,
        recall_by_case_view or None,
        failures,
        pauc_gate_note=_pauc_gate_note_for(entry),
        pauc=entry.pauc if show_pauc else None,
        tau=entry.threshold if show_pauc else None,
        q=ctx.selection_q if show_pauc else None,
        concrete_misses=misses,
        failure_artifacts=failure_artifacts,
        stage_hints=ctx.prompting.include_pipeline_skeleton_block,
        # QUARANTINE INVARIANT (Phase A, docs/ROADMAP.md): this list crosses into
        # `llm/prompts.py::build_program_block` -- LLM-facing. Never thread a TLS-correlation
        # value (tls_correlation.py) into it, here or at any future call site.
        diagnostic_metadata_notes=diagnostic_metadata_notes,
    )


def _archive_digest(entries: list[ArchiveEntry], *, show_pauc: bool = False) -> str:
    """`entries` (Phase 2.2: changed from an `Archive` to a bare entry list so a caller can pass
    either `archive.sampleable()` -- today's full digest, byte-identical -- or
    `archive.digest_sample(generation, slot, k)`'s per-slot subsample; this function itself has no
    opinion on which, it just renders whatever list it's given, in the order given (both producers
    already return fitness-desc order, so this doesn't re-sort).

    `show_pauc` (Phase 1.2, `PromptingConfig.show_pauc_and_tau`): appends a short `pAUC=0.31`
    token after the `F=` token on each digest line, only when the flag is on -- this content is
    in the cached prefix (see build_generation_prompt's cache_control breakpoint), so its cost is
    amortized across a generation's concurrent candidates rather than paid per call
    (docs/phase1_plan_draft.md section 1.2's D1 rationale). Default False so a caller that
    predates this param (and byte-identity tests against flag-off output) sees no change."""
    lines = []
    for entry in entries:
        label = "BLS baseline" if entry.is_baseline else f"candidate {entry.candidate_id}"
        idea = (entry.hypothesis or "").strip().splitlines()[0][:120] if entry.hypothesis else ""
        idea_part = f" -- {idea}" if idea else ""
        gate_part = (
            f" [pAUC-GATED {entry.pauc:.0%}]" if entry.pauc_gated and entry.pauc is not None else ""
        )
        pauc_part = f" pAUC={entry.pauc:.2f}" if show_pauc and entry.pauc is not None else ""
        axis_part = (
            f" [{entry.approach_axis}]"
            if entry.approach_axis and entry.approach_axis != UNSPECIFIED_AXIS
            else ""
        )
        lines.append(
            f"- F={entry.fitness:.3f}{pauc_part} ({label}){gate_part}{idea_part}{axis_part}"
        )
    return "\n".join(lines)


def _contrarian_context_from_archive(archive: Archive, limit: int = 3) -> str:
    """Short, deterministic summary of the archive's own recently-accepted hypotheses -- its
    current `sampleable()` representatives, already in the same fitness-desc order every prompt's
    digest reads, so this doesn't introduce a second, independently-drifting notion of "recent" --
    used to build `llm/directions.py::direction_for`'s `contrarian_context` param. Pure function
    of archive state as of generation start (no store read of its own), truncated to `limit`
    entries so the appended contrarian paragraph stays short. Baseline/reference entries and
    entries with no hypothesis text are skipped; if nothing usable remains (e.g. generation 1,
    archive is baseline-only), returns a generic fallback sentence rather than an empty string --
    an empty `contrarian_context` would render `direction_for`'s "already lean toward: " with
    nothing after the colon, which reads as a bug, not as "nothing to contradict yet"."""
    hypotheses = [
        entry.hypothesis.strip().splitlines()[0][:160]
        for entry in archive.sampleable()[:limit]
        if entry.hypothesis
    ]
    if not hypotheses:
        return "the existing BLS baseline approach (no archived candidate hypothesis yet)."
    return "; ".join(hypotheses) + "."


def _evaluate_one_candidate(
    gen: int,
    slot: int,
    parent: ArchiveEntry,
    inspiration: ArchiveEntry | None,
    diverge: bool,
    ctx: _GenerationPromptContext,
    universe: list,
    baseline_dev_score: float | None,
    manifest: DatasetManifest,
    cache_dir: Path,
    seed: int,
    llm_provider: LLMProvider,
    store: EvolutionStore,
    tracker: BudgetTracker,
    budgets: Budgets,
    funnel_config: FunnelConfig,
    pricing: dict,
    baseline_val_recall: list[dict],
    log: Callable[[str], None],
    seen_source_hashes: set[str],
    seen_source_hashes_lock: threading.Lock,
    run_id: str,
    star_cache: _PreparedStarCache,
    property_check_config: PropertyCheckConfig | None = None,
    *,
    # Keyword-only and placed last so the long positional call from `_run_evolution_locked`'s
    # executor.submit is untouched. `None` = fall back to the raw budget, preserving every
    # existing caller (tests included) that doesn't pass it.
    max_concurrent_evaluations: int | None = None,
) -> _CandidateEvalResult:
    """One full candidate lifecycle: build prompt from the slot's sampled (parent, inspiration)
    archive representatives, call the LLM (with bounded repair retries), run the staged funnel,
    persist to the store. Runs inside a worker thread -- every shared resource it touches
    (`store`, `tracker`) is internally lock-protected, and every argument here is read-only
    archive/config state snapshotted once per generation BEFORE the fan-out (parent sampling
    happens in the main thread; see run_evolution), not mutated by any candidate mid-generation.
    The caller reduces over results in SLOT ORDER after all of a generation's candidates
    complete -- archive insertion and promotion never happen here."""
    parent_block = _program_block_for(parent, "PARENT program", ctx, universe, is_parent=True)
    inspiration_block = (
        _program_block_for(inspiration, "Inspiration program", ctx, universe, is_parent=False)
        if inspiration is not None and inspiration.signature != parent.signature
        else None
    )
    slot_digest = ctx.digest_by_slot.get(slot, ctx.digest)
    slot_direction = ctx.direction_by_slot.get(slot)
    cached_prefix, rest = build_generation_prompt(
        parent_block,
        inspiration_block,
        slot_digest,
        ctx.budget_summary,
        diverge=diverge,
        direction=slot_direction,
    )

    # Attempt 0 is the real generation prompt; attempts 1..max_repair_attempts continue the SAME
    # conversation (the model's own malformed reply plus a short reformat instruction) rather than
    # resending the whole original prompt from scratch. `max_repair_attempts` is a tunable dial
    # (configs/budgets.yaml).
    parsed = None
    stop_reason: str | None = None
    last_response_text: str | None = None
    # Set only when the LAST attempt parsed but still failed validate_candidate_source -- lets a
    # candidate whose static-safety violations survive every repair attempt short-circuit straight
    # to the same rejected_at_stage0 outcome run_funnel's own stage0 would produce, without paying
    # for a CandidateWorkerPool spin-up on code already known to fail. Reset to None on every parse
    # failure so a parse-failure-then-give-up sequence can't be misread as a validation failure.
    final_violations: list[str] | None = None
    # First user message is split into two content blocks, each behind its own `cache_control`
    # breakpoint (cumulative, so the second one covers digest+rest together). Both blocks are
    # byte-identical across a candidate's own repair-retry continuations -- appended to, never
    # rebuilt, by the loop below -- so a validation- or parse-failure retry reads the whole first
    # message from cache instead of rebilling ~10-20k tokens of parent/inspiration source at full
    # price. That property holds on every config and is the reliable win here.
    #
    # CROSS-SLOT SHARING, HOWEVER, IS CONFIG-DEPENDENT. This comment used to say the archive-digest
    # prefix "is shared across this generation's concurrently-sampled candidates" without
    # qualification. It is shared only when `PromptingConfig.digest_sample_k is None` -- the
    # field's default, and what `configs/prompting.phase1_on.yaml` (a live gate arm config) uses.
    # When it IS set (`configs/prompting.yaml` and `configs/prompting.phase2_track_a_on.yaml` both
    # set 5), `slot_digest` above resolves to a per-slot `digest_by_slot` sample, so the prefix
    # differs per slot and no two slots can share it. The claim expired when Phase 2.2's per-slot
    # digest sampling landed. Two consequences worth stating so nobody re-derives them: the first
    # breakpoint is NOT dead code to be cleaned up (on a no-`digest_sample_k` config it is live,
    # and it moves `cache_read_input_tokens` -> `compare_runs.py`'s `cache_hit_rate` guardrail,
    # which has already produced a NO-GO on a real gate), and its cross-slot value must not be
    # counted on when reasoning about a config that sets `digest_sample_k`.
    #
    # Known limitation, independent of the above: the first wave of a generation's concurrent
    # dispatch (ThreadPoolExecutor fan-out below) races the cache write, so none of those initial
    # calls see a warm cache from each other -- only later repair-retry calls within the same
    # candidate do.
    messages: list[dict] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": cached_prefix, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": rest, "cache_control": {"type": "ephemeral"}},
            ],
        }
    ]
    for _attempt in range(1 + budgets.llm_max_repair_attempts):
        joined = _joined(messages)

        violation = tracker.check_before_llm_call(gen, llm_provider.model, joined)
        if violation:
            stop_reason = violation.reason
            break

        # Logged BEFORE the call (not just after) so a hang/slow-retry inside generate() shows up
        # as the last line in the logs with a timestamp, instead of silence indistinguishable from
        # a live process -- see anthropic_provider.py's timeout comment for the incident this
        # traces back to.
        call_started = time_module.monotonic()
        log(f"  [llm] gen={gen} slot={slot} attempt={_attempt} calling {llm_provider.model} ...")
        try:
            response = llm_provider.generate(ctx.system_prompt, messages)
        except Exception:
            # Nothing was committed to the store -- safe (and necessary, or a failed call would
            # hold its reservation forever) to release immediately.
            tracker.release_reservation(gen, llm_provider.model, joined)
            log(
                f"  [llm] gen={gen} slot={slot} attempt={_attempt} FAILED after "
                f"{time_module.monotonic() - call_started:.1f}s"
            )
            raise
        # Measured once and used for both the log line and the persisted column, rather than
        # calling monotonic() twice -- the DB value is then exactly the number the logs show.
        call_duration_seconds = time_module.monotonic() - call_started
        log(
            f"  [llm] gen={gen} slot={slot} attempt={_attempt} returned in "
            f"{call_duration_seconds:.1f}s"
        )

        cost = estimate_cost_usd(
            response.model,
            response.input_tokens,
            response.output_tokens,
            pricing,
            response.cache_creation_input_tokens,
            response.cache_read_input_tokens,
            response.cache_creation_1h_input_tokens,
        )
        store.insert_llm_call(
            None,
            gen,
            response.model,
            response.input_tokens,
            response.output_tokens,
            cost,
            run_id,
            response.cache_creation_input_tokens,
            response.cache_read_input_tokens,
            f"{ctx.system_prompt}\n\n{joined}",
            response.text,
            call_duration_seconds,
        )
        # Release only AFTER the real call is committed (matches BudgetTracker's documented
        # contract, budgets.py) -- releasing right after generate() returns, before the commit,
        # opens a window where a concurrent candidate's check_before_llm_call sees the reservation
        # already gone but the commit not yet visible in total_llm_calls_this_generation, letting
        # it slip through and overshoot max_llm_calls_per_generation by one call.
        tracker.release_reservation(gen, llm_provider.model, joined)

        last_response_text = response.text
        parsed = extract_hypothesis_and_code(response.text)
        if parsed is None:
            final_violations = None
            messages.append({"role": "assistant", "content": response.text})
            messages.append({"role": "user", "content": _REPAIR_SUFFIX})
            continue

        _, candidate_source = parsed
        final_violations = validate_candidate_source(candidate_source)
        if not final_violations:
            break

        messages.append({"role": "assistant", "content": response.text})
        messages.append(
            {"role": "user", "content": build_validation_repair_message(final_violations)}
        )

    if stop_reason:
        return _CandidateEvalResult(None, False, None, None, None, None, None, stop_reason)

    # Phase 3 (docs/ROADMAP.md 3.1): extracted from the raw response text, deliberately separate
    # from `extract_hypothesis_and_code` above -- a missing/garbled `<approach>` tag must never
    # affect the parse-success/repair-retry decision, only ever fold to UNSPECIFIED_AXIS.
    approach_axis = normalize_approach_axis(
        extract_approach(last_response_text) if last_response_text is not None else None
    )

    parent_id = parent.candidate_id
    inspiration_ids = (
        [inspiration.candidate_id]
        if inspiration is not None and inspiration.candidate_id is not None
        else None
    )

    if parsed is None:
        # Persist the LAST attempt's raw text (not the first) -- it's the most-repaired version
        # and the most informative one to look at when diagnosing a systemic prompt/format issue.
        candidate_id = store.insert_candidate(
            gen,
            parent_id,
            None,
            None,
            "llm_invalid_output",
            raw_response_text=last_response_text,
            run_id=run_id,
            inspiration_ids=inspiration_ids,
            slot=slot,
        )
        log(
            f"  candidate {candidate_id}: llm_invalid_output "
            f"(unparseable after {budgets.llm_max_repair_attempts} repair attempt(s))"
        )
        return _CandidateEvalResult(candidate_id, False, None, None, None, None, None, None)

    hypothesis, source_code = parsed

    if budgets.skip_duplicate_candidates:
        source_hash = _hash_source(source_code)
        with seen_source_hashes_lock:
            is_duplicate = source_hash in seen_source_hashes
            seen_source_hashes.add(source_hash)
        if is_duplicate:
            candidate_id = store.insert_candidate(
                gen,
                parent_id,
                hypothesis,
                source_code,
                "skipped_duplicate",
                run_id=run_id,
                inspiration_ids=inspiration_ids,
                slot=slot,
                approach_axis=approach_axis,
            )
            log(
                f"  candidate {candidate_id}: skipped_duplicate (matches an already-tried candidate's source)"
            )
            return _CandidateEvalResult(
                candidate_id,
                False,
                None,
                source_code,
                None,
                None,
                None,
                None,
                approach_axis=approach_axis,
            )

    candidate_id = store.insert_candidate(
        gen,
        parent_id,
        hypothesis,
        source_code,
        "pending",
        run_id=run_id,
        inspiration_ids=inspiration_ids,
        slot=slot,
        approach_axis=approach_axis,
    )

    if final_violations:
        # Every repair attempt still failed validate_candidate_source -- this is the identical
        # terminal shape run_funnel's own stage0 check (funnel.py) would produce, constructed
        # directly so we skip spinning up a CandidateWorkerPool for code already known to fail.
        funnel_result = CandidateFunnelResult(
            "stage0", False, {}, None, "; ".join(final_violations), False, final_violations
        )
        return _finalize_candidate_result(
            candidate_id,
            source_code,
            hypothesis,
            funnel_result,
            store,
            baseline_val_recall,
            log,
            approach_axis=approach_axis,
        )

    def _on_evaluation(event: EvaluationEvent) -> None:
        store.insert_evaluation_event(
            run_id,
            gen,
            candidate_id,
            event.tic_id,
            event.case,
            event.seed,
            event.stage,
            event.status,
            event.score,
            event.elapsed_seconds,
            injected_rp_rs=event.injected_rp_rs,
            true_period_days=event.true_period_days,
            recovered_period_days=event.recovered_period_days,
            inclination_deg=event.inclination_deg,
            a_rs=event.a_rs,
            duration_days=event.duration_days,
            star_noise_ppm=event.star_noise_ppm,
        )

    # Stage2's cheap-triage gate compares against the FIXED BLS baseline dev score, not the
    # moving champion's: under F(q)-driven selection candidates no longer optimize raw recall,
    # and a moving threshold could kill abstaining-style detectors (good F(q), mediocre raw
    # recall) before stage3 ever scores them.
    # One persistent worker pool per candidate (2026-08-23, pool-per-candidate work): spawned once
    # here, torn down when this candidate's whole funnel run finishes -- amortizes the CPython-
    # startup + numpy/scipy/astropy import tax across every (star, case, seed) evaluation of THIS
    # candidate, while keeping process isolation at the candidate boundary (never shared with any
    # other candidate's LLM-generated code -- see sandbox/pool.py's module docstring). The only
    # other legitimate construction site is `cli/main.py::replay_candidate`, same invariant (one
    # pool per one candidate's whole funnel run, torn down after) -- don't share a pool across
    # two different candidates' source anywhere.
    sandbox_tmp_root = Path(cache_dir) / "sandbox_tmp" if cache_dir is not None else None
    with CandidateWorkerPool(
        source_code,
        max_concurrent_evaluations
        if max_concurrent_evaluations is not None
        else budgets.max_concurrent_evaluations_per_candidate,
        tmp_dir_root=sandbox_tmp_root,
    ) as pool:
        funnel_result = run_funnel(
            source_code,
            manifest,
            cache_dir,
            seed,
            funnel_config,
            budgets.max_candidate_runtime_seconds,
            baseline_dev_score,
            star_cache=star_cache,
            on_evaluation=_on_evaluation,
            pool=pool,
            property_config=property_check_config,
        )

    return _finalize_candidate_result(
        candidate_id,
        source_code,
        hypothesis,
        funnel_result,
        store,
        baseline_val_recall,
        log,
        approach_axis=approach_axis,
    )


def _finalize_candidate_result(
    candidate_id: int,
    source_code: str | None,
    hypothesis: str | None,
    funnel_result: CandidateFunnelResult,
    store: EvolutionStore,
    baseline_val_recall: list[dict],
    log: Callable[[str], None],
    *,
    approach_axis: str | None = None,
) -> _CandidateEvalResult:
    """Shared tail for both a freshly-generated candidate (`_evaluate_one_candidate`) and a
    resumed one (`_resume_one_candidate`): persists per-stage metrics, updates the terminal
    status, logs the outcome, and builds the `_CandidateEvalResult` the generation-level reduction
    consumes. Extracted from `_evaluate_one_candidate`'s previously-inlined post-`run_funnel`
    logic so both paths share it verbatim rather than duplicating ~80 lines of bookkeeping."""
    for stage_name, records in funnel_result.recall_by_case.items():
        stage_score = recall_score_from_recall_by_case(pd.DataFrame(records)) if records else None
        # FPR needs the raw (pre-aggregation) multi-case rows -- `records` here is the aggregated
        # recall_by_case output, which excludes control rows entirely. Only stage3 actually runs
        # the control case (see funnel.py's skip_control_before_stage3).
        is_terminal_stage = stage_name == funnel_result.stage_reached
        store.insert_metrics(
            candidate_id,
            stage_name,
            records,
            stage_score,
            funnel_result.stage_runtimes.get(stage_name, 0.0),
            len(records),
            funnel_result.error if is_terminal_stage else None,
            stage3_raw_rows=funnel_result.stage3_raw_rows if stage_name == "stage3" else None,
            stdout=funnel_result.error_stdout if is_terminal_stage else None,
            stderr=funnel_result.error_stderr if is_terminal_stage else None,
        )
    if funnel_result.stage_reached not in funnel_result.recall_by_case:
        # A stage 0 rejection (no records at all), or a later stage crashing/timing out AFTER an
        # earlier stage already succeeded, would otherwise leave no queryable trace of *why*.
        # A stage3 crash/timeout can still carry real (partial) stage3_raw_rows -- e.g. a
        # crash-tolerant rejection after some evaluations already ran -- so stage3_raw_rows must be
        # populated here too, not just on the "stage completed normally" path above, or FPR data
        # would be silently missing for every stage3-rejected candidate.
        store.insert_metrics(
            candidate_id,
            funnel_result.stage_reached,
            None,
            None,
            funnel_result.stage_runtimes.get(funnel_result.stage_reached, 0.0),
            0,
            funnel_result.error,
            stage3_raw_rows=funnel_result.stage3_raw_rows
            if funnel_result.stage_reached == "stage3"
            else None,
            stdout=funnel_result.error_stdout,
            stderr=funnel_result.error_stderr,
            property_violations=funnel_result.property_violations,
        )

    final_status = (
        funnel_result.stage_reached
        if funnel_result.passed
        else f"rejected_at_{funnel_result.stage_reached}"
    )
    store.update_candidate_status(candidate_id, final_status)
    log(
        f"  candidate {candidate_id}: stage={funnel_result.stage_reached} "
        f"passed={funnel_result.passed} recall_score={funnel_result.recall_score}"
    )

    # Diagnostic only -- computed from whatever stage the candidate actually reached (stage3
    # preferred, falling back to stage2), never fed into promotion/scoring.
    latest_records = funnel_result.recall_by_case.get("stage3") or funnel_result.recall_by_case.get(
        "stage2"
    )
    if latest_records:
        deltas = recall_delta_vs_baseline(latest_records, baseline_val_recall)
        if deltas:
            log(f"    vs baseline: {format_recall_delta(deltas)}")
        warning = monotonicity_warning(latest_records)
        if warning:
            log(f"    WARNING: {warning}")

    stage3_records = funnel_result.recall_by_case.get("stage3")
    stage2_records = funnel_result.recall_by_case.get("stage2")
    dev_score = (
        recall_score_from_recall_by_case(pd.DataFrame(stage2_records)) if stage2_records else None
    )

    return _CandidateEvalResult(
        candidate_id=candidate_id,
        passed=bool(funnel_result.passed and funnel_result.recall_score is not None),
        recall_score=funnel_result.recall_score,
        source_code=source_code,
        stage3_records=stage3_records,
        stage2_records=stage2_records,
        dev_score=dev_score,
        stop_reason=None,
        stage3_raw_rows=funnel_result.stage3_raw_rows,
        hypothesis=hypothesis,
        approach_axis=approach_axis,
    )


def _resume_one_candidate(
    gen: int,
    orphan: dict,
    manifest: DatasetManifest,
    cache_dir: Path,
    seed: int,
    store: EvolutionStore,
    budgets: Budgets,
    funnel_config: FunnelConfig,
    baseline_dev_score: float | None,
    baseline_val_recall: list[dict],
    log: Callable[[str], None],
    run_id: str,
    star_cache: _PreparedStarCache,
    property_check_config: PropertyCheckConfig | None = None,
    *,
    max_concurrent_evaluations: int | None = None,  # see _evaluate_one_candidate's own comment
) -> _CandidateEvalResult:
    """Resumes an orphaned `status='pending'` candidate left behind by a crashed prior attempt at
    this exact generation: reuses its existing `candidate_id`/`source_code`/`hypothesis` (no new
    LLM call, no new `store.insert_candidate`, no new `parent_samples` row -- its `parent_id`/
    `inspiration_ids` are already correct from the original attempt), queries
    `evaluation_events` for already-recorded work items per stage, and re-enters `run_funnel` with
    that coverage so already-done sandbox evaluations are never re-invoked. Mirrors
    `_evaluate_one_candidate`'s post-funnel bookkeeping exactly via the shared
    `_finalize_candidate_result` helper -- only the pre-funnel LLM-generation/insert_candidate
    prologue differs (there isn't one).

    Phase 3 (docs/ROADMAP.md 3.1): `orphan["approach_axis"]` (from
    `store.get_orphaned_pending_candidates`'s SELECT) is the value the original, crashed attempt
    already persisted via `insert_candidate` -- re-normalized here (not re-extracted; there is no
    LLM response to extract from on a resume) so a resumed candidate's in-memory archive entry
    matches what a fresh, uninterrupted run would have produced, instead of silently falling back
    to UNSPECIFIED_AXIS and making grid-novelty admission diverge before vs. after a restart."""
    candidate_id = orphan["id"]
    source_code = orphan["source_code"]
    hypothesis = orphan["hypothesis"]

    completed_by_stage = {
        stage: store.get_completed_evaluation_rows(candidate_id, stage)
        for stage in ("stage1", "stage2", "stage3")
    }
    completed_by_stage = {k: v for k, v in completed_by_stage.items() if v}
    n_prior_events = sum(len(v) for v in completed_by_stage.values())
    log(f"  candidate {candidate_id}: resuming ({n_prior_events} prior evaluation(s) recorded)")

    def _on_evaluation(event: EvaluationEvent) -> None:
        store.insert_evaluation_event(
            run_id,
            gen,
            candidate_id,
            event.tic_id,
            event.case,
            event.seed,
            event.stage,
            event.status,
            event.score,
            event.elapsed_seconds,
            injected_rp_rs=event.injected_rp_rs,
            true_period_days=event.true_period_days,
            recovered_period_days=event.recovered_period_days,
            inclination_deg=event.inclination_deg,
            a_rs=event.a_rs,
            duration_days=event.duration_days,
            star_noise_ppm=event.star_noise_ppm,
        )

    sandbox_tmp_root = Path(cache_dir) / "sandbox_tmp" if cache_dir is not None else None
    with CandidateWorkerPool(
        source_code,
        max_concurrent_evaluations
        if max_concurrent_evaluations is not None
        else budgets.max_concurrent_evaluations_per_candidate,
        tmp_dir_root=sandbox_tmp_root,
    ) as pool:
        funnel_result = run_funnel(
            source_code,
            manifest,
            cache_dir,
            seed,
            funnel_config,
            budgets.max_candidate_runtime_seconds,
            baseline_dev_score,
            star_cache=star_cache,
            on_evaluation=_on_evaluation,
            completed_by_stage=completed_by_stage,
            pool=pool,
            property_config=property_check_config,
        )

    return _finalize_candidate_result(
        candidate_id,
        source_code,
        hypothesis,
        funnel_result,
        store,
        baseline_val_recall,
        log,
        approach_axis=normalize_approach_axis(orphan.get("approach_axis")),
    )


_BLAS_PIN_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def _pin_blas_threads() -> None:
    """`ProcessPoolExecutor` initializer that pins BLAS to one thread per worker, mirroring what
    sandbox subprocesses already get via `sandbox/_pid_registry.py`'s env block.

    The baseline pool's workers do not inherit that pinning, and while the BLS detector itself is
    Cython with no BLAS dependency, the same pool also serves the TLS-like control and
    `evaluation/holdout.py` paths where that has not been audited. One worker per vCPU with each
    worker free to spin up its own BLAS thread pool is the classic oversubscription footgun, so
    pin it rather than re-derive the argument later.

    Caveat, recorded so nobody reads more into this than it delivers: under `spawn` the child has
    usually already imported numpy (to unpickle the submitted callable) by the time an initializer
    runs, and OpenBLAS reads its thread count at load time -- so this is a best-effort guard that
    is fully effective only where the import happens after the initializer. It costs nothing and
    is correct where it applies; it is not a substitute for measuring if oversubscription is ever
    actually observed."""
    os.environ.update(_BLAS_PIN_ENV)


_BOOTSTRAP_EXECUTOR_ENV_VAR = "MERIDIA_BOOTSTRAP_EXECUTOR"


def _bootstrap_executor(max_workers: int):
    """The executor the promotion bootstraps fan out over. `thread` (today's behavior) unless
    MERIDIA_BOOTSTRAP_EXECUTOR=process.

    `paired_bootstrap_delta` is pure Python and GIL-bound, so a ThreadPoolExecutor gives it
    roughly nothing and processes would give it real parallelism. It is also a deterministic pure
    function of picklable arguments with its RNG seeded per call, and results are collected in
    submission order (Holm zips them positionally against the challenger list), so WHICH executor
    runs it cannot change the outcome -- only how long it takes. That is what makes this a safe
    dial rather than a behavior change.

    Defaulted to `thread` anyway, because the plan gates the swap on measuring the bootstrap block
    first and skipping it under ~60s/generation, and that measurement has not been taken. The
    tradeoff is not obviously one-sided: each challenger's two row lists have to be pickled to a
    worker, and process startup is not free on a box that is already saturated. Measure the block
    (P1-1 persists the timings that make this answerable), then flip the variable, then -- if it
    is a win -- make `process` the default in its own change.

    Equality of the two paths is asserted in tests/test_evolution_statistics.py rather than
    argued, since "it's a pure function" is exactly the kind of claim that stops being true
    quietly."""
    kind = os.environ.get(_BOOTSTRAP_EXECUTOR_ENV_VAR, "thread").strip().lower()
    if kind == "process":
        return ProcessPoolExecutor(max_workers=max_workers, initializer=_pin_blas_threads)
    return ThreadPoolExecutor(max_workers=max_workers)


def _control_rows_for_star(
    tic_id: str,
    time_arr,
    flux_arr,
    flux_err,
    seed: int,
    control_seeds: tuple[int, ...],
    detector: TransitDetector,
) -> list[dict]:
    """One star's worth of `_baseline_control_rows`: loop this star's control realizations and
    return its rows, in `control_seeds` order.

    Module-level (not a closure) so it stays picklable for `ProcessPoolExecutor`, exactly like
    `baseline_benchmark._benchmark_one_star`. Star *preparation* deliberately stays in the parent
    (it is a cheap `_PreparedStarCache` hit by this point, and the cache is in-process only), so
    all this function receives is prepared arrays plus pure, deterministic work:
    `scramble_control_flux` and `detector.detect` are both pure functions of their inputs, which
    is what makes the parallel row list byte-identical to the serial one."""
    rows: list[dict] = []
    for control_seed in control_seeds:
        flux = (
            flux_arr
            if control_seed == seed
            else scramble_control_flux(time_arr, flux_arr, control_seed, tic_id)
        )
        result = detector.detect(time_arr, flux, flux_err)
        top = result.candidates[0] if result.candidates else None
        rows.append(
            {
                "tic_id": tic_id,
                "seed": control_seed,
                "case": "control",
                "injected_rp_rs": None,
                "true_period_days": None,
                "recovered_period_days": top.period_days if top else None,
                "status": None,
                "top_score": top.score if top else None,
            }
        )
    return rows


def _baseline_control_rows(
    manifest: DatasetManifest,
    cache_dir: Path,
    detector: TransitDetector,
    seed: int,
    n_realizations: int,
    star_cache: _PreparedStarCache,
    split: SplitName = SplitName.VALIDATION,
    pool: ProcessPoolExecutor | None = None,
) -> list[dict]:
    """The BLS baseline's control-case rows under the SAME realization protocol candidates get
    in stage3 (identity first, then block-scrambled variants) -- without this, the baseline's
    F(q) threshold would rest on n duplicated copies of one score per star while candidates'
    rest on genuinely distinct realizations, and the two would not be comparable.
    run_baseline_benchmark's own control rows are dropped by the caller in favor of these.
    Trusted baseline code runs in-process (no sandbox), same as run_baseline_benchmark; a star
    that fails preparation is skipped as an isolated infra failure.

    `split`: defaults to VALIDATION (every existing caller's behavior, unchanged). Passing
    HOLDOUT is how evaluation/holdout.py reaches the preregistered endpoint split -- this
    function itself has no opinion on which split is appropriate, unlike run_funnel, which
    structurally cannot reach HOLDOUT at all.

    `pool`: an already-open `ProcessPoolExecutor` (the one
    `stage3_rows_for_trusted_detector` already opens for its per-seed benchmark loop) to fan the
    per-star work out over. This loop is 46 stars x 8 control seeds of pure CPU-bound detection
    and was fully serial; it is a discrete phase that never overlaps any sandboxed,
    wall-clock-timeout-bearing evaluation, so unlike the funnel paths, contention here cannot
    change any outcome. Rows are collected in SUBMISSION order (stars in split order, each star's
    rows in `control_seeds` order), which is exactly the serial order -- the parallel row list is
    required to equal the serial one element-for-element, and that equality is the merge criterion
    (see tests/test_baseline_control_rows_parallel.py). FAILURE semantics match too, deliberately:
    an exception raised by the work itself (a `detector.detect` bug, a numerical edge case)
    PROPAGATES and aborts the pass on both paths -- the serial path has no per-star guard at all,
    so swallowing one here would mean the shipped 32-worker default silently shrinks the control
    sample (and with it every F(q)/pauc threshold candidates are scored against) where a
    single-worker dev run would have failed loudly. The one parallel-only case is BrokenExecutor
    -- a worker process dying outright, which has no serial analogue -- handled explicitly below.

    `pool is None` is a live, reachable state, not a defensive branch: the pool is only built when
    `max_workers > 1`, and `run_evolution`'s `baseline_workers` defaults to 1 -- so every caller
    that does not pass `--workers` (local dev runs included) takes the serial path below."""
    control_seeds = tuple(control_realization_seeds(seed, n_realizations))

    prepared: list[tuple[str, tuple]] = []
    for entry in manifest.stars_in_split(split):
        try:
            time_arr, flux_arr, flux_err, _params, _noise = star_cache.get_or_prepare(
                entry, cache_dir, seed
            )
        except Exception:  # noqa: BLE001 -- infra failure, isolate like the funnel does
            continue
        prepared.append((entry.tic_id, (time_arr, flux_arr, flux_err)))

    if pool is None or len(prepared) <= 1:
        rows: list[dict] = []
        for tic_id, (time_arr, flux_arr, flux_err) in prepared:
            rows.extend(
                _control_rows_for_star(
                    tic_id, time_arr, flux_arr, flux_err, seed, control_seeds, detector
                )
            )
        return rows

    # `pool` is SHARED and reused across every stage3-seed iteration (see
    # stage3_rows_for_trusted_detector's ExitStack), so it may ALREADY be broken on entry: a
    # worker OOM-killed during an earlier iteration poisons the executor permanently, and
    # `submit()` itself then raises BrokenExecutor before any future exists. Submitting inside
    # the guard (rather than in a bare comprehension) is what keeps that from crashing the whole
    # baseline pass at a point where no per-star handling has been reached yet.
    futures = []
    submitted: list[str] = []
    for tic_id, (time_arr, flux_arr, flux_err) in prepared:
        try:
            futures.append(
                pool.submit(
                    _control_rows_for_star,
                    tic_id,
                    time_arr,
                    flux_arr,
                    flux_err,
                    seed,
                    control_seeds,
                    detector,
                )
            )
        except BrokenExecutor as exc:
            # The pool is dead for good; every remaining star would raise identically. Warn ONCE
            # with the full scope of what is missing rather than n near-identical warnings, so the
            # log states how much of the control sample was actually lost.
            warnings.warn(
                f"baseline control rows: executor is broken ({exc}); "
                f"{len(prepared) - len(submitted)} of {len(prepared)} stars could not be "
                "submitted and contribute no control rows",
                RuntimeWarning,
                stacklevel=2,
            )
            break
        submitted.append(tic_id)

    rows = []
    for tic_id, future in zip(submitted, futures, strict=False):
        try:
            rows.extend(future.result())
        except BrokenExecutor as exc:
            # A worker process died outright (crash/OOM-kill) rather than raising inside its own
            # work. Same treatment run_baseline_benchmark gives it at baseline_benchmark.py:138 --
            # an explicit, named failure that contributes no rows, rather than letting it
            # propagate and lose the whole batch. Note the blast radius: a single worker death
            # cascades BrokenExecutor to every outstanding future at once, so this warning fires
            # per remaining star, not just for the one that died.
            warnings.warn(
                f"baseline control rows: worker process failed for TIC {tic_id}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
    return rows


def _baseline_real_far_rows(
    manifest: DatasetManifest,
    cache_dir: Path,
    detector: TransitDetector,
    seed: int,
    funnel_config: FunnelConfig,
    star_cache: _PreparedStarCache,
) -> list[dict]:
    """Phase 5.5-F: the trusted comparators' real_far rows, produced under exactly the protocol
    candidates get in `funnel.py`'s real_far sub-pass -- the SAME K DEV stars from
    `funnel.real_far_stars(manifest, seed, ...)`, the SAME two `real_far_realization_seeds`, and
    the SAME `real_far_realizations` transforms.

    Trusted code runs in-process (no sandbox), matching `_baseline_control_rows`; a star that
    fails preparation is skipped as an isolated infra failure. Kept serial deliberately: this is
    at most K x 2 = 40 detections against `_baseline_control_rows`' 46 x 8 = 368, so the pool
    plumbing that function needs would be all cost and no benefit here.

    Unlike a candidate's real_far pass, a crash here is NOT scored as an alarm -- a trusted
    comparator raising is an infrastructure bug to fix, not evidence about the detector's
    real-noise behavior, and silently scoring it as a false alarm would corrupt the very baseline
    every challenger is measured against. It propagates, same as `_control_rows_for_star`."""
    real_far_seeds = real_far_realization_seeds(seed)
    rows: list[dict] = []
    for entry in real_far_stars(manifest, seed, funnel_config.real_far_n_stars):
        try:
            time_arr, flux_arr, flux_err, _params, _noise = star_cache.get_or_prepare(
                entry, cache_dir, seed
            )
        except Exception:  # noqa: BLE001 -- infra failure, isolate like _baseline_control_rows
            continue
        for i, label in enumerate(("inverted", "inverted_scrambled")):
            realization_seed = real_far_seeds[i]
            flux = real_far_realizations(
                time_arr, flux_arr, entry.tic_id, realization_seed, warn_identity=False
            )[label]
            result = detector.detect(time_arr, flux, flux_err)
            top = result.candidates[0] if result.candidates else None
            rows.append(
                {
                    "tic_id": entry.tic_id,
                    "seed": realization_seed,
                    "case": REAL_FAR_CASE.label,
                    "injected_rp_rs": None,
                    "true_period_days": None,
                    "recovered_period_days": top.period_days if top else None,
                    "status": None,
                    "top_score": top.score if top else None,
                }
            )
    return rows


def stage3_rows_for_trusted_detector(
    detector: TransitDetector,
    manifest: DatasetManifest,
    cache_dir: Path,
    seed: int,
    funnel_config: FunnelConfig,
    star_cache: _PreparedStarCache,
    max_workers: int = 1,
    split: SplitName = SplitName.VALIDATION,
) -> list[dict]:
    """Stage3-equivalent rows for a TRUSTED in-process detector (the BLS baseline at generation
    0, a hand-written reference like the TLS-like control, or -- via evaluation/holdout.py -- the
    BLS side of the preregistered holdout endpoint comparison).

    Benchmarked once per stage3 seed and concatenated, tagged with a "seed" column -- so the rows
    are paired-compatible with candidates' multi-seed stage3 rows. Control rows from these
    per-seed runs are DROPPED and replaced by realization-protocol control rows
    (_baseline_control_rows): the per-seed benchmark's control inputs are byte-identical across
    seeds (duplicated scores, not information), and the detector's F(q) threshold must rest on
    the same kind of control sample as candidates' stage3 rows or the two are not comparable.

    `split`: defaults to VALIDATION (every existing caller's behavior, unchanged)."""
    stage3_seeds = tuple(
        seed + 1000 * i for i in range(max(1, funnel_config.stage3_injection_seeds))
    )
    val_dfs = []
    with contextlib.ExitStack() as stack:
        # One pool reused across every stage3 seed, rather than paying ProcessPoolExecutor
        # startup/teardown cost per seed.
        pool = (
            stack.enter_context(
                ProcessPoolExecutor(max_workers=max_workers, initializer=_pin_blas_threads)
            )
            if max_workers > 1
            else None
        )
        for stage3_seed in stage3_seeds:
            seed_val_df, _ = run_baseline_benchmark(
                manifest,
                cache_dir,
                detector,
                stage3_seed,
                splits=(split,),
                max_workers=max_workers,
                executor=pool,
            )
            seed_val_df = seed_val_df.copy()
            seed_val_df["seed"] = stage3_seed
            val_dfs.append(seed_val_df[seed_val_df["case"] != "control"])

        # Inside the ExitStack, deliberately: this call used to sit in the `return` statement
        # AFTER the `with` block exited, so `pool` was already shut down and the control loop had
        # no executor to reuse. Moving it in is what lets _baseline_control_rows fan out over the
        # pool that already exists, instead of paying a second pool's startup cost or staying
        # serial. `pool` is still None whenever max_workers <= 1 -- see that function's docstring.
        control_rows = _baseline_control_rows(
            manifest,
            cache_dir,
            detector,
            seed,
            funnel_config.stage3_control_seeds,
            star_cache,
            split=split,
            pool=pool,
        )
        # Phase 5.5-F: mirror the real_far rows for the trusted comparators too. Without this,
        # the BLS baseline and the TLS-like reference would carry NO real_far rows, and
        # `fitness()` would hand them an implicit far_penalty of 1.0 by sheer absence -- i.e.
        # every LLM candidate would be scored against a real-noise bar the comparators are
        # silently exempt from. That is not a level comparison, and since the baseline is what
        # the promotion gate measures challengers against, the exemption would flow straight
        # into every promotion decision.
        real_far_rows = (
            _baseline_real_far_rows(manifest, cache_dir, detector, seed, funnel_config, star_cache)
            if funnel_config.real_far_enabled
            else []
        )
    val_df = pd.concat(val_dfs, ignore_index=True)
    return val_df.to_dict(orient="records") + control_rows + real_far_rows


def ensure_baseline_rows(
    store: EvolutionStore,
    manifest: DatasetManifest,
    cache_dir: Path,
    seed: int,
    funnel_config: FunnelConfig,
    star_cache: _PreparedStarCache,
    log: Callable[[str], None] | None = None,
    fresh_start: bool = False,
    max_workers: int = 1,
) -> tuple[float | None, list[dict]]:
    """Get-or-compute the BLS baseline's dev score and stage3-equivalent validation rows,
    cached by the content-based cache_key. The cold path always computes BOTH the dev split and
    the validation rows before writing the cache row -- a partial row (dev_score=None) hit later
    by `evolve` would silently zero the stage-2 dev gate (funnel.py's champion-reference
    threshold), so no caller is allowed a validation-only write to the shared BLS key."""

    def _log(msg: str) -> None:
        if log:
            log(msg)

    manifest_hash = _hash_manifest(manifest)
    funnel_config_hash = _hash_funnel_config(funnel_config)
    cache_key = f"{manifest_hash}:{seed}:{funnel_config_hash}"
    cached_baseline = None if fresh_start else store.get_cached_baseline(cache_key)
    if cached_baseline is not None:
        _log(
            "Using cached BLS baseline benchmark (matching manifest/seed/funnel-config found in store) ..."
        )
        return cached_baseline["dev_score"], cached_baseline["val_raw_rows"]

    _log("Benchmarking BLS baseline (generation 0 champion) ...")
    dev_df, _outcomes = run_baseline_benchmark(
        manifest, cache_dir, BLSDetector(), seed, splits=(SplitName.DEV,), max_workers=max_workers
    )
    baseline_dev_score = recall_score_from_recall_by_case(recall_by_case(dev_df))
    baseline_val_rows = stage3_rows_for_trusted_detector(
        BLSDetector(), manifest, cache_dir, seed, funnel_config, star_cache, max_workers=max_workers
    )
    val_score_for_cache = recall_score_from_recall_by_case(
        recall_by_case(pd.DataFrame(baseline_val_rows))
    )
    store.insert_baseline_cache(
        cache_key,
        manifest_hash,
        seed,
        funnel_config_hash,
        baseline_dev_score,
        val_score_for_cache,
        baseline_val_rows,
    )
    return baseline_dev_score, baseline_val_rows


def ensure_tls_correlation_check(
    store: EvolutionStore,
    manifest: DatasetManifest,
    cache_dir: Path,
    seed: int,
    funnel_config: FunnelConfig,
    star_cache: _PreparedStarCache,
    selection_config: SelectionConfig,
    run_id: str | None = None,
    generation: int | None = None,
    log: Callable[[str], None] | None = None,
    max_workers: int = 1,
    force_recompute: bool = False,
) -> TlsCorrelationStats:
    """Phase A (docs/ROADMAP.md): get-or-compute the BLS<->TLS rank-correlation diagnostic,
    mirroring `ensure_baseline_rows`' get-or-compute pattern exactly. Ensures BLS baseline rows
    exist (`ensure_baseline_rows`) and TLS reference rows exist (`ensure_reference_rows` w/
    `TLSReferenceDetector`), computes their correlation (`tls_correlation.compute_tls_correlation`),
    persists the report via `store.insert_tls_correlation_check`, and returns the stats.

    Deliberately touches NEITHER the behavioral archive NOR the candidates table -- no `Archive`
    construction, no `Archive.seed_baseline`, no `Archive.insert`. `tau_bls`/`tau_tls` are each
    detector's own matched-FPR threshold (`fitness.py::matched_fpr_threshold`) -- the exact pure
    function `Archive.seed_baseline`/`Archive.score` already call internally (via `score_rows`) --
    invoked directly here rather than reimplemented or routed through the archive layer. This
    keeps the diagnostic side-effect-free on the archive/candidates tables, matching the
    `tls-correlation-check` CLI command's "no archive/prompt side effects" contract.

    `force_recompute`: bypasses both the BLS baseline-cache and TLS reference-cache reads (still
    writes fresh cache rows via `insert_baseline_cache`/`insert_reference_cache`'s usual
    INSERT-OR-IGNORE, so an existing persisted row is left as-is) -- the row-level analogue of
    `ensure_baseline_rows`' own `fresh_start`."""

    def _log(msg: str) -> None:
        if log:
            log(msg)

    manifest_hash = _hash_manifest(manifest)
    funnel_config_hash = _hash_funnel_config(funnel_config)

    _, bls_rows = ensure_baseline_rows(
        store,
        manifest,
        cache_dir,
        seed,
        funnel_config,
        star_cache,
        log=_log,
        fresh_start=force_recompute,
        max_workers=max_workers,
    )

    from meridia.detectors.reference.tls_reference import TLSReferenceDetector

    tls_detector = TLSReferenceDetector()
    tls_rows = ensure_reference_rows(
        tls_detector,
        store,
        manifest,
        cache_dir,
        seed,
        funnel_config,
        star_cache,
        max_workers=max_workers,
        log=_log,
        force_recompute=force_recompute,
    )

    tau_bls = matched_fpr_threshold(bls_rows, selection_config.q)
    tau_tls = matched_fpr_threshold(tls_rows, selection_config.q)

    stats_result = compute_tls_correlation(bls_rows, tls_rows, tau_bls, tau_tls, log=_log)

    bls_cache_key = f"{manifest_hash}:{seed}:{funnel_config_hash}"
    tls_cache_key = _reference_cache_key(tls_detector, manifest_hash, seed, funnel_config_hash)
    store.insert_tls_correlation_check(
        run_id,
        f"{manifest_hash}:{funnel_config_hash}:{seed}",
        generation,
        stats_result.n_items,
        stats_result.n_items_weak,
        stats_result.n_items_moderate,
        stats_result.n_items_easy,
        stats_result.spearman_rho,
        stats_result.spearman_pvalue,
        stats_result.kendall_tau,
        stats_result.kendall_pvalue,
        stats_result.weak_case_spearman_rho,
        stats_result.recovery_concordance,
        bls_cache_key,
        tls_cache_key,
    )
    return stats_result


@dataclass
class ReferenceBenchmarkReport:
    detector_name: str
    already_present: bool
    archive_outcome: str | None  # None when already_present
    fitness_reference: float | None
    fitness_baseline: float | None
    threshold_reference: float | None
    q: float
    bootstrap: PairedBootstrapResult | None  # ΔF = F_reference - F_baseline, validation split


def _reference_cache_key(
    detector: TransitDetector, manifest_hash: str, seed: int, funnel_config_hash: str
) -> str:
    """Content-based cache key for a trusted reference detector's stage3 rows -- carries the
    detector's constructor params AND version (retuning or reimplementing the reference must
    recompute its rows, same reasoning as `_hash_funnel_config` embedding `BLSDetector`'s params;
    version stands in for the source, which `vars()` can't see). Factored out of
    `ensure_reference_rows` so `ensure_tls_correlation_check` can derive the SAME key for
    persistence without duplicating the formula."""
    params_hash = hashlib.sha256(repr(sorted(vars(detector).items())).encode("utf-8")).hexdigest()
    return f"{manifest_hash}:{seed}:{funnel_config_hash}:{detector.name}:{detector.version}:{params_hash}"


def ensure_reference_rows(
    detector: TransitDetector,
    store: EvolutionStore,
    manifest: DatasetManifest,
    cache_dir: Path,
    seed: int,
    funnel_config: FunnelConfig,
    star_cache: _PreparedStarCache,
    max_workers: int = 1,
    log: Callable[[str], None] | None = None,
    force_recompute: bool = False,
) -> list[dict]:
    """Get-or-compute a trusted reference detector's stage3-equivalent validation rows, cached by
    a content-based key that also carries the detector's identity/version/constructor params
    (retuning or reimplementing the reference must recompute its rows -- see the cache-key
    comment this docstring replaces at the former loop.py:1616 inline site).

    Extracted from `run_reference_benchmark` (Phase A, docs/ROADMAP.md) so the new TLS-correlation
    diagnostic can reuse TLS row caching without paying for `run_reference_benchmark`'s
    archive-insert/bootstrap side effects, which are quarantine-adjacent machinery this diagnostic
    has no business touching. `run_reference_benchmark` calls this internally; cache keys and
    returned rows are byte-identical to the pre-extraction inline block (see
    tests/test_evolution_loop.py::test_ensure_reference_rows_refactor_byte_identical_report)."""

    def _log(msg: str) -> None:
        if log:
            log(msg)

    manifest_hash = _hash_manifest(manifest)
    funnel_config_hash = _hash_funnel_config(funnel_config)
    ref_cache_key = _reference_cache_key(detector, manifest_hash, seed, funnel_config_hash)
    rows = None if force_recompute else store.get_cached_reference_rows(ref_cache_key)
    if rows is None:
        _log(f"Benchmarking reference detector '{detector.name}' (stage3 protocol, in-process) ...")
        rows = stage3_rows_for_trusted_detector(
            detector, manifest, cache_dir, seed, funnel_config, star_cache, max_workers=max_workers
        )
        store.insert_reference_cache(
            ref_cache_key, manifest_hash, seed, funnel_config_hash, detector.name, rows
        )
    else:
        _log(f"Using cached reference rows for '{detector.name}' ...")
    return rows


def run_reference_benchmark(
    detector: TransitDetector,
    source_code: str,
    hypothesis: str,
    store: EvolutionStore,
    manifest: DatasetManifest,
    cache_dir: Path,
    seed: int,
    funnel_config: FunnelConfig,
    selection_config: SelectionConfig,
    log: Callable[[str], None] | None = None,
    max_workers: int = 1,
) -> ReferenceBenchmarkReport:
    """Score a TRUSTED hand-written reference detector under the exact stage3 protocol the BLS
    baseline gets, insert it into the behavioral archive with status='reference' (displayed,
    never sampled as a parent, never in a prompt -- the positive-control quarantine required by
    docs/ENDPOINT.md), and report F(q) vs the baseline with a paired star-level bootstrap.

    The printed comparison is a DIAGNOSTIC on the validation split, never a result: reference
    beating baseline validates the measurement pipeline; reference losing indicts the
    hand-rolled reference, not the metric (the synthetic ladder in tests/test_fitness.py is the
    metric's falsifier).

    Idempotent: re-running with byte-identical detector source updates nothing. Rows are cached
    in reference_cache (NOT baseline_cache -- replay reads that table as "the BLS baseline")."""

    def _log(msg: str) -> None:
        if log:
            log(msg)

    star_cache = _PreparedStarCache()
    manifest_hash = _hash_manifest(manifest)
    funnel_config_hash = _hash_funnel_config(funnel_config)
    scope_key = f"{manifest_hash}:{funnel_config_hash}:{seed}"
    run_id = "reference-benchmark"

    _, baseline_val_rows = ensure_baseline_rows(
        store,
        manifest,
        cache_dir,
        seed,
        funnel_config,
        star_cache,
        log=_log,
        max_workers=max_workers,
    )
    universe = item_universe_from_rows([baseline_val_rows])
    archive = Archive(store, scope_key, universe, selection_config, seed)
    baseline_scored = archive.seed_baseline(baseline_val_rows, run_id)

    source_hash = _hash_source(source_code)
    already_present = any(
        e.status == REFERENCE_STATUS
        and e.source_code
        and _hash_source(e.source_code) == source_hash
        for e in archive.entries
    )

    rows = ensure_reference_rows(
        detector,
        store,
        manifest,
        cache_dir,
        seed,
        funnel_config,
        star_cache,
        max_workers=max_workers,
        log=_log,
    )

    scored = archive.score(rows)
    bootstrap = paired_bootstrap_delta(rows, baseline_val_rows, selection_config.q, seed)

    archive_outcome = None
    if not already_present:
        candidate_id = store.insert_candidate(
            generation=0,
            parent_id=None,
            hypothesis=hypothesis,
            source_code=source_code,
            status="reference",
            run_id=None,
        )
        archive_outcome = archive.insert(
            candidate_id,
            scored,
            source_code,
            hypothesis,
            generation=0,
            run_id=run_id,
            status=REFERENCE_STATUS,
            pauc=partial_auc(rows, selection_config.q),
        )

    return ReferenceBenchmarkReport(
        detector_name=detector.name,
        already_present=already_present,
        archive_outcome=archive_outcome,
        fitness_reference=scored.fitness,
        fitness_baseline=baseline_scored.fitness,
        threshold_reference=scored.threshold,
        q=selection_config.q,
        bootstrap=bootstrap,
    )


def run_evolution(
    generations: int,
    population: int,
    manifest: DatasetManifest,
    cache_dir: Path,
    seed: int,
    llm_provider: LLMProvider,
    store: EvolutionStore,
    budgets: Budgets,
    funnel_config: FunnelConfig,
    pricing: dict,
    selection_config: SelectionConfig | None = None,
    prompting_config: PromptingConfig | None = None,
    property_check_config: PropertyCheckConfig | None = None,
    on_progress: Callable[[str], None] | None = None,
    fresh_start: bool = False,
    resume: bool = False,
    no_carry_over: bool = False,
    baseline_workers_override: int | None = None,
) -> EvolutionSummary:
    """Thin wrapper around `_run_evolution_locked`: resolves the `run_id` (a fresh `uuid4()`, or
    -- under `resume=True` -- the most recent UNFINISHED prior run whose (manifest_hash, seed,
    funnel_config_hash) identity matches, via `EvolutionStore.get_last_completed_generation`),
    then holds the run's advisory lock (`_run_lock`) for the whole invocation so a second
    concurrent invocation against the same `run_id` fails fast instead of racing.

    Raises `ResumeTargetNotFoundError` if `resume=True` but no unfinished matching run exists
    (never started, or the most recent match already finished normally) -- callers must not
    silently fall through to a fresh run on a scope mismatch. Raises `RunAlreadyInProgressError`
    if another invocation already holds the target `run_id`'s lock.

    `baseline_workers_override`: process-pool size for the one-time BLS baseline benchmark
    (`ensure_baseline_rows`) ONLY -- unrelated to candidate funnel evaluation's own concurrency
    (`Budgets.max_concurrent_candidates`/`max_concurrent_evaluations_per_candidate`). `None` (the
    default) means "let `concurrency.py::resolve_concurrency` decide": 1 under `cpu_scaling.mode:
    fixed`, matching `ensure_baseline_rows`'s own default so no existing caller's behavior
    changes, or the detected CPU budget under `mode: auto`. `cli/main.py`'s `evolve --workers`
    passes an explicit value here to override that. `0` is treated as unset, not as a literal
    zero-worker request.

    Named `..._override` rather than `baseline_workers` on purpose: it used to default to
    `os.cpu_count() or 4` at the CLI layer and was therefore ALWAYS set, which is exactly what
    made the auto-detection path unreachable for the baseline pass (found 2026-09-08: `evolve`
    had no `--workers` flag at all before that, so the pass ran fully serial across the whole
    manifest regardless of available cores)."""
    if resume and fresh_start:
        raise ValueError("resume and fresh_start are mutually exclusive")

    manifest_hash = _hash_manifest(manifest)
    funnel_config_hash = _hash_funnel_config(funnel_config)
    selection_config_hash = _hash_selection_config(selection_config or SelectionConfig())
    prompting_config = prompting_config or PromptingConfig()
    prompting_config_hash = _hash_prompting_config(prompting_config)
    property_check_config = property_check_config or PropertyCheckConfig()
    property_check_config_hash = _hash_property_check_config(property_check_config)

    if resume:
        resume_target = store.get_last_completed_generation(manifest_hash, seed, funnel_config_hash)
        if resume_target is None:
            raise ResumeTargetNotFoundError(
                "--resume: no unfinished prior run found for this manifest/seed/funnel-config "
                "scope -- nothing to resume"
            )
        run_id, start_generation = resume_target
        original_config = store.get_run_config(run_id)
        if original_config is not None:
            (
                original_population,
                original_model,
                original_prompting_hash,
                original_property_check_hash,
                original_selection_hash,
            ) = original_config
            if original_population != population or original_model != llm_provider.model:
                raise ResumeConfigMismatchError(
                    f"--resume: run {run_id} was started with population={original_population} "
                    f"model={original_model!r}, but this invocation has population={population} "
                    f"model={llm_provider.model!r} -- resuming with a different population/model "
                    "would silently change archive-sampling and per-generation call semantics "
                    "mid-run. Re-run with the original --population/--model, or start fresh."
                )
            # A NULL original_prompting_hash means run_id predates this column (before Phase
            # 1's PR-1) -- its actual prompt config is unknown, not "no config", so treat that
            # as "unknown, allow" rather than a hard mismatch: raising here would break every
            # in-flight resume the day this merges. Only raise when both hashes are known and
            # differ -- a live prompting-config change mid-run would otherwise silently mix
            # prompt regimes within one run's archive/promotion history.
            if (
                original_prompting_hash is not None
                and original_prompting_hash != prompting_config_hash
            ):
                raise ResumeConfigMismatchError(
                    f"--resume: run {run_id} was started with a different --prompting-config "
                    "(prompting_config_hash mismatch) -- resuming with different prompt content "
                    "would silently mix prompt regimes within one run. Re-run with the original "
                    "--prompting-config, or start fresh."
                )
            elif original_prompting_hash is None and on_progress:
                with contextlib.suppress(Exception):
                    on_progress(
                        f"Resuming run {run_id}: original prompting_config_hash is unknown "
                        "(started before Phase 1 PR-1) -- proceeding without a mismatch check."
                    )
            # Same "NULL = unknown, allow" rule as prompting_config_hash above -- NULL means
            # run_id predates the property_check_config_hash column (before Phase 3's PR-3b).
            if (
                original_property_check_hash is not None
                and original_property_check_hash != property_check_config_hash
            ):
                raise ResumeConfigMismatchError(
                    f"--resume: run {run_id} was started with a different --property-check-config "
                    "(property_check_config_hash mismatch) -- resuming with a different "
                    "property-check regime would silently mix which candidates get admitted past "
                    "stage1 within one run. Re-run with the original --property-check-config, or "
                    "start fresh."
                )
            elif original_property_check_hash is None and on_progress:
                with contextlib.suppress(Exception):
                    on_progress(
                        f"Resuming run {run_id}: original property_check_config_hash is unknown "
                        "(started before Phase 3 PR-3b) -- proceeding without a mismatch check."
                    )
            # Same "NULL = unknown, allow" rule as the two hashes above. Phase 5.5-B (docs/
            # ROADMAP.md): this comparison did not previously exist -- selection_config_hash was
            # computed and stored at insert_run time but never read back or compared, despite
            # SelectionConfig's own docstring claiming it was. Closed now because
            # promotion_reliability_gate_enabled makes silently flipping this config mid-run via
            # --resume a real promotion-safety gap, not just a stale claim (see
            # store.py::get_run_config's docstring).
            if (
                original_selection_hash is not None
                and original_selection_hash != selection_config_hash
            ):
                raise ResumeConfigMismatchError(
                    f"--resume: run {run_id} was started with a different --selection-config "
                    "(selection_config_hash mismatch) -- resuming with a different selection "
                    "config (q, far_cap, promotion_reliability_gate_enabled, ...) would silently "
                    "change promotion-gating semantics mid-run. Re-run with the original "
                    "--selection-config, or start fresh."
                )
            elif original_selection_hash is None and on_progress:
                with contextlib.suppress(Exception):
                    on_progress(
                        f"Resuming run {run_id}: original selection_config_hash is unknown "
                        "(started before Phase 5.5-B) -- proceeding without a mismatch check."
                    )
        if on_progress:
            try:
                on_progress(f"Resuming run {run_id} from generation {start_generation}")
            except Exception:
                pass
    else:
        # Identifies this specific invocation for budget scoping only -- generation numbers
        # restart at 1 every fresh invocation, but the DB persists across invocations that share
        # a cache dir (dedup and lineage want that continuity), so without a run_id,
        # max_llm_calls_per_generation would incorrectly inherit an earlier invocation's
        # already-spent generation-1 call count. See EvolutionStore.total_llm_calls_this_generation.
        run_id = uuid.uuid4().hex
        start_generation = 0
        store.insert_run(
            run_id,
            datetime.now().isoformat(),
            generations,
            population,
            llm_provider.model,
            manifest.dataset_name,
            seed,
            manifest_hash,
            funnel_config_hash,
            selection_config_hash,
            prompting_config_hash=prompting_config_hash,
            property_check_config_hash=property_check_config_hash,
        )

    with _run_lock(cache_dir, run_id):
        return _run_evolution_locked(
            generations=generations,
            population=population,
            manifest=manifest,
            cache_dir=cache_dir,
            seed=seed,
            llm_provider=llm_provider,
            store=store,
            budgets=budgets,
            funnel_config=funnel_config,
            pricing=pricing,
            selection_config=selection_config,
            prompting_config=prompting_config,
            property_check_config=property_check_config,
            on_progress=on_progress,
            fresh_start=fresh_start,
            resume=resume,
            no_carry_over=no_carry_over,
            run_id=run_id,
            start_generation=start_generation,
            manifest_hash=manifest_hash,
            funnel_config_hash=funnel_config_hash,
            baseline_workers_override=baseline_workers_override,
        )


def _run_evolution_locked(
    generations: int,
    population: int,
    manifest: DatasetManifest,
    cache_dir: Path,
    seed: int,
    llm_provider: LLMProvider,
    store: EvolutionStore,
    budgets: Budgets,
    funnel_config: FunnelConfig,
    pricing: dict,
    selection_config: SelectionConfig | None,
    prompting_config: PromptingConfig | None,
    on_progress: Callable[[str], None] | None,
    fresh_start: bool,
    resume: bool,
    run_id: str,
    start_generation: int,
    manifest_hash: str,
    funnel_config_hash: str,
    no_carry_over: bool = False,
    baseline_workers_override: int | None = None,
    property_check_config: PropertyCheckConfig | None = None,
) -> EvolutionSummary:
    """Archive-driven selection (see evolution/archive.py): every stage3-passing candidate joins
    a behavioral-signature-clustered archive seeded with the BLS baseline, each generation's
    `population` slots draw their own (parent, inspiration) pair from cluster representatives by
    softmax(F/T) BEFORE the concurrent fan-out, and the primary fitness is the threshold-matched
    F(q) = recall at matched false-positive rate (evolution/fitness.py) -- NOT the legacy
    unthresholded recall_score, which is still recorded for continuity/diagnostics.

    Verified-champion promotion (Tier 2) is decoupled from archive admission: EVERY
    stage3-passing challenger with F above the champion's gets a paired star-level bootstrap
    p-value (statistics.py::paired_bootstrap_delta -- tau recomputed per resample), the family is
    Holm-corrected at alpha=0.10, and the highest-F rejector is promoted. This replaces the old
    argmax-McNemar gate (an uncorrected selection-of-the-maximum) and the min_champion_margin
    dial (a rejected bootstrap null already implies a meaningful delta at these sample sizes).
    Mid-run promotion reuses the same validation stars across generations, so these are
    SELECTION metrics, never results -- the scientific claim belongs to the one-shot holdout
    endpoint (docs/ENDPOINT.md).

    Determinism contract: the LLM is the only stochastic operator. Parent sampling is seeded per
    (run seed, generation, slot); the reduction, archive insertion, and promotion run after the
    executor barrier in SLOT ORDER (futures submission order, never as_completed); all
    tie-breaking is total-ordered. Replaying stored responses through a fake provider must
    reproduce identical archive states, promotion decisions, and parent samples.

    Baseline/resume behavior: the anchor generation (`start_generation` -- 0 for a fresh run, or
    the resumed run's last-completed generation) resumes a prior promoted champion or
    benchmarks/loads the BLS baseline, scoped by content hashes of manifest/seed/funnel config.
    Under `resume=True`, champion state comes from `get_champion_state_as_of(run_id,
    start_generation)` -- scoped to THIS run_id only, not `get_resumable_champion`'s cross-run_id
    walk, which could otherwise pick a different run's later champion -- and the anchor's
    `generations` row is NOT re-inserted (it already exists from before the crash). The baseline's
    control rows are produced under the same control-realization protocol as candidates
    (_baseline_control_rows), or its F(q) threshold would not be comparable."""

    log_lock = threading.Lock()

    def _log(msg: str) -> None:
        # Called from worker threads via `_finalize_candidate_result` -- a transient failure
        # writing progress output (e.g. a closed/hiccuped stdout on a hosted runner) must not
        # propagate through the future and abort the whole run over a lost log line. Same
        # non-fatal philosophy as `run_evolve_job.sh`'s periodic state snapshot upload.
        if on_progress:
            with log_lock:
                try:
                    on_progress(msg)
                except Exception:
                    pass

    # Resolve every pool width for this run, ONCE, before anything is sized. Under the shipped
    # configs (all `cpu_scaling.mode: fixed`) this returns the config scalars verbatim without
    # reading `cpu` at all, so it is a behavior no-op until someone deliberately flips a config
    # or sets MERIDIA_CPU_SCALING=auto. See evolution/concurrency.py for why the result is
    # threaded through explicit locals instead of being folded back into `budgets`.
    cpu_budget = detect_cpu_budget()
    resolved = resolve_concurrency(
        budgets,
        population,
        cpu_budget,
        baseline_workers_override=baseline_workers_override,
    )

    # Startup CPU inventory. `os.cpu_count()` inside a container reports the HOST's core count,
    # not the plan's vCPU limit -- so a Railway job can silently size its process pools for a
    # machine it does not actually have. The `usable=` half is the answer to that (see
    # utils/cpu.py); the os.cpu_count() half is kept so the two can be compared directly in a
    # deploy log, which is the whole point of the line.
    _log(
        f"CPU inventory: os.cpu_count()={os.cpu_count()} "
        f"baseline_workers={resolved.baseline_workers} "
        f"detected[{cpu_budget.describe()}] resolved[{resolved.describe()}]"
    )
    for note in resolved.notes:
        _log(f"  concurrency: {note}")

    # Startup echo of the two performance dials that are read straight from the environment
    # rather than from a config file (MERIDIA_BOOTSTRAP_EXECUTOR here, MERIDIA_SHARED_NPZ in
    # sandbox/pool.py). Both default OFF and neither can change any output -- but this project
    # runs live A/B gates between two Railway configurations, and a variable that exists only in
    # os.environ is invisible to the per-arm variable comparison in
    # docs/phase1_measurement_gate.md unless something prints it. A stray leftover setting on one
    # arm would bias that arm's wall clock (MERIDIA_SHARED_NPZ warms the page cache) with nothing
    # in the deploy log to show for it. Logged, not enforced: the arm-parity check is the
    # reviewer's, this just makes it answerable.
    from meridia.sandbox.pool import _SHARED_NPZ_ENV_VAR, shared_npz_enabled

    _log(
        "Performance dials: "
        f"{_BOOTSTRAP_EXECUTOR_ENV_VAR}="
        f"{os.environ.get(_BOOTSTRAP_EXECUTOR_ENV_VAR, 'thread (default)')} "
        f"{_SHARED_NPZ_ENV_VAR}="
        f"{os.environ.get(_SHARED_NPZ_ENV_VAR, '0 (default)')} "
        f"(shared_npz_enabled={shared_npz_enabled()}) "
        # Same arm-parity reasoning, extended to the two CPU-scaling variables: both can change
        # every pool width in this run and neither appears in any config diff, so a stray value
        # left on one A/B arm would otherwise be invisible to the per-arm comparison.
        f"{CPU_BUDGET_ENV_VAR}={os.environ.get(CPU_BUDGET_ENV_VAR, 'unset')} "
        f"{CPU_SCALING_ENV_VAR}={os.environ.get(CPU_SCALING_ENV_VAR, 'unset')} "
        f"(resolved mode={resolved.mode})"
    )

    tracker = BudgetTracker(budgets, store, pricing, run_id)
    # Seeded from the store, not just this process's memory, so an exact-duplicate proposal is
    # caught even against candidates persisted by an earlier `evolve` run sharing this DB file.
    seen_source_hashes = {_hash_source(src) for src in store.get_all_source_code()}
    seen_source_hashes_lock = threading.Lock()
    # One cache for the whole run -- shared across every candidate in every generation, so cleaned
    # star data is prepared at most once per (tic_id, resolved_sector, seed), not once per
    # candidate. See _PreparedStarCache's docstring for why this is in-process-only.
    star_cache = _PreparedStarCache()

    baseline_dev_score, baseline_val_rows = ensure_baseline_rows(
        store,
        manifest,
        cache_dir,
        seed,
        funnel_config,
        star_cache,
        log=_log,
        fresh_start=fresh_start,
        max_workers=resolved.baseline_workers,
    )

    # Kept separately from champion state (which gets reassigned on promotion) so every
    # candidate's per-case delta can always be compared against the ORIGINAL BLS baseline --
    # diagnostic only, never affects promotion. Never touched by champion-resume below.
    baseline_val_recall = recall_by_case(pd.DataFrame(baseline_val_rows)).to_dict(orient="records")

    # The behavioral archive: scoped by (manifest_hash, funnel_config_hash, seed) -- signatures
    # from different item universes are never comparable, and the universe is itself seed-derived
    # (stage3's injection realizations come from the ambient seed) -- and persistent across
    # invocations sharing this DB (same table the dashboard reads). The item universe comes from
    # the baseline's injected rows: the full validation-star x stage3-seed x fitness-case battery.
    selection = selection_config or SelectionConfig()
    prompting = prompting_config or PromptingConfig()
    property_check = property_check_config or PropertyCheckConfig()
    # Computed ONCE per run (not per candidate/call) -- static text, so this is cheap either way,
    # but keeping it off the hot path matches D6's "pure function of run-level state, snapshotted
    # once" contract the rest of _GenerationPromptContext follows.
    system_prompt = build_system_prompt(
        prompting.include_domain_science_block,
        include_pipeline_skeleton_block=prompting.include_pipeline_skeleton_block,
    )
    scope_key = f"{manifest_hash}:{funnel_config_hash}:{seed}"
    universe = item_universe_from_rows([baseline_val_rows])
    archive = Archive(
        store,
        scope_key,
        universe,
        selection,
        seed,
        require_real_far=funnel_config.real_far_enabled,
    )
    baseline_scored = archive.seed_baseline(baseline_val_rows, run_id)
    _log(
        f"Archive: {len(archive.sampleable())} cluster(s); baseline F(q={selection.q})="
        f"{baseline_scored.fitness:.3f} (tau={baseline_scored.threshold:.4g})"
    )

    # Auto-carry-over (docs/ROADMAP.md's "Scope stability" note): if this run's own scope has no
    # active archive entries yet (a genuinely cold target -- baseline-only is still cold) and this
    # isn't a resume/fresh-start/--no-carry-over invocation, look for the most recent OTHER-scope
    # run and re-seed this scope's archive from its surviving representatives rather than starting
    # cold. Gating on "target scope is cold" (not "scope differs from the last run") is what makes
    # this idempotent and immune to thrashing between alternating scopes (e.g. smoke vs. a real
    # manifest) -- see carry_over.py's module docstring and the plan's design-decisions section.
    if not resume and not fresh_start and not no_carry_over:
        already_warm = any(e.status == ACTIVE_STATUS for e in archive.entries)
        if not already_warm:
            prior_run = store.most_recent_different_scope_run(
                manifest_hash, funnel_config_hash, seed, run_id
            )
            if prior_run is not None:
                from_scope_key = (
                    f"{prior_run['manifest_hash']}:{prior_run['funnel_config_hash']}:"
                    f"{prior_run['seed']}"
                )
                _log(
                    f"New scope (was {from_scope_key}) -- auto-carrying over prior archive "
                    "representatives before generation 1 ..."
                )
                carry_report = carry_over_archive(
                    store,
                    from_scope_key,
                    archive,
                    funnel_config,
                    manifest,
                    cache_dir,
                    seed,
                    run_id,
                    baseline_dev_score,
                    star_cache,
                    budgets.max_candidate_runtime_seconds,
                    resolved.max_concurrent_evaluations_per_candidate,
                    log=_log,
                )
                for line in carry_report.summary_lines():
                    _log(line)

    champion_val_rows = baseline_val_rows
    champion_fitness = baseline_scored.fitness or 0.0
    champion_score = recall_score_from_recall_by_case(
        recall_by_case(pd.DataFrame(baseline_val_rows))
    )
    champion_source = BASELINE_SOURCE_DESCRIPTION
    champion_candidate_id: int | None = None
    champion_dev_score = baseline_dev_score

    if resume:
        resumed = store.get_champion_state_as_of(run_id, start_generation)
    else:
        resumed = (
            None
            if fresh_start
            else store.get_resumable_champion(manifest_hash, seed, funnel_config_hash)
        )
    if resumed is not None and resumed["val_raw_rows"] is not None:
        resumed_scored = archive.score(resumed["val_raw_rows"])
        if resumed_scored.fitness is not None:
            _log(
                f"Resuming champion from a prior invocation: candidate {resumed['candidate_id']} "
                f"(F={resumed_scored.fitness:.3f})"
            )
            champion_source = resumed["source_code"] or champion_source
            champion_candidate_id = resumed["candidate_id"]
            champion_fitness = resumed_scored.fitness
            champion_val_rows = resumed["val_raw_rows"]
            if resumed["recall_score"] is not None:
                champion_score = resumed["recall_score"]
            if resumed["dev_score"] is not None:
                champion_dev_score = resumed["dev_score"]

    history = [
        GenerationRecord(
            start_generation,
            champion_candidate_id,
            champion_score,
            champion_candidate_id is not None,
            0,
        )
    ]
    if not resume:
        store.insert_generation(
            run_id,
            start_generation,
            champion_candidate_id,
            champion_score,
            partial_auc(champion_val_rows, selection.q),
            champion_candidate_id is not None,
            0,
            champion_val_rows,
            champion_dev_score,
        )
    stop_reason: str | None = None

    # ONE promotion-bootstrap executor for the whole run, not one per generation. Same reasoning
    # as the stage3/baseline pool's ExitStack in stage3_rows_for_trusted_detector: under
    # MERIDIA_BOOTSTRAP_EXECUTOR=process, a per-generation executor pays full pool
    # startup/teardown (fork/spawn, interpreter init, numpy re-import per worker) every
    # generation, which is exactly the cost `_bootstrap_executor`'s own docstring flags as "not
    # free on a box that is already saturated". Built lazily, so a run whose generations produce
    # no challengers never spawns one at all. Output is unaffected: the executor's identity
    # cannot change the result (see _bootstrap_executor's docstring), and results are still
    # collected in submission order per generation.
    bootstrap_stack = contextlib.ExitStack()
    bootstrap_executor_cell: list = []

    def _shared_bootstrap_executor():
        if not bootstrap_executor_cell:
            bootstrap_executor_cell.append(
                bootstrap_stack.enter_context(_bootstrap_executor(resolved.bootstrap_workers))
            )
        return bootstrap_executor_cell[0]

    for gen in range(start_generation + 1, start_generation + 1 + generations):
        _log(
            f"Generation {gen}/{generations} starting (champion F={champion_fitness:.3f}, "
            f"T={archive.temperature(gen):.3f}, {len(archive.sampleable())} archive cluster(s)) ..."
        )
        gen_start = time_module.perf_counter()

        # Per-evaluation idempotent resume: only on the FIRST generation targeted by this resume
        # (every later generation in this invocation has never been attempted before, so the
        # lookup is a guaranteed no-op there) -- discover candidates a prior crashed attempt at
        # this exact generation left behind (status='pending', never reached a terminal outcome)
        # so they get finished instead of abandoned again, and cap fresh LLM-generated candidates
        # at whatever's still needed to reach `population`. `next_slot` ensures a freshly-generated
        # candidate never reuses a slot number an orphan (or any past attempt) already drew via
        # archive.sample_parents -- see EvolutionStore.get_next_available_slot.
        orphans: list[dict] = []
        n_new_needed = population
        next_slot = 0
        if resume and gen == start_generation + 1:
            orphans = store.get_orphaned_pending_candidates(run_id, gen)
            terminal_count = store.get_terminal_candidate_count_for_generation(run_id, gen)
            n_new_needed = max(0, population - (terminal_count + len(orphans)))
            next_slot = store.get_next_available_slot(run_id, gen)
            if orphans:
                _log(
                    f"Resuming {len(orphans)} orphaned candidate(s) from generation {gen} "
                    f"before generating {n_new_needed} new one(s)"
                )

        # Parent sampling happens HERE, in the main thread, before the fan-out -- one seeded
        # draw per slot, recorded to parent_samples for the determinism audit trail. The archive
        # digest and best entry are snapshotted once so every slot sees the same state. Orphans
        # need no new parent sample -- they already have one (or none, if the crash predated it)
        # from their original attempt.
        best_entry = archive.best()
        digest = _archive_digest(archive.sampleable(), show_pauc=prompting.show_pauc_and_tau)
        # Phase 2.1: contrarian mode is a GENERATION-level trigger (every Nth generation, per
        # `contrarian_every_n_generations`), applied uniformly to every slot's direction this
        # generation rather than singling out one slot -- simpler to reason about and keeps every
        # slot still working its own rotated axis (contrarian framing stacks onto that, see
        # llm/directions.py::direction_for), not just contradicting the archive in one place.
        # Computed once, pre-fan-out, from archive state as of generation start -- pure/
        # deterministic like everything else on this path. None (the default, and always when
        # direction assignment itself is off) means no contrarian paragraph this generation.
        contrarian_context: str | None = None
        if (
            prompting.direction_assignment_enabled
            and prompting.contrarian_every_n_generations > 0
            and gen % prompting.contrarian_every_n_generations == 0
        ):
            contrarian_context = _contrarian_context_from_archive(archive)
        # Phase 1.3: `failure_artifacts_per_parent == 0` (the default) is a fast-path skip -- no
        # store query at all, matching PromptingConfig's "0 = off" convention and keeping the
        # flag-off path byte-identical to pre-Phase-1.3 prompts. Query result isn't scoped to this
        # generation's specific sampled parent ids (unlike stage3_rows_by_candidate's plan) because
        # `get_recent_rejected_candidates` is already cheap (indexed on run_id/generation, bounded
        # by the lookback window) and grouping happens in memory regardless.
        failure_artifacts_by_parent: dict[int | None, list[FailureArtifact]] = {}
        if prompting.failure_artifacts_per_parent > 0:
            rejected_rows = store.get_recent_rejected_candidates(
                run_id, gen, prompting.failure_artifact_lookback_generations
            )
            for artifact in artifacts_from_rows(
                rejected_rows,
                error_chars=prompting.failure_artifact_error_chars,
                stderr_tail_chars=prompting.failure_artifact_stderr_tail_chars,
            ):
                bucket = failure_artifacts_by_parent.setdefault(artifact.parent_id, [])
                if len(bucket) < prompting.failure_artifacts_per_parent:
                    bucket.append(artifact)
        slot_draws = []
        # Phase 2.1/2.2 per-slot overrides -- populated only when the corresponding
        # PromptingConfig dial is on, so an all-off config leaves both dicts empty and
        # _GenerationPromptContext falls back to today's shared `digest`/no-direction behavior
        # (see that dataclass's docstring).
        digest_by_slot: dict[int, str] = {}
        direction_by_slot: dict[int, str] = {}
        for offset in range(n_new_needed):
            slot = next_slot + offset
            parent, inspiration, temperature, rng_key = archive.sample_parents(gen, slot)
            diverge = parent.signature != best_entry.signature
            slot_draws.append((slot, parent, inspiration, diverge))

            slot_digest_sample_ids: list[int | None] | None = None
            if prompting.digest_sample_k is not None:
                sample_entries = archive.digest_sample(
                    gen, slot, prompting.digest_sample_k, parent=parent
                )
                digest_by_slot[slot] = _archive_digest(
                    sample_entries, show_pauc=prompting.show_pauc_and_tau
                )
                slot_digest_sample_ids = [e.candidate_id for e in sample_entries]

            slot_direction: str | None = None
            if prompting.direction_assignment_enabled:
                slot_direction = direction_for(gen, slot, contrarian_context)
                direction_by_slot[slot] = slot_direction

            store.insert_parent_sample(
                run_id,
                gen,
                slot,
                parent.candidate_id,
                inspiration.candidate_id if inspiration else None,
                temperature,
                rng_key,
                direction=slot_direction,
                digest_sample_ids=slot_digest_sample_ids,
            )

        # Phase 1.1: fetch stage3 rows ONLY for the candidate ids actually being shown to a slot
        # this generation (parents -- misses only ever render in the parent block, but inspiration
        # ids are harmless/cheap to include too since they come from the same batch query) --
        # never all 32 sampleable archive entries. Key None (the baseline) is never looked up via
        # the store; it's `baseline_val_rows`, already held in memory since gen 0.
        needed_candidate_ids = sorted(
            {
                entry.candidate_id
                for _, parent, inspiration, _ in slot_draws
                for entry in (parent, inspiration)
                if entry is not None and entry.candidate_id is not None
            }
        )
        stage3_rows_by_candidate: dict[int | None, list[dict]] = (
            store.get_stage3_raw_rows_for_candidate_ids(needed_candidate_ids)
            if needed_candidate_ids
            else {}
        )
        if any(
            entry is not None and entry.candidate_id is None
            for _, parent, inspiration, _ in slot_draws
            for entry in (parent, inspiration)
        ):
            stage3_rows_by_candidate[None] = baseline_val_rows

        gen_ctx = _GenerationPromptContext(
            digest=digest,
            best_entry=best_entry,
            budget_summary=_budget_summary(store, run_id, gen, budgets),
            prompting=prompting,
            selection_q=selection.q,
            system_prompt=system_prompt,
            stage3_rows_by_candidate=stage3_rows_by_candidate,
            failure_artifacts_by_parent=failure_artifacts_by_parent,
            digest_by_slot=digest_by_slot,
            direction_by_slot=direction_by_slot,
        )

        with ThreadPoolExecutor(max_workers=resolved.max_concurrent_candidates) as executor:
            # Orphans first (by id, i.e. oldest crashed attempt first -- see
            # get_orphaned_pending_candidates), then fresh slots by slot index -- a fixed,
            # reproducible submission order independent of what `population` happened to be in the
            # original vs. this resuming invocation.
            futures = [
                executor.submit(
                    _resume_one_candidate,
                    gen,
                    orphan,
                    manifest,
                    cache_dir,
                    seed,
                    store,
                    budgets,
                    funnel_config,
                    baseline_dev_score,
                    baseline_val_recall,
                    _log,
                    run_id,
                    star_cache,
                    property_check,
                    max_concurrent_evaluations=resolved.max_concurrent_evaluations_per_candidate,
                )
                for orphan in orphans
            ] + [
                executor.submit(
                    _evaluate_one_candidate,
                    gen,
                    slot,
                    parent,
                    inspiration,
                    diverge,
                    gen_ctx,
                    universe,
                    baseline_dev_score,
                    manifest,
                    cache_dir,
                    seed,
                    llm_provider,
                    store,
                    tracker,
                    budgets,
                    funnel_config,
                    pricing,
                    baseline_val_recall,
                    _log,
                    seen_source_hashes,
                    seen_source_hashes_lock,
                    run_id,
                    star_cache,
                    property_check,
                    max_concurrent_evaluations=resolved.max_concurrent_evaluations_per_candidate,
                )
                for slot, parent, inspiration, diverge in slot_draws
            ]
            # Submission order, never as_completed: the reduction below (archive insertion,
            # promotion) must be a deterministic function of the results, not of thread completion
            # timing.
            #
            # Per-future try/except (not a bare list comprehension): a candidate's LLM call can
            # still raise after exhausting the SDK's own retries (anthropic_provider.py's
            # max_retries=6 -- observed live: a sustained Anthropic API timeout that outlasted
            # every retry). Before this, that single slot's exception propagated out of `.result()`
            # and crashed the entire `evolve` process mid-generation, discarding every other
            # slot's already-computed result and requiring a manual `--resume` to recover. One
            # slot's exhausted-retry failure shouldn't sacrifice the rest of the generation --
            # treat it as a no-candidate result (matches the existing candidate_id=None,
            # stop_reason=None shape nothing downstream needs to special-case) and keep going.
            results: list[_CandidateEvalResult] = []
            for i, f in enumerate(futures):
                try:
                    results.append(f.result())
                except Exception as exc:
                    _log(
                        f"  [gen={gen}] future {i} raised {type(exc).__name__}: {exc} -- "
                        "treating as no-candidate for this slot rather than aborting the run"
                    )
                    results.append(
                        _CandidateEvalResult(None, False, None, None, None, None, None, None)
                    )

        candidates_tried = sum(1 for r in results if r.candidate_id is not None)
        gen_stop_reasons = [r.stop_reason for r in results if r.stop_reason]
        if gen_stop_reasons:
            stop_reason = gen_stop_reasons[0]

        # Tier-2 verified-champion promotion: paired star-level bootstrap for EVERY challenger,
        # Holm across the family -- never just the argmax.
        promoted = False
        champion_fitness_before = champion_fitness
        # pAUC(q) (a second, different axis from F(q) -- see archive.py::SelectionConfig.
        # pauc_regression_tolerance; formerly the legacy FPR metric, renamed in Phase 0.1)
        # computed against the CURRENT champion, before any promotion this generation reassigns
        # champion_val_rows below. Computed BEFORE archive insertion (moved up from after it,
        # 2026-08-24) so a challenger's own pAUC-gate outcome can be tagged onto its archive entry
        # at insertion time -- see archive.py::Archive.insert's pauc_gated param and its docstring
        # for why this closes a real gap (a gated candidate was otherwise archived as an ordinary
        # sampleable entry and kept getting resampled as parent/inspiration, re-deriving the same
        # already-known-bad scoring trick).
        champion_pauc_before = partial_auc(champion_val_rows, selection.q)

        # Archive insertion in slot order for every stage3-passing candidate (a materially
        # complete row set by construction -- crashed/timed-out stage3 runs have passed=False
        # and are recorded in the store but not archived; a partial signature is not comparable).
        # Tuple: (result, fitness, pauc, pauc_gated). Phase 1.2: `pauc` (the candidate's own
        # pAUC(q)) is now computed for EVERY archived candidate, not just challengers -- see
        # docs/phase1_plan_draft.md section 1.2. `pauc_gated` stays challenger-only, always a
        # real bool for those, None for non-challengers.
        challengers: list[tuple[_CandidateEvalResult, float, float | None, bool | None]] = []
        for r in results:
            if not (r.passed and r.stage3_raw_rows and r.candidate_id is not None):
                continue
            scored = archive.score(r.stage3_raw_rows)
            if scored.signature is None or scored.fitness is None:
                _log(
                    f"  candidate {r.candidate_id}: F(q) undefined (no control rows) -- not archived"
                )
                continue

            # Unconditional as of Phase 1.2 (previously computed only when is_challenger below) --
            # this is the Phase 1 primary metric's input (docs/phase1_plan_draft.md section 4.4:
            # median candidate_metrics.pauc over stage3-passing candidates) and needs a value for
            # every archived candidate, not just ones that beat the champion.
            candidate_pauc: float | None = partial_auc(r.stage3_raw_rows, selection.q)
            store.update_stage3_fitness(
                r.candidate_id,
                scored.fitness,
                scored.q,
                scored.threshold,
                scored.signature,
                pauc=candidate_pauc,
                # Phase 5.5-F: persist the factors, not just the product -- see
                # store.update_stage3_fitness's docstring.
                f_recall=scored.f_recall,
                far_real=scored.far_real,
                far_penalty=scored.far_penalty,
            )

            is_challenger = scored.fitness > champion_fitness
            pauc_gated: bool | None = None
            if is_challenger:
                pauc_gated = (
                    candidate_pauc is not None
                    and champion_pauc_before is not None
                    and candidate_pauc < champion_pauc_before - selection.pauc_regression_tolerance
                )

            outcome = archive.insert(
                r.candidate_id,
                scored,
                r.source_code or "",
                r.hypothesis,
                gen,
                run_id,
                pauc=candidate_pauc,
                pauc_gated_vs_champion_pauc=champion_pauc_before if is_challenger else None,
                pauc_gated=pauc_gated,
                approach_axis=r.approach_axis,
            )
            gate_suffix = " pAUC-GATED" if pauc_gated else ""
            _log(
                f"  candidate {r.candidate_id}: F={scored.fitness:.3f} archive={outcome}{gate_suffix}"
            )
            if is_challenger:
                challengers.append((r, scored.fitness, candidate_pauc, pauc_gated))

        if challengers:
            bootstrap_executor = _shared_bootstrap_executor()
            bootstrap_futures = [
                bootstrap_executor.submit(
                    paired_bootstrap_delta,
                    r.stage3_raw_rows,
                    champion_val_rows,
                    selection.q,
                    seed=_hash64(seed, "promo", gen, r.candidate_id),
                    n_resamples=4000,
                )
                for r, _f, _pauc, _gated in challengers
            ]
            # Challenger order, not as_completed: Holm rejection below zips bootstrap_results
            # against challengers positionally, and must be a deterministic function of the
            # results, not of thread completion timing.
            bootstrap_results = [f.result() for f in bootstrap_futures]
            p_values = [b.p_value if b is not None else 1.0 for b in bootstrap_results]
            # Loosened 0.05 -> 0.10 on 2026-08-22: promotion here isn't a one-shot decision the way
            # a clinical trial's alpha is -- a false positive (promoting on a fluke) just becomes
            # next generation's champion to beat, and gets dethroned the moment a real improvement
            # clears the bar. The asymmetric cost that justifies alpha=0.05 elsewhere (locking in a
            # wrong conclusion) doesn't hold here, while the Type II cost (re-testing every future
            # challenger against an unnecessarily weak champion) does.
            rejections = holm_reject(p_values, alpha=0.10)

            # pauc/pauc_gated already computed once, above, alongside archive insertion -- carried
            # through the challengers tuple rather than recomputed here (this used to be two
            # separate dict comprehensions independently re-deriving the identical values the
            # archive-insertion loop just computed; consolidated 2026-08-24 to remove that
            # drift risk). Every entry here is a challenger, so pauc_gated is always a real bool,
            # never None (see the challengers-list comment above).
            promotable = [
                (r, f, b, p, adj_rejected, pauc, pauc_gated)
                for (r, f, pauc, pauc_gated), b, p, adj_rejected in zip(
                    challengers, bootstrap_results, p_values, rejections, strict=False
                )
            ]

            winner = max(
                (
                    entry
                    for entry in promotable
                    if entry[4] and entry[2] is not None and not entry[6]
                ),
                key=lambda entry: (entry[1], -(entry[0].candidate_id or 0)),
                default=None,
            )

            # Phase 5.5-B (docs/ROADMAP.md): `promotion_attempts` is now inserted AFTER both the
            # racing veto below and the new pre-promotion reliability gate further below have had
            # their say, not before -- fixes a pre-existing bug for free (previously, `promoted`
            # was bound to the pre-racing decision, so a candidate racing later vetoed kept a
            # stale `promoted=1` row with no correction path; the new gate would have had the
            # identical problem if inserted the old way). `pre_veto_winner` remembers which
            # challenger (if any) Holm accepted, so the eventual insert loop can attach the
            # racing/gate outcome to that specific candidate's row regardless of whether `winner`
            # itself ends up reset to None by either veto stage.
            pre_veto_winner = winner
            gate_result: PromotionGateResult | None = None

            # Phase 2.4 (B4c): racing/Hoeffding extra-seed spend, opt-in (default off -- see
            # SelectionConfig.racing_near_tie_enabled). Applied only to the winning candidate
            # Holm already accepted -- this can only VETO a marginal promotion (near-tie that
            # never resolves within the budget cap), never promote something Holm rejected.
            # Never allowed to crash the run: a racing failure falls back to trusting the
            # already-computed Holm decision unchanged.
            if winner is not None and selection.racing_near_tie_enabled:
                r, f, b, p, _adj, _pauc, _gated = winner
                try:
                    racing_result = resolve_near_tie(
                        champion_source,
                        r.source_code or "",
                        champion_val_rows,
                        r.stage3_raw_rows or [],
                        manifest,
                        cache_dir,
                        base_seed=_hash64(seed, "racing", gen, r.candidate_id) % 1_000_000,
                        funnel_config=funnel_config,
                        q=selection.q,
                        star_cache=star_cache,
                        max_candidate_runtime_seconds=budgets.max_candidate_runtime_seconds,
                        # Deliberately RAW `budgets.*`, not `resolved.*` (see
                        # evolution/concurrency.py): this path runs after the candidate executor
                        # has already closed, on an otherwise-idle box, and is not exercised by
                        # the RUN_MODE=benchmark harness that gates the evals-per-candidate knob.
                        # It also calls run_funnel with no `pool=`, so it falls through to
                        # _InlineSandboxPool under the same flat per_star_timeout_seconds --
                        # changing its concurrency would be an ungated change to a
                        # promotion-relevant output.
                        max_concurrent_evaluations=max(1, budgets.max_concurrent_candidates),
                        baseline_dev_score=baseline_dev_score,
                        standard_eval_seed_count=funnel_config.stage3_injection_seeds,
                        max_extra_seed_fraction=selection.racing_max_extra_seed_fraction,
                        se_multiple=selection.racing_near_tie_se_multiple,
                        bootstrap_seed=_hash64(seed, "promo", gen, r.candidate_id),
                        # `b` is the Holm-test bootstrap already computed above for this exact
                        # (rows, q, bootstrap_seed, n_resamples=4000) -- avoids redoing an
                        # identical 4000-resample computation inside resolve_near_tie.
                        initial_bootstrap=b,
                    )
                    if racing_result.outcome != "not_near_tie":
                        _log(
                            f"  candidate {r.candidate_id}: racing near-tie -- "
                            f"{racing_result.outcome} after {racing_result.extra_rounds_spent} "
                            "extra round(s)"
                        )
                    if racing_result.round_errors:
                        # Distinguishes an infra failure (sandbox crash/timeout) eating the round
                        # budget from a genuine, data-backed near-tie -- both currently still
                        # reject conservatively (see must_reject_conservatively's docstring), but
                        # this makes the actual cause visible in the log instead of collapsing
                        # both into the same "still a near-tie" message.
                        _log(
                            f"  candidate {r.candidate_id}: racing rounds hit "
                            f"{len(racing_result.round_errors)} funnel error(s): "
                            f"{'; '.join(racing_result.round_errors)}"
                        )
                    if racing_result.must_reject_conservatively:
                        _log(
                            f"  candidate {r.candidate_id}: still a near-tie after the racing "
                            "budget cap -- rejecting conservatively, not promoting"
                        )
                        winner = None
                except Exception as exc:  # noqa: BLE001 -- must not crash the run over a refinement step
                    _log(f"  racing near-tie resolution failed (non-fatal): {exc}")

            # Phase 5.5-B (docs/ROADMAP.md): pre-promotion real-data sanity gate, opt-in (default
            # off -- see SelectionConfig.promotion_reliability_gate_enabled). Runs only on
            # whatever survived Holm + the racing veto above -- can only VETO an already-accepted
            # promotion, never promote something Holm/racing rejected. FAIL-OPEN on an
            # infra/inconclusive result (never veto on it -- see
            # evaluation/promotion_gate.py's module docstring); FAIL-CLOSED only on a real,
            # scoreable over-cap result.
            if winner is not None and selection.promotion_reliability_gate_enabled:
                r, f, b, p, _adj, _pauc, _gated = winner
                try:
                    gate_result = check_promotion_candidate(
                        store,
                        scope_key,
                        selection,
                        manifest,
                        cache_dir,
                        seed,
                        selection.q,
                        funnel_config.per_star_timeout_seconds,
                        budgets.promotion_reliability_gate_max_seconds,
                        funnel_config.real_far_cap,
                        r.candidate_id,
                        r.source_code or "",
                        star_cache,
                        budgets.promotion_reliability_gate_n_stars,
                        workers=budgets.max_concurrent_evaluations_per_candidate,
                    )
                except Exception as exc:  # noqa: BLE001 -- fail-open: a gate crash must not veto or crash the run
                    gate_result = None
                    _log(
                        f"  candidate {r.candidate_id}: pre-promotion reliability gate crashed "
                        f"(non-fatal, allowing promotion): {exc}"
                    )
                if gate_result is not None:
                    if not gate_result.ran:
                        _log(
                            f"  candidate {r.candidate_id}: pre-promotion reliability gate "
                            f"inconclusive ({gate_result.infra_error}) -- allowing promotion "
                            "(Phase 5.5-F's DEV-side far_cap penalty remains the backstop)"
                        )
                    elif not gate_result.passed:
                        _log(
                            f"  candidate {r.candidate_id}: pre-promotion reliability gate FAILED "
                            f"(inverted_far={gate_result.inverted_far:.3f}, "
                            f"inverted_scrambled_far={gate_result.inverted_scrambled_far:.3f}, "
                            f"cap={funnel_config.real_far_cap}) -- rejecting, not promoting"
                        )
                        winner = None

            for r, f, b, p, adj_rejected, pauc, pauc_gated in promotable:
                is_winner = winner is not None and r.candidate_id == winner[0].candidate_id
                is_gate_target = (
                    gate_result is not None
                    and pre_veto_winner is not None
                    and r.candidate_id == pre_veto_winner[0].candidate_id
                )
                # A single dict built once, rather than six separate `X if is_gate_target else
                # None` expressions inline below -- keeps "all six gate_* fields, or none of
                # them" a structural guarantee (add a 7th field here and it's covered
                # automatically) rather than something a future edit could partially miss.
                gate_kwargs = (
                    {
                        "gate_ran": gate_result.ran,
                        "gate_passed": gate_result.passed,
                        "gate_inverted_far": gate_result.inverted_far,
                        "gate_inverted_scrambled_far": gate_result.inverted_scrambled_far,
                        "gate_wall_clock_seconds": gate_result.wall_clock_seconds,
                        "gate_infra_error": gate_result.infra_error,
                    }
                    if is_gate_target
                    else {}
                )
                store.insert_promotion_attempt(
                    run_id,
                    gen,
                    r.candidate_id,
                    champion_candidate_id,
                    f,
                    champion_fitness_before,
                    f - champion_fitness_before,
                    None,
                    True,
                    adj_rejected,
                    p,
                    b.n_discordant if b is not None else None,
                    is_winner,
                    p_value_adjusted=p * len(p_values) if p is not None else None,
                    test_kind="paired_bootstrap_holm",
                    pauc=pauc,
                    champion_pauc_before=champion_pauc_before,
                    pauc_regression_flagged=pauc_gated,
                    **gate_kwargs,
                )
                if not adj_rejected:
                    _log(
                        f"  candidate {r.candidate_id}: F +{f - champion_fitness_before:.4f} over champion "
                        f"but not significant under Holm (p={p:.3f}, family={len(p_values)}) -- not promoting"
                    )
                elif pauc_gated:
                    # pauc_gated=True only when both values were non-None (see the flip condition
                    # above), so the unconditional format is safe.
                    _log(
                        f"  candidate {r.candidate_id}: significant (p={p:.3f}) but pAUC(q) fell "
                        f"{champion_pauc_before:.1%} -> {pauc:.1%} beyond "
                        f"tolerance ({selection.pauc_regression_tolerance:.1%}) -- gated, not promoting"
                    )

            if winner is not None:
                r, f, b, p, _adj, _pauc, _gated = winner
                champion_fitness = f
                champion_score = r.recall_score if r.recall_score is not None else champion_score
                champion_candidate_id = r.candidate_id
                champion_source = r.source_code or champion_source
                champion_val_rows = r.stage3_raw_rows or champion_val_rows
                if r.dev_score is not None:
                    champion_dev_score = r.dev_score
                promoted = True
                _log(
                    f"  PROMOTED candidate {r.candidate_id}: F {champion_fitness_before:.3f} -> {f:.3f} "
                    f"(dF={b.delta_observed:.4f}, p={p:.4f}, Holm family={len(p_values)})"
                )

                # Phase 2.4 (B4b): optimizer's-curse re-evaluation, opt-in (default off -- see
                # SelectionConfig.champion_reeval_enabled). Never allowed to fail the run: this is
                # purely a de-biasing measurement on top of an already-decided promotion, not part
                # of the promotion decision itself.
                if selection.champion_reeval_enabled:
                    champ_entry = next(
                        (e for e in archive.entries if e.candidate_id == r.candidate_id), None
                    )
                    if champ_entry is not None:
                        fresh_seed = (
                            _hash64(seed, "champion_reeval", gen, r.candidate_id) % 1_000_000
                            + 10_000_000
                        )
                        try:
                            reeval_result = reevaluate_champion(
                                store,
                                champ_entry.archive_id,
                                champ_entry.source_code or r.source_code or "",
                                manifest,
                                cache_dir,
                                fresh_seed,
                                funnel_config,
                                selection.q,
                                run_id,
                                gen,
                                star_cache,
                                budgets.max_candidate_runtime_seconds,
                                # Deliberately RAW `budgets.*`, not `resolved.*` -- same reasoning
                                # as the resolve_near_tie call above: post-executor, benchmark-
                                # ungated, and pool-less run_funnel under the same flat timeout.
                                max(1, budgets.max_concurrent_candidates),
                                baseline_dev_score,
                            )
                            _log(
                                f"  champion re-eval (fresh seed {fresh_seed}): "
                                f"{reeval_result.outcome}"
                                + (
                                    f" F={reeval_result.fitness:.3f}"
                                    if reeval_result.fitness is not None
                                    else ""
                                )
                            )
                        except Exception as exc:  # noqa: BLE001 -- measurement-only, must not crash the run
                            _log(f"  champion re-eval failed (non-fatal): {exc}")

        history.append(
            GenerationRecord(gen, champion_candidate_id, champion_score, promoted, candidates_tried)
        )
        store.insert_generation(
            run_id,
            gen,
            champion_candidate_id,
            champion_score,
            partial_auc(champion_val_rows, selection.q),
            promoted,
            candidates_tried,
            champion_val_rows if promoted else None,
            champion_dev_score,
        )

        elapsed_minutes = (time_module.perf_counter() - gen_start) / 60.0
        gen_violation = tracker.check_after_generation(elapsed_minutes)
        if gen_violation:
            stop_reason = gen_violation.reason

        if stop_reason:
            _log(f"Stopping: {stop_reason}")
            break

    # Every exit from the generation loop above is a `break` or normal exhaustion (there is no
    # `return` inside it), so this covers all of them, budget-stop included. An exception escaping
    # run_evolution entirely leaves teardown to ProcessPoolExecutor's own atexit hook, same as
    # before this became a per-run executor.
    bootstrap_stack.close()

    total_cost_usd = store.total_cost_usd(run_id=run_id)
    total_llm_calls = store.total_llm_calls(run_id=run_id)
    generations_run = start_generation + len(history) - 1
    store.finish_run(
        run_id,
        datetime.now().isoformat(),
        generations_run,
        total_cost_usd,
        total_llm_calls,
        stop_reason,
        champion_score,
    )

    # Phase 4.3 (docs/ROADMAP.md): the held-out DR25-style reliability check
    # (evaluation/reliability_check.py), run ONCE here -- after `store.finish_run` above, before
    # constructing `EvolutionSummary` below. This point is shared by both a fresh `evolve` run and
    # a `--resume` completion (every exit from the generation loop above is a `break`, never a
    # skip of `finish_run` -- see that loop's own comment), and is reached even for a
    # cost-capped/budget-stopped run; only a hard kill/uncaught exception skips it, which is
    # acceptable (see SelectionConfig.reliability_check_enabled's docstring). Wrapped broad and
    # non-fatal: this measurement must never fail or block a run's completion. Off by default
    # (`selection.reliability_check_enabled`); resolves "the champion" via the promotion-gate-
    # verified rule (`evolution/store.py::resolve_verified_champion`, built on
    # `get_resumable_champion` -- see Phase 5.5-A3, docs/ROADMAP.md), NOT `Archive(...).best()`
    # and NOT this function's own `champion_candidate_id`/`champion_source` locals, so this call
    # site and the manual `meridia reliability-check` CLI command always agree on what "the
    # champion" means. (`evaluation/holdout.py::select_entrant` still uses `Archive(...).best()`
    # -- that's `docs/ENDPOINT.md`'s preregistered rule for the sealed holdout comparison, a
    # deliberate exception, not something this comment's "the champion" claim extends to.)
    if selection.reliability_check_enabled:
        try:
            reliability_report = run_reliability_check(
                store,
                scope_key,
                selection,
                manifest,
                cache_dir,
                seed,
                selection.q,
                funnel_config.per_star_timeout_seconds,
                budgets.reliability_check_max_seconds,
                star_cache=star_cache,
                workers=resolved.max_concurrent_evaluations_per_candidate,
            )
            if reliability_report is not None:
                persist_reliability_check(store, run_id, reliability_report)
                _log(format_reliability_report(reliability_report))
            else:
                _log("Reliability check: archive has no sampleable entries yet -- skipped.")
        except Exception as exc:  # noqa: BLE001 -- measurement-only, must never fail the run
            _log(f"Reliability check failed (non-fatal): {exc}")

    return EvolutionSummary(
        generations_run=generations_run,
        champion_history=history,
        total_cost_usd=total_cost_usd,
        total_llm_calls=total_llm_calls,
        stop_reason=stop_reason,
        final_champion_source=champion_source,
        final_champion_recall_score=champion_score,
    )

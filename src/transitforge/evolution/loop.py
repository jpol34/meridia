from __future__ import annotations

import hashlib
import threading
import time as time_module
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import pandas as pd

from transitforge.data.dataset_manifest import DatasetManifest
from transitforge.data.splits import SplitName
from transitforge.detectors.baseline.bls import BLSDetector
from transitforge.evaluation.baseline_benchmark import recall_by_case, run_baseline_benchmark
from transitforge.evolution.budgets import Budgets, BudgetTracker
from transitforge.evolution.context import (
    build_champion_summary,
    false_positive_rate,
    format_recall_delta,
    monotonicity_warning,
    paired_significance_test,
    recall_delta_vs_baseline,
    summarize_recent_candidates,
    weakest_case,
)
from transitforge.evolution.funnel import (
    FunnelConfig,
    _PreparedStarCache,
    recall_score_from_recall_by_case,
    run_funnel,
)
from transitforge.evolution.store import EvolutionStore
from transitforge.llm.prompts import (
    SYSTEM_PROMPT,
    build_generation_prompt,
    build_repair_prompt,
    extract_hypothesis_and_code,
)
from transitforge.llm.provider import LLMProvider, estimate_cost_usd

BASELINE_SOURCE_DESCRIPTION = (
    "BLS baseline (astropy.timeseries.BoxLeastSquares) -- see "
    "src/transitforge/detectors/baseline/bls.py"
)


def _hash_source(source_code: str) -> str:
    """Exact-match (not fuzzy) fingerprint for duplicate-candidate detection -- whitespace at the
    ends of the whole module is normalized away, but no AST-level canonicalization, since a looser
    similarity notion would need its own tuning and risks misclassifying genuinely different
    candidates as duplicates."""
    return hashlib.sha256(source_code.strip().encode("utf-8")).hexdigest()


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
    defaults, used alongside _hash_manifest to scope baseline-cache and champion-resume lookups.
    Must include stage3_injection_seeds in particular -- it determines how many/which seeded
    VALIDATION baseline runs get computed (see run_evolution's stage3_seeds derivation) -- but
    hashing the whole config is simpler and no less correct than cherry-picking fields, and stays
    correct if a future field is added that also affects baseline computation. BLSDetector's
    params (min/max_period_days, n_periods, duration_days, n_top_candidates) aren't part of
    FunnelConfig but DO affect run_baseline_benchmark's output -- they're currently hardcoded (not
    user-configurable), so this is latent today, but a future BLS-tuning change reused against an
    old evolve.db should bust the cache rather than silently serve a stale baseline."""
    detector = BLSDetector()
    detector_payload = repr(
        (
            detector.min_period_days, detector.max_period_days, detector.n_periods,
            tuple(detector.duration_days), detector.n_top_candidates,
        )
    )
    payload = funnel_config.model_dump_json() + detector_payload
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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


def _evaluate_one_candidate(
    gen: int,
    explore: bool,
    champion_source: str,
    champion_val_recall: list[dict],
    champion_score: float,
    champion_dev_score: float | None,
    champion_candidate_id: int | None,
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
) -> _CandidateEvalResult:
    """One full candidate lifecycle: build prompt, call the LLM (with bounded repair retries),
    run the staged funnel, persist to the store. Runs inside a worker thread -- every shared
    resource it touches (`store`, `tracker`) is internally lock-protected, and every argument
    here is read-only champion/config state snapshotted once per generation, not mutated by any
    candidate mid-generation. Returns a small result the caller reduces over after all of a
    generation's candidates complete."""
    champion_summary = build_champion_summary(champion_source, champion_val_recall, champion_score)
    weak = weakest_case(champion_val_recall)
    recent = summarize_recent_candidates(store, 5)
    budget_summary = (
        f"${store.total_cost_usd():.4f} spent of ${budgets.max_external_spend_usd:.2f} total; "
        f"{store.total_llm_calls_this_generation(gen)}/{budgets.max_llm_calls_per_generation} "
        f"calls used this generation"
    )
    prompt = build_generation_prompt(champion_summary, weak, recent, budget_summary, explore=explore)

    # Attempt 0 is the real generation prompt; attempts 1..max_repair_attempts are independent
    # repair retries (each built fresh from the original `prompt`, not chained) when the previous
    # response didn't parse. `max_repair_attempts` is a tunable dial (configs/budgets.yaml).
    parsed = None
    stop_reason: str | None = None
    last_response_text: str | None = None
    for attempt in range(1 + budgets.llm_max_repair_attempts):
        attempt_prompt = prompt if attempt == 0 else build_repair_prompt(prompt)

        violation = tracker.check_before_llm_call(gen, llm_provider.model, attempt_prompt)
        if violation:
            stop_reason = violation.reason
            break

        try:
            response = llm_provider.generate(SYSTEM_PROMPT, attempt_prompt)
        finally:
            tracker.release_reservation(gen, llm_provider.model, attempt_prompt)

        cost = estimate_cost_usd(response.model, response.input_tokens, response.output_tokens, pricing)
        store.insert_llm_call(
            None, gen, response.model, response.input_tokens, response.output_tokens, cost, run_id
        )

        last_response_text = response.text
        parsed = extract_hypothesis_and_code(response.text)
        if parsed is not None:
            break

    if stop_reason:
        return _CandidateEvalResult(None, False, None, None, None, None, None, stop_reason)

    if parsed is None:
        # Persist the LAST attempt's raw text (not the first) -- it's the most-repaired version
        # and the most informative one to look at when diagnosing a systemic prompt/format issue.
        candidate_id = store.insert_candidate(
            gen, champion_candidate_id, None, None, "llm_invalid_output",
            raw_response_text=last_response_text, run_id=run_id,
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
                gen, champion_candidate_id, hypothesis, source_code, "skipped_duplicate", run_id=run_id
            )
            log(f"  candidate {candidate_id}: skipped_duplicate (matches an already-tried candidate's source)")
            return _CandidateEvalResult(candidate_id, False, None, source_code, None, None, None, None)

    candidate_id = store.insert_candidate(gen, champion_candidate_id, hypothesis, source_code, "pending", run_id=run_id)

    funnel_result = run_funnel(
        source_code, manifest, cache_dir, seed, funnel_config, budgets.max_candidate_runtime_seconds, champion_dev_score,
        star_cache=star_cache, max_concurrent_evaluations=budgets.max_concurrent_evaluations_per_candidate,
    )

    for stage_name, records in funnel_result.recall_by_case.items():
        stage_score = recall_score_from_recall_by_case(pd.DataFrame(records)) if records else None
        # FPR needs the raw (pre-aggregation) multi-case rows -- `records` here is the aggregated
        # recall_by_case output, which excludes control rows entirely. Only stage3 actually runs
        # the control case (see funnel.py's skip_control_before_stage3).
        store.insert_metrics(
            candidate_id,
            stage_name,
            records,
            stage_score,
            funnel_result.stage_runtimes.get(stage_name, 0.0),
            len(records),
            funnel_result.error if stage_name == funnel_result.stage_reached else None,
            stage3_raw_rows=funnel_result.stage3_raw_rows if stage_name == "stage3" else None,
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
            stage3_raw_rows=funnel_result.stage3_raw_rows if funnel_result.stage_reached == "stage3" else None,
        )

    final_status = funnel_result.stage_reached if funnel_result.passed else f"rejected_at_{funnel_result.stage_reached}"
    store.update_candidate_status(candidate_id, final_status)
    log(
        f"  candidate {candidate_id}: stage={funnel_result.stage_reached} "
        f"passed={funnel_result.passed} recall_score={funnel_result.recall_score}"
    )

    # Diagnostic only -- computed from whatever stage the candidate actually reached (stage3
    # preferred, falling back to stage2), never fed into promotion/scoring.
    latest_records = funnel_result.recall_by_case.get("stage3") or funnel_result.recall_by_case.get("stage2")
    if latest_records:
        deltas = recall_delta_vs_baseline(latest_records, baseline_val_recall)
        if deltas:
            log(f"    vs baseline: {format_recall_delta(deltas)}")
        warning = monotonicity_warning(latest_records)
        if warning:
            log(f"    WARNING: {warning}")

    stage3_records = funnel_result.recall_by_case.get("stage3")
    stage2_records = funnel_result.recall_by_case.get("stage2")
    dev_score = recall_score_from_recall_by_case(pd.DataFrame(stage2_records)) if stage2_records else None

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
    explore_every: int = 3,
    on_progress: Callable[[str], None] | None = None,
    fresh_start: bool = False,
) -> EvolutionSummary:
    """Gen 0's champion is either a resumed prior invocation's promoted candidate, or the BLS
    baseline (benchmarked fresh, or loaded from cache) if nothing resumable exists or
    `fresh_start=True`. Champion state and the baseline benchmark result both persist across
    invocations sharing a cache dir by default -- scoped by content hashes of the exact dataset
    manifest, seed, and funnel/baseline-detector config (see _hash_manifest/_hash_funnel_config),
    so switching any of those never wrongly inherits an unrelated invocation's state.
    `fresh_start=True` forces the old always-fresh behavior. Each generation runs `population`
    candidates CONCURRENTLY (up to `budgets.max_concurrent_candidates` at a time) -- they're
    independent of each other within a generation (each is proposed against the same fixed
    champion, and only compared against siblings after all finish), but generations themselves
    stay strictly sequential: generation N+1's prompt depends on generation N's actual promotion
    decision, so there's no equivalent parallelism across generations. Promotes a new champion
    only when BOTH conditions hold: improvement of at least `funnel_config.min_champion_margin`
    over the incumbent's validation recall_score, AND a paired McNemar significance test
    (context.py::paired_significance_test) on the stage3 (tic_id, seed, case) items shared between
    champion and candidate is significant at alpha=0.05 -- guards against both a
    large-looking-but-noisy margin and a significant-but-practically-trivial one.
    Ties/regressions/non-significant margins all keep the incumbent, so the loop never
    regresses."""

    log_lock = threading.Lock()

    def _log(msg: str) -> None:
        if on_progress:
            with log_lock:
                on_progress(msg)

    # Identifies this specific invocation for budget scoping only -- generation numbers restart
    # at 1 every invocation, but the DB persists across invocations that share a cache dir (dedup
    # and lineage want that continuity), so without a run_id, max_llm_calls_per_generation would
    # incorrectly inherit an earlier invocation's already-spent generation-1 call count. See
    # EvolutionStore.total_llm_calls_this_generation.
    run_id = uuid.uuid4().hex
    manifest_hash = _hash_manifest(manifest)
    funnel_config_hash = _hash_funnel_config(funnel_config)
    store.insert_run(
        run_id, datetime.now().isoformat(), generations, population, llm_provider.model, manifest.dataset_name, seed,
        manifest_hash, funnel_config_hash,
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

    cache_key = f"{manifest_hash}:{seed}:{funnel_config_hash}"
    cached_baseline = None if fresh_start else store.get_cached_baseline(cache_key)

    if cached_baseline is not None:
        _log("Using cached BLS baseline benchmark (matching manifest/seed/funnel-config found in store) ...")
        champion_dev_score = cached_baseline["dev_score"]
        champion_val_rows = cached_baseline["val_raw_rows"]
    else:
        _log("Benchmarking BLS baseline (generation 0 champion) ...")
        dev_df, _outcomes = run_baseline_benchmark(manifest, cache_dir, BLSDetector(), seed, splits=(SplitName.DEV,))
        champion_dev_score = recall_score_from_recall_by_case(recall_by_case(dev_df))

        # Validation is benchmarked once per stage3 seed and concatenated, tagged with a "seed"
        # column -- so the generation-0 baseline is paired-compatible with candidates' multi-seed
        # stage3 rows from generation 1 onward (see paired_significance_test), not just a
        # single-seed snapshot. Reuses run_baseline_benchmark as-is; no internal modification
        # needed since it already returns per-row tic_id/case/status.
        stage3_seeds = tuple(seed + 1000 * i for i in range(max(1, funnel_config.stage3_injection_seeds)))
        val_dfs = []
        for stage3_seed in stage3_seeds:
            seed_val_df, _ = run_baseline_benchmark(manifest, cache_dir, BLSDetector(), stage3_seed, splits=(SplitName.VALIDATION,))
            seed_val_df = seed_val_df.copy()
            seed_val_df["seed"] = stage3_seed
            val_dfs.append(seed_val_df)
        val_df = pd.concat(val_dfs, ignore_index=True)
        champion_val_rows = val_df.to_dict(orient="records")

        val_score_for_cache = recall_score_from_recall_by_case(recall_by_case(pd.DataFrame(champion_val_rows)))
        store.insert_baseline_cache(
            cache_key, manifest_hash, seed, funnel_config_hash, champion_dev_score, val_score_for_cache, champion_val_rows,
        )

    champion_val_recall = recall_by_case(pd.DataFrame(champion_val_rows)).to_dict(orient="records")
    champion_score = recall_score_from_recall_by_case(recall_by_case(pd.DataFrame(champion_val_rows)))
    # Kept separately from champion_val_recall (which gets reassigned on promotion) so every
    # candidate's per-case delta can always be compared against the ORIGINAL BLS baseline, not
    # whatever the current champion happens to be -- diagnostic only, never affects promotion.
    # Deliberately computed BEFORE any champion-resume below, and never touched by it.
    baseline_val_recall = champion_val_recall
    champion_source = BASELINE_SOURCE_DESCRIPTION
    champion_candidate_id: int | None = None

    resumed = None if fresh_start else store.get_resumable_champion(manifest_hash, seed, funnel_config_hash)
    if resumed is not None:
        _log(
            f"Resuming champion from a prior invocation: candidate {resumed['candidate_id']} "
            f"(recall_score={resumed['recall_score']:.3f})"
        )
        champion_source = resumed["source_code"] or champion_source
        champion_candidate_id = resumed["candidate_id"]
        if resumed["recall_score"] is not None:
            champion_score = resumed["recall_score"]
        if resumed["dev_score"] is not None:
            champion_dev_score = resumed["dev_score"]
        if resumed["val_raw_rows"] is not None:
            champion_val_rows = resumed["val_raw_rows"]
            champion_val_recall = recall_by_case(pd.DataFrame(champion_val_rows)).to_dict(orient="records")

    history = [GenerationRecord(0, champion_candidate_id, champion_score, champion_candidate_id is not None, 0)]
    store.insert_generation(
        run_id, 0, champion_candidate_id, champion_score, false_positive_rate(champion_val_rows),
        champion_candidate_id is not None, 0, champion_val_rows, champion_dev_score,
    )
    stop_reason: str | None = None

    for gen in range(1, generations + 1):
        _log(f"Generation {gen}/{generations} starting (champion recall_score={champion_score:.3f}) ...")
        gen_start = time_module.perf_counter()
        explore = gen % explore_every == 0

        with ThreadPoolExecutor(max_workers=max(1, budgets.max_concurrent_candidates)) as executor:
            futures = [
                executor.submit(
                    _evaluate_one_candidate,
                    gen, explore, champion_source, champion_val_recall, champion_score, champion_dev_score,
                    champion_candidate_id, manifest, cache_dir, seed, llm_provider, store, tracker, budgets,
                    funnel_config, pricing, baseline_val_recall, _log,
                    seen_source_hashes, seen_source_hashes_lock, run_id, star_cache,
                )
                for _ in range(population)
            ]
            results = [f.result() for f in as_completed(futures)]

        candidates_tried = sum(1 for r in results if r.candidate_id is not None)
        gen_stop_reasons = [r.stop_reason for r in results if r.stop_reason]
        if gen_stop_reasons:
            stop_reason = gen_stop_reasons[0]

        gen_best_candidate_id: int | None = None
        gen_best_score: float | None = None
        gen_best_source: str | None = None
        gen_best_val_recall: list[dict] | None = None
        gen_best_dev_score: float | None = None
        gen_best_stage3_raw_rows: list[dict] | None = None
        for r in results:
            if r.passed and r.recall_score is not None:
                if gen_best_score is None or r.recall_score > gen_best_score:
                    gen_best_score = r.recall_score
                    gen_best_candidate_id = r.candidate_id
                    gen_best_source = r.source_code
                    gen_best_val_recall = r.stage3_records or []
                    gen_best_dev_score = r.dev_score
                    gen_best_stage3_raw_rows = r.stage3_raw_rows

        promoted = False
        margin_required = funnel_config.min_champion_margin
        champion_score_before = champion_score
        if gen_best_score is not None and (gen_best_score - champion_score) >= margin_required:
            sig = paired_significance_test(champion_val_rows, gen_best_stage3_raw_rows or [])
            if sig.significant:
                champion_score = gen_best_score
                champion_candidate_id = gen_best_candidate_id
                champion_source = gen_best_source or champion_source
                champion_val_recall = gen_best_val_recall or champion_val_recall
                champion_val_rows = gen_best_stage3_raw_rows or champion_val_rows
                if gen_best_dev_score is not None:
                    champion_dev_score = gen_best_dev_score
                promoted = True
            else:
                _log(
                    f"  margin met (+{gen_best_score - champion_score:.4f}) but not statistically "
                    f"significant (p={sig.p_value:.3f}, n_discordant={sig.n_discordant}) -- not promoting"
                )
            store.insert_promotion_attempt(
                run_id, gen, gen_best_candidate_id, champion_candidate_id, gen_best_score, champion_score_before,
                gen_best_score - champion_score_before, margin_required, True, sig.significant, sig.p_value,
                sig.n_discordant, promoted,
            )
        elif gen_best_score is not None:
            # Margin itself wasn't met -- record this too, so "near-miss" data is genuinely
            # complete rather than only covering significance-test near-misses.
            store.insert_promotion_attempt(
                run_id, gen, gen_best_candidate_id, champion_candidate_id, gen_best_score, champion_score_before,
                gen_best_score - champion_score_before, margin_required, False, None, None, None, False,
            )

        history.append(GenerationRecord(gen, champion_candidate_id, champion_score, promoted, candidates_tried))
        store.insert_generation(
            run_id, gen, champion_candidate_id, champion_score, false_positive_rate(champion_val_rows),
            promoted, candidates_tried, champion_val_rows if promoted else None, champion_dev_score,
        )

        elapsed_minutes = (time_module.perf_counter() - gen_start) / 60.0
        gen_violation = tracker.check_after_generation(elapsed_minutes)
        if gen_violation:
            stop_reason = gen_violation.reason

        if stop_reason:
            _log(f"Stopping: {stop_reason}")
            break

    total_cost_usd = store.total_cost_usd()
    total_llm_calls = store.total_llm_calls()
    store.finish_run(
        run_id, datetime.now().isoformat(), len(history) - 1, total_cost_usd, total_llm_calls, stop_reason, champion_score
    )

    return EvolutionSummary(
        generations_run=len(history) - 1,
        champion_history=history,
        total_cost_usd=total_cost_usd,
        total_llm_calls=total_llm_calls,
        stop_reason=stop_reason,
        final_champion_source=champion_source,
        final_champion_recall_score=champion_score,
    )

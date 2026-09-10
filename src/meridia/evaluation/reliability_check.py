"""Phase 4.3 (docs/ROADMAP.md): a held-out, never-shown-to-the-LLM reliability check.

Runs the champion (and, paired in the same report, the trusted BLS baseline) against
`reliability_transforms.py`'s fixed DR25-style battery of inverted/scrambled REAL (non-injected)
VALIDATION-split light curves, and reports false-alarm behavior against a threshold derived from
this check's OWN local control distribution -- never the archive's possibly-stale stored
threshold (see `_threshold_and_far`'s docstring for why). Scored only at milestones (end of an
`evolve` run, or on demand via `meridia reliability-check`), never per-generation, and its output
is NEVER fed back into the archive digest or any prompt-facing content -- see
`evolution/store.py`'s `reliability_checks` table docstring and `evolution/archive.py`'s
`ArchiveEntry`/`get_active_archive` warnings for the enforced isolation.

Design deviations from the roadmap's original one-line sketch (adversarial plan review, see
docs/ROADMAP.md's Phase 4.3 entry for the full rationale):

1. Threshold self-consistency: never reuses `archive.py::ArchiveEntry.threshold` (can be stale, or
   belong to a different candidate's source under `novelty_mode="grid"` representative
   replacement) -- instead derives a threshold from THIS check's own `scrambled_scr1/2/3`
   real-noise realizations via `fitness.py::matched_fpr_threshold`, at the live `q`.
2. `_PreparedStarCache` reuse (not raw `download_light_curve`/`clean_light_curve`): this check runs
   AFTER `store.finish_run`, so a hung MAST fetch here would hang the CLI indefinitely with no
   "still running" signal otherwise -- `_PreparedStarCache._PREPARE_TIMEOUT_SECONDS` bounds it.
3. VALIDATION-split only (not DEV+VALIDATION): matches the split stage3 itself thresholds against,
   and roughly halves cost.
4. No dedup guard: the automatic loop-completion call site runs exactly once per `run_id` by
   construction (a finished run is structurally unresumable -- see
   `store.py::get_last_completed_generation`'s `finished_at IS NULL` filter), and the manual CLI
   command is explicitly meant to be freely re-runnable -- see `cli/main.py`'s `reliability-check`
   command.

Phase 5.5-B (docs/ROADMAP.md) reuses this module's machinery for a second purpose: a cheap
pre-promotion sanity gate, invoked SYNCHRONOUSLY inside `evolution/loop.py`'s promotion block
(between the racing-near-tie veto and promotion finalization), not only at end-of-run/milestone as
points 1-4 above assume. Three additive, default-preserving parameters support this:

- `champion_override` (a `VerifiedChampion`): used verbatim in place of `resolve_verified_champion`'s
  lookup. The promotion gate needs to score a Holm-accepted CHALLENGER, which the archive/store has
  no record of ever being promoted -- `resolve_verified_champion` would not find it.
- `include_baseline=False`: skips the paired BLS-baseline pass entirely (both the per-star BLS
  `detect()` calls and the final `_run_battery_for_source("bls_baseline", ...)` call). The
  promotion gate's pass/fail criterion never reads `bls_baseline`, so scoring it is pure waste in
  the promotion hot path; the end-of-run/CLI call paths keep `include_baseline=True` (default) so
  their existing paired-baseline report is unchanged.
- `max_stars`: deterministically subsamples the VALIDATION split down to this many stars (seeded by
  `seed`, stable across calls) instead of scoring the full split. See
  `evaluation/promotion_gate.py::check_promotion_candidate` for how the gate uses all three; the
  full 6-variant-battery/full-VALIDATION-split cost budgeted for `reliability_check_max_seconds`
  intentionally does NOT need to be paid on every promotion.
"""

from __future__ import annotations

import hashlib
import time as time_module
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from meridia.data.dataset_manifest import DatasetManifest, DatasetStarEntry
from meridia.data.splits import SplitName
from meridia.detectors.baseline.bls import BLSDetector
from meridia.evaluation.reliability_transforms import (
    BATTERY_LABELS,
    dr25_style_realizations,
)
from meridia.evolution.archive import Archive, SelectionConfig
from meridia.evolution.fitness import matched_fpr_threshold
from meridia.evolution.funnel import _PreparedStarCache
from meridia.evolution.store import EvolutionStore, VerifiedChampion, resolve_verified_champion
from meridia.sandbox.runner import run_candidate_in_sandbox
from meridia.sandbox.validate import validate_candidate_source

# The realizations `_threshold_and_far` treats as this check's own local real-noise control
# sample -- see module docstring point 1.
_SCR_LABELS = ("scrambled_scr1", "scrambled_scr2", "scrambled_scr3")
# The realizations actually reported as false-alarm-rate axes (the genuinely new information this
# check exists to surface -- see docs/ROADMAP.md's Phase 4.3 entry).
_REPORTED_FAR_LABELS = ("inverted", "inverted_scrambled")


def _hash64(*parts) -> int:
    """Same deterministic RNG-seed derivation as `evolution/archive.py::_hash64`/
    `evolution/funnel.py::_hash64` -- duplicated here rather than imported, matching those two
    modules' own established convention of not taking a cross-layer dependency just for this one
    helper."""
    return int.from_bytes(hashlib.sha256(repr(parts).encode("utf-8")).digest()[:8], "big")


@dataclass
class ReliabilitySourceResult:
    """One battery pass's summary, for one source (the champion, or the paired BLS baseline)."""

    label: str  # "champion" | "bls_baseline"
    candidate_id: int | None
    n_stars_scored: int
    threshold: float | None  # this source's own scr1/2/3-derived matched-FPR threshold
    # Sanity-check axis: expected to land near `q` by construction (the threshold IS a quantile of
    # this same distribution) -- reported explicitly so a wildly-off number flags a bug, not
    # buried as an unstated assumption.
    scr_variant_far: float | None
    identity_far: float | None
    inverted_far: float | None
    inverted_scrambled_far: float | None
    # Raw per-(tic_id, variant) top_score rows, for storage/debugging -- {variant: [score, ...]}.
    variant_scores: dict[str, list[float | None]] = field(default_factory=dict)


@dataclass
class ReliabilityCheckReport:
    scope_key: str
    q: float
    champion_is_baseline: bool
    n_stars_total: int
    n_stars_evaluated: int
    budget_exhausted: bool
    champion: ReliabilitySourceResult | None
    bls_baseline: ReliabilitySourceResult | None
    errors: list[str] = field(default_factory=list)


def _top_score(detection_result) -> float | None:
    if detection_result is None or not detection_result.candidates:
        return None
    return float(detection_result.candidates[0].score)


def _far(scores: list[float | None], threshold: float) -> float | None:
    """Fraction of `scores` strictly clearing `threshold` -- the false-alarm rate on this
    realization. `None` (no candidate returned) never counts as a false alarm. `None` overall when
    `scores` is empty (nothing evaluated, rather than a misleading 0.0).

    Strict `>`, not `>=` (fixed alongside Phase 5.5-A2's `fitness.py::_row_recovered` change,
    2026-09-09): `threshold` comes from `matched_fpr_threshold`, which as of 5.5-A2 is defined as
    the smallest observed control score with `mean(s > threshold) <= q` -- that bound only holds
    under a strict comparison. Comparing with `>=` here would silently reintroduce the exact
    tied-mass tautology 5.5-A2 fixed in `fitness.py`, specifically for this check: a candidate whose
    real-noise scores are all tied at one value (the failure mode that produced candidate 245's
    100% FAR) would again report FAR 1.0 here even though `fitness()` now correctly reports 0.0 for
    the same score distribution."""
    if not scores:
        return None
    alarms = sum(1 for s in scores if s is not None and s > threshold)
    return alarms / len(scores)


def _threshold_and_fars(
    variant_scores: dict[str, list[float | None]], q: float
) -> tuple[float | None, dict[str, float | None]]:
    """REQUIRED FIX 1 (adversarial review): derive a threshold self-consistent with THIS check's
    own battery, rather than trusting `archive.py::ArchiveEntry.threshold` (can be stale, or
    belong to a different candidate's source under grid-mode representative replacement -- see
    module docstring). `scrambled_scr1/2/3`'s real-noise scores are treated as this source's own
    local control-score distribution and fed straight into `fitness.py::matched_fpr_threshold`
    (the exact same quantile math the live per-generation F(q) threshold uses), shaped as
    synthetic `{"case": "control", "top_score": ...}` rows -- that function only ever reads
    `row["case"] == "control"` and `row["top_score"]`, so this reuse is exact, not approximate."""
    scr_scores = [s for label in _SCR_LABELS for s in variant_scores.get(label, [])]
    control_rows = [{"case": "control", "top_score": s} for s in scr_scores]
    threshold = matched_fpr_threshold(control_rows, q)
    if threshold is None:
        return None, {}
    fars = {"scr_variant_far": _far(scr_scores, threshold)}
    for label in ("identity", *_REPORTED_FAR_LABELS):
        fars[label] = _far(variant_scores.get(label, []), threshold)
    return threshold, fars


def _run_battery_for_source(
    label: str,
    candidate_id: int | None,
    star_battery_scores: list[tuple[str, dict[str, float | None]]],
    q: float,
) -> ReliabilitySourceResult:
    variant_scores: dict[str, list[float | None]] = {v: [] for v in BATTERY_LABELS}
    for _tic_id, scores in star_battery_scores:
        for variant, score in scores.items():
            variant_scores[variant].append(score)

    threshold, fars = _threshold_and_fars(variant_scores, q)
    return ReliabilitySourceResult(
        label=label,
        candidate_id=candidate_id,
        n_stars_scored=len(star_battery_scores),
        threshold=threshold,
        scr_variant_far=fars.get("scr_variant_far"),
        identity_far=fars.get("identity"),
        inverted_far=fars.get("inverted"),
        inverted_scrambled_far=fars.get("inverted_scrambled"),
        variant_scores=variant_scores,
    )


def _subsample_stars(
    stars: list[DatasetStarEntry], max_stars: int | None, seed: int
) -> list[DatasetStarEntry]:
    """Deterministic subsample for Phase 5.5-B's cheap promotion-gate mode: stable across calls
    for the same `(stars, max_stars, seed)` (sorted by `tic_id` first so the input order never
    matters), never used when `max_stars` is `None` or already covers the whole split -- the
    end-of-run/CLI call paths never pass `max_stars`, so they are byte-for-byte unaffected. Uses
    this codebase's established domain-separated seeding convention
    (`_hash64(seed, "<purpose>")` feeding `np.random.default_rng`) rather than a bare
    `random.Random(seed)`, matching `funnel.py::real_far_stars`'s identical "draw K stars
    deterministically" pattern -- keeps this file consistent with the rest of the codebase even
    though the two RNG implementations don't share state either way."""
    if max_stars is None or max_stars >= len(stars):
        return stars
    ordered = sorted(stars, key=lambda entry: entry.tic_id)
    rng = np.random.default_rng(_hash64(seed, "promotion_gate_stars"))
    chosen = rng.choice(len(ordered), size=max_stars, replace=False)
    return [ordered[int(i)] for i in sorted(chosen)]


def run_reliability_check(
    store: EvolutionStore,
    scope_key: str,
    selection_config: SelectionConfig,
    manifest: DatasetManifest,
    cache_dir: Path,
    seed: int,
    q: float,
    per_star_timeout_seconds: float,
    max_wall_clock_seconds: float,
    star_cache: _PreparedStarCache | None = None,
    workers: int = 1,
    champion_override: VerifiedChampion | None = None,
    include_baseline: bool = True,
    max_stars: int | None = None,
) -> ReliabilityCheckReport | None:
    """Full orchestration: resolve the champion via the promotion-gate-verified rule
    (`evolution/store.py::resolve_verified_champion`, built on `get_resumable_champion` -- see
    Phase 5.5-A3, docs/ROADMAP.md), per REQUIRED FIX -- never the loop's own
    `champion_candidate_id`/`champion_source` locals, so the automatic loop-completion call site
    and the manual CLI command always agree on "the champion". This intentionally DIVERGED from
    `evaluation/holdout.py::select_entrant` as of 5.5-A3: that entry point still resolves via
    `Archive(...).best()` (fitness-argmax over `store.get_active_archive(scope_key)`, ignoring
    promotion-gate outcome) because it's `docs/ENDPOINT.md`'s preregistered rule for the sealed
    holdout comparison -- this check has no such preregistration constraint and existed
    specifically to catch a promotion-gate-rejected candidate still being treated as "the
    champion" elsewhere, so it must not reuse that same resolution. The "always agree with each
    other" requirement is about this function's own two callers, not about agreeing with
    `select_entrant`. Run it and the trusted BLS baseline through the identical DR25-style
    battery on VALIDATION stars, and
    report both in one paired result. Returns `None` if the archive has no sampleable entries at
    all (nothing has ever been seeded into this scope) -- distinct from the champion still being
    the baseline itself, which is reported normally (`champion_is_baseline=True`, `champion` and
    `bls_baseline` carry the same numbers by construction).

    Untrusted champion source is sandboxed (`run_candidate_in_sandbox`, static-validated first);
    the trusted BLS baseline runs in-process directly, matching `evolution/loop.py`'s existing
    trusted-vs-untrusted split. `star_cache` should be a fresh or shared `_PreparedStarCache` --
    REQUIRED FIX 2: every star preparation goes through it (never raw
    `download_light_curve`/`clean_light_curve`), so a hung MAST fetch is bounded by
    `_PreparedStarCache._PREPARE_TIMEOUT_SECONDS` instead of hanging this call (and therefore the
    CLI, or a completing `evolve` run) indefinitely.

    Cost control: VALIDATION-split stars only, plus `max_wall_clock_seconds` -- an explicit
    overall stage budget (checked between stars, mirroring `funnel.py::_run_stage`'s
    `remaining_budget_seconds` pattern) so a slow pass stops early (reporting partial results,
    `budget_exhausted=True`) rather than hanging finalization indefinitely even with the
    per-star watchdog in place.

    `workers`: each VALIDATION star's full battery pass (BLS baseline + champion, both over all 6
    `dr25_style_realizations` variants) is independent of every other star's, so passes are
    dispatched to this many worker threads at once -- same submit/`as_completed`-style fan-out
    `funnel.py::_run_stage` already uses for its own per-item concurrency, adapted here to
    per-star granularity since this check evaluates ONE fixed champion source across many stars
    (the `CandidateWorkerPool`/`_InlineSandboxPool` per-(star,case,seed) item contract doesn't fit
    this check's simpler realization-battery shape). Defaults to 1 (fully sequential, the
    pre-existing behavior) -- callers pass `budgets.max_concurrent_evaluations_per_candidate`,
    the same dial `funnel.py`/`holdout.py` already use for "one source, many items, sandboxed"
    concurrency. `max_wall_clock_seconds` is still enforced across the WHOLE batch: once
    exceeded, no NEW star is dispatched, but stars already claimed by a worker thread run to
    completion -- bounded overshoot of at most `workers` stars, matching `_run_stage`'s own
    accepted bound for the same reason (an in-flight sandboxed subprocess can't be preempted
    mid-evaluation).

    `champion_override`, when given, is used verbatim in place of `resolve_verified_champion`'s
    lookup -- used by Phase 5.5-B's pre-promotion gate to check a Holm-accepted CHALLENGER (not
    yet the champion) without the archive/store containing any evidence it was ever promoted.
    Callers passing this should always set `champion.is_baseline=False`; the baseline-degrade path
    just below (missing/invalid source) still applies unchanged regardless of how `champion` was
    obtained. `include_baseline=False` skips the paired BLS-baseline pass entirely (see module
    docstring); `max_stars` deterministically subsamples the VALIDATION split via
    `_subsample_stars` instead of scoring it in full."""
    archive = Archive(store, scope_key, universe=[], config=selection_config, run_seed=seed)
    if champion_override is None and not archive.sampleable():
        return None
    champion = (
        champion_override
        if champion_override is not None
        else resolve_verified_champion(store, scope_key, seed)
    )
    champion_is_baseline = champion.is_baseline
    champion_candidate_id = champion.candidate_id
    champion_source = champion.source_code

    errors: list[str] = []
    if not champion_is_baseline:
        if not champion_source:
            errors.append("champion archive entry has no source_code -- skipping champion battery")
            champion_is_baseline = True  # degrade to baseline-only reporting, not a crash
            # These two locals are what `_run_battery_for_source`/`persist_reliability_check`/
            # `format_reliability_report` actually read as "the champion" -- leaving
            # `champion_candidate_id` pointing at the real (non-baseline) candidate here would
            # persist/print a row that claims candidate N's numbers when they are really just the
            # BLS baseline's (see store.py's `reliability_checks` table docstring: NULL
            # champion_candidate_id means "still the baseline itself at check time"). Null both
            # out together so the degrade is honest end-to-end.
            champion_candidate_id = None
            champion_source = None
        else:
            violations = validate_candidate_source(champion_source)
            if violations:
                errors.append(f"champion source failed static validation: {'; '.join(violations)}")
                champion_is_baseline = True
                champion_candidate_id = None
                champion_source = None

    stars = _subsample_stars(manifest.stars_in_split(SplitName.VALIDATION), max_stars, seed)
    cache = star_cache if star_cache is not None else _PreparedStarCache()
    sandbox_tmp_root = Path(cache_dir) / "sandbox_tmp" if cache_dir is not None else None
    bls_detector = BLSDetector()

    champion_scores: list[tuple[str, dict[str, float | None]]] = []
    bls_scores: list[tuple[str, dict[str, float | None]]] = []
    budget_exhausted = False
    start = time_module.perf_counter()

    def _process_star(
        entry,
    ) -> tuple[
        str, bool, dict[str, float | None] | None, dict[str, float | None] | None, list[str]
    ]:
        """One star's full battery pass (BLS baseline, unless `include_baseline=False`, and the
        champion unless `champion_is_baseline`), run entirely on whichever worker thread claims
        it. Returns `(tic_id, prepared_ok, bls_star_scores, champ_star_scores, star_errors)`.
        `prepared_ok=False` means star preparation itself failed (an infra failure, not a detector
        failure) -- the star contributes nothing to either score list. `bls_star_scores` is `None`
        when `prepared_ok` and `include_baseline=False` and `champion_is_baseline` is also False
        (baseline genuinely not needed and not computed); it is ALWAYS computed, regardless of
        `include_baseline`, when `champion_is_baseline` is True, since that's the only source of
        scores in the degenerate/no-candidate-source case."""
        star_errors: list[str] = []
        try:
            time_arr, flux_arr, flux_err, _base_params, _noise = cache.get_or_prepare(
                entry, cache_dir, seed
            )
        except Exception as exc:  # noqa: BLE001 -- an infra failure on one star must not abort the check
            star_errors.append(f"{entry.tic_id}: star preparation failed: {exc}")
            return entry.tic_id, False, None, None, star_errors

        realizations = dr25_style_realizations(time_arr, flux_arr, entry.tic_id, seed)

        bls_star_scores: dict[str, float | None] | None = None
        if include_baseline or champion_is_baseline:
            bls_star_scores = {}
            for variant, variant_flux in realizations.items():
                try:
                    result = bls_detector.detect(time_arr, variant_flux, flux_err)
                    bls_star_scores[variant] = _top_score(result)
                except Exception as exc:  # noqa: BLE001 -- one variant's failure must not sink the star
                    star_errors.append(
                        f"{entry.tic_id}/{variant}: BLS baseline detect failed: {exc}"
                    )
                    bls_star_scores[variant] = None

        if champion_is_baseline:
            # `bls_star_scores` is guaranteed non-None here (the `if` above always computes it
            # when `champion_is_baseline`), and stands in as the champion's own scores too.
            return entry.tic_id, True, bls_star_scores, dict(bls_star_scores), star_errors

        champ_star_scores: dict[str, float | None] = {}
        for variant, variant_flux in realizations.items():
            sandbox_result = run_candidate_in_sandbox(
                champion_source,
                time_arr,
                variant_flux,
                flux_err,
                per_star_timeout_seconds,
                tmp_dir_root=sandbox_tmp_root,
            )
            if sandbox_result.error is not None:
                star_errors.append(
                    f"{entry.tic_id}/{variant}: champion sandbox error: {sandbox_result.error}"
                )
                champ_star_scores[variant] = None
            else:
                champ_star_scores[variant] = _top_score(sandbox_result.detection_result)
        return entry.tic_id, True, bls_star_scores, champ_star_scores, star_errors

    # REQUIRED FIX (adversarial code review): dispatch each star's battery pass to `workers`
    # worker threads instead of one subprocess spawn at a time on this single thread -- see this
    # function's own docstring, "`workers`" paragraph, for the concurrency/budget rationale.
    star_iter = iter(stars)

    def _try_submit(executor: ThreadPoolExecutor):
        nonlocal budget_exhausted
        if time_module.perf_counter() - start > max_wall_clock_seconds:
            budget_exhausted = True
            return None
        try:
            entry = next(star_iter)
        except StopIteration:
            return None
        return executor.submit(_process_star, entry)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        in_flight: set = set()
        for _ in range(max(1, workers)):
            future = _try_submit(executor)
            if future is not None:
                in_flight.add(future)

        while in_flight:
            done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                tic_id, prepared_ok, bls_star_scores, champ_star_scores, star_errors = (
                    future.result()
                )
                errors.extend(star_errors)
                if prepared_ok:
                    if bls_star_scores is not None:
                        bls_scores.append((tic_id, bls_star_scores))
                    champion_scores.append((tic_id, champ_star_scores))
                next_future = _try_submit(executor)
                if next_future is not None:
                    in_flight.add(next_future)

    champion_result = _run_battery_for_source("champion", champion_candidate_id, champion_scores, q)
    # `bls_result` is None when `include_baseline=False` and the champion wasn't degraded to
    # baseline-only reporting (i.e. `bls_scores` was never populated) -- callers must treat a None
    # `bls_baseline` as "not scored", never as "baseline scored zero-star".
    bls_result = (
        _run_battery_for_source("bls_baseline", None, bls_scores, q) if bls_scores else None
    )

    return ReliabilityCheckReport(
        scope_key=scope_key,
        q=q,
        champion_is_baseline=champion_is_baseline,
        n_stars_total=len(stars),
        n_stars_evaluated=len(champion_scores),
        budget_exhausted=budget_exhausted,
        champion=champion_result,
        bls_baseline=bls_result,
        errors=errors,
    )


def persist_reliability_check(
    store: EvolutionStore, run_id: str | None, report: ReliabilityCheckReport
) -> int:
    """Insert one `reliability_checks` row from `report`. NEVER joined by anything prompt-facing
    -- see `store.py`'s `reliability_checks` table docstring."""
    return store.insert_reliability_check(
        run_id=run_id,
        scope_key=report.scope_key,
        q=report.q,
        champion_candidate_id=report.champion.candidate_id if report.champion else None,
        champion_is_baseline=report.champion_is_baseline,
        n_stars_total=report.n_stars_total,
        n_stars_evaluated=report.n_stars_evaluated,
        budget_exhausted=report.budget_exhausted,
        champion_threshold=report.champion.threshold if report.champion else None,
        champion_scr_variant_far=report.champion.scr_variant_far if report.champion else None,
        champion_identity_far=report.champion.identity_far if report.champion else None,
        champion_inverted_far=report.champion.inverted_far if report.champion else None,
        champion_inverted_scrambled_far=(
            report.champion.inverted_scrambled_far if report.champion else None
        ),
        bls_threshold=report.bls_baseline.threshold if report.bls_baseline else None,
        bls_scr_variant_far=report.bls_baseline.scr_variant_far if report.bls_baseline else None,
        bls_identity_far=report.bls_baseline.identity_far if report.bls_baseline else None,
        bls_inverted_far=report.bls_baseline.inverted_far if report.bls_baseline else None,
        bls_inverted_scrambled_far=(
            report.bls_baseline.inverted_scrambled_far if report.bls_baseline else None
        ),
        errors=report.errors,
    )


def format_reliability_report(report: ReliabilityCheckReport) -> str:
    """Human-readable summary for CLI/log output -- includes the `scr_variant_far ~= q` sanity
    line REQUIRED FIX 3 calls for."""
    lines = [
        f"Reliability check (scope {report.scope_key}, q={report.q}): "
        f"{report.n_stars_evaluated}/{report.n_stars_total} VALIDATION stars evaluated"
        + (" (budget exhausted, partial)" if report.budget_exhausted else ""),
    ]
    for result in (report.champion, report.bls_baseline):
        if result is None:
            continue
        if result.threshold is None:
            lines.append(f"  {result.label}: no threshold (no control rows) -- skipped")
            continue
        lines.append(
            f"  {result.label} (candidate_id={result.candidate_id}, tau={result.threshold:.4g}): "
            f"scr_variant_far={result.scr_variant_far:.3f} (expected ~= q={report.q}) | "
            f"inverted_far={result.inverted_far:.3f} | "
            f"inverted_scrambled_far={result.inverted_scrambled_far:.3f}"
        )
    if report.errors:
        lines.append(f"  {len(report.errors)} non-fatal error(s), see stored report for detail")
    return "\n".join(lines)

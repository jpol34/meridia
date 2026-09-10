from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from concurrent.futures import as_completed
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, Field

from meridia.data.dataset_manifest import DatasetManifest, DatasetStarEntry
from meridia.data.download import DownloadError, download_light_curve
from meridia.data.splits import SplitName
from meridia.evaluation.baseline_benchmark import recall_by_case
from meridia.evaluation.benchmark import (
    DEFAULT_CASES,
    REAL_FAR_CASE,
    BenchmarkCase,
    CaseKind,
)
from meridia.evaluation.controls import (
    control_realization_seeds,
    real_far_realization_seeds,
    scramble_control_flux,
)
from meridia.evaluation.recovery import RecoveryStatus, classify_recovery
from meridia.evaluation.reliability_transforms import real_far_realizations
from meridia.evolution.property_checks import (
    PropertyCheckConfig,
    PropertyViolation,
    check_constant_score,
    check_determinism,
    check_time_shift,
    format_property_violations,
)
from meridia.evolution.timeout_scaling import TimeoutScalingConfig, make_timeout_resolver
from meridia.injection.inject import inject_transit
from meridia.injection.sampling import (
    _transit_duration_days,
    impact_parameter_from_inclination,
    sample_base_params,
)
from meridia.preprocessing.clean import clean_light_curve
from meridia.sandbox.pool import CandidateWorkerPool, _InlineSandboxPool
from meridia.sandbox.runner import (
    run_candidate_in_sandbox,  # noqa: F401 -- re-exported; tests monkeypatch this module-level name
)
from meridia.sandbox.validate import validate_candidate_source

# Phase 5.5-A (docs/ROADMAP.md): `DetectionResult.metadata` is a detector-computed diagnostic dict
# (e.g. a `fallback` flag some detectors set when they silently degrade to a default/backup code
# path) that was correctly transported across the sandbox boundary
# (`sandbox/worker.py`->`sandbox/runner.py`->`sandbox/pool.py`->`SandboxResult.detection_result.
# metadata`) but then silently dropped here -- this stage's row dicts never read `.metadata` at
# all, so nothing downstream (fitness, prompt context) could ever see it, even though it's exactly
# the kind of diagnostic that would have made a real bug (a detector quietly falling back) visible
# immediately instead of just looking like an unexplained bad score.
#
# `sandbox/worker.py::_sanitize_metadata` already caps the RAW metadata at 2048 bytes and to
# bool/int/float/str values before it ever leaves the sandbox -- this is a SECOND, smaller cap
# applied here, specifically because this dict is about to be embedded in an LLM prompt
# (`llm/prompts.py::build_program_block`), not just stored: prompt tokens cost real money per
# candidate per generation, so a per-row budget well under the sandbox's own cap keeps a single
# chatty candidate's diagnostics from crowding out everything else in the program block. Mirrors
# `failure_artifacts.py`'s "hard cap + truncation flag" shape (its `stderr_tail`/`_cap_error`)
# rather than silently dropping keys past the budget.
_MAX_ROW_METADATA_BYTES = 300


def _capped_row_metadata(metadata: dict | None) -> dict | None:
    """`None` for an empty/missing dict (the common case -- keeps row dicts flat when a detector
    sets no metadata at all, same convention as `crashed`/other optional row keys in this module).
    Otherwise the metadata dict, dropped entirely (not partially truncated key-by-key, which could
    leave a misleadingly-partial value) if its JSON encoding exceeds `_MAX_ROW_METADATA_BYTES`."""
    if not metadata:
        return None
    encoded = json.dumps(metadata, sort_keys=True)
    if len(encoded.encode("utf-8")) > _MAX_ROW_METADATA_BYTES:
        return {"_truncated": True, "_original_keys": sorted(metadata.keys())}
    return metadata


def _hash64(*parts) -> int:
    """First 8 bytes of sha256 over the repr of the parts -- the same deterministic RNG-seed
    derivation `evolution/archive.py::_hash64` uses for parent sampling and digest subsampling.
    Duplicated rather than imported to keep `funnel` free of an `archive` dependency (funnel is
    the lower layer); `tests/test_funnel.py` pins the two to the same value."""
    return int.from_bytes(hashlib.sha256(repr(parts).encode("utf-8")).digest()[:8], "big")


def real_far_stars(manifest: DatasetManifest, run_seed: int, k: int) -> list[DatasetStarEntry]:
    """The K DEV-split stars Phase 5.5-F's real-noise false-alarm axis is measured on.

    DEV, not VALIDATION, on purpose: the whole point of this axis is GENERALIZATION pressure.
    stage3's `control` case is already real, never-injected VALIDATION flux, and
    `matched_fpr_threshold` already derives `tau` from it -- so a candidate that scores real noise
    highly already loses recall through its own inflated threshold. What nothing checked before
    is whether that in-sample-fitted `tau` still HOLDS on real noise the candidate was never
    thresholded against. That mirrors `evaluation/reliability_check.py`'s own distinction between
    its in-sample `scr_variant_far` ("a sanity axis") and its held-out `inverted_far` /
    `inverted_scrambled_far` ("the genuinely new information").

    Returns a deterministic draw that is a PURE FUNCTION of `(run_seed, manifest)` and nothing
    else -- no wall clock, no generation counter, no candidate identity. That is load-bearing in
    three separate places: `--resume` must reconstruct the identical star list or its stored rows
    stop matching the work items; separate worker processes must agree on it; and the set must be
    FIXED for the whole run, because `far_penalty` is compared across archive entries from
    different generations and a rotating star list would make those numbers incomparable.

    The candidate list is sorted by tic_id before drawing, so the result depends only on WHICH
    stars are in the DEV split, never on their order in the manifest file."""
    dev = sorted(manifest.stars_in_split(SplitName.DEV), key=lambda e: e.tic_id)
    if k >= len(dev):
        return dev
    rng = np.random.default_rng(_hash64(run_seed, "real_far"))
    chosen = rng.choice(len(dev), size=k, replace=False)
    # Re-sorted so the returned order is the manifest's tic_id order, not the draw order.
    return [dev[int(i)] for i in sorted(chosen)]


def _seeds_for_case(
    case: BenchmarkCase,
    stage_seeds: tuple[int, ...],
    control_seeds: tuple[int, ...] | None,
    seed: int,
) -> tuple[int, ...]:
    """Which realization seeds a case is evaluated under -- an exhaustive three-way dispatch on
    `case.kind` (Phase 5.5-F), replacing the old two-way `case.rp_rs is None` test.

    INJECTED -> the stage's injection seeds. CONTROL -> the control-realization seeds when the
    caller supplied them, else the stage seeds (pre-existing behavior, unchanged). REAL_FAR ->
    its own fixed pair from `real_far_realization_seeds`, which is deliberately independent of
    both of the others."""
    if case.kind is CaseKind.REAL_FAR:
        return real_far_realization_seeds(seed)
    if case.kind is CaseKind.CONTROL:
        return control_seeds if control_seeds is not None else stage_seeds
    return stage_seeds


def _estimate_star_noise_ppm(flux: np.ndarray) -> float | None:
    """Robust photometric noise-floor estimate for a cleaned (normalized-to-~1.0), NOT-yet
    injected flux array, in parts-per-million -- Phase 2.4 (B3)'s SNR-plumbing prerequisite
    (docs/phase2_plan.md's corrected B3 analysis): a graded difficulty/SNR axis for a future
    isotonic completeness-curve fitness aggregation needs a per-star noise scale, which nothing
    in this codebase computed before this PR (confirmed via full-file grep -- genuinely new,
    unlike inclination_deg/a_rs/duration_days below, which were already computed and just not
    threaded through).

    Uses the median absolute deviation (MAD), scaled by the standard 1.4826 factor to a
    Gaussian-equivalent sigma, rather than a raw standard deviation -- MAD is robust to the
    occasional un-cleaned outlier/systematic a raw std would inflate. Computed on the RAW cleaned
    flux (before any transit injection/control-scrambling), so it reflects this star's intrinsic
    photometric noise floor, not a property of any one injected case. Returns None for a
    degenerate (empty or entirely non-finite) flux array rather than raising -- a missing noise
    estimate should degrade gracefully (star_noise_ppm stays NULL downstream), not crash a whole
    candidate evaluation over a display/future-feature field."""
    finite = flux[np.isfinite(flux)]
    if finite.size == 0:
        return None
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    return mad * 1.4826 * 1e6


@dataclass
class CaseFluxResult:
    """Return type of `_PreparedStarCache.get_or_prepare_case_flux`. Beyond the flux array a
    candidate is actually scored against, carries the injected orbital geometry
    (inclination_deg/a_rs/duration_days) behind it -- previously computed and discarded once
    `case_flux` was produced. `meridia serve`'s live particle-viewer PoC needs these to
    animate the actual star+planet orbit for a clicked evaluation, not just its period/radius
    ratio. All three (plus true_period_days) are None for control (non-injected) cases.

    `star_noise_ppm` (Phase 2.4 / B3 prerequisite): the STAR's photometric noise floor
    (`_estimate_star_noise_ppm`, computed once per (star, seed) in `get_or_prepare`, independent
    of `case` -- unlike the other fields here, it is populated for control cases too, since noise
    is a property of the star/light-curve, not of whether a transit was injected)."""

    time: np.ndarray
    flux: np.ndarray
    flux_err: np.ndarray
    true_period_days: float | None
    inclination_deg: float | None
    a_rs: float | None
    duration_days: float | None
    star_noise_ppm: float | None = None


class _PreparedStarCache:
    """In-process cache of cleaned light-curve arrays + sampled injection params, keyed by
    (tic_id, resolved_sector, seed) -- both `clean_light_curve` and `sample_base_params` are pure
    functions of those inputs, and the seed is fixed for a whole `evolve` run, so redoing this
    work for every candidate/generation that touches the same star is pure waste. Downloads are
    already cached to disk separately (`data/cache.py`'s CacheManifest); this only saves the
    CPU-bound cleaning/sampling on top of that.

    Also caches the per-(star, case, seed) injected/scrambled flux array itself (see
    `get_or_prepare_case_flux`) -- `inject_transit`/`scramble_control_flux` are pure functions of
    those same inputs and independent of `candidate_source`, so without this every candidate in
    every generation was redoing that work from scratch for identical (star, case, seed) triples.

    Deliberately NOT persisted to disk and NOT shared across separate `evolve` invocations (unlike
    the SQLite store, which intentionally IS shared for dedup/lineage) -- one instance lives for
    the lifetime of a single `run_evolution()` call. Implemented inline here (not a separate
    module) so it keeps calling `download_light_curve`/`clean_light_curve`/`sample_base_params` via
    the exact module-level names `tests/test_funnel.py` already monkeypatches.

    Thread-safe via get-or-compute-UNDER-lock, not just lock-protected dict access -- otherwise
    concurrent first-touches of the same star (multiple candidates racing at the start of a
    generation) would duplicate the exact work this cache exists to avoid. Locking is PER-KEY
    (2026-08-23, ahead of the 100 -> 500 star expansion): a `_meta_lock` guards the dicts
    themselves (including handing out one leaf Lock per key), and computation runs under the
    key's own lock only -- so same-key racers still compute once, but unrelated stars no longer
    serialize behind a single global lock on a cold cache. The meta lock is never held during
    computation, and key locks are never nested (`get_or_prepare` releases the star lock before
    taking the base-params lock; `get_or_prepare_case_flux` fully finishes its `get_or_prepare`
    call before taking the flux key's lock), so there is no deadlock surface.
    Side effect, accepted deliberately: different stars' first-touches can now download from
    MAST concurrently (the old global lock accidentally serialized ALL downloads).
    `data/cache.py`'s CacheManifest holds a cross-process file lock so the manifest is safe;
    concurrency is bounded by the worker-thread count, and `_PREPARE_TIMEOUT_SECONDS` bounds
    each attempt. Lock-dict growth is bounded by key count (500 stars x a handful of seeds =
    a few thousand Lock objects -- trivial for an in-process per-run cache; no eviction).

    Layering (P3-2): `get_or_prepare`'s work is split into a seed-INDEPENDENT inner layer keyed
    `(tic_id, resolved_sector)` -- download + clean + noise estimate, the expensive part -- and a
    seed-DEPENDENT outer layer keyed `(tic_id, resolved_sector, seed)` holding only
    `base_params`, the single element of the returned tuple that varies with the seed. The
    returned values are unchanged; they are simply computed fewer times (stage3's 8 seeds used to
    pay 8 full FITS parses and 8 cross-process `CacheManifest` file-lock acquisitions per star).
    See `_get_or_prepare_star` for the two consequences that are NOT free: array aliasing across
    seeds (guarded by a regression test), and a coarser per-star lock and failure granularity in
    place of the previous per-seed one.

    `_get_or_prepare_star` bounds its `download_light_curve`/`clean_light_curve` work with
    `_PREPARE_TIMEOUT_SECONDS` -- live investigation of a stuck `evolve --resume` run
    found a single star's MAST fetch hanging indefinitely (no exception, no timeout of its own;
    `lk.search_lightcurve`/`.download()` have no caller-side bound), which -- since this whole
    block ran under a then-global lock -- permanently occupied one of the run's worker threads
    AND blocked every other star behind the same global lock, silently starving the rest of the
    generation. (Per-key locking now confines a hang's lock-side blast radius to that one star;
    the timeout is still what frees the calling worker thread.) A timed-out attempt raises
    `DownloadError`, which `_eval_one`'s existing `except Exception: return None` already treats
    as an ordinary per-star infra failure (skip, don't record an event, don't crash the
    candidate) -- no new error-handling path needed.

    The bounded wait uses a raw daemon `threading.Thread`, deliberately NOT
    `ThreadPoolExecutor`/`future.result(timeout=...)` -- `concurrent.futures`' worker threads are
    joined by an `atexit` hook regardless of `shutdown(wait=False)`, so a genuinely-hung call would
    still block the whole `evolve` process from exiting at the end of the run, just later. Python
    cannot forcibly kill a thread blocked in native/network I/O either way; a daemon thread is
    simply abandoned (and killed outright at interpreter exit) rather than joined, so this bounds
    *this call's* wait without deferring the hang to shutdown."""

    _PREPARE_TIMEOUT_SECONDS = 60.0

    def __init__(self) -> None:
        # Seed-INDEPENDENT layer: keyed (tic_id, resolved_sector) only. Holds the expensive part
        # -- download + clean + noise estimate -- which is a pure function of the star, not of
        # the seed. This used to be keyed on the seed too, so each of stage3's 8 seeds paid a
        # full FITS parse/clean (and a cross-process CacheManifest file-lock acquisition) for the
        # same star: ~322 redundant preparations per run on the smoke manifest.
        self._star_entries: dict[tuple[str, int | None], tuple] = {}
        self._star_locks: dict[tuple[str, int | None], threading.Lock] = {}
        # Seed-DEPENDENT layer: keyed (tic_id, resolved_sector, seed). Holds only base_params,
        # i.e. `sample_base_params(tic_id, time_arr, seed)` -- the one value in the returned tuple
        # that actually varies with the seed. Cheap and pure (no I/O), so it needs no watchdog.
        self._base_params: dict[tuple[str, int | None, int], object] = {}
        self._base_params_locks: dict[tuple[str, int | None, int], threading.Lock] = {}
        self._case_flux_entries: dict[tuple[str, int | None, str, int], tuple] = {}
        self._case_flux_locks: dict[tuple[str, int | None, str, int], threading.Lock] = {}
        # Phase 5.5-F: stars whose real_far silent-identity check has already been run, so the
        # warning fires at most once per (tic_id, resolved_sector) per run rather than once per
        # candidate per generation (which would be ~hundreds of duplicate warnings). Guarded by
        # `_meta_lock` like the other dicts here.
        self._real_far_warned: set[tuple[str, int | None]] = set()
        self._meta_lock = threading.Lock()

    def _lock_for(self, locks: dict, key) -> threading.Lock:
        with self._meta_lock:
            return locks.setdefault(key, threading.Lock())

    def _get_or_prepare_star(self, entry: DatasetStarEntry, cache_dir: Path) -> tuple:
        """The seed-independent inner layer: `(time_arr, flux_arr, flux_err, star_noise_ppm)` for
        one star, computed at most once per `(tic_id, resolved_sector)` for the whole run.

        Two consequences of sharing this across seeds, both real and both accepted:

        1. **Aliasing.** All seeds of a star now receive the SAME array objects, where before each
           seed got its own copies. Every consumer on this path was audited to be non-mutating:
           `inject_transit` returns a new array, `scramble_control_flux` returns a `.copy()` or a
           fresh `np.concatenate`. `tests/test_funnel.py`'s aliasing regression test asserts the
           cached arrays are bitwise unchanged after a full seed sweep, so a future consumer that
           starts mutating in place fails a test rather than silently corrupting every later seed.

        2. **A new serialization point, and coarser failure isolation.** Before, a star's 8 seeds
           took 8 independent per-key locks and could proceed concurrently with each other; they
           now queue behind this one per-star lock. The net is still a clear win (one computation
           instead of eight), but it is a tradeoff, not pure removal. Likewise a failure here now
           fails all of a star's seeds at once instead of per seed -- uniform rather than partial,
           which the funnel's own per-star isolation already handles, but it is a behavior change
           in a path that feeds `recall_by_case`, not a no-op."""
        key = (entry.tic_id, entry.resolved_sector)
        with self._lock_for(self._star_locks, key):
            with self._meta_lock:
                if key in self._star_entries:
                    return self._star_entries[key]

            outcome: dict[str, object] = {}

            def _prepare() -> None:
                try:
                    lc, _cache_entry = download_light_curve(
                        entry.tic_id, cache_dir, sector=entry.resolved_sector or entry.sector
                    )
                    time_arr, flux_arr, flux_err, _report = clean_light_curve(lc)
                    star_noise_ppm = _estimate_star_noise_ppm(flux_arr)
                    outcome["value"] = (time_arr, flux_arr, flux_err, star_noise_ppm)
                except Exception as exc:  # noqa: BLE001 -- re-raised on the caller's thread below
                    outcome["error"] = exc

            thread = threading.Thread(target=_prepare, daemon=True)
            thread.start()
            thread.join(timeout=self._PREPARE_TIMEOUT_SECONDS)
            if thread.is_alive():
                raise DownloadError(
                    f"star preparation for TIC {entry.tic_id} timed out after "
                    f"{self._PREPARE_TIMEOUT_SECONDS}s (likely a hung MAST call)"
                )
            if "error" in outcome:
                raise outcome["error"]
            prepared = outcome["value"]
            with self._meta_lock:
                self._star_entries[key] = prepared
            return prepared

    def get_or_prepare(self, entry: DatasetStarEntry, cache_dir: Path, seed: int) -> tuple:
        """`(time_arr, flux_arr, flux_err, base_params, star_noise_ppm)` -- the same 5-tuple, with
        the same values, this method has always returned. Only the number of times each element is
        computed changed: the first four come from the shared per-star layer, and only
        `base_params` is derived per seed.

        Lock ordering: the inner star lock is fully released before the base-params lock is taken
        (never nested), matching the existing `get_or_prepare` -> `get_or_prepare_case_flux`
        discipline, so the no-deadlock argument in the class docstring still holds."""
        time_arr, flux_arr, flux_err, star_noise_ppm = self._get_or_prepare_star(entry, cache_dir)

        key = (entry.tic_id, entry.resolved_sector, seed)
        with self._lock_for(self._base_params_locks, key):
            with self._meta_lock:
                if key in self._base_params:
                    base_params = self._base_params[key]
                    return time_arr, flux_arr, flux_err, base_params, star_noise_ppm
            # No watchdog thread here, deliberately: sample_base_params is pure CPU on
            # already-loaded arrays with no I/O and nothing to hang on. The timeout exists to
            # bound a hung MAST fetch, which lives entirely in the inner layer above.
            base_params = sample_base_params(entry.tic_id, time_arr, seed)
            with self._meta_lock:
                self._base_params[key] = base_params
        return time_arr, flux_arr, flux_err, base_params, star_noise_ppm

    def get_or_prepare_case_flux(
        self,
        entry: DatasetStarEntry,
        case: BenchmarkCase,
        sd: int,
        seed: int,
        cache_dir: Path,
        control_seeds: tuple[int, ...] | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, CaseFluxResult]:
        """Returns `(time_arr, case_flux, flux_err, result)` for one (star, case, seed) work
        item, where `result` is a `CaseFluxResult` carrying `true_period_days` plus the injected
        orbital geometry. Keyed by `(tic_id, resolved_sector, case.label, sd)` -- `case.label`
        distinguishes control from each injected case (unique given `DEFAULT_CASES`), and `sd` is
        the injection/scramble seed (equal to the ambient `seed` for control's identity
        realization, i.e. `sd == control_seeds[0]`). Independent of `candidate_source`, so this is
        shared across every candidate/generation that evaluates the same (star, case, seed) triple
        -- see the class docstring."""
        # Dispatch on `case.kind`, NEVER on `case.rp_rs is None` -- REAL_FAR also carries
        # rp_rs=None and must not fall into the control branch (see benchmark.py::CaseKind).
        is_control = case.kind is CaseKind.CONTROL
        is_real_far = case.kind is CaseKind.REAL_FAR
        # real_far's flux is a pure function of the star (not of any injection realization), so
        # like control it prepares against the ambient run seed; `sd` selects WHICH of its two
        # realizations to build, below.
        prepare_seed = seed if (is_control or is_real_far) else sd
        time_arr, flux_arr, flux_err, base_params, star_noise_ppm = self.get_or_prepare(
            entry, cache_dir, prepare_seed
        )

        key = (entry.tic_id, entry.resolved_sector, case.label, sd)
        with self._lock_for(self._case_flux_locks, key):
            with self._meta_lock:
                cached = self._case_flux_entries.get(key)
            if cached is not None:
                case_flux, result = cached
                return time_arr, case_flux, flux_err, result

            if is_real_far:
                # Phase 5.5-F: REAL, never-injected DEV flux under the two DR25-style
                # signal-destroying transforms. `sd` is one of real_far_realization_seeds(seed):
                # index 0 -> "inverted", index 1 -> "inverted_scrambled". The two seeds are
                # distinct so the (tic_id, case_label, seed) resume-dedup key and store unique
                # index can tell the two realizations apart under one case label.
                real_far_seeds = real_far_realization_seeds(seed)
                label = "inverted" if sd == real_far_seeds[0] else "inverted_scrambled"
                # The silent-identity guard is memoized per (tic_id, resolved_sector) so it warns
                # once per star per run instead of once per candidate per generation.
                warn_key = (entry.tic_id, entry.resolved_sector)
                with self._meta_lock:
                    should_warn = warn_key not in self._real_far_warned
                    self._real_far_warned.add(warn_key)
                case_flux = real_far_realizations(
                    time_arr, flux_arr, entry.tic_id, sd, warn_identity=should_warn
                )[label]
                result = CaseFluxResult(
                    time=time_arr,
                    flux=case_flux,
                    flux_err=flux_err,
                    true_period_days=None,
                    inclination_deg=None,
                    a_rs=None,
                    duration_days=None,
                    star_noise_ppm=star_noise_ppm,
                )
            elif is_control:
                if control_seeds is not None and sd != control_seeds[0]:
                    case_flux = scramble_control_flux(time_arr, flux_arr, sd, entry.tic_id)
                else:
                    case_flux = flux_arr
                result = CaseFluxResult(
                    time=time_arr,
                    flux=case_flux,
                    flux_err=flux_err,
                    true_period_days=None,
                    inclination_deg=None,
                    a_rs=None,
                    duration_days=None,
                    star_noise_ppm=star_noise_ppm,
                )
            else:
                params = replace(base_params, rp_rs=case.rp_rs)
                case_flux = inject_transit(time_arr, flux_arr, params)
                # b doesn't depend on rp_rs, but isn't carried explicitly on InjectionParams --
                # recomputed here from the orbital elements sample_base_params already fixed,
                # via the SAME (eccentric-aware) formula it used to go the other way, so the two
                # sides can't silently disagree on the effective transit geometry.
                b = impact_parameter_from_inclination(
                    params.a_rs, params.inclination_deg, params.ecc, params.w_deg
                )
                duration_days = _transit_duration_days(
                    params.period_days, params.a_rs, b, params.rp_rs, params.ecc, params.w_deg
                )
                result = CaseFluxResult(
                    time=time_arr,
                    flux=case_flux,
                    flux_err=flux_err,
                    true_period_days=params.period_days,
                    inclination_deg=params.inclination_deg,
                    a_rs=params.a_rs,
                    duration_days=duration_days,
                    star_noise_ppm=star_noise_ppm,
                )

            with self._meta_lock:
                self._case_flux_entries[key] = (case_flux, result)
            return time_arr, case_flux, flux_err, result


class FunnelConfig(BaseModel):
    stage1_n_dev_stars: int = 3
    dev_promotion_fraction: float = 0.5
    min_champion_margin: float = 0.0625
    per_star_timeout_seconds: float = 20.0
    # Stage 1 (the smoke test) always has zero crash tolerance -- its explicit purpose (per the
    # spec) is "detect crashes, reject catastrophically bad detectors" cheaply. Stage 2/3 instead
    # tolerate individual star/case crashes as isolated failures (scored as not_recovered, same
    # as a real miss) UNLESS the crash rate for that stage exceeds this fraction, in which case
    # the candidate is still rejected outright as too unstable to score meaningfully. Originally
    # every stage had zero tolerance uniformly; a live run found that too strict -- one edge-case
    # crash on a single star discarded an otherwise-evaluable candidate, unlike how
    # `benchmark-baseline` treats individual star failures as isolated for the baseline itself.
    max_crash_fraction: float = 0.5
    # `control` (the no-injection case) is diagnostic-only -- an FPR signal that never gates
    # promotion (recall_score_from_recall_by_case never reads it) and has no other consumer. Stage1
    # (3 stars) and stage2 (the dev-split gate, ~20 stars) both pay for a control evaluation per
    # star that can never influence whether a candidate advances. `easy` is deliberately NOT
    # skipped here even though it's also excluded from recall_score -- it feeds
    # evolution/context.py's monotonicity_warning, which has already caught a real candidate bug
    # (easy recall lower than moderate) without needing to read source, and most candidates never
    # reach stage3 (rejected at dev_promotion_fraction below), so disabling it pre-stage3 would
    # silently remove that bug-catcher for the majority of every run -- not worth it for one fewer
    # eval per star. Stage3 always runs the full case battery regardless of this dial.
    skip_control_before_stage3: bool = True
    # Stage3 (the promotion-driving validation pass) evaluates each star/case against this many
    # distinct injection realizations instead of just the one ambient `--seed`, so a candidate is
    # scored against more than a single static answer key. Seeds are derived deterministically as
    # [seed, seed+1000, ..., seed+1000*(k-1)] -- see run_funnel. Stage1/stage2 stay single-seed
    # (full rigor only where the promotion number actually comes from -- same reasoning already
    # applied to skip_control_before_stage3). This reduces, but does not eliminate, the
    # fixed-answer-key risk: every generation and candidate in one `evolve` invocation still sees
    # the same fixed seed list, just more than one realization instead of exactly one.
    stage3_injection_seeds: int = 2
    # Stage3's control (no-injection) case is evaluated against this many realizations per star:
    # realization 0 is the real, unscrambled curve (identity -- continuity with every
    # pre-existing control row), realizations 1..n-1 are block-scrambled variants (see
    # evaluation/controls.py). This exists because the F(q) matched-FPR threshold is a quantile
    # of the candidate's own control-score distribution, and a plain seed fan-out would produce
    # byte-identical scores (control input never varied with seed) -- k copies of the same 27
    # numbers, not k times the information. Injected cases are unaffected by this dial.
    stage3_control_seeds: int = 8
    # Phase 3 follow-up (docs/ROADMAP.md, evolution/timeout_scaling.py): cadence-aware per-item
    # sandbox timeout, OFF by default (byte-identical to today's flat `per_star_timeout_seconds`
    # for every star). Deliberately a NESTED field here, not a separate sibling config excluded
    # from `_hash_funnel_config` the way `PropertyCheckConfig` is -- this dial changes which
    # sandbox calls get killed and therefore which items become crashed/not_recovered rows feeding
    # F(q)/pauc/promotion, so it must participate in the same scope key every other funnel-shape
    # field does. See timeout_scaling.py's module docstring for the full rationale and revisit
    # trigger before ever setting `enabled: true`.
    timeout_scaling: TimeoutScalingConfig = Field(default_factory=TimeoutScalingConfig)
    # Phase 5.5-F: the held-out real-noise false-alarm axis folded into fitness (see
    # evolution/fitness.py::fitness). Shipped ON in the same commit that adds the field, and that
    # is a deliberate sequencing decision, not haste: `_hash_funnel_config` hashes the WHOLE
    # config, so merely ADDING this field busts `scope_key` regardless of its value. There is
    # therefore no staging benefit to landing it `false` first -- doing so would pay the full
    # cold-recompute cost for both trusted comparators and get nothing for it, then pay nothing
    # extra to flip it later. Land it on, once.
    real_far_enabled: bool = True
    # How many DEV-split stars the real_far axis is measured on (x2 realizations each = 40 evals
    # per candidate, ~2.7% on top of stage3's 1,472). Fixed for a whole run and drawn as a pure
    # function of (run_seed, manifest) -- see funnel.real_far_stars.
    real_far_n_stars: int = 20
    # The far_real at which far_penalty reaches zero. See fitness.FAR_CAP: calibrated against an
    # offline replay of the archived candidate population, not picked by feel.
    real_far_cap: float = 0.50


def load_funnel_config(path: Path) -> FunnelConfig:
    return FunnelConfig.model_validate(yaml.safe_load(Path(path).read_text()))


@dataclass
class CandidateFunnelResult:
    stage_reached: str  # "stage0" | "stage1" | "stage2" | "stage3"
    passed: bool
    recall_by_case: dict  # {stage_name: [ {case, n, recall, exact_recall}, ... ]}
    recall_score: float | None
    error: str | None
    runtime_exceeded: bool
    static_violations: list[str]
    # Raw (pre-aggregation) stage3 rows -- carries tic_id/seed/case/status per evaluation, needed
    # by evolution/statistics.py::paired_bootstrap_delta to pair a candidate's stage3 results
    # against the champion's on identical (tic_id, seed, case) items. None unless stage3 actually
    # ran (even if it then rejected -- a crash-tolerant reject still has real rows to compare).
    stage3_raw_rows: list[dict] | None = None
    # Per-stage elapsed seconds (keys: "stage1"/"stage2"/"stage3"), each the `added` value from
    # that stage's own `_run_stage` call -- NOT cumulative across stages. Only keys for stages
    # that actually ran are present.
    stage_runtimes: dict[str, float] = field(default_factory=dict)
    # Captured stdout/stderr (bounded, see sandbox/runner.py::_MAX_CAPTURED_OUTPUT_BYTES) from the
    # ONE sandbox invocation that produced `error`, when `error` came from a crash/timeout on this
    # stage -- never one row per evaluation (stage2/3 run dozens-200+ invocations per candidate;
    # only the terminal failure's output is diagnostically load-bearing). None whenever `error` is
    # None, and None for non-crash rejections (e.g. scored below the stage2 threshold) that have no
    # single failing invocation to attribute output to.
    error_stdout: str | None = None
    error_stderr: str | None = None
    # Phase 5.5-F: fraction of the real_far sub-pass's evaluations that crashed. A DEDICATED
    # field, deliberately NOT a key in `recall_by_case`: that dict is structurally
    # {stage_name: [records]} and `loop.py` iterates it building a DataFrame per value, so a bare
    # float in there is a runtime crash on the metrics-persistence path, not a display quirk.
    #
    # Reported separately from the main stage3 crash fraction and never pooled into
    # `max_crash_fraction`'s denominator: 40 real_far evaluations against stage3's ~1,472 means a
    # candidate that crashes on EVERY inverted curve and no injected one would read a ~2.7% pooled
    # crash rate -- far under the 0.5 threshold -- and pass as healthy. None when the axis is
    # disabled or produced no rows.
    real_far_crash_fraction: float | None = None
    # Phase 3 (docs/ROADMAP.md item 3.2): kinds of any property-check violations
    # (`property_checks.py::PropertyViolation.kind`) that rejected this candidate at stage1. None
    # for every other rejection reason (including a stage1 rejection for a different reason), and
    # None whenever property checks are disabled/absent -- a strict superset-free field, never
    # populated alongside `error_stdout`/`error_stderr` (property violations have no single
    # sandbox invocation's captured output to attribute).
    property_violations: list[str] | None = None


def recall_score_from_recall_by_case(recall_df: pd.DataFrame) -> float:
    """mean(weak_recall, moderate_recall) -- the spec's stated primary objective ("maximize
    weak-transit recall") while not collapsing on the easy case (easy recall is still recorded,
    just not part of the promotion score)."""
    scores = []
    for case in ("weak", "moderate"):
        row = recall_df[recall_df["case"] == case]
        if not row.empty:
            scores.append(float(row.iloc[0]["recall"]))
    return sum(scores) / len(scores) if scores else 0.0


@dataclass
class StageOutcome:
    """Named replacement for `_run_stage`'s old 5-element positional-tuple return -- it was
    already unwieldy at 5 elements, and PR1 adds 2 more (crash_stdout/crash_stderr), so naming it
    now avoids a second churn later."""

    rows: list[dict]
    elapsed_seconds_added: float
    crashed: bool
    runtime_exceeded: bool
    crash_error: str | None
    # Captured stdout/stderr of the ONE sandbox invocation that produced `crash_error`, bounded
    # per sandbox/runner.py::_MAX_CAPTURED_OUTPUT_BYTES. `_run_stage` has two distinct capture
    # sites feeding these, with different first-vs-last semantics -- see the docstring below.
    crash_stdout: str | None = None
    crash_stderr: str | None = None


@dataclass
class EvaluationEvent:
    """One (star, case, seed) evaluation's outcome, emitted live as `_eval_one` produces it --
    PR2's structured per-evaluation event stream, distinct from `_log`'s human-readable
    candidate-level narration (see `run_funnel`'s `on_evaluation` param).

    `run_id`/`generation`/`candidate_id` default to empty/zero here because `run_funnel` (and
    everything it calls, including `_eval_one`) has no candidate identity to attach -- it only
    ever sees `candidate_source` as raw text. The consuming closure built in
    `loop.py::_evaluate_one_candidate` (`_on_evaluation`) already closes over the real
    `run_id`/`generation`/`candidate_id` for the candidate it's evaluating and supplies those to
    `store.insert_evaluation_event(...)` directly, ignoring these placeholders -- candidate_id at
    that point is always a real int (evaluations only happen for an already-inserted candidate;
    `store.insert_candidate(...)` runs before `run_funnel(...)` in that same function)."""

    tic_id: str
    case: str
    seed: int
    stage: str  # "stage1" | "stage2" | "stage3"
    status: str | None  # classify_recovery's values, plus "crashed"; None for a control evaluation
    score: float | None
    elapsed_seconds: float
    timestamp: str  # ISO, set at emission
    run_id: str = ""
    generation: int = 0
    candidate_id: int = 0
    # Reconstruction fields for per-evaluation idempotent resume (evolution/loop.py::
    # _resume_one_candidate) -- a resumed stage needs to rebuild a full `rows` dict (see the
    # literals in `_run_stage` below) from a stored event alone, without re-deriving true_period
    # etc. from scratch. None for a control evaluation (true_period is always None there too).
    injected_rp_rs: float | None = None
    true_period_days: float | None = None
    recovered_period_days: float | None = None
    # Injected orbital geometry (CaseFluxResult), None for control evaluations -- see the
    # `evaluation_events.inclination_deg`/`a_rs`/`duration_days` migration comment in store.py.
    inclination_deg: float | None = None
    a_rs: float | None = None
    duration_days: float | None = None
    # Phase 2.4 (B3 prerequisite): the STAR's photometric noise floor (`_estimate_star_noise_ppm`)
    # -- unlike the three fields above, populated for control evaluations too (noise is a
    # property of the star, not of whether a transit was injected). See
    # `evaluation_events.star_noise_ppm`'s migration comment in store.py.
    star_noise_ppm: float | None = None


def _run_stage(
    candidate_source: str,
    star_entries: list,
    cache_dir: Path,
    seed: int,
    funnel_config: FunnelConfig,
    remaining_budget_seconds: float,
    star_cache: _PreparedStarCache,
    pool: CandidateWorkerPool | _InlineSandboxPool,
    crash_tolerant: bool = False,
    cases: tuple[BenchmarkCase, ...] = DEFAULT_CASES,
    seeds: tuple[int, ...] | None = None,
    control_seeds: tuple[int, ...] | None = None,
    stage_name: str = "",
    on_evaluation: Callable[[EvaluationEvent], None] | None = None,
    completed_rows: dict[tuple[str, str, int], dict] | None = None,
    crash_fraction_gate: bool = True,
) -> StageOutcome:
    """Returns a `StageOutcome`. A star that can't even be downloaded/cleaned is skipped (infra
    failure, same isolation philosophy as evaluation/baseline_benchmark.py). `crash_error` carries
    the actual sandbox error/timeout message (not just "crashed") so it's queryable later instead
    of requiring a manual re-run to diagnose -- a real gap a live run hit.

    `crash_stdout`/`crash_stderr` carry the captured output of exactly ONE failing sandbox
    invocation, not an accumulation across every crash in the stage -- which invocation depends on
    `crash_tolerant`:
      - `crash_tolerant=False` (stage1): the FIRST crash observed (in completion order) returns
        immediately, cancelling every not-yet-dispatched item via `pool.cancel_pending()` --
        `crash_stdout`/`crash_stderr` come from that same first-crashing invocation.
      - `crash_tolerant=True` (stage2/3): `last_crash_error` (below) is overwritten on EVERY crash
        observed, ending up holding the LAST one seen in completion order; `crash_stdout`/
        `crash_stderr` come from that same last-crashing invocation.

    When `crash_tolerant=False` (Stage 1, the smoke test -- per the spec, its job is "detect
    crashes, reject catastrophically bad detectors" cheaply), any single sandbox error/timeout
    instantly rejects the whole candidate, as before.

    `crash_fraction_gate=False` (Phase 5.5-F, used ONLY by the real_far sub-pass) keeps rows and
    crash accounting exactly as they are but skips the `max_crash_fraction` REJECTION below.
    Required, not cosmetic: on the real_far axis a crash IS the measurement -- a detector that
    blows up on inverted real flux has failed on real data, and `real_far_rate` scores those rows
    as alarms so the candidate lands at `far_real == 1.0` and `F' == 0`. With the ordinary gate
    active, a candidate crashing on more than half its real_far evaluations would instead abort
    the sub-stage and return NO rows, which reads downstream as "the axis was never measured" --
    handing the very worst offenders an exemption from the penalty rather than the maximum one.
    The crash rate is still reported (as `real_far_crash_fraction`), just not used to reject.

    When `crash_tolerant=True` (Stage 2/3), an individual star/case crash is instead scored as
    `not_recovered` (functionally: the candidate failed to detect that case, which is what a
    crash means from the benchmark's perspective) and evaluation continues -- unless the crash
    rate for this stage exceeds `funnel_config.max_crash_fraction`, in which case the candidate
    is still rejected as too unstable to score meaningfully. A live run found the original
    uniform zero-tolerance policy too strict: an otherwise-evaluable candidate that hit one
    edge-case crash on a single star (out of 9-17) was discarded entirely, unlike how individual
    star failures are treated as isolated for the baseline itself in
    evaluation/baseline_benchmark.py.

    `pool` (2026-08-23, persistent-worker-pool work -- see sandbox/pool.py): all of this stage's
    (star, case, seed) work items are submitted to `pool` UP FRONT (not in lock-step batches), and
    results are folded in COMPLETION order via `concurrent.futures.as_completed`, not submission
    order -- a free worker immediately pulls the next queued item (work-stealing, no artificial
    barrier), replacing the old fixed-`batch_size` `ThreadPoolExecutor` loop. Both the runtime-
    budget check and the crash-fast-path are now evaluated PER COMPLETED ITEM instead of per
    batch: overshoot on either is bounded by however many items were already in flight when the
    trip is observed (at most `pool`'s worker count), tighter than the old "up to batch_size - 1
    extra evaluations" bound. `pool.cancel_pending()` drains anything still queued the moment
    either trips, so already-submitted-but-undispatched items don't run to completion after the
    stage has decided to abort. Row order therefore no longer matches input (star, case)
    enumeration order at all -- `recall_by_case`'s pandas groupby is order-independent so this is
    safe, but don't rely on ordering.

    `seeds`: defaults to the single ambient `seed` (current behavior, used by stage1/stage2).
    Stage3 passes multiple seeds (Lever 2 -- see FunnelConfig.stage3_injection_seeds); each
    (star, case) pair is then evaluated once per seed against a distinct injection realization
    from `_PreparedStarCache` (already keyed on (tic_id, resolved_sector, seed), so this is
    additive, not a cache redesign).

    `control_seeds`: when given, the control (no-injection) case iterates over these seeds
    instead of `seeds`, with the FIRST entry evaluated as the identity (real curve) and every
    later entry as a block-scrambled realization (evaluation/controls.py) -- the F(q) threshold's
    control-score sample. Cleaning is seed-independent, so control evaluations always prepare the
    star under the ambient `seed` rather than paying a redundant clean per control seed.

    `stage_name`/`on_evaluation`: when `on_evaluation` is given, one `EvaluationEvent` (tagged
    with `stage_name`) is emitted per completed work item -- both the crash and success paths
    emit (a crash emits status="crashed"), EXCEPT a result whose `sandbox_result.killed_by_shutdown`
    is set (the pool was torn down mid-item, e.g. by a Ctrl-C or this stage's own abort -- not a
    real crash from the candidate's own code; skipped entirely, no event, no row, no crash-count
    contribution, so a pool teardown never inflates a future resume's crash-fraction gate). See
    `EvaluationEvent`.

    `completed_rows`: per-evaluation idempotent resume (evolution/loop.py::_resume_one_candidate).
    Keyed by `(tic_id, case_label, seed)` -- from `EvolutionStore.get_completed_evaluation_rows`.
    When given, any work item whose key is present is skipped entirely (the sandbox is never
    invoked for it) and its stored outcome is folded into `rows`/`eval_count`/`crash_count`/
    `elapsed_added` exactly as if it had just been computed fresh in this call -- so the crash-rate
    gate and cumulative runtime budget still see the full stage's history, not just what's newly
    run. `None` (the default) is a complete no-op: zero behavior change from before this feature
    existed. A `crash_tolerant=False` stage (stage1) with any preloaded crashed item rejects
    immediately, before dispatching anything fresh -- replaying an intolerant-stage crash must
    still reject the candidate exactly as a live crash would."""
    stage_seeds = seeds if seeds is not None else (seed,)
    all_work_items = [
        (entry, case, sd)
        for entry in star_entries
        for case in cases
        # Three-way dispatch on `case.kind` (Phase 5.5-F). REAL_FAR has its own fixed pair of
        # realization seeds and must NOT inherit control_seeds (which would give it the control
        # battery's 8 identity/scramble realizations) nor stage_seeds (the injection seeds).
        for sd in _seeds_for_case(case, stage_seeds, control_seeds, seed)
    ]

    rows: list[dict] = []
    elapsed_added = 0.0
    crash_count = 0
    eval_count = 0
    last_crash_error: str | None = None
    last_crash_stdout: str | None = None
    last_crash_stderr: str | None = None

    if completed_rows:
        work_items = [
            item
            for item in all_work_items
            if (item[0].tic_id, item[1].label, item[2]) not in completed_rows
        ]
        for (tic_id, case_label, sd), ev in completed_rows.items():
            eval_count += 1
            elapsed_added += ev["elapsed_seconds"] or 0.0
            if ev["status"] == "crashed":
                crash_count += 1
                crash_error = f"{tic_id}/{case_label}/seed{sd}: (from a prior resumed attempt)"
                last_crash_error = crash_error
                last_crash_stdout = None
                last_crash_stderr = None
                if not crash_tolerant:
                    return StageOutcome(rows, elapsed_added, True, False, crash_error)
                # Phase 5.5-F: mirrors the live path's gate below -- a resumed real_far crash is
                # still an alarm and must not be silently dropped, or a `--resume` would quietly
                # erase the very penalty the original run measured.
                is_real_far_row = case_label == REAL_FAR_CASE.label
                if ev["true_period_days"] is not None or is_real_far_row:
                    rows.append(
                        {
                            "tic_id": tic_id,
                            "seed": sd,
                            "case": case_label,
                            "injected_rp_rs": ev["injected_rp_rs"],
                            "true_period_days": ev["true_period_days"],
                            "recovered_period_days": None,
                            "status": (
                                None if is_real_far_row else RecoveryStatus.NOT_RECOVERED.value
                            ),
                            "top_score": None,
                            # Phase 1.1 (evolution/fitness.py::classify_miss): marks this row as an
                            # in-worker crash, not a "no candidate returned" outcome. Non-crash rows
                            # omit the key entirely (row.get("crashed", False) everywhere it's read)
                            # to keep persisted JSON size flat.
                            "crashed": True,
                            # Phase 2.4 (B3 prerequisite): threaded through from the resumed
                            # evaluation_events row -- see get_completed_evaluation_rows' SELECT.
                            "inclination_deg": ev.get("inclination_deg"),
                            "a_rs": ev.get("a_rs"),
                            "duration_days": ev.get("duration_days"),
                            "star_noise_ppm": ev.get("star_noise_ppm"),
                        }
                    )
                continue
            rows.append(
                {
                    "tic_id": tic_id,
                    "seed": sd,
                    "case": case_label,
                    "injected_rp_rs": ev["injected_rp_rs"],
                    "true_period_days": ev["true_period_days"],
                    "recovered_period_days": ev["recovered_period_days"],
                    "status": ev["status"],
                    "top_score": ev["score"],
                    "inclination_deg": ev.get("inclination_deg"),
                    "a_rs": ev.get("a_rs"),
                    "duration_days": ev.get("duration_days"),
                    "star_noise_ppm": ev.get("star_noise_ppm"),
                    # Always None on the resume path: `EvaluationEvent`/`evaluation_events` has no
                    # metadata column, so a resumed row can never recover the detector's
                    # `DetectionResult.metadata` from a prior attempt -- present anyway (not
                    # omitted) so every row dict this function produces has the same shape and a
                    # consumer can uniformly do `row.get("metadata")` regardless of resume state.
                    "metadata": None,
                }
            )
    else:
        work_items = all_work_items

    # Budget already exhausted purely from resumed `completed_rows` history, before dispatching
    # anything fresh -- mirrors the old pre-batch check that ran before the first `while` iteration.
    if elapsed_added >= remaining_budget_seconds:
        return StageOutcome(rows, elapsed_added, False, True, None)

    def _prepare(item: tuple) -> tuple:
        """Star-flux prep, called lazily by whichever dispatcher thread claims this item (see
        `CandidateWorkerPool.submit`) -- NOT here at submission time, so submitting hundreds of
        stage3 items up front doesn't serialize their flux preparation onto this single calling
        thread before any dispatch can overlap. Raises on infra failure; the pool catches it and
        resolves that item's future with `None` (skip), matching the old `_eval_one`'s
        `except Exception: return None` contract exactly."""
        entry, case, sd = item
        return star_cache.get_or_prepare_case_flux(entry, case, sd, seed, cache_dir, control_seeds)

    def _emit_event(entry, case, sd, case_flux_result, sandbox_result) -> None:
        if on_evaluation is None:
            return
        true_period = case_flux_result.true_period_days if case_flux_result is not None else None
        if sandbox_result.error is not None:
            event_status, event_score = "crashed", None
        else:
            event_top = (
                sandbox_result.detection_result.candidates[0]
                if sandbox_result.detection_result.candidates
                else None
            )
            if true_period is None:
                event_status = None
            elif event_top is None:
                event_status = RecoveryStatus.NOT_RECOVERED.value
            else:
                event_status = classify_recovery(true_period, event_top.period_days).value
            event_score = event_top.score if event_top else None
        on_evaluation(
            EvaluationEvent(
                tic_id=entry.tic_id,
                case=case.label,
                seed=sd,
                stage=stage_name,
                status=event_status,
                score=event_score,
                elapsed_seconds=sandbox_result.elapsed_seconds,
                timestamp=datetime.now().isoformat(),
                injected_rp_rs=case.rp_rs,
                true_period_days=true_period,
                recovered_period_days=(
                    event_top.period_days
                    if sandbox_result.error is None and event_top is not None
                    else None
                ),
                inclination_deg=case_flux_result.inclination_deg if case_flux_result else None,
                a_rs=case_flux_result.a_rs if case_flux_result else None,
                duration_days=case_flux_result.duration_days if case_flux_result else None,
                star_noise_ppm=case_flux_result.star_noise_ppm if case_flux_result else None,
            )
        )

    timeout_resolver = make_timeout_resolver(
        funnel_config.per_star_timeout_seconds, funnel_config.timeout_scaling
    )
    futures = [
        pool.submit(
            item,
            _prepare,
            funnel_config.per_star_timeout_seconds,
            timeout_resolver=timeout_resolver,
        )
        for item in work_items
    ]

    for future in as_completed(futures):
        result = future.result()
        if result is None:
            continue  # star infra failure, or never dispatched (pool cancelled it) -- skip
        entry, case, sd, case_flux_result, sandbox_result = result
        # case_flux_result is None exactly when the worker died/timed out before preparation
        # info could be attached to the result (sandbox/pool.py's _handle_dead_worker and
        # _monitor_loop timeout/RSS paths) -- always paired with sandbox_result.error set, so
        # this item is unconditionally treated as a crash below; true_period is simply unknown.
        true_period = case_flux_result.true_period_days if case_flux_result is not None else None

        if sandbox_result.killed_by_shutdown:
            continue  # pool torn down mid-item -- not a real crash, no event/row/count

        elapsed_added += sandbox_result.elapsed_seconds
        _emit_event(entry, case, sd, case_flux_result, sandbox_result)

        if sandbox_result.error is not None:
            crash_error = f"{entry.tic_id}/{case.label}/seed{sd}: {sandbox_result.error}"
            if not crash_tolerant:
                pool.cancel_pending()
                return StageOutcome(
                    rows,
                    elapsed_added,
                    True,
                    False,
                    crash_error,
                    crash_stdout=sandbox_result.stdout,
                    crash_stderr=sandbox_result.stderr,
                )
            crash_count += 1
            eval_count += 1
            last_crash_error = crash_error
            last_crash_stdout = sandbox_result.stdout
            last_crash_stderr = sandbox_result.stderr
            # Phase 5.5-F: a crashed REAL_FAR row MUST be emitted, not suppressed. Crashing on
            # inverted flux (`2.0 - flux`, values > 1 -- a plausible trip for a detector that
            # assumes normalized dips) IS a failure on real data, which is precisely what this
            # axis exists to measure; dropping the row would let such a candidate show zero
            # real_far rows and therefore zero penalty. `far_real` counts crashed rows as alarms
            # in both numerator and denominator (see fitness.py::real_far_rate).
            if true_period is not None or case.kind is CaseKind.REAL_FAR:
                rows.append(
                    {
                        "tic_id": entry.tic_id,
                        "seed": sd,
                        "case": case.label,
                        "injected_rp_rs": case.rp_rs,
                        "true_period_days": true_period,
                        "recovered_period_days": None,
                        # A real_far row has no ground-truth period, so "not_recovered" would be
                        # a category error (and would make it look like a missed injection to
                        # every consumer keyed on status). None matches what a non-crashed
                        # real_far/control row carries.
                        "status": (
                            None
                            if case.kind is CaseKind.REAL_FAR
                            else RecoveryStatus.NOT_RECOVERED.value
                        ),
                        "top_score": None,
                        # Phase 1.1: see the resume-path append above for the marker's rationale.
                        "crashed": True,
                        # Phase 2.4 (B3 prerequisite): see CaseFluxResult's docstring -- these
                        # were already computed by star_cache.get_or_prepare_case_flux, just not
                        # previously threaded into the row dict fitness.py/archive.py consume.
                        "inclination_deg": (
                            case_flux_result.inclination_deg if case_flux_result else None
                        ),
                        "a_rs": case_flux_result.a_rs if case_flux_result else None,
                        "duration_days": (
                            case_flux_result.duration_days if case_flux_result else None
                        ),
                        "star_noise_ppm": (
                            case_flux_result.star_noise_ppm if case_flux_result else None
                        ),
                        # A crash means `sandbox_result.detection_result` is None -- there is no
                        # metadata to carry, same reasoning as the resume path above.
                        "metadata": None,
                    }
                )
        else:
            eval_count += 1
            candidates = sandbox_result.detection_result.candidates
            top = candidates[0] if candidates else None

            if true_period is None:
                status = None
            elif top is None:
                status = RecoveryStatus.NOT_RECOVERED
            else:
                status = classify_recovery(true_period, top.period_days)

            rows.append(
                {
                    "tic_id": entry.tic_id,
                    "seed": sd,
                    "case": case.label,
                    "injected_rp_rs": case.rp_rs,
                    "true_period_days": true_period,
                    "recovered_period_days": top.period_days if top else None,
                    "status": status.value if status else None,
                    "top_score": top.score if top else None,
                    "inclination_deg": (
                        case_flux_result.inclination_deg if case_flux_result else None
                    ),
                    "a_rs": case_flux_result.a_rs if case_flux_result else None,
                    "duration_days": (case_flux_result.duration_days if case_flux_result else None),
                    "star_noise_ppm": (
                        case_flux_result.star_noise_ppm if case_flux_result else None
                    ),
                    # Phase 5.5-A (docs/ROADMAP.md): thread the detector's own diagnostic metadata
                    # (e.g. a `fallback` flag) through to the row dict -- see
                    # `_capped_row_metadata`'s docstring for the size-cap rationale.
                    "metadata": _capped_row_metadata(sandbox_result.detection_result.metadata),
                }
            )

        if elapsed_added >= remaining_budget_seconds:
            pool.cancel_pending()
            return StageOutcome(rows, elapsed_added, False, True, None)

    if (
        crash_tolerant
        and crash_fraction_gate
        and eval_count > 0
        and (crash_count / eval_count) > funnel_config.max_crash_fraction
    ):
        return StageOutcome(
            rows,
            elapsed_added,
            True,
            False,
            f"crash rate {crash_count}/{eval_count} exceeded max_crash_fraction "
            f"({funnel_config.max_crash_fraction}); last error: {last_crash_error}",
            crash_stdout=last_crash_stdout,
            crash_stderr=last_crash_stderr,
        )

    return StageOutcome(rows, elapsed_added, False, False, None)


def _run_property_probes(
    pool: CandidateWorkerPool | _InlineSandboxPool,
    star_cache: _PreparedStarCache,
    cache_dir: Path,
    seed: int,
    stage1_stars: list[DatasetStarEntry],
    cases: tuple[BenchmarkCase, ...],
    funnel_config: FunnelConfig,
    property_config: PropertyCheckConfig,
    stage1_rows: list[dict],
    remaining_budget_seconds: float,
) -> tuple[list[PropertyViolation], float]:
    """Phase 3 (docs/ROADMAP.md item 3.2). Returns `(violations, elapsed_seconds_added)`. At most
    TWO extra sandbox calls per candidate (a time-shift probe and a determinism/repeat probe), both
    submitted to `pool` together and awaited via `Future.result()` -- called only once per
    candidate (right after stage1), so there is no dispatch-overlap benefit to gain from
    `as_completed` here the way `_run_stage` needs it across dozens/hundreds of items.

    Deliberately never emits an `EvaluationEvent` and never appends to any row list that becomes
    part of stage1's persisted results (`stage1_rows` is read-only input here, not mutated) --
    these two synthetic probe items have no place in `evaluation_events`: a resumed run
    reconstructs `completed_rows` from that table keyed by `(tic_id, case_label, seed)`, and a
    persisted probe row would be replayed as phantom completed stage1 work on the next resume
    attempt. The accepted cost of NOT persisting them: probes re-run on every `--resume` of a
    candidate that reaches this point, a small permanent per-resume cost, judged worth it to avoid
    corrupting the stage1 resume-reconstruction contract.

    Probe target is the first entry of `stage1_stars` that actually has an "easy"-case row in
    `stage1_rows` (NOT unconditionally `stage1_stars[0]` -- if that star's row is missing, e.g. a
    download/clean-infra skip, falling back to the next star instead of silently giving up avoids
    disabling both probes for every candidate in the whole run over one bad star). The strongest
    injected signal ("easy", least ambiguous period) is used specifically so a violation is
    maximally unlikely to be a false positive from a hard, weak, or coincidentally-poorly-phased
    case.

    `remaining_budget_seconds` (`max_candidate_runtime_seconds - cumulative_seconds` as of right
    after stage1): if `<= 0`, the probes are skipped entirely (no sandbox calls submitted) rather
    than dispatched anyway -- dispatching into an already-exhausted budget would let the overshoot
    get folded into `cumulative_seconds` and then misattributed to STAGE2's own budget check (which
    runs next and has no way to know the overshoot actually happened during stage1's property
    probes). The caller additionally re-checks the budget after this call returns and attributes
    any overshoot from the probes themselves to stage1 explicitly -- see `_run_funnel_stages`.

    A probe that errors, times out, or resolves `None` (prepare failure or pool cancellation) is
    SKIPPED, not treated as a violation -- `check_time_shift`'s "shifted is None" violation branch
    is reserved for a probe that ran the sandbox successfully and the detector legitimately
    reported nothing, which is a real signal; an infra failure carries none."""
    violations: list[PropertyViolation] = []
    elapsed_added = 0.0

    if property_config.constant_score_enabled:
        constant_violation = check_constant_score(stage1_rows, property_config)
        if constant_violation is not None:
            violations.append(constant_violation)

    if not stage1_stars:
        return violations, elapsed_added
    easy_case = next((c for c in cases if c.label == "easy"), None)
    if easy_case is None:
        return violations, elapsed_added
    if not property_config.time_shift_enabled and not property_config.determinism_enabled:
        return violations, elapsed_added
    if remaining_budget_seconds <= 0:
        # Budget is already exhausted from stage1 alone -- don't dispatch anything that would
        # overshoot further and get misattributed to stage2's budget check.
        return violations, elapsed_added

    target_entry: DatasetStarEntry | None = None
    baseline_row: dict | None = None
    for entry in stage1_stars:
        row = next(
            (
                r
                for r in stage1_rows
                if r["tic_id"] == entry.tic_id and r["case"] == "easy" and r["seed"] == seed
            ),
            None,
        )
        if row is not None:
            target_entry = entry
            baseline_row = row
            break
    if baseline_row is None or target_entry is None:
        # No stage1 star has an "easy" row at all (e.g. every star hit a crash-tolerant infra skip,
        # or a resumed stage1 didn't cover this exact seed) -- nothing to compare a probe against.
        return violations, elapsed_added

    # Synthetic case labels embed the actual shift value / a distinct suffix -- NOT bare constant
    # strings -- so the shared-.npz cache (sandbox/pool.py's `_shared_npz_key`, keyed on
    # `(tic_id, resolved_sector, case.label, seed)`, NOT array contents) can never serve a stale
    # array under a key that survived a config change to `time_shift_days`.
    shift_case = replace(easy_case, label=f"easy__propshift_{property_config.time_shift_days:g}")
    repeat_case = replace(easy_case, label="easy__proprepeat")

    def _prepare_shift(item: tuple) -> tuple:
        entry, _case, sd = item
        time_arr, case_flux, flux_err, result = star_cache.get_or_prepare_case_flux(
            entry, easy_case, seed, seed, cache_dir, None
        )
        # Reuses the real cached "easy" case flux (cache hit, no re-injection) -- only the time
        # axis handed to the sandbox is shifted; the underlying array in the star cache is
        # untouched (a fresh array is returned here, never mutated in place).
        return time_arr + property_config.time_shift_days, case_flux, flux_err, result

    def _prepare_repeat(item: tuple) -> tuple:
        entry, _case, sd = item
        return star_cache.get_or_prepare_case_flux(entry, easy_case, seed, seed, cache_dir, None)

    probe_timeout_resolver = make_timeout_resolver(
        funnel_config.per_star_timeout_seconds, funnel_config.timeout_scaling
    )
    futures: dict[str, object] = {}
    if property_config.time_shift_enabled:
        futures["shift"] = pool.submit(
            (target_entry, shift_case, seed),
            _prepare_shift,
            funnel_config.per_star_timeout_seconds,
            timeout_resolver=probe_timeout_resolver,
        )
    if property_config.determinism_enabled:
        futures["repeat"] = pool.submit(
            (target_entry, repeat_case, seed),
            _prepare_repeat,
            funnel_config.per_star_timeout_seconds,
            timeout_resolver=probe_timeout_resolver,
        )

    results: dict[str, tuple | None] = {}
    for key, future in futures.items():
        result = future.result()
        results[key] = result
        if result is not None:
            _entry, _case, _sd, _case_flux_result, sandbox_result = result
            if not sandbox_result.killed_by_shutdown:
                elapsed_added += sandbox_result.elapsed_seconds

    if property_config.time_shift_enabled:
        shift_result = results.get("shift")
        if shift_result is not None:
            _entry, _case, _sd, _case_flux_result, sandbox_result = shift_result
            if sandbox_result.error is None:
                candidates = sandbox_result.detection_result.candidates
                top = candidates[0] if candidates else None
                shifted_period = top.period_days if top else None
                time_shift_violation = check_time_shift(
                    baseline_row.get("recovered_period_days"), shifted_period, property_config
                )
                if time_shift_violation is not None:
                    violations.append(time_shift_violation)

    if property_config.determinism_enabled:
        repeat_result = results.get("repeat")
        if repeat_result is not None:
            _entry, _case, _sd, _case_flux_result, sandbox_result = repeat_result
            if sandbox_result.error is None:
                candidates = sandbox_result.detection_result.candidates
                top = candidates[0] if candidates else None
                repeat_period = top.period_days if top else None
                repeat_score = top.score if top else None
                determinism_violation = check_determinism(
                    (baseline_row.get("recovered_period_days"), baseline_row.get("top_score")),
                    (repeat_period, repeat_score),
                    property_config,
                )
                if determinism_violation is not None:
                    violations.append(determinism_violation)

    return violations, elapsed_added


def run_funnel(
    candidate_source: str,
    manifest: DatasetManifest,
    cache_dir: Path,
    seed: int,
    funnel_config: FunnelConfig,
    max_candidate_runtime_seconds: float,
    champion_recall_score: float | None,
    star_cache: _PreparedStarCache | None = None,
    max_concurrent_evaluations: int = 1,
    on_evaluation: Callable[[EvaluationEvent], None] | None = None,
    completed_by_stage: dict[str, dict[tuple[str, str, int], dict]] | None = None,
    pool: CandidateWorkerPool | _InlineSandboxPool | None = None,
    property_config: PropertyCheckConfig | None = None,
) -> CandidateFunnelResult:
    """Stage 0-3 staged funnel. Only ever reads `manifest.stars_in_split(SplitName.DEV)` /
    `(SplitName.VALIDATION)` -- no parameter here accepts or can express SplitName.HOLDOUT, so
    the holdout split is unreachable from this function by construction. Do not add a parameter
    that threads the raw manifest or a holdout split into this function without re-reviewing
    that invariant.

    `star_cache`: pass a shared `_PreparedStarCache` (see evolution/loop.py) so repeated candidates
    across a generation/run reuse cleaned star data. Defaults to a fresh, single-use cache when
    omitted (e.g. in tests/one-off calls) -- functionally identical to no caching at all.

    `on_evaluation`: optional callback invoked once per (star, case, seed) work item, right after
    its sandbox invocation returns -- see `EvaluationEvent`. Passed through unchanged to every
    `_run_stage` call below, each supplying its own stage name.

    `completed_by_stage`: per-evaluation idempotent resume -- `{"stage1": {...}, "stage2": {...},
    "stage3": {...}}`, each value a `(tic_id, case_label, seed) -> row` mapping from
    `EvolutionStore.get_completed_evaluation_rows`. Only stages with recorded history need be
    present; passed straight through to the matching `_run_stage` call as `completed_rows`. `None`
    (the default) behaves exactly as before this feature existed. Stage0 is always re-run
    unconditionally regardless of this parameter -- it's a static, instant, no-I/O check with no
    `evaluation_events` row and nothing to skip.

    `pool` (2026-08-23, persistent-worker-pool work): a `CandidateWorkerPool` scoped to ONE
    candidate's whole lifetime (spawned/torn down by the caller -- see evolution/loop.py, the only
    place one should be constructed). When omitted (the default, used by every test in this suite
    and any other direct caller that doesn't manage a pool itself), `run_funnel` transparently
    constructs and tears down its own thread-based `_InlineSandboxPool` -- functionally identical
    to the OLD concurrent-batch dispatch (still calling the module-level `run_candidate_in_sandbox`
    name, so existing `monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", ...)` tests keep
    working unmodified). Real subprocess-pool concurrency -- the actual performance win this whole
    mechanism exists for -- only happens when a caller explicitly passes a real
    `CandidateWorkerPool`; `evolution/loop.py` and `scripts/benchmark_eval_throughput.py` both do.

    `property_config` (Phase 3, docs/ROADMAP.md item 3.2): property/invariant checks run cheaply
    right after stage1 -- constant-score rejection, time-shift invariance, determinism (see
    `property_checks.py` and `_run_property_probes`). Defaults to a fresh, DISABLED
    `PropertyCheckConfig()` when omitted, making every existing caller/test a byte-for-byte no-op:
    zero extra sandbox calls, `CandidateFunnelResult.property_violations` stays `None`. Deliberately
    NOT wired into `evolution/loop.py::run_evolution` or `cli/main.py` by this same change -- that
    wiring is a follow-up PR (see this PR's description)."""
    violations = validate_candidate_source(candidate_source)
    if violations:
        return CandidateFunnelResult(
            "stage0", False, {}, None, "; ".join(violations), False, violations
        )

    if star_cache is None:
        star_cache = _PreparedStarCache()
    effective_property_config = (
        property_config if property_config is not None else PropertyCheckConfig()
    )

    # Dedicated scratch dir for sandbox invocations (2026-08-23), instead of the OS temp root --
    # lets a targeted antivirus path exclusion cover exactly where untrusted LLM-generated
    # candidate code is written and executed, without excluding the whole system temp folder (a
    # real security regression: excludes scanning of everything else that lands there too).
    # `cache_dir=None` is a real, exercised test pattern (the sandbox is fully faked in those
    # tests, so no real cache path is ever needed) -- falls back to the OS temp root.
    sandbox_tmp_root = Path(cache_dir) / "sandbox_tmp" if cache_dir is not None else None

    if pool is not None:
        return _run_funnel_stages(
            pool,
            candidate_source,
            manifest,
            cache_dir,
            seed,
            funnel_config,
            max_candidate_runtime_seconds,
            champion_recall_score,
            star_cache,
            on_evaluation,
            completed_by_stage,
            effective_property_config,
        )

    with _InlineSandboxPool(
        candidate_source,
        max(1, max_concurrent_evaluations),
        sandbox_fn=run_candidate_in_sandbox,
        tmp_dir_root=sandbox_tmp_root,
    ) as inline_pool:
        return _run_funnel_stages(
            inline_pool,
            candidate_source,
            manifest,
            cache_dir,
            seed,
            funnel_config,
            max_candidate_runtime_seconds,
            champion_recall_score,
            star_cache,
            on_evaluation,
            completed_by_stage,
            effective_property_config,
        )


def _run_funnel_stages(
    pool: CandidateWorkerPool | _InlineSandboxPool,
    candidate_source: str,
    manifest: DatasetManifest,
    cache_dir: Path,
    seed: int,
    funnel_config: FunnelConfig,
    max_candidate_runtime_seconds: float,
    champion_recall_score: float | None,
    star_cache: _PreparedStarCache,
    on_evaluation: Callable[[EvaluationEvent], None] | None,
    completed_by_stage: dict[str, dict[tuple[str, str, int], dict]] | None,
    property_config: PropertyCheckConfig | None = None,
) -> CandidateFunnelResult:
    """Stage 1-3 body, extracted from `run_funnel` so both the real-pool and fallback-pool paths
    share it verbatim -- `pool` is always live/entered by the time this runs. Stage0's static
    check and `star_cache` defaulting stay in `run_funnel` itself (they don't need a pool)."""
    cumulative_seconds = 0.0
    stage_runtimes: dict[str, float] = {}

    pre_stage3_cases = (
        tuple(c for c in DEFAULT_CASES if c.rp_rs is not None)
        if funnel_config.skip_control_before_stage3
        else DEFAULT_CASES
    )
    stage3_seeds = tuple(
        seed + 1000 * i for i in range(max(1, funnel_config.stage3_injection_seeds))
    )
    stage3_control_seeds = control_realization_seeds(seed, funnel_config.stage3_control_seeds)

    dev_stars = manifest.stars_in_split(SplitName.DEV)
    stage1_stars = dev_stars[: funnel_config.stage1_n_dev_stars]

    stage1_outcome = _run_stage(
        candidate_source,
        stage1_stars,
        cache_dir,
        seed,
        funnel_config,
        max_candidate_runtime_seconds - cumulative_seconds,
        star_cache,
        cases=pre_stage3_cases,
        pool=pool,
        stage_name="stage1",
        on_evaluation=on_evaluation,
        completed_rows=(completed_by_stage or {}).get("stage1"),
    )
    cumulative_seconds += stage1_outcome.elapsed_seconds_added
    stage_runtimes["stage1"] = stage1_outcome.elapsed_seconds_added
    if stage1_outcome.runtime_exceeded:
        return CandidateFunnelResult(
            "stage1",
            False,
            {},
            None,
            "candidate runtime budget exceeded",
            True,
            [],
            stage_runtimes=stage_runtimes,
        )
    if stage1_outcome.crashed:
        return CandidateFunnelResult(
            "stage1",
            False,
            {},
            None,
            f"crashed on stage1 smoke test: {stage1_outcome.crash_error}",
            False,
            [],
            stage_runtimes=stage_runtimes,
            error_stdout=stage1_outcome.crash_stdout,
            error_stderr=stage1_outcome.crash_stderr,
        )

    effective_property_config = (
        property_config if property_config is not None else PropertyCheckConfig()
    )
    if effective_property_config.enabled:
        property_violations, probe_seconds = _run_property_probes(
            pool,
            star_cache,
            cache_dir,
            seed,
            stage1_stars,
            pre_stage3_cases,
            funnel_config,
            effective_property_config,
            stage1_outcome.rows,
            max_candidate_runtime_seconds - cumulative_seconds,
        )
        cumulative_seconds += probe_seconds
        stage_runtimes["stage1"] = stage_runtimes["stage1"] + probe_seconds
        # Attribute an overshoot caused by the probes themselves to stage1 explicitly -- otherwise
        # stage2's OWN pre-dispatch budget check (fed a now-negative remaining budget) would trip
        # first and misreport this as a stage2 rejection, even though the overshoot happened here.
        if cumulative_seconds >= max_candidate_runtime_seconds:
            return CandidateFunnelResult(
                "stage1",
                False,
                {},
                None,
                "candidate runtime budget exceeded",
                True,
                [],
                stage_runtimes=stage_runtimes,
            )
        if property_violations:
            return CandidateFunnelResult(
                "stage1",
                False,
                {},
                None,
                format_property_violations(property_violations),
                False,
                [],
                stage_runtimes=stage_runtimes,
                property_violations=[v.kind for v in property_violations],
            )

    stage2_outcome = _run_stage(
        candidate_source,
        dev_stars,
        cache_dir,
        seed,
        funnel_config,
        max_candidate_runtime_seconds - cumulative_seconds,
        star_cache,
        crash_tolerant=True,
        cases=pre_stage3_cases,
        pool=pool,
        stage_name="stage2",
        on_evaluation=on_evaluation,
        completed_rows=(completed_by_stage or {}).get("stage2"),
    )
    stage2_rows = stage2_outcome.rows
    cumulative_seconds += stage2_outcome.elapsed_seconds_added
    stage_runtimes["stage2"] = stage2_outcome.elapsed_seconds_added
    if stage2_outcome.runtime_exceeded:
        return CandidateFunnelResult(
            "stage2",
            False,
            {},
            None,
            "candidate runtime budget exceeded",
            True,
            [],
            stage_runtimes=stage_runtimes,
        )
    if stage2_outcome.crashed:
        return CandidateFunnelResult(
            "stage2",
            False,
            {},
            None,
            f"crashed on stage2 development benchmark: {stage2_outcome.crash_error}",
            False,
            [],
            stage_runtimes=stage_runtimes,
            error_stdout=stage2_outcome.crash_stdout,
            error_stderr=stage2_outcome.crash_stderr,
        )

    stage2_recall_df = recall_by_case(pd.DataFrame(stage2_rows))
    stage2_score = recall_score_from_recall_by_case(stage2_recall_df)
    stage_metrics = {"stage2": stage2_recall_df.to_dict(orient="records")}

    threshold = (
        funnel_config.dev_promotion_fraction * champion_recall_score
        if champion_recall_score
        else 0.0
    )
    if stage2_score < threshold:
        return CandidateFunnelResult(
            "stage2",
            False,
            stage_metrics,
            stage2_score,
            None,
            False,
            [],
            stage_runtimes=stage_runtimes,
        )

    # Phase 5.5-F: stage3 is now TWO `_run_stage` calls sharing one resume bucket, so the stored
    # rows must be PARTITIONED between them by case label before either runs.
    #
    # This is not tidiness -- it is a correctness requirement. `_run_stage`'s resume path
    # iterates the WHOLE `completed_rows` dict unconditionally (not just the entries matching its
    # own work items) and folds every entry into `rows`/`eval_count`/`crash_count`/
    # `elapsed_added`. Handing both calls the same unpartitioned "stage3" dict would therefore
    # replay every completed row TWICE on `--resume` -- duplicating the entire stage, so recall
    # and far_real would both be computed over doubled data, and the runtime budget would be
    # charged twice for work done once.
    stage3_completed = (completed_by_stage or {}).get("stage3") or {}
    stage3_recall_completed = {
        key: ev for key, ev in stage3_completed.items() if key[1] != REAL_FAR_CASE.label
    }
    stage3_real_far_completed = {
        key: ev for key, ev in stage3_completed.items() if key[1] == REAL_FAR_CASE.label
    }

    validation_stars = manifest.stars_in_split(SplitName.VALIDATION)
    stage3_outcome = _run_stage(
        candidate_source,
        validation_stars,
        cache_dir,
        seed,
        funnel_config,
        max_candidate_runtime_seconds - cumulative_seconds,
        star_cache,
        crash_tolerant=True,
        pool=pool,
        seeds=stage3_seeds,
        control_seeds=stage3_control_seeds,
        stage_name="stage3",
        on_evaluation=on_evaluation,
        completed_rows=stage3_recall_completed or None,
    )
    stage3_rows = stage3_outcome.rows
    cumulative_seconds += stage3_outcome.elapsed_seconds_added
    stage_runtimes["stage3"] = stage3_outcome.elapsed_seconds_added
    if stage3_outcome.runtime_exceeded:
        return CandidateFunnelResult(
            "stage3",
            False,
            stage_metrics,
            stage2_score,
            "candidate runtime budget exceeded",
            True,
            [],
            stage3_rows,
            stage_runtimes=stage_runtimes,
        )
    if stage3_outcome.crashed:
        return CandidateFunnelResult(
            "stage3",
            False,
            stage_metrics,
            stage2_score,
            f"crashed on stage3 validation benchmark: {stage3_outcome.crash_error}",
            False,
            [],
            stage3_rows,
            stage_runtimes=stage_runtimes,
            error_stdout=stage3_outcome.crash_stdout,
            error_stderr=stage3_outcome.crash_stderr,
        )

    # --- Phase 5.5-F: the real_far sub-pass -----------------------------------------------------
    #
    # A SECOND `_run_stage` call, not a widening of the one above, because `_run_stage` builds its
    # work items as `star_entries x cases x seeds` from ONE star list -- and this axis is measured
    # on DEV stars while the pass above runs on VALIDATION stars. Enumerating both from a single
    # widened star list would cross-produce every case against every star (injecting transits into
    # DEV stars and inverting VALIDATION ones), which is not what either axis means.
    #
    # `stage_name="stage3"` so its rows land in the SAME resume bucket as the recall pass and a
    # `--resume` reconstructs both together from one `get_completed_evaluation_rows` call.
    real_far_crash_fraction: float | None = None
    if funnel_config.real_far_enabled:
        real_far_outcome = _run_stage(
            candidate_source,
            real_far_stars(manifest, seed, funnel_config.real_far_n_stars),
            cache_dir,
            seed,
            funnel_config,
            # The SAME remaining budget, not a separate allowance. A candidate too slow to afford
            # 40 more evaluations should score fitness=None, not be quietly exempted from the
            # penalty -- an exemption would make "be slow" a way to dodge the real-noise axis.
            max_candidate_runtime_seconds - cumulative_seconds,
            star_cache,
            crash_tolerant=True,
            pool=pool,
            cases=(REAL_FAR_CASE,),
            seeds=real_far_realization_seeds(seed),
            stage_name="stage3",
            on_evaluation=on_evaluation,
            completed_rows=stage3_real_far_completed or None,
            # A crash here is the MEASUREMENT, not grounds to abort -- see _run_stage's docstring.
            crash_fraction_gate=False,
        )
        stage3_rows = stage3_rows + real_far_outcome.rows
        cumulative_seconds += real_far_outcome.elapsed_seconds_added
        # A SEPARATE runtime key: "stage3" stays the recall pass alone so its value remains
        # comparable with every historical run's stage3 timing.
        stage_runtimes["stage3_real_far"] = real_far_outcome.elapsed_seconds_added
        if real_far_outcome.runtime_exceeded:
            return CandidateFunnelResult(
                "stage3",
                False,
                stage_metrics,
                stage2_score,
                "candidate runtime budget exceeded during the real_far pass",
                True,
                [],
                stage3_rows,
                stage_runtimes=stage_runtimes,
            )
        # real_far's crash fraction is reported SEPARATELY and is deliberately NOT pooled into
        # the main stage3 `max_crash_fraction` denominator (that pooling is why `_run_stage` is
        # called twice rather than once): 40 real_far evals against stage3's 1,472 means a
        # candidate that crashes on EVERY inverted curve and none of the injected ones would read
        # a 2.7% pooled crash rate -- comfortably under the 0.5 threshold -- and sail through with
        # zero real_far rows and therefore zero penalty. Exactly the silent-exemption hole this
        # item exists to close.
        # Carried on its own typed field, NOT as a `stage_metrics` key -- that dict is
        # {stage_name: [records]} and loop.py builds a DataFrame from each value.
        n_real_far = len(real_far_outcome.rows)
        real_far_crash_fraction = (
            sum(1 for r in real_far_outcome.rows if r.get("crashed", False)) / n_real_far
            if n_real_far
            else None
        )

    # Only the INJECTED/CONTROL rows feed recall_by_case: a real_far row has no ground truth, so
    # including it would add a phantom "case" to the recall table.
    stage3_recall_df = recall_by_case(
        pd.DataFrame([r for r in stage3_rows if r["case"] != REAL_FAR_CASE.label])
    )
    stage3_score = recall_score_from_recall_by_case(stage3_recall_df)
    stage_metrics["stage3"] = stage3_recall_df.to_dict(orient="records")

    return CandidateFunnelResult(
        "stage3",
        True,
        stage_metrics,
        stage3_score,
        None,
        False,
        [],
        stage3_rows,
        stage_runtimes=stage_runtimes,
        real_far_crash_fraction=real_far_crash_fraction,
    )

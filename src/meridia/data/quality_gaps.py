"""Diagnostic (NOT a gate): measures how much of this pipeline's REAL cadence-exclusion
behavior overlaps an injected transit's window, for stars in this project's "few-transit
regime" (~2 observed transits per validation star, per `injection/sampling.py`'s period bounds).

`src/meridia/data/download.py::download_light_curve` calls lightkurve's `.download()`/`.read()`
with no explicit `quality_bitmask`, so lightkurve applies its own "default" bitmask (17087) at
FITS-parse time. But `preprocessing/clean.py::clean_light_curve` applies a SECOND, STRICTER
filter on the survivors: `lc_clean[lc_clean["quality"] == 0]` -- ANY quality bit set is dropped,
not just the bits `LIGHTKURVE_DEFAULT_BITMASK` covers (e.g. ApertureCosmic=64, Discontinuity=256,
CollateralCosmic=1024, Straylight=2048/4096, PlanetSearchExclude=8192, InsufficientTargets=32768
all survive lightkurve's own "default" but are dropped by `quality == 0`). So the REAL, effective
exclusion criterion this pipeline runs in production is `quality_raw != 0` -- equivalent to
lightkurve's "hardest" bitmask, 65535 -- not the "default" 17087 a naive reading of the module
docstrings would assume. `PIPELINE_EFFECTIVE_BITMASK` is this module's PRIMARY, default metric;
`LIGHTKURVE_DEFAULT_BITMASK` is reported only for context, clearly labeled as not what this
pipeline runs.

QUARANTINE INVARIANT (same pattern as `evolution/tls_correlation.py`'s module docstring): nothing
this module computes -- `QualityGapIntervals`, `TransitGapOverlapResult`, any of their fields, or
any intermediate value computed here -- may ever be formatted into `diagnostic_metadata_notes` or
any other prompt-facing string list, or otherwise reach `src/meridia/llm/prompts.py` in any form.
This module's output is operator-facing only: `run_health.py`, the `meridia quality-gap-check`
CLI command, and `scripts/quality_gap_check.py` are allowed to name it openly; the LLM-facing
prompt path is not. `tests/test_llm_prompts.py` enforces the import side of this (an AST check
that `prompts.py` never imports this module), same structural defense as the TLS-correlation
quarantine, with the same documented residual gap (a pre-formatted string crossing the module
boundary as inert data).
"""

from __future__ import annotations

import itertools
import logging
import statistics
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from meridia.evaluation.benchmark import DEFAULT_CASES, CaseKind
from meridia.injection.sampling import (
    _transit_duration_days,
    impact_parameter_from_inclination,
    sample_base_params,
)

if TYPE_CHECKING:
    from meridia.data.cache import CacheManifest

logger = logging.getLogger(__name__)

LIGHTKURVE_DEFAULT_BITMASK = 17087  # lightkurve's own "default" preset -- reported for context
# only, NOT what this pipeline actually runs (see module
# docstring above).
# The real, effective exclusion criterion clean_light_curve applies: ANY quality bit set (not
# just bits covered by LIGHTKURVE_DEFAULT_BITMASK) is dropped -- equivalent to lightkurve's
# "hardest" bitmask (65535), i.e. `quality_raw != 0`. This is the PRIMARY metric this module
# measures.
PIPELINE_EFFECTIVE_BITMASK = 65535

# LEO-Vetter's (arXiv:2509.10619) "near a gap" convention, reused here as a STARTING parameter --
# not validated for this project's specific quality-mask-driven gap mechanism (this project's
# gaps come from a stricter-than-lightkurve-default quality filter, not the raw-data-availability
# gaps LEO-Vetter's own convention was tuned against).
DEFAULT_OVERLAP_THRESHOLD_TRANSIT_DURATIONS = 2.0
# LEO-Vetter's own aggregate "affected" cutoff -- reused the same way, as a starting parameter.
DEFAULT_AGGREGATE_FLAG_FRACTION = 0.5
# The injection-parameter sampling seed `meridia quality-gap-check`/`scripts/quality_gap_check.py`
# default to (must match the campaign's own `--seed`, conventionally 42 -- see
# `cli/main.py::quality_gap_check_command`/`evolve`'s own `--seed` default). `run_health.py`'s
# DB-wide aggregate summary pins to this seed (and to `DEFAULT_OVERLAP_THRESHOLD_TRANSIT_DURATIONS`)
# so an exploratory sweep run with a different `--seed`/`--overlap-threshold` can't silently mix
# into that summary's count.
DEFAULT_SWEEP_SEED = 42


def load_raw_quality_lightcurve(local_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Reads the raw FITS file's TIME and QUALITY columns DIRECTLY off the first binary-table HDU
    via astropy, bypassing lightkurve's own row-dropping entirely -- deliberately NOT
    `lightkurve.read(local_path, quality_bitmask=0)`, even though that bitmask value looks like
    "keep everything" (0 is lightkurve's "none" sentinel). It isn't: lightkurve unconditionally
    drops any row with a NaN TIME value before any bitmask is even applied, REGARDLESS of the
    bitmask passed. On real TESS files those NaN-TIME rows are exactly the quality-flagged ones
    (verified on cached FITS for TIC 25155310 sector 1: raw FITS has 20076 rows, 815 with NaN
    TIME, all 815 also `quality != 0`) -- so `lk.read(..., quality_bitmask=0)` silently returned
    only 19261 of the true 20076 raw rows, undercounting `n_cadences_total`/`n_cadences_excluded`
    by exactly the NaN-TIME rows it dropped before we ever got a chance to count them.

    No network I/O: `local_path` (`CacheManifestEntry.local_path`) is the raw, unmasked FITS file
    already on disk from prewarm/evolve -- nothing in this codebase ever rewrites it.

    Distinct from `clean_light_curve`'s input, which has already had masking applied at
    FITS-parse time by whatever bitmask `download_light_curve` used (lightkurve's own "default",
    17087) and so cannot recover cadences that parse already dropped.

    Returns `(time_raw, quality_raw)` -- ALL raw rows, including any with NaN TIME.
    `compute_quality_gap_intervals` is responsible for folding NaN-TIME rows into its exclusion
    accounting (see that function's docstring)."""
    from astropy.io import fits

    with fits.open(local_path) as hdul:
        data = hdul[1].data
        time_raw = np.asarray(data["TIME"], dtype=float)
        quality_raw = np.asarray(data["QUALITY"], dtype=np.int64)
    return time_raw, quality_raw


@dataclass
class QualityGapIntervals:
    bitmask: int
    n_cadences_total: int
    n_cadences_excluded: int
    gap_start_times: np.ndarray
    gap_end_times: np.ndarray
    total_gap_days: float


def compute_quality_gap_intervals(
    time_raw: np.ndarray,
    quality_raw: np.ndarray,
    bitmask: int = PIPELINE_EFFECTIVE_BITMASK,
) -> QualityGapIntervals:
    """Finds contiguous runs of cadences where `(quality_raw & bitmask) != 0` (note: bitmask=
    65535 makes this equivalent to `quality_raw != 0`, matching `clean_light_curve`'s real
    behavior) and merges each run of adjacent excluded-cadence ARRAY INDICES into ONE gap
    interval -- a single quality event (e.g. one momentum dump) spans several consecutive
    cadences and should read as one gap, not one-per-cadence.

    NaN TIME cadences: `time_raw` (from `load_raw_quality_lightcurve`) can contain NaN, and on
    real TESS files a NaN-TIME cadence is always quality-flagged too -- but this function ORs a
    NaN-TIME mask into `excluded` explicitly rather than relying on that correlation, so a
    NaN-TIME cadence is counted as excluded even in the hypothetical case its quality happens to
    read 0. `n_cadences_total`/`n_cadences_excluded` therefore reflect every raw row, NaN-TIME
    ones included -- this is the fix for the undercount `lightkurve.read(..., quality_bitmask=0)`
    used to produce by silently dropping NaN-TIME rows before they could be counted at all.

    Gap interval start/end times fall back to the nearest non-NaN TIME within a run when the
    run's own first/last cadence has NaN TIME. A gap's `total_gap_days` contribution is normally
    `time_raw[end] - time_raw[start]`, which reads 0.0 for a single isolated excluded cadence (or
    NaN when an entire run has no valid TIME at all) -- both cases fall back to an estimate of
    `median_inter_cadence_spacing_days * n_cadences_in_run`, using the median spacing between
    consecutive valid-TIME cadences elsewhere in the light curve as a proxy for one cadence's own
    time width, so `total_gap_days` can never silently read near-zero (or NaN) while
    `n_cadences_excluded` is large.

    NaN-FLUX cadences are a SEPARATE exclusion mechanism (`remove_nans()`, applied independently
    of the quality column, on the flux array not modeled here at all) -- this function only
    excludes on the quality bitmask and NaN TIME, never on flux value, so it must not be read as
    reproducing `clean_light_curve`'s full exclusion set."""
    time_raw = np.asarray(time_raw, dtype=float)
    quality_raw = np.asarray(quality_raw, dtype=np.int64)
    n_total = len(time_raw)

    if bitmask == 0:
        excluded = np.zeros(n_total, dtype=bool)
    else:
        excluded = (quality_raw & bitmask) != 0
    nan_time = np.isnan(time_raw)
    excluded = excluded | nan_time
    valid_time = ~nan_time

    if valid_time.sum() >= 2:
        diffs = np.diff(np.sort(time_raw[valid_time]))
        diffs = diffs[diffs > 0]
        median_cadence_days = float(np.median(diffs)) if len(diffs) else 0.0
    else:
        median_cadence_days = 0.0

    gap_starts: list[float] = []
    gap_ends: list[float] = []
    total_gap_days = 0.0

    i = 0
    while i < n_total:
        if not excluded[i]:
            i += 1
            continue
        j = i
        while j + 1 < n_total and excluded[j + 1]:
            j += 1
        run_valid_idx = [k for k in range(i, j + 1) if valid_time[k]]
        n_run = j - i + 1
        if run_valid_idx:
            start_t = float(time_raw[run_valid_idx[0]])
            end_t = float(time_raw[run_valid_idx[-1]])
            duration = end_t - start_t
            if duration <= 0.0:
                duration = median_cadence_days * n_run
        else:
            # Entire run has no valid TIME -- no start/end timestamp to anchor an interval on;
            # still contribute a non-zero duration estimate so total_gap_days doesn't silently
            # ignore this run.
            start_t = float("nan")
            end_t = float("nan")
            duration = median_cadence_days * n_run
        gap_starts.append(start_t)
        gap_ends.append(end_t)
        total_gap_days += duration
        i = j + 1

    return QualityGapIntervals(
        bitmask=bitmask,
        n_cadences_total=n_total,
        n_cadences_excluded=int(excluded.sum()),
        gap_start_times=np.array(gap_starts, dtype=float),
        gap_end_times=np.array(gap_ends, dtype=float),
        total_gap_days=total_gap_days,
    )


@dataclass
class TransitGapOverlapResult:
    case_label: str  # which DEFAULT_CASES tier this duration/overlap result is for
    rp_rs: float
    duration_days: float
    n_transits_observed: int
    n_transits_overlapping_gap: int
    fraction_transits_affected: float | None  # None (not 0.0) when n_transits_observed == 0
    overlap_threshold_transit_durations: float


def _enumerate_transit_epochs(
    t0_btjd: float,
    period_days: float,
    observation_start_btjd: float,
    observation_end_btjd: float,
) -> list[float]:
    """Every `t0_btjd + n*period_days` (integer n, positive/negative/zero) falling within
    [observation_start_btjd, observation_end_btjd] inclusive. `t0_btjd` may precede
    `observation_start_btjd` -- `sample_base_params` anchors t0 to `time[0] +
    uniform(0, period_days)`, which is always >= observation_start_btjd for the star it was
    sampled against, but a caller may legitimately pass a different observation window (e.g. the
    raw, wider pre-cleaning baseline), so this does not assume t0 >= observation_start_btjd."""
    if period_days <= 0:
        raise ValueError(f"period_days must be positive, got {period_days}")

    n_min = int(np.ceil((observation_start_btjd - t0_btjd) / period_days - 1e-9))
    epochs: list[float] = []
    for n in itertools.count(n_min):
        epoch = t0_btjd + n * period_days
        if epoch > observation_end_btjd + 1e-9:
            break
        if epoch >= observation_start_btjd - 1e-9:
            epochs.append(epoch)
    return epochs


def _overlaps_any_gap(window_start: float, window_end: float, gaps: QualityGapIntervals) -> bool:
    """Interval overlap (not point containment), inclusive at the boundary: a window edge landing
    EXACTLY on a gap edge counts as overlapping."""
    for gap_start, gap_end in zip(gaps.gap_start_times, gaps.gap_end_times, strict=False):
        if window_start <= gap_end and window_end >= gap_start:
            return True
    return False


def compute_transit_gap_overlap(
    gaps: QualityGapIntervals,
    observation_start_btjd: float,
    observation_end_btjd: float,
    t0_btjd: float,
    period_days: float,
    duration_days: float,
    case_label: str,
    rp_rs: float,
    overlap_threshold_transit_durations: float = DEFAULT_OVERLAP_THRESHOLD_TRANSIT_DURATIONS,
) -> TransitGapOverlapResult:
    """Enumerates transit epochs `t0_btjd + n*period_days` falling within
    [observation_start_btjd, observation_end_btjd], then checks whether each epoch's window
    [epoch - threshold*duration, epoch + threshold*duration] overlaps ANY gap interval (interval
    overlap, inclusive at the boundary -- see `_overlaps_any_gap`)."""
    epochs = _enumerate_transit_epochs(
        t0_btjd, period_days, observation_start_btjd, observation_end_btjd
    )
    half_window = overlap_threshold_transit_durations * duration_days

    n_overlapping = 0
    for epoch in epochs:
        if _overlaps_any_gap(epoch - half_window, epoch + half_window, gaps):
            n_overlapping += 1

    n_observed = len(epochs)
    fraction = (n_overlapping / n_observed) if n_observed > 0 else None

    return TransitGapOverlapResult(
        case_label=case_label,
        rp_rs=rp_rs,
        duration_days=duration_days,
        n_transits_observed=n_observed,
        n_transits_overlapping_gap=n_overlapping,
        fraction_transits_affected=fraction,
        overlap_threshold_transit_durations=overlap_threshold_transit_durations,
    )


@dataclass
class QualityGapCheckResult:
    tic_id: str
    resolved_sector: int | None
    gaps: QualityGapIntervals
    per_case: list[TransitGapOverlapResult] = field(default_factory=list)
    seed: int | None = None
    preprocessing_version: str | None = None


def run_quality_gap_check_for_star(
    tic_id: str,
    resolved_sector: int | None,
    local_path: str,
    *,
    seed: int | None = None,
    time_clean: np.ndarray | None = None,
    preprocessing_version: str | None = None,
    bitmask: int = PIPELINE_EFFECTIVE_BITMASK,
    overlap_threshold_transit_durations: float = DEFAULT_OVERLAP_THRESHOLD_TRANSIT_DURATIONS,
) -> QualityGapCheckResult:
    """Orchestrates: `load_raw_quality_lightcurve` -> `compute_quality_gap_intervals`, and, when
    `seed` is given, `sample_base_params(tic_id, time_clean, seed)` -> `compute_transit_gap_overlap`
    ONCE PER `DEFAULT_CASES` INJECTED TIER (control's `rp_rs=None` is skipped -- there is no
    injected transit to check overlap for), using each tier's own `rp_rs` to compute duration via
    `_transit_duration_days` -- duration is NOT safely approximable by one representative rp_rs
    near grazing configurations (impact parameter b sampled up to 1.0), so this must be computed
    per case, not once.

    `time_clean`/`preprocessing_version` are required together iff `seed` is not None (raises
    ValueError otherwise) -- `sample_base_params` is a pure function of `(tic_id, time, seed)`
    where `time` comes from `clean_light_curve`'s output, so the sampled params are implicitly
    dependent on `PREPROCESSING_VERSION`; both must be supplied together so the caller can
    persist `preprocessing_version` alongside the result for future staleness detection."""
    if seed is not None and (time_clean is None or preprocessing_version is None):
        raise ValueError(
            "time_clean and preprocessing_version are required together when seed is given"
        )
    if seed is None and (time_clean is not None or preprocessing_version is not None):
        raise ValueError(
            "time_clean/preprocessing_version were given but seed is None -- pass seed to use them"
        )

    time_raw, quality_raw = load_raw_quality_lightcurve(local_path)

    gaps = compute_quality_gap_intervals(time_raw, quality_raw, bitmask)

    per_case: list[TransitGapOverlapResult] = []
    if seed is not None:
        base_params = sample_base_params(tic_id, time_clean, seed)
        b = impact_parameter_from_inclination(
            base_params.a_rs, base_params.inclination_deg, base_params.ecc, base_params.w_deg
        )
        # Anchored to the CLEANED time array's own start/end -- matching what `sample_base_params`
        # anchored `t0_btjd` to (`time_clean[0]`) and what the real detector pipeline actually
        # observes -- NOT `time_raw`'s wider, unmasked baseline. If a star's leading/trailing
        # cadences are quality-flagged, `time_raw` is wider than `time_clean`, and using it here
        # would count an epoch in that widened margin as "observed" even though it falls outside
        # the real observation window, inflating `n_transits_observed` and biasing
        # `fraction_transits_affected` downward.
        observation_start = float(time_clean[0])
        observation_end = float(time_clean[-1])
        for case in DEFAULT_CASES:
            if case.kind is not CaseKind.INJECTED:  # e.g. control -- no injected transit to check
                continue
            duration_days = _transit_duration_days(
                base_params.period_days,
                base_params.a_rs,
                b,
                case.rp_rs,
                base_params.ecc,
                base_params.w_deg,
            )
            per_case.append(
                compute_transit_gap_overlap(
                    gaps,
                    observation_start,
                    observation_end,
                    base_params.t0_btjd,
                    base_params.period_days,
                    duration_days,
                    case.label,
                    case.rp_rs,
                    overlap_threshold_transit_durations,
                )
            )

    return QualityGapCheckResult(
        tic_id=tic_id,
        resolved_sector=resolved_sector,
        gaps=gaps,
        per_case=per_case,
        seed=seed,
        preprocessing_version=preprocessing_version,
    )


# --- Sweep orchestration (shared by scripts/quality_gap_check.py and the `meridia
# quality-gap-check` CLI command -- deliberately one implementation, not duplicated logic) --------

_CASE_LABELS = [c.label for c in DEFAULT_CASES if c.rp_rs is not None]


@dataclass
class StarQualityGapCheck:
    tic_id: str
    resolved_sector: int | None
    cache_dir: str
    local_path: str
    result: QualityGapCheckResult


def _check_one_star(
    tic_id: str,
    resolved_sector: int | None,
    manifest: CacheManifest,
    seed: int,
    overlap_threshold_transit_durations: float,
    log: Callable[[str], None],
) -> StarQualityGapCheck | None:
    """Returns None (logged via `log`) on any per-star failure -- missing cache entry, deleted
    file, unreadable FITS, etc. -- mirroring `funnel.py`'s per-star `except Exception: return
    None` resilience precedent. Never raises: a single star's failure must not abort the sweep.

    Takes an already-constructed `manifest` (one per sweep, built by `run_quality_gap_sweep`)
    rather than a `cache_dir` to build its own from -- this sweep never writes to the cache, so
    the manifest never changes mid-sweep, and constructing a fresh `CacheManifest` per star would
    mean hundreds of redundant cross-process advisory-lock acquisitions and `manifest.json`
    re-parses over a sweep of hundreds of stars, contending with any concurrent
    `evolve`/prewarm process's real use of that lock."""
    from meridia.preprocessing.clean import clean_light_curve

    if resolved_sector is None:
        # A real, distinct condition from "cache entry missing": `DatasetStarEntry.resolved_sector`
        # is legitimately `int | None` (e.g. resolution never ran or found nothing), and
        # `CacheManifest.find` requires a concrete sector -- there is no cache lookup to even
        # attempt here, so don't blame a missing prewarm run for it.
        log(
            f"SKIP TIC {tic_id}: resolved_sector is None -- this diagnostic needs a resolved "
            "sector to look up a cache entry (no sector was resolved for this star, independent "
            "of whether prewarm has run)"
        )
        return None

    entry = manifest.find(tic_id, resolved_sector)
    if entry is None:
        log(
            f"SKIP TIC {tic_id} sector {resolved_sector}: no cache entry found (has "
            "prewarm_star_cache.py run for this manifest/cache_dir?)"
        )
        return None
    if not Path(entry.local_path).exists():
        log(
            f"SKIP TIC {tic_id} sector {resolved_sector}: cache entry points at "
            f"{entry.local_path!r}, which no longer exists on disk"
        )
        return None

    try:
        import lightkurve as lk

        lc = lk.read(entry.local_path)
        time_clean, _flux, _flux_err, report = clean_light_curve(lc)

        result = run_quality_gap_check_for_star(
            tic_id,
            resolved_sector,
            entry.local_path,
            seed=seed,
            time_clean=time_clean,
            preprocessing_version=report.version,
            overlap_threshold_transit_durations=overlap_threshold_transit_durations,
        )
    except Exception as exc:  # noqa: BLE001 -- any per-star failure is a skip, not an abort
        log(f"SKIP TIC {tic_id} sector {resolved_sector}: {exc!r}")
        return None

    return StarQualityGapCheck(
        tic_id=tic_id,
        resolved_sector=resolved_sector,
        cache_dir=str(manifest.cache_dir),
        local_path=entry.local_path,
        result=result,
    )


def _persist_star_check(store, star_check: StarQualityGapCheck) -> None:
    """One gap-interval-only row (seed/case_label NULL) plus one row per injected
    `DEFAULT_CASES` tier, so the gap-interval fields are queryable even by a caller uninterested
    in transit overlap."""
    gaps = star_check.result.gaps
    common = {
        "tic_id": star_check.tic_id,
        "resolved_sector": star_check.resolved_sector,
        "bitmask": gaps.bitmask,
        "n_cadences_total": gaps.n_cadences_total,
        "n_cadences_excluded": gaps.n_cadences_excluded,
        "n_gap_intervals": len(gaps.gap_start_times),
        "total_gap_days": gaps.total_gap_days,
        "preprocessing_version": star_check.result.preprocessing_version,
        "cache_dir": star_check.cache_dir,
        "local_path": star_check.local_path,
    }
    store.insert_quality_gap_check(
        seed=None,
        case_label=None,
        n_transits_observed=None,
        n_transits_overlapping_gap=None,
        fraction_transits_affected=None,
        overlap_threshold_transit_durations=None,
        rp_rs=None,
        duration_days=None,
        **common,
    )
    for case_result in star_check.result.per_case:
        store.insert_quality_gap_check(
            seed=star_check.result.seed,
            case_label=case_result.case_label,
            n_transits_observed=case_result.n_transits_observed,
            n_transits_overlapping_gap=case_result.n_transits_overlapping_gap,
            fraction_transits_affected=case_result.fraction_transits_affected,
            overlap_threshold_transit_durations=case_result.overlap_threshold_transit_durations,
            rp_rs=case_result.rp_rs,
            duration_days=case_result.duration_days,
            **common,
        )


def run_quality_gap_sweep(
    entries,
    cache_dir: Path,
    seed: int,
    overlap_threshold_transit_durations: float,
    store,
    log: Callable[[str], None] = print,
) -> list[StarQualityGapCheck]:
    """For every `entries` item (a `DatasetStarEntry`-shaped object with `.tic_id`/
    `.resolved_sector`), runs `_check_one_star` and persists every result via `store`
    (`EvolutionStore`). Assumes prewarm has already run -- never downloads. A per-star failure --
    in COMPUTATION (`_check_one_star`'s own try/except) or in PERSISTENCE (the DB insert below,
    e.g. a `sqlite3.OperationalError` from a concurrent `evolve` run holding the write lock) --
    is skipped (logged via `log`), not raised: the whole sweep completing, with as many stars
    persisted as possible, is the point. A single star's persist failure must not abort the sweep
    and silently discard every star after it.

    Builds ONE `CacheManifest` for the whole sweep (not one per star): this sweep never writes to
    the cache, so the manifest never changes mid-sweep, and reconstructing it per star would mean
    hundreds of redundant cross-process advisory-lock acquisitions and `manifest.json` re-parses
    over a sweep of hundreds of stars."""
    from meridia.data.cache import CacheManifest

    manifest = CacheManifest(cache_dir)

    checks: list[StarQualityGapCheck] = []
    for entry in entries:
        star_check = _check_one_star(
            entry.tic_id,
            entry.resolved_sector,
            manifest,
            seed,
            overlap_threshold_transit_durations,
            log,
        )
        if star_check is None:
            continue
        try:
            _persist_star_check(store, star_check)
        except Exception as exc:  # noqa: BLE001 -- a persist failure is a skip, not an abort
            log(f"SKIP-PERSIST TIC {entry.tic_id} sector {entry.resolved_sector}: {exc!r}")
            continue
        checks.append(star_check)
        log(f"{len(checks)}/{len(entries)} ok: TIC {entry.tic_id}")
    return checks


def format_quality_gap_sweep_summary(checks: list[StarQualityGapCheck]) -> str:
    """Human-readable aggregate summary of a sweep's results: n_stars, n_stars_with_any_gap,
    mean/median/max fraction_cadences_excluded, and PER CASE TIER (duration varies per case, so
    these cannot be collapsed into one number) n_stars_with_transit_overlap and
    n_stars_over_aggregate_threshold (LEO-Vetter's own >=50% "affected" cutoff), plus worst-
    offender TIC IDs."""
    lines = [f"n_stars={len(checks)}"]
    if not checks:
        return "\n".join(lines)

    fractions_excluded = []
    n_stars_with_any_gap = 0
    worst_excluded: list[tuple[str, float]] = []
    for c in checks:
        gaps = c.result.gaps
        frac = gaps.n_cadences_excluded / gaps.n_cadences_total if gaps.n_cadences_total else 0.0
        fractions_excluded.append(frac)
        if gaps.n_cadences_excluded > 0:
            n_stars_with_any_gap += 1
        worst_excluded.append((c.tic_id, frac))

    lines.append(f"n_stars_with_any_gap={n_stars_with_any_gap}")
    lines.append(
        f"fraction_cadences_excluded: mean={statistics.mean(fractions_excluded):.4f} "
        f"median={statistics.median(fractions_excluded):.4f} max={max(fractions_excluded):.4f}"
    )
    worst_excluded.sort(key=lambda t: t[1], reverse=True)
    lines.append(f"worst offenders (fraction_cadences_excluded): {worst_excluded[:5]}")

    for case_label in _CASE_LABELS:
        case_results = [
            (c.tic_id, cr)
            for c in checks
            for cr in c.result.per_case
            if cr.case_label == case_label
        ]
        if not case_results:
            continue
        n_with_overlap = sum(
            1
            for _tic, cr in case_results
            if cr.fraction_transits_affected is not None and cr.fraction_transits_affected > 0
        )
        n_over_threshold = sum(
            1
            for _tic, cr in case_results
            if cr.fraction_transits_affected is not None
            and cr.fraction_transits_affected >= DEFAULT_AGGREGATE_FLAG_FRACTION
        )
        worst_case = sorted(
            case_results, key=lambda t: (t[1].fraction_transits_affected or 0.0), reverse=True
        )[:5]
        lines.append(
            f"case={case_label}: n_stars_with_transit_overlap={n_with_overlap}, "
            f"n_stars_over_aggregate_threshold(>={DEFAULT_AGGREGATE_FLAG_FRACTION:.0%})="
            f"{n_over_threshold}, worst offenders="
            f"{[(tic, cr.fraction_transits_affected) for tic, cr in worst_case]}"
        )

    return "\n".join(lines)

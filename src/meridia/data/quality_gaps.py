"""Diagnostic (NOT a gate): computes this pipeline's REAL cadence-exclusion behavior --
seed-independent quality-gap INTERVALS only, since the redesign described below. Transit-overlap
(how much those gaps overlap an injected transit's window, for stars in this project's
"few-transit regime" -- ~1-54 observed transits per validation star, per `injection/sampling.py`'s
period bounds) is no longer computed or persisted here.

FOUNDATIONAL REDESIGN (2026-09, PR #110/#112 follow-up): this module used to also compute
seed-dependent transit-overlap, gated behind ONE hardcoded injection seed (`meridia
quality-gap-check --seed 42`). But real stage3 scoring evaluates each star/case with 8 different
per-item seeds (`seed + 1000*i for i in range(funnel_config.stage3_injection_seeds)`, see
`evolution/loop.py`/`evolution/funnel.py`), so a table keyed by one hardcoded seed could only ever
match ~12.5% of real scored rows -- fundamentally unfixable by picking a "better" seed list, since
every row's own real seed differs. The fix moved transit-overlap computation to JOIN TIME, in
`evolution/gap_recall_impact.py`: each scored row already carries its own real `seed` and real
`injected_rp_rs`, so overlap is now computed fresh per row using THAT row's own values, making
100% coverage structural rather than a matter of enumerating enough seeds. This module is KEPT
(not deleted) purely because `evolution/run_health.py`'s informational summary line still reads
its gap-interval-only rows for a DB-wide "has this diagnostic ever run, how bad are the gaps"
signal -- it is NOT a cache `gap-recall-impact` reads (that tool recomputes overlap fresh on every
invocation; see Part 2 of this redesign), so do not describe it as a pre-warm cache for
`gap-recall-impact` anywhere in this codebase, that would be false. Any `quality_gap_checks` rows
written before this redesign that still carry a non-NULL `case_label` are stale history from the
old (buggy, single-seed) computation -- inert, not a bug in this module, not read by anything
after this change.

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
this module computes -- `QualityGapIntervals`, `TransitCoverageResult`, any of their fields, or
any intermediate value computed here -- may ever be formatted into `diagnostic_metadata_notes` or
any other prompt-facing string list, or otherwise reach `src/meridia/llm/prompts.py` in any form.
This module's output is operator-facing only: `run_health.py`, the `meridia quality-gap-check`
CLI command, and `scripts/quality_gap_check.py` are allowed to name it openly; the LLM-facing
prompt path is not. `tests/test_llm_prompts.py` enforces the import side of this (an AST check
that `prompts.py` never imports this module), same structural defense as the TLS-correlation
quarantine, with the same documented residual gap (a pre-formatted string crossing the module
boundary as inert data).

DUTY-CYCLE / FRACTIONAL COVERAGE MODEL (2026-09, roadmap 6.0.8): replaces the old binary "does this
transit epoch's window touch a gap at all" usable/not-usable call
(`TransitGapOverlapResult`/`compute_transit_gap_overlap`, both now removed) with a continuous
per-epoch coverage fraction, computed via `window_coverage_fraction`/`compute_transit_coverage`.
Per epoch `i`, over its in-transit window `[epoch_i - D/2, epoch_i + D/2]`:
`overlap_i` = total duration that window shares with the union of quality-mask gap intervals;
`c_i = clamp(1 - overlap_i / D, 0, 1)`, pure interval arithmetic, no cadence counting; `N_eff =
sum(c_i)`. `N_eff` is defined so `sqrt(N_eff)` is the relative SNR versus a fully-sampled star
(since `MES ~ sqrt(sum of in-transit points)`, and for near-uniform per-star cadence, time-coverage
fraction is a direct proxy for point-count fraction). The sqrt only ever appears when converting
`N_eff` to an SNR statement -- it never appears in bucketing arithmetic, and `c_i` never multiplies
a depth anywhere.

Coverage is computed from gap INTERVALS (`QualityGapIntervals`), not by counting cadences against
`time_clean`: NaN-flux removal and sigma-clipping (`preprocessing/clean.py`'s
`remove_nans`/`remove_outliers`, which produce `time_clean`) are a separate exclusion mechanism from
the quality-mask gaps this model is about, and counting against `time_clean` would silently fold
sigma-clipping noise into the coverage number. No `cadence_days`/`median_cadence_days` plumbing is
needed for this reason.

RETAINED, UNCHANGED: the old `+/-2*duration` "touches a gap" test (`_overlaps_any_gap`) and its
resulting per-epoch count, now named `n_epochs_touching_gap_window` on `TransitCoverageResult` --
this is the near-gap *systematics* signal (momentum-dump ramps, scattered light), a DIFFERENT
quantity from the fine-grained coverage fraction above, and the one
`evolution/gap_recall_impact.py::_exclude_gap_affected`/`_downweighted_recall` already calibrate
their `0.5` threshold and weighting against. Those two functions must keep reading this retained
quantity, not the new coverage fraction -- see that module's docstring.
"""

from __future__ import annotations

import itertools
import logging
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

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
class TransitCoverageResult:
    case_label: str  # which DEFAULT_CASES tier this coverage result is for
    rp_rs: float
    duration_days: float
    n_epochs: int
    epoch_coverage_fractions: list[float]  # c_i per measurable epoch, in epoch order
    n_effective_transits: float | None  # N_eff = sum(c_i); None (not 0.0) when no epoch measurable
    mean_coverage_fraction: float | None  # None (not 0.0) when no epoch measurable
    n_epochs_with_any_coverage: int  # epochs with c_i > 0
    n_epochs_unmeasurable: int  # epochs whose window_coverage_fraction returned None (hi<=lo)
    n_epochs_touching_gap_window: int  # RETAINED, unchanged: the old +/-2*duration "touches a gap"
    # count (`_overlaps_any_gap`) -- a different, coarser quantity from the coverage fractions
    # above; see the module docstring's "RETAINED, UNCHANGED" note for why this must not be
    # repointed at the fine-grained coverage measure.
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


def window_gap_overlap_duration(gaps: QualityGapIntervals, lo: float, hi: float) -> float:
    """Total duration (days) that `[lo, hi]` shares with the union of `gaps`' intervals -- pure
    interval arithmetic, reusing the same interval representation `_overlaps_any_gap` already
    walks, but returning a continuous overlap duration rather than a boolean touch/no-touch call.
    `compute_quality_gap_intervals` merges adjacent excluded cadences into one interval per run, so
    gap intervals never overlap each other -- summing per-interval overlap here is therefore exact
    (no double-counting from overlapping gap intervals)."""
    total = 0.0
    for gap_start, gap_end in zip(gaps.gap_start_times, gaps.gap_end_times, strict=False):
        overlap = min(hi, gap_end) - max(lo, gap_start)
        if overlap > 0.0:
            total += overlap
    return total


def window_coverage_fraction(gaps: QualityGapIntervals, lo: float, hi: float) -> float | None:
    """`clamp(1 - overlap/(hi-lo), 0, 1)` -- the fraction of window `[lo, hi]` NOT covered by a
    quality-mask gap, via `window_gap_overlap_duration`. Returns `None` -- never `0.0` -- when
    `hi <= lo` (a degenerate/zero-width window has no coverage fraction to measure), matching the
    existing `None`-is-not-zero discipline already used for `fraction_transits_affected`-style
    fields elsewhere in this module."""
    width = hi - lo
    if width <= 0.0:
        return None
    overlap = window_gap_overlap_duration(gaps, lo, hi)
    return max(0.0, min(1.0, 1.0 - overlap / width))


def compute_transit_coverage(
    gaps: QualityGapIntervals,
    observation_start_btjd: float,
    observation_end_btjd: float,
    t0_btjd: float,
    period_days: float,
    duration_days: float,
    case_label: str,
    rp_rs: float,
    overlap_threshold_transit_durations: float = DEFAULT_OVERLAP_THRESHOLD_TRANSIT_DURATIONS,
) -> TransitCoverageResult:
    """Enumerates transit epochs `t0_btjd + n*period_days` falling within
    [observation_start_btjd, observation_end_btjd], then computes TWO independent per-epoch
    measurements against `gaps`:

    1. The continuous coverage fraction `c_i = window_coverage_fraction(gaps, epoch - D/2, epoch +
       D/2)` (D = `duration_days`) for every epoch -- `N_eff = sum(c_i)` over the epochs where `c_i`
       is measurable. `N_eff` is defined so `sqrt(N_eff)` is the relative SNR versus a fully-sampled
       star (MES ~ sqrt(number of in-transit points), and time-coverage fraction proxies point-count
       fraction for near-uniform per-star cadence). The sqrt only ever appears when converting
       `N_eff` to an SNR statement -- it never appears in bucketing arithmetic, and `c_i` never
       multiplies a depth anywhere.
    2. The RETAINED, UNCHANGED `+/-threshold*duration` "touches a gap at all" test
       (`_overlaps_any_gap`), counted into `n_epochs_touching_gap_window` -- a coarser, near-gap
       systematics signal, a different quantity from (1); see the module docstring."""
    epochs = _enumerate_transit_epochs(
        t0_btjd, period_days, observation_start_btjd, observation_end_btjd
    )
    half_duration = duration_days / 2.0
    half_window = overlap_threshold_transit_durations * duration_days

    epoch_coverage_fractions: list[float] = []
    n_unmeasurable = 0
    n_touching = 0
    for epoch in epochs:
        coverage = window_coverage_fraction(gaps, epoch - half_duration, epoch + half_duration)
        if coverage is None:
            n_unmeasurable += 1
        else:
            epoch_coverage_fractions.append(coverage)
        if _overlaps_any_gap(epoch - half_window, epoch + half_window, gaps):
            n_touching += 1

    if epoch_coverage_fractions:
        n_effective_transits = sum(epoch_coverage_fractions)
        mean_coverage_fraction = n_effective_transits / len(epoch_coverage_fractions)
    else:
        n_effective_transits = None
        mean_coverage_fraction = None
    n_with_any_coverage = sum(1 for c in epoch_coverage_fractions if c > 0.0)

    return TransitCoverageResult(
        case_label=case_label,
        rp_rs=rp_rs,
        duration_days=duration_days,
        n_epochs=len(epochs),
        epoch_coverage_fractions=epoch_coverage_fractions,
        n_effective_transits=n_effective_transits,
        mean_coverage_fraction=mean_coverage_fraction,
        n_epochs_with_any_coverage=n_with_any_coverage,
        n_epochs_unmeasurable=n_unmeasurable,
        n_epochs_touching_gap_window=n_touching,
        overlap_threshold_transit_durations=overlap_threshold_transit_durations,
    )


@dataclass
class QualityGapCheckResult:
    tic_id: str
    resolved_sector: int | None
    gaps: QualityGapIntervals


def run_quality_gap_check_for_star(
    tic_id: str,
    resolved_sector: int | None,
    local_path: str,
    *,
    bitmask: int = PIPELINE_EFFECTIVE_BITMASK,
) -> QualityGapCheckResult:
    """Orchestrates: `load_raw_quality_lightcurve` -> `compute_quality_gap_intervals`. Purely
    seed-independent gap-INTERVAL computation -- no per-injection-seed transit-overlap computation
    happens here anymore (that moved to `evolution/gap_recall_impact.py`, which computes overlap
    at JOIN TIME using each scored row's own real per-item seed and real `injected_rp_rs`; see
    that module's docstring for why one hardcoded sweep seed here could never cover the 8
    per-item seeds `funnel.py` actually scores with)."""
    time_raw, quality_raw = load_raw_quality_lightcurve(local_path)

    gaps = compute_quality_gap_intervals(time_raw, quality_raw, bitmask)

    return QualityGapCheckResult(
        tic_id=tic_id,
        resolved_sector=resolved_sector,
        gaps=gaps,
    )


# --- Sweep orchestration (shared by scripts/quality_gap_check.py and the `meridia
# quality-gap-check` CLI command -- deliberately one implementation, not duplicated logic) --------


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
    `evolve`/prewarm process's real use of that lock.

    Gap-interval-only now (no injection/overlap computation here) -- only needs the raw FITS path
    from the manifest entry, no `lightkurve.read`/`clean_light_curve` at all."""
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
        result = run_quality_gap_check_for_star(
            tic_id,
            resolved_sector,
            entry.local_path,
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
    """One gap-interval-only row per star (seed/case_label and every retired per-case field
    NULL) -- transit-overlap is no longer computed here at all (see `evolution/gap_recall_impact.py`,
    which computes it fresh at join time from each row's own real seed)."""
    gaps = star_check.result.gaps
    store.insert_quality_gap_check(
        tic_id=star_check.tic_id,
        resolved_sector=star_check.resolved_sector,
        seed=None,
        case_label=None,
        bitmask=gaps.bitmask,
        n_cadences_total=gaps.n_cadences_total,
        n_cadences_excluded=gaps.n_cadences_excluded,
        n_gap_intervals=len(gaps.gap_start_times),
        total_gap_days=gaps.total_gap_days,
        n_transits_observed=None,
        n_transits_overlapping_gap=None,
        fraction_transits_affected=None,
        overlap_threshold_transit_durations=None,
        rp_rs=None,
        duration_days=None,
        preprocessing_version=None,
        cache_dir=star_check.cache_dir,
        local_path=star_check.local_path,
    )


def run_quality_gap_sweep(
    entries,
    cache_dir: Path,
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
    mean/median/max fraction_cadences_excluded, plus worst-offender TIC IDs. Purely gap-INTERVAL
    based (n_cadences_excluded/n_cadences_total) -- no per-case transit-overlap tiers here anymore
    (that moved to `evolution/gap_recall_impact.py`, computed fresh per invocation from each row's
    own real seed; see that module and `data/quality_gaps.py`'s module docstring)."""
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

    return "\n".join(lines)

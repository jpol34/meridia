"""Offline analysis (NOT a live scoring change): measures how much BLS/TLS-reference recall
would shift if injected-transit items whose ground-truth transit window overlaps a quality-mask
data gap (`data/quality_gaps.py`) were excluded or down-weighted from scoring. Follow-up to PR
#110's quality-gap diagnostic, which found 76-79% of stars have >=50% of observed transits
gap-affected on the real dataset -- this module turns that finding into a NUMBER (a go/no-go
input for a later, separate decision about whether to build a real scoring-path fix), by joining
an already-computed BLS/TLS reference row set against FRESH, per-row transit-gap-overlap computed
at join time and recomputing recall under an "exclude gap-affected items" and a "down-weight by
1 - fraction_affected" variant.

FOUNDATIONAL REDESIGN (2026-09, PR #110/#112 follow-up -- fixes a real bug found by a real
Railway run): this module used to join against `quality_gap_checks` rows precomputed by `meridia
quality-gap-check --seed 42` -- ONE hardcoded injection seed. But real stage3 scoring evaluates
each star/case with 8 different per-item seeds (`seed + 1000*i for i in
range(funnel_config.stage3_injection_seeds)`, confirmed at `evolution/loop.py`/
`evolution/funnel.py`), so that join only ever matched ~12.5% (1-in-8) of real scored rows --
87.5% silently read as "no gap data," making this diagnostic's verdict untrustworthy regardless of
how the numbers looked. The fix: every scored row already carries its own real `seed` and real
`injected_rp_rs` field (confirmed at `funnel.py:815,841,979,1031`). `build_coverage_lookup_for_rows`
(below) computes each row's transit coverage FRESH, using THAT row's own real seed and real
`injected_rp_rs` -- making the geometry-seed and the row's-actual-seed the same value by
construction, so coverage is 100% structurally, not a matter of guessing the right seed list.
`data/quality_gaps.py` (and `meridia quality-gap-check`) is KEPT, but only for
`run_health.py`'s informational gap-INTERVAL summary -- it is NOT read by this module anymore;
see that module's docstring. Any `gap_recall_impact_checks`/`quality_gap_checks` rows from before
this redesign are stale history from the old (buggy, single-seed) computation -- inert, not
trustworthy, not read by anything after this change; a real re-run is required for a trustworthy
verdict.

SCOPE NOTE: this diagnostic is scoped to BLS/TLS-REFERENCE recall (both are candidate-independent,
run uniformly across every star via `run_baseline_benchmark`/`ensure_reference_rows`), not
necessarily representative of any specific evolved candidate's own stage3 recall shift -- its
output must not be over-read as universal.

NO change to `fitness.py`/`funnel.py`'s live scoring, NO change to `clean_light_curve`'s masking,
NO new exclusion/weighting mechanism wired into anything the promotion gate touches. Pure,
I/O-free functions mirroring `tls_correlation.py`'s style; the CLI command
(`meridia gap-recall-impact`) and `store.py`'s persistence are the only I/O-touching pieces, and
both are diagnostic-only (see `cli/main.py::gap_recall_impact_command`).

QUARANTINE INVARIANT (same pattern as `tls_correlation.py`/`quality_gaps.py`'s module
docstrings): nothing this module computes -- `CaseTierImpact`, `GapRecallImpactStats`, any of
their fields, or any intermediate value computed here -- may ever be formatted into
`diagnostic_metadata_notes` or any other prompt-facing string list, or otherwise reach
`src/meridia/llm/prompts.py` in any form. This module's output is operator-facing only:
`run_health.py` (informational line only, never a gate) and the `meridia gap-recall-impact` CLI
command are allowed to name it openly; the LLM-facing prompt path is not.
`tests/test_llm_prompts.py` enforces the import side of this (an AST check that `prompts.py`
never imports this module), same structural defense as the TLS-correlation/quality-gap
quarantines, with the same documented residual gap (a pre-formatted string crossing the module
boundary as inert data).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from meridia.data.quality_gaps import (
    DEFAULT_AGGREGATE_FLAG_FRACTION,
    DEFAULT_OVERLAP_THRESHOLD_TRANSIT_DURATIONS,
    QualityGapIntervals,
    TransitCoverageResult,
    compute_quality_gap_intervals,
    compute_transit_coverage,
    load_raw_quality_lightcurve,
)
from meridia.evolution.fitness import (
    DISPLAY_CASES,
    FITNESS_CASES,
    _row_recovered,
    matched_fpr_threshold,
    thresholded_recall_by_case,
)
from meridia.evolution.statistics import bootstrap_recall_ci
from meridia.injection.sampling import (
    _transit_duration_days,
    impact_parameter_from_inclination,
    sample_base_params,
)

# Verdict thresholds on |delta| = |recall_excluded - recall_baseline|.
DELTA_NOISE_THRESHOLD = 0.02  # 2 percentage points
DELTA_MATERIAL_THRESHOLD = 0.08  # 8 percentage points
# Roughly a third of the promotion gate's real working scale (n=46 unique stars) -- below this,
# a case tier's excluded-variant recall is treated as too small-N to trust, regardless of delta
# size (see _verdict's precedence rule).
MIN_UNIQUE_STARS_SOFT_WARNING = 15


def _row_key(row: dict, *, sector_field: str, case_field: str) -> tuple[str, int | None, int, str]:
    """(tic_id, resolved_sector, seed, case) -- the join key shared between baseline/reference
    cache rows (own column names `sector`/`case`) and this module's own freshly-computed gap
    lookup (own column names `resolved_sector`/`case_label`, matching what `quality_gap_checks`
    rows used to use, kept for continuity). `sector_field`/`case_field` name which of the two
    naming conventions `row` uses, so this one function builds a consistent key from BOTH sides of
    the join -- callers pass `sector_field="sector", case_field="case"` for baseline/reference
    rows and `sector_field="resolved_sector", case_field="case_label"` for the gap lookup (see
    `compute_gap_recall_impact`/`build_coverage_lookup_for_rows`)."""
    return (
        row.get("tic_id"),
        row.get(sector_field),
        row.get("seed"),
        row.get(case_field),
    )


@dataclass
class StarGapContext:
    """One star's loaded raw light-curve time baseline (cleaned) and quality-gap intervals --
    everything `compute_row_transit_coverage` needs to compute transit coverage for ANY
    seed/case/rp_rs combination for this star, without re-touching disk. Built once per unique
    (tic_id, sector) by `build_coverage_lookup_for_rows`, then reused across every row for that star
    (a star can have up to 24 rows -- 8 seeds x up to 3 injected case tiers)."""

    tic_id: str
    resolved_sector: int | None
    time_clean: np.ndarray
    gaps: QualityGapIntervals


def load_star_gap_context(
    tic_id: str,
    resolved_sector: int | None,
    manifest,  # meridia.data.cache.CacheManifest -- ALREADY CONSTRUCTED by the caller, see below
    cache_dir: Path,
) -> StarGapContext | None:
    """Returns None (caller logs+skips) on a missing cache entry or unreadable file -- mirrors
    `quality_gaps.py::_check_one_star`'s resilience (a bad star must not abort the whole run).

    Loads the raw FITS path via `manifest.find`, then: `lightkurve.read` + `clean_light_curve`
    (reused from `preprocessing.clean`, NOT duplicated) for `time_clean`, and
    `load_raw_quality_lightcurve` + `compute_quality_gap_intervals` (reused from
    `data/quality_gaps.py`, NOT duplicated) for `gaps`.

    CRITICAL: `manifest` must be an already-constructed `CacheManifest`, passed in by the caller
    (`build_coverage_lookup_for_rows` constructs exactly ONE for the whole invocation) -- NOT
    constructed fresh here per star. This exact bug (reconstructing `CacheManifest` per star, each
    construction re-acquiring a cross-process advisory lock and re-parsing the whole
    manifest.json) was already found and fixed once in `quality_gaps.py`'s sibling code path
    (`run_quality_gap_sweep`/`_check_one_star`) -- do not reintroduce it here."""
    from meridia.preprocessing.clean import clean_light_curve

    if resolved_sector is None:
        return None

    entry = manifest.find(tic_id, resolved_sector)
    if entry is None or not Path(entry.local_path).exists():
        return None

    import lightkurve as lk

    lc = lk.read(entry.local_path)
    time_clean, _flux, _flux_err, _report = clean_light_curve(lc)

    time_raw, quality_raw = load_raw_quality_lightcurve(entry.local_path)
    gaps = compute_quality_gap_intervals(time_raw, quality_raw)

    return StarGapContext(
        tic_id=tic_id,
        resolved_sector=resolved_sector,
        time_clean=time_clean,
        gaps=gaps,
    )


def compute_row_transit_coverage(
    ctx: StarGapContext,
    seed: int,
    case_label: str,
    rp_rs: float,
    overlap_threshold_transit_durations: float = DEFAULT_OVERLAP_THRESHOLD_TRANSIT_DURATIONS,
) -> TransitCoverageResult:
    """Pure given `ctx` (already-loaded `time_clean`/`gaps`) -- computes ONE row's transit coverage
    using THAT row's own real `seed` and real `rp_rs` (read by the caller directly off the row's
    own `injected_rp_rs` field -- NEVER re-derived from a static case-label table; see
    `build_coverage_lookup_for_rows`'s docstring for why).

    Calls `sample_base_params(ctx.tic_id, ctx.time_clean, seed)` -> `impact_parameter_from_
    inclination` -> `_transit_duration_days(..., rp_rs)` -> `compute_transit_coverage`.

    CRITICAL: observation window MUST be `ctx.time_clean[0]`/`ctx.time_clean[-1]` (the
    cleaned/masked array's bounds), NOT any raw/unmasked array's bounds -- this is deliberate,
    matching a previously-fixed bug (an earlier version of `quality_gaps.py` used the wrong,
    wider raw-array bounds, inflating `n_epochs` and biasing coverage downward). Do not regress
    this."""
    base_params = sample_base_params(ctx.tic_id, ctx.time_clean, seed)
    b = impact_parameter_from_inclination(
        base_params.a_rs, base_params.inclination_deg, base_params.ecc, base_params.w_deg
    )
    duration_days = _transit_duration_days(
        base_params.period_days,
        base_params.a_rs,
        b,
        rp_rs,
        base_params.ecc,
        base_params.w_deg,
    )
    observation_start = float(ctx.time_clean[0])
    observation_end = float(ctx.time_clean[-1])
    return compute_transit_coverage(
        ctx.gaps,
        observation_start,
        observation_end,
        base_params.t0_btjd,
        base_params.period_days,
        duration_days,
        case_label,
        rp_rs,
        overlap_threshold_transit_durations,
    )


def build_coverage_lookup_for_rows(
    rows: list[dict],
    cache_dir: Path,
    overlap_threshold_transit_durations: float = DEFAULT_OVERLAP_THRESHOLD_TRANSIT_DURATIONS,
    log: Callable[[str], None] = lambda _msg: None,
) -> dict[tuple, TransitCoverageResult]:
    """Constructs ONE `CacheManifest(cache_dir)` for this call (never one per star -- see
    `load_star_gap_context`'s docstring on why that matters). For every unique (tic_id, sector) in
    `rows`: loads `load_star_gap_context` once, cached in a dict for the rest of this call. For
    every row with `injected_rp_rs is not None` (control/real_far rows have no injected transit to
    check overlap for, so they're skipped) whose star context loaded successfully: computes
    `compute_row_transit_coverage` using THAT row's own `seed`/`case`/`injected_rp_rs` -- `rp_rs`
    comes directly from `row["injected_rp_rs"]`, NEVER looked up from a static `DEFAULT_CASES`/
    case-label table (that would be exactly the class of drift-between-a-hardcoded-reference-and-
    the-row's-actual-real-value bug this whole redesign exists to eliminate).

    Returns a dict keyed `(tic_id, sector, seed, case)` -- same shape `_row_key` already produces
    -- ready for the join. Rows whose star failed to load are logged (not silently dropped) and
    simply absent from the returned dict; the caller's existing `n_no_gap_data` accounting (in
    `_exclude_gap_affected`/`_downweighted_recall`) already handles "key not in lookup" correctly.

    Sequential, not parallelized -- matches `quality_gaps.py::run_quality_gap_sweep`'s existing
    style (see this module's non-goals)."""
    from meridia.data.cache import CacheManifest

    manifest = CacheManifest(cache_dir)

    star_contexts: dict[tuple, StarGapContext | None] = {}
    lookup: dict[tuple, TransitCoverageResult] = {}

    for row in rows:
        if row.get("injected_rp_rs") is None:
            continue  # control/real_far row -- no injected transit to check overlap for

        tic_id = row.get("tic_id")
        sector = row.get("sector")
        star_key = (tic_id, sector)

        if star_key not in star_contexts:
            ctx = load_star_gap_context(tic_id, sector, manifest, cache_dir)
            if ctx is None:
                log(f"SKIP TIC {tic_id} sector {sector}: star gap context failed to load")
            star_contexts[star_key] = ctx
        ctx = star_contexts[star_key]
        if ctx is None:
            continue

        seed = row.get("seed")
        case_label = row.get("case")
        rp_rs = row["injected_rp_rs"]
        result = compute_row_transit_coverage(
            ctx, seed, case_label, rp_rs, overlap_threshold_transit_durations
        )
        key = _row_key(row, sector_field="sector", case_field="case")
        lookup[key] = result

    return lookup


def _gap_touching_fraction(gap_row: TransitCoverageResult) -> float | None:
    """The RETAINED, roadmap-6.0.8-unchanged near-gap-systematics fraction: `n_epochs_touching_
    gap_window / n_epochs` -- the same `+/-2*duration` "touches a gap at all" quantity the old
    `TransitGapOverlapResult.fraction_transits_affected` computed, now read off
    `TransitCoverageResult`'s retained fields instead of a dedicated fraction field. `None` (not
    `0.0`) when `n_epochs == 0` -- deliberately NOT the new fine-grained coverage measure (see this
    module's and `quality_gaps.py`'s docstrings on why `_exclude_gap_affected`/
    `_downweighted_recall` must keep reading THIS quantity, unchanged)."""
    if gap_row.n_epochs == 0:
        return None
    return gap_row.n_epochs_touching_gap_window / gap_row.n_epochs


def _exclude_gap_affected(
    rows: list[dict],
    gap_lookup: dict[tuple, TransitCoverageResult],
    min_fraction_to_exclude: float,
) -> tuple[list[dict], list[dict], int, int]:
    """Returns `(unaffected_rows, affected_rows, n_no_gap_data, n_zero_transits_observed)`.

    `unaffected_rows` pass through when the RETAINED gap-touching fraction (`_gap_touching_
    fraction` -- unchanged by roadmap 6.0.8, see that function's docstring) is `<
    min_fraction_to_exclude` (or no gap data / a None fraction, per existing behavior --
    unchanged). `affected_rows` are the ones that WOULD be excluded from the "excluded" recall
    variant (fraction `>= min_fraction_to_exclude`) -- actually RETAINED here (not discarded via a
    bare `continue`), so recovery rate can be computed on this group too (see
    `bootstrap_recovery_rate_difference`/`compute_gap_recall_impact`'s recovery-rate-by-gap-
    affectedness fields).

    A row with no matching gap-lookup entry passes through UNCHANGED into `unaffected_rows` (not
    dropped, not treated as excluded/affected) -- counted in `n_no_gap_data`, not silently absorbed
    into the excluded or kept count without a trace. A row whose matching entry's fraction is
    `None` (i.e. `n_epochs == 0` in the gap check) ALSO passes through unchanged into
    `unaffected_rows`, counted separately in `n_zero_transits_observed` -- `None` is NOT the same
    as `0.0` and must never be treated as "not affected" (that would silently keep a row this
    diagnostic has no actual overlap measurement for, as if it had been checked and cleared)."""
    unaffected: list[dict] = []
    affected: list[dict] = []
    n_no_gap_data = 0
    n_zero_transits_observed = 0
    for row in rows:
        key = _row_key(row, sector_field="sector", case_field="case")
        gap_row = gap_lookup.get(key)
        if gap_row is None:
            n_no_gap_data += 1
            unaffected.append(row)
            continue
        fraction = _gap_touching_fraction(gap_row)
        if fraction is None:
            n_zero_transits_observed += 1
            unaffected.append(row)
            continue
        if fraction >= min_fraction_to_exclude:
            affected.append(row)
            continue
        unaffected.append(row)
    return unaffected, affected, n_no_gap_data, n_zero_transits_observed


def _downweighted_recall(
    case_rows: list[dict],
    gap_lookup: dict[tuple, TransitCoverageResult],
    tau: float,
) -> float | None:
    """Weighted recall over `case_rows`, weight = `1 - fraction` per row, `fraction` the RETAINED
    gap-touching fraction (`_gap_touching_fraction` -- unchanged by roadmap 6.0.8). A row with no
    matching gap-lookup entry, or whose match has a `None` fraction, gets weight 1.0 --
    conservative: it does not invent an exclusion/down-weight for an item this diagnostic has no
    actual overlap measurement for. Returns `None` if total weight is 0 (every row's weight
    collapsed to 0, i.e. every row is fully gap-affected).

    `_row_recovered` is imported at module top-level (not lazily) -- roadmap 6.0.8's
    `bootstrap_weighted_recall_ci` calls this function ~4000 times per case tier per detector, so a
    per-call `import` (a `sys.modules` lookup + attribute bind on every invocation, found by
    /code-review) is real, avoidable overhead in that hot loop."""
    total_weight = 0.0
    recovered_weight = 0.0
    for row in case_rows:
        key = _row_key(row, sector_field="sector", case_field="case")
        gap_row = gap_lookup.get(key)
        fraction = None if gap_row is None else _gap_touching_fraction(gap_row)
        weight = 1.0 if fraction is None else max(0.0, 1.0 - fraction)
        total_weight += weight
        if _row_recovered(row, tau):
            recovered_weight += weight
    if total_weight == 0.0:
        return None
    return recovered_weight / total_weight


def bootstrap_recovery_rate_difference(
    affected_rows: list[dict],
    unaffected_rows: list[dict],
    tau: float,
    n_resamples: int = 4000,
    seed: int = 0,
) -> tuple[float, float] | None:
    """Star-resampled bootstrap CI for `(recovery_rate_unaffected - recovery_rate_affected)`.

    WHY NOT A PER-ROW FISHER'S EXACT TEST: rows from the same star are NOT independent trials -- a
    single star contributes up to 24 rows to one case tier (8 injection seeds x up to 3 cases), all
    sharing that star's own photometry/systematics. Treating each row as an i.i.d. Bernoulli trial
    would be exactly the pseudo-replication `paired_bootstrap_delta`'s own docstring warns against
    ("seeds and cases within a star are correlated... item-level pairing... pretends far more
    independent information than exists") -- a naive per-row test here would be systematically
    overconfident given the true independent sample size is ~46 unique stars, not ~368 rows.
    Instead this mirrors `paired_bootstrap_delta`'s star-resampling design (same B=4000 default,
    same `np.random.default_rng(seed)` convention, same paired-per-resample construction).

    RESAMPLING-UNIT DESIGN (the statistically load-bearing decision here): `affected_rows`/
    `unaffected_rows` are a ROW-level partition (from `_exclude_gap_affected`) -- a single star can
    contribute SOME rows to each side, because different seeds/cases for the same star can differ
    in whether that particular injected transit's window overlaps a gap. So "resample stars" for
    this test cannot mean resampling a fixed affected/unaffected split of stars -- it means: each
    bootstrap iteration draws unique `tic_id`s WITH REPLACEMENT from the pool of stars appearing in
    EITHER group, then recomputes recovery_rate_affected/recovery_rate_unaffected using ALL rows
    (from both original groups) belonging to the resampled stars, with a star drawn twice
    contributing its full row set twice. The difference of THOSE two recomputed rates is one
    resample's value. This is the same "one star draw feeds both quantities being differenced, in
    one resample" pairing `paired_bootstrap_delta` uses (there: both candidates; here: both
    affected/unaffected recomputed rates) -- it correctly preserves within-star correlation while
    respecting that affected/unaffected is a row-level, not star-level, property.

    Returns `None` if there are fewer than 2 unique stars in EITHER group (mirrors
    `bootstrap_recall_ci`'s existing None-below-2-stars convention, `statistics.py:34`) -- checked
    on the ORIGINAL (non-resampled) group membership, since that's what determines whether either
    side of the observed statistic is itself well-defined."""
    if not affected_rows or not unaffected_rows:
        return None

    stars_affected = {row.get("tic_id") for row in affected_rows}
    stars_unaffected = {row.get("tic_id") for row in unaffected_rows}
    if len(stars_affected) < 2 or len(stars_unaffected) < 2:
        return None

    # Group ALL rows (both groups) by star, tagging each row with which group it belongs to --
    # this is what lets one resampled star draw feed both recomputed rates together (paired).
    by_star: dict[object, list[tuple[dict, bool]]] = {}
    for row in affected_rows:
        by_star.setdefault(row.get("tic_id"), []).append((row, True))
    for row in unaffected_rows:
        by_star.setdefault(row.get("tic_id"), []).append((row, False))
    all_stars = np.array(sorted(by_star.keys(), key=str))

    def _rate_difference(star_ids) -> float | None:
        n_aff = n_rec_aff = 0
        n_unaff = n_rec_unaff = 0
        for star_id in star_ids:
            for row, is_affected in by_star[star_id]:
                recovered = _row_recovered_safe(row, tau)
                if is_affected:
                    n_aff += 1
                    n_rec_aff += int(recovered)
                else:
                    n_unaff += 1
                    n_rec_unaff += int(recovered)
        if n_aff == 0 or n_unaff == 0:
            return None
        return (n_rec_unaff / n_unaff) - (n_rec_aff / n_aff)

    rng = np.random.default_rng(seed)
    diffs: list[float] = []
    for _ in range(n_resamples):
        drawn = rng.choice(all_stars, size=len(all_stars), replace=True)
        diff = _rate_difference(drawn)
        # A resample whose draw happens to contain zero rows for one side (possible only in
        # degenerate small-N draws) is scored as no-difference rather than silently dropped --
        # dropping would bias the tail/CI toward whichever side survives more draws.
        diffs.append(0.0 if diff is None else diff)

    diffs_arr = np.asarray(diffs)
    lower = float(np.percentile(diffs_arr, 2.5))
    upper = float(np.percentile(diffs_arr, 97.5))
    return lower, upper


def bootstrap_weighted_recall_ci(
    rows: list[dict],
    gap_lookup: dict[tuple, TransitCoverageResult],
    tau: float,
    point_estimate: float,
    n_resamples: int = 4000,
    seed: int = 0,
) -> tuple[float, float] | None:
    """Star-resampled bootstrap CI for `_downweighted_recall`'s weighted recovery rate (weight = `1
    - fraction_transits_affected` per row, from the RETAINED `n_epochs_touching_gap_window`-based
    fraction -- the same source `_downweighted_recall` itself reads, unchanged by roadmap 6.0.8).
    Mirrors `bootstrap_recovery_rate_difference`'s star-resampling design directly (same B=4000
    default, same `np.random.default_rng(seed)` convention, same reason: rows from one star are not
    independent trials -- a single star contributes up to 24 rows across seeds/cases -- so this
    resamples STARS with replacement, not rows, recomputing `sum(w*recovered)/sum(w)` over each
    resample's full row set.

    `point_estimate`: the ALREADY-COMPUTED `_downweighted_recall(rows, gap_lookup, tau)` result,
    passed in by the caller (`compute_gap_recall_impact` computes this as `recall_downweighted`
    moments before calling here) rather than recomputed inside this function -- avoids a redundant
    full pass over `rows` on every call (found by /code-review). Must not be `None`; callers guard
    this at the call site (mirroring how `recall_downweighted is not None` already gates the call).

    DEGENERATE RESAMPLE HANDLING (statistically load-bearing, and DELIBERATELY DIFFERENT from
    `bootstrap_recovery_rate_difference`'s convention -- found and fixed by /code-review): when a
    resample's total weight collapses to 0 (every drawn row is fully gap-affected),
    `_downweighted_recall` returns `None` for THAT resample -- there is no information about the
    ratio in that particular draw. `bootstrap_recovery_rate_difference` substitutes `0.0` ("no
    difference") for its DIFFERENCE statistic on a degenerate draw, which is a genuinely neutral
    value for a difference. This function computes a RATIO (a weighted recall in `[0, 1]`), not a
    difference, so there is no equivalent "neutral" ratio value: substituting the point estimate
    (an earlier draft's bug) artificially narrows the CI toward the point estimate, exactly in the
    small-N/gap-heavy tiers where the CI matters most; substituting `0.0` or `1.0` would inject a
    fabricated, directionally-biased value with no basis in the resampled data. The defensible
    choice for a ratio estimator with an undefined value on some resamples (the standard treatment
    for bootstrapped ratio statistics with a collapsing denominator) is to DROP that resample from
    the percentile distribution entirely -- it contributes no information about the ratio, so it
    must not contribute a value (real or synthetic) to the distribution characterizing the ratio's
    spread.

    Returns None if there are fewer than 2 unique stars in `rows`, if `point_estimate` is `None`, or
    if EVERY resample is degenerate (the distribution would otherwise be empty) -- the first two
    mirror `bootstrap_recall_ci`/`bootstrap_recovery_rate_difference`'s existing None-below-2-stars
    convention."""
    if point_estimate is None:
        return None
    stars = {row.get("tic_id") for row in rows}
    if len(stars) < 2:
        return None

    by_star: dict[object, list[dict]] = {}
    for row in rows:
        by_star.setdefault(row.get("tic_id"), []).append(row)
    all_stars = np.array(sorted(by_star.keys(), key=str))

    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(n_resamples):
        drawn = rng.choice(all_stars, size=len(all_stars), replace=True)
        resampled_rows = [row for star_id in drawn for row in by_star[star_id]]
        rate = _downweighted_recall(resampled_rows, gap_lookup, tau)
        if rate is not None:
            values.append(rate)

    if not values:
        return None

    values_arr = np.asarray(values)
    lower = float(np.percentile(values_arr, 2.5))
    upper = float(np.percentile(values_arr, 97.5))
    return lower, upper


def _verdict(delta: float | None, bootstrap_viable: bool) -> str:
    """Decision criteria, in explicit precedence order:

    1. `not bootstrap_viable` OVERRIDES the delta-based verdict entirely, regardless of delta
       size -- a large delta computed from too few unique stars is not trustworthy enough to call
       "material"; it's a signal to down-weight (soft, proportional) rather than act on a hard
       exclude/include call. Returns "down-weight-only (small-N override)".
    2. Else, `abs(delta) < DELTA_NOISE_THRESHOLD` (strictly less than 0.02) -> "noise".
    3. Else, `abs(delta) <= DELTA_MATERIAL_THRESHOLD` (less than or equal to 0.08) -> "modest".
    4. Else (`abs(delta) > DELTA_MATERIAL_THRESHOLD`) -> "material".

    `delta is None` (no baseline recall to compare, e.g. no control rows / tau undefined) is
    treated as non-viable for a delta-based verdict: falls through to "down-weight-only (small-N
    override)" when not bootstrap_viable, otherwise "noise" is not applicable so it also returns
    the small-N-style label to avoid asserting a verdict this function cannot actually support."""
    if not bootstrap_viable or delta is None:
        return "down-weight-only (small-N override)"
    abs_delta = abs(delta)
    if abs_delta < DELTA_NOISE_THRESHOLD:
        return "noise"
    if abs_delta <= DELTA_MATERIAL_THRESHOLD:
        return "modest"
    return "material"


@dataclass
class CaseTierImpact:
    case: str
    n_baseline: int
    n_excluded: int
    n_no_gap_data: int  # rows with no matching quality_gap_checks entry
    n_zero_transits_observed: (
        int  # rows where the retained gap-touching fraction is None (n_epochs == 0)
    )
    recall_baseline: float | None
    recall_excluded: float | None
    recall_downweighted: float | None
    delta: float | None  # recall_excluded - recall_baseline
    n_unique_stars_baseline: int
    n_unique_stars_excluded: int
    bootstrap_viable: bool  # n_unique_stars_excluded >= 2
    bootstrap_ci_baseline: tuple[float, float] | None
    verdict: str  # "noise" | "modest" | "material", or "down-weight-only (small-N override)"
    # Direct recovery-rate-by-gap-affectedness comparison (does NOT require inferring direction
    # from `delta`'s sign/algebra) -- see `bootstrap_recovery_rate_difference`'s docstring for the
    # star-resampled significance test and why a per-row Fisher's exact test would be wrong here.
    n_affected: int
    n_unaffected: int
    n_recovered_affected: int | None  # None if n_affected == 0
    n_recovered_unaffected: int | None  # None if n_unaffected == 0
    recovery_rate_affected: float | None
    recovery_rate_unaffected: float | None
    rate_difference: float | None  # recovery_rate_unaffected - recovery_rate_affected
    rate_difference_ci: tuple[float, float] | None  # from bootstrap_recovery_rate_difference
    significant: bool | None  # CI excludes 0; None if CI itself is None (e.g. <2 stars in a group)
    # Roadmap 6.0.8: star-resampled bootstrap CI for `recall_downweighted`, from
    # `bootstrap_weighted_recall_ci` -- that recall previously had no CI at all. None if <2 unique
    # stars in `case_rows`, or if `recall_downweighted` itself is None (tau undefined, or every
    # row's weight collapsed to 0).
    recall_downweighted_ci: tuple[float, float] | None
    # Roadmap 6.0.8: mean of `TransitCoverageResult.mean_coverage_fraction` across `case_rows` that
    # have a measurable coverage lookup entry -- the fine-grained coverage measure, DISTINCT from
    # (and never substituted for) the gap-touching fraction `_exclude_gap_affected`/
    # `_downweighted_recall` above still read. None if no row in `case_rows` has a measurable entry.
    mean_coverage_fraction: float | None
    n_rows_coverage_measured: int  # rows contributing to mean_coverage_fraction above


@dataclass
class GapRecallImpactStats:
    detector_name: str  # "baseline" (BLS) or whichever reference detector name was used
    seed: int
    min_fraction_to_exclude: float
    per_case: list[CaseTierImpact] = field(default_factory=list)


def _unique_stars(rows: list[dict]) -> int:
    return len({row.get("tic_id") for row in rows})


def compute_gap_recall_impact(
    rows: list[dict],
    gap_lookup: dict[tuple, TransitCoverageResult],
    q: float,
    detector_name: str,
    seed: int,
    min_fraction_to_exclude: float = DEFAULT_AGGREGATE_FLAG_FRACTION,
) -> GapRecallImpactStats:
    """Pure function -- no I/O. `rows`: baseline_cache or reference_cache `val_raw_rows`, already
    loaded by the caller. `gap_lookup`: pre-built by the caller via `build_coverage_lookup_for_rows`
    (the only I/O-touching piece besides the CLI/store) -- this function's own logic is unchanged
    by the redesign, only its second argument's provenance (freshly computed per-row, keyed the
    same way a precomputed `quality_gap_checks` join used to be) changed.

    Baseline `tau`/recall reuse `fitness.py::matched_fpr_threshold`/`thresholded_recall_by_case`
    directly, UNMODIFIED -- computed once, over the full (unfiltered) `rows`, and shared by every
    case tier's excluded/down-weighted variants below (a per-case-tier tau would let the
    exclusion itself shift the threshold, conflating "recall changed because gap-affected items
    were removed" with "recall changed because tau moved").

    For each of `DISPLAY_CASES` (weak, moderate -- FITNESS_CASES -- plus easy, display-only,
    matching `fitness.py`'s DISPLAY_CASES boundary): builds the excluded-variant row set via
    `_exclude_gap_affected`, computes excluded-variant recall via `thresholded_recall_by_case`
    (reusing the SAME baseline tau, not a freshly refit one -- see above) restricted to that
    excluded row set, computes the down-weighted-variant recall via `_downweighted_recall`, and
    the bootstrap CI cross-check via `statistics.py::bootstrap_recall_ci` restricted to the
    baseline (unfiltered) case-tier rows.

    `bootstrap_viable` = `n_unique_stars_excluded >= 2` (statistics.py's own hard floor,
    `bootstrap_recall_ci` returns None below that -- mirrored here explicitly so a case tier's
    entry can report the floor even when bootstrap_recall_ci itself was never called for it,
    e.g. because n_unique_stars_excluded == 0). `MIN_UNIQUE_STARS_SOFT_WARNING` (15) is not
    directly gating `bootstrap_viable` -- it's a softer, informational floor a caller/printer may
    choose to surface separately; only the hard `>= 2` floor participates in `_verdict`'s
    precedence rule."""
    tau = matched_fpr_threshold(rows, q)
    baseline_recall_by_case = thresholded_recall_by_case(rows, q) if tau is not None else None

    per_case: list[CaseTierImpact] = []
    for case in DISPLAY_CASES:
        case_rows = [row for row in rows if row.get("case") == case]
        n_baseline = len(case_rows)
        n_unique_stars_baseline = _unique_stars(case_rows)

        recall_baseline = (
            baseline_recall_by_case[case]["recall"]
            if baseline_recall_by_case and case in baseline_recall_by_case
            else None
        )

        unaffected_rows, affected_rows, n_no_gap_data, n_zero_transits_observed = (
            _exclude_gap_affected(case_rows, gap_lookup, min_fraction_to_exclude)
        )
        # n_excluded == len(affected_rows) by construction (_exclude_gap_affected partitions
        # case_rows into exactly these two lists plus nothing else) -- using the direct count now
        # that affected_rows is available, rather than keeping two different ways (this count vs.
        # n_baseline - len(unaffected_rows)) of computing the same number.
        n_excluded = len(affected_rows)
        n_unique_stars_excluded = _unique_stars(unaffected_rows)

        if tau is not None and unaffected_rows:
            recovered = sum(1 for row in unaffected_rows if _row_recovered_safe(row, tau))
            recall_excluded = recovered / len(unaffected_rows)
        else:
            recall_excluded = None

        recall_downweighted = (
            _downweighted_recall(case_rows, gap_lookup, tau) if tau is not None else None
        )

        delta = (
            recall_excluded - recall_baseline
            if recall_excluded is not None and recall_baseline is not None
            else None
        )

        bootstrap_viable = n_unique_stars_excluded >= 2
        # bootstrap_recall_ci -> recall_score_from_recall_by_case (funnel.py) only ever averages
        # case names "weak"/"moderate" and silently returns 0.0 for anything else -- calling it
        # for "easy" alone would produce a degenerate (0.0, 0.0) CI on every resample regardless
        # of actual data (found by /code-review). Restrict to FITNESS_CASES, matching this
        # module's own plan-stage output example, which always showed "n/a (display only)" for
        # easy's CI column. Also note: even for weak/moderate this CI reflects
        # recall_by_case's un-thresholded exact+harmonic status metric, not the tau-thresholded
        # recall_baseline displayed beside it -- a real metric-mismatch caveat (flagged by
        # /code-review as a softer, non-blocking note), kept as a cross-check on the general
        # scale of sampling noise for this tier, not a CI on recall_baseline itself.
        bootstrap_ci_baseline = (
            bootstrap_recall_ci(case_rows) if case_rows and case in FITNESS_CASES else None
        )

        verdict = _verdict(delta, bootstrap_viable)

        # Direct recovery-rate-by-gap-affectedness comparison -- answers "does recovery rate
        # differ between gap-affected and unaffected items, beyond what chance would produce?"
        # directly, rather than requiring the reader to infer direction from `delta`'s sign. All
        # denominators guarded (None, never ZeroDivisionError) -- some detector/tier/seed
        # combinations legitimately have n_affected == 0 (e.g. "easy" tier rarely overlaps gaps).
        n_affected = len(affected_rows)
        n_unaffected = len(unaffected_rows)
        n_recovered_affected = (
            None
            if n_affected == 0 or tau is None
            else sum(1 for row in affected_rows if _row_recovered_safe(row, tau))
        )
        n_recovered_unaffected = (
            None
            if n_unaffected == 0 or tau is None
            else sum(1 for row in unaffected_rows if _row_recovered_safe(row, tau))
        )
        recovery_rate_affected = (
            None if n_recovered_affected is None else n_recovered_affected / n_affected
        )
        recovery_rate_unaffected = (
            None if n_recovered_unaffected is None else n_recovered_unaffected / n_unaffected
        )
        rate_difference = (
            recovery_rate_unaffected - recovery_rate_affected
            if recovery_rate_affected is not None and recovery_rate_unaffected is not None
            else None
        )
        rate_difference_ci = (
            bootstrap_recovery_rate_difference(affected_rows, unaffected_rows, tau)
            if tau is not None and affected_rows and unaffected_rows
            else None
        )
        significant = (
            None
            if rate_difference_ci is None
            else not (rate_difference_ci[0] <= 0.0 <= rate_difference_ci[1])
        )

        # /code-review finding: bootstrap_weighted_recall_ci must reuse the point estimate
        # compute_gap_recall_impact already computed above (recall_downweighted), not recompute a
        # second full `_downweighted_recall(case_rows, ...)` pass over the unresampled rows.
        recall_downweighted_ci = (
            bootstrap_weighted_recall_ci(case_rows, gap_lookup, tau, recall_downweighted)
            if tau is not None and recall_downweighted is not None
            else None
        )

        # Roadmap 6.0.8: the fine-grained coverage measure, aggregated separately from (and never
        # substituted for) the gap-touching fraction above. Weighted by each row's own MEASURED
        # epoch count (/code-review finding: an unweighted mean-of-means lets a row with 1 measured
        # epoch swing the tier-level average as much as a row with 20 -- weighting by epoch count
        # is equivalent to `sum(n_effective_transits) / sum(measured_epoch_count)`, a direct
        # coverage-weighted average over every measured epoch in this tier, not just over rows).
        coverage_entries = [
            gap_lookup[key]
            for row in case_rows
            if (key := _row_key(row, sector_field="sector", case_field="case")) in gap_lookup
            and gap_lookup[key].mean_coverage_fraction is not None
        ]
        n_rows_coverage_measured = len(coverage_entries)
        total_measured_epochs = sum(
            len(result.epoch_coverage_fractions) for result in coverage_entries
        )
        mean_coverage_fraction = (
            sum(result.n_effective_transits for result in coverage_entries) / total_measured_epochs
            if total_measured_epochs
            else None
        )

        per_case.append(
            CaseTierImpact(
                case=case,
                n_baseline=n_baseline,
                n_excluded=n_excluded,
                n_no_gap_data=n_no_gap_data,
                n_zero_transits_observed=n_zero_transits_observed,
                recall_baseline=recall_baseline,
                recall_excluded=recall_excluded,
                recall_downweighted=recall_downweighted,
                delta=delta,
                n_unique_stars_baseline=n_unique_stars_baseline,
                n_unique_stars_excluded=n_unique_stars_excluded,
                bootstrap_viable=bootstrap_viable,
                bootstrap_ci_baseline=bootstrap_ci_baseline,
                verdict=verdict,
                n_affected=n_affected,
                n_unaffected=n_unaffected,
                n_recovered_affected=n_recovered_affected,
                n_recovered_unaffected=n_recovered_unaffected,
                recovery_rate_affected=recovery_rate_affected,
                recovery_rate_unaffected=recovery_rate_unaffected,
                rate_difference=rate_difference,
                rate_difference_ci=rate_difference_ci,
                significant=significant,
                recall_downweighted_ci=recall_downweighted_ci,
                mean_coverage_fraction=mean_coverage_fraction,
                n_rows_coverage_measured=n_rows_coverage_measured,
            )
        )

    return GapRecallImpactStats(
        detector_name=detector_name,
        seed=seed,
        min_fraction_to_exclude=min_fraction_to_exclude,
        per_case=per_case,
    )


# --------------------------------------------------------------------------------------------
# Roadmap 6.0.4 / 6.0.8: benchmark N-mix calibration report.
#
# The "calibrate" half of 6.0.4, as opposed to the caption/README "report the regime" half. The
# question it answers, with real numbers rather than prose: what fraction of this benchmark's
# injected case-rows actually sit in the few-transit regime where the achievable completeness
# ceiling is ~50-60%, versus the many-transit regime -- and does recovery rate differ between the
# two buckets?
#
# 6.0.8 REPLACED the original 6.0.4 report's binary bracket (two hardcoded counting extremes,
# "nominal" and "gap-corrected", bracketing the true few-transit share 5.7%-62.3% on the real PR
# #122 production run -- too wide to be a useful single number) with ONE continuous number: N_eff,
# the coverage-weighted effective transit count from `quality_gaps.py::compute_transit_coverage`
# (`N_eff = sum(c_i)`, `c_i` a per-epoch coverage fraction against quality-mask gap intervals).
# Bucketing is on N_eff via `completeness_regimes.stratum_label_for` (widened to accept a float),
# not on the old binary "usable/not usable" epoch counts -- see `quality_gaps.py`'s module
# docstring for the model and its adversarial-review history.
#
# That PR #122 5.7%-62.3% figure is now INVALIDATED, not merely provisional: it was computed under
# `injection/sampling.py`'s pre-fix `[2,10]` day period distribution, which structurally excluded
# N=1 and under-represented N=2 relative to the documented/intended `[0.5,15]` day range that
# sampler now actually draws from (v3, stratified -- see that module's version-history comment). A
# re-run against the corrected sampler is the next (human-triggered) validation step; the figure
# above should not be treated as a valid (even if loose) bound on the real picture.
#
# It reuses `_row_key` and the exact (tic_id, sector, seed, case) join this module's coverage
# analysis already uses, `matched_fpr_threshold`/`_row_recovered` for the recovery outcome, and
# `completeness_regimes.wilson_interval`/`stratum_label_for` for the bucketing and CI. It does NOT
# touch the row-level gap-touching-fraction logic above (`_exclude_gap_affected`/
# `_downweighted_recall`), which reads a DIFFERENT, coarser, deliberately-unchanged quantity.
# --------------------------------------------------------------------------------------------


@dataclass
class NBucketStats:
    """One N bucket (few-transit or many-transit) within one scope (overall, or one case tier)."""

    label: str  # FEW_EVENT_LABEL or MANY_EVENT_LABEL
    n_rows: int
    fraction_of_bucketed_rows: float | None  # of rows that HAVE a measurable N_eff > 0
    n_unique_stars: int
    n_recovered: int | None  # None when tau is undefined (no recovery outcome computable)
    recovery_rate: float | None
    # Row-level Wilson CI. ANTI-CONSERVATIVE by construction -- rows from one star are correlated
    # (up to 8 seeds x 3 case tiers per star), so this is a scale-of-noise indicator, not a claim.
    # Printed with that caveat attached everywhere; see `wilson_interval`'s own docstring.
    ci_lower: float | None
    ci_upper: float | None
    # Roadmap 6.0.8: mean `N_eff` and mean `n_epochs_with_any_coverage` (a raw epoch count) across
    # this bucket's rows. Carried SEPARATELY, never averaged into one number -- the window-function
    # literature this bucketing follows counts epochs, the SNR literature this report's recovery
    # rate is driven by sums coverage, and the two can legitimately disagree (see this report's
    # printed divergence note and `quality_gaps.py`'s module docstring for why bucketing is on
    # N_eff, not raw epoch count).
    mean_n_effective_transits: float | None
    mean_epochs_with_any_coverage: float | None


@dataclass
class NMixScope:
    """The N mix for one scope: `case` is None for the all-injected-tiers overall scope."""

    case: str | None
    n_rows_total: int  # injected rows in this scope, before any N_eff filtering
    n_rows_no_n_data: int  # no matching entry in the coverage lookup, or N_eff unmeasurable there
    n_rows_zero_transits: int  # N_eff == 0: no usable coverage at all
    few: NBucketStats
    many: NBucketStats


@dataclass
class BenchmarkNMixReport:
    detector_name: str
    seed: int
    q: float
    tau: float | None
    overall: NMixScope
    per_case: list[NMixScope] = field(default_factory=list)


def _build_n_bucket(
    label: str,
    bucket_entries: list[tuple[dict, TransitCoverageResult]],
    n_bucketed_total: int,
    tau: float | None,
) -> NBucketStats:
    from meridia.evaluation.completeness_regimes import wilson_interval

    n_rows = len(bucket_entries)
    bucket_rows = [row for row, _result in bucket_entries]
    fraction = (n_rows / n_bucketed_total) if n_bucketed_total else None
    if tau is None or n_rows == 0:
        n_recovered = None
        recovery_rate = None
        ci = None
    else:
        n_recovered = sum(1 for row in bucket_rows if _row_recovered_safe(row, tau))
        recovery_rate = n_recovered / n_rows
        ci = wilson_interval(n_recovered, n_rows)
    mean_n_eff = (
        sum(result.n_effective_transits for _row, result in bucket_entries) / n_rows
        if n_rows
        else None
    )
    mean_epochs_any = (
        sum(result.n_epochs_with_any_coverage for _row, result in bucket_entries) / n_rows
        if n_rows
        else None
    )
    return NBucketStats(
        label=label,
        n_rows=n_rows,
        fraction_of_bucketed_rows=fraction,
        n_unique_stars=_unique_stars(bucket_rows),
        n_recovered=n_recovered,
        recovery_rate=recovery_rate,
        ci_lower=None if ci is None else ci[0],
        ci_upper=None if ci is None else ci[1],
        mean_n_effective_transits=mean_n_eff,
        mean_epochs_with_any_coverage=mean_epochs_any,
    )


def _build_n_mix_scope(
    case: str | None,
    scope_rows: list[dict],
    gap_lookup: dict[tuple, TransitCoverageResult],
    tau: float | None,
) -> NMixScope:
    from meridia.evaluation.completeness_regimes import (
        FEW_EVENT_LABEL,
        MANY_EVENT_LABEL,
        stratum_label_for,
    )

    few_entries: list[tuple[dict, TransitCoverageResult]] = []
    many_entries: list[tuple[dict, TransitCoverageResult]] = []
    n_no_n_data = 0
    n_zero_transits = 0

    for row in scope_rows:
        key = _row_key(row, sector_field="sector", case_field="case")
        # `key not in lookup` and a lookup entry with `n_effective_transits is None` are the same
        # thing for this report's purposes (no usable N_eff), and both are counted together
        # deliberately and NOT folded into either bucket -- an unmeasured row must never be
        # silently counted as many-transit.
        result = gap_lookup.get(key)
        n_eff = None if result is None else result.n_effective_transits
        if n_eff is None:
            n_no_n_data += 1
            continue
        if n_eff <= 0.0:
            # N_eff == 0: no usable coverage at all -- every enumerated epoch (if any) was fully
            # gap-covered. Not a few-transit data point; reported on its own line rather than
            # inflating the few-transit bucket's denominator.
            n_zero_transits += 1
            continue
        if stratum_label_for(n_eff) == FEW_EVENT_LABEL:
            few_entries.append((row, result))
        else:
            many_entries.append((row, result))

    n_bucketed = len(few_entries) + len(many_entries)
    return NMixScope(
        case=case,
        n_rows_total=len(scope_rows),
        n_rows_no_n_data=n_no_n_data,
        n_rows_zero_transits=n_zero_transits,
        few=_build_n_bucket(FEW_EVENT_LABEL, few_entries, n_bucketed, tau),
        many=_build_n_bucket(MANY_EVENT_LABEL, many_entries, n_bucketed, tau),
    )


def compute_benchmark_n_mix(
    rows: list[dict],
    gap_lookup: dict[tuple, TransitCoverageResult],
    q: float,
    detector_name: str,
    seed: int,
) -> BenchmarkNMixReport:
    """Pure function -- no I/O. Roadmap 6.0.4's calibration deliverable, put on a continuous
    duty-cycle/coverage-fraction basis by roadmap 6.0.8.

    `rows`: the same `baseline_cache`/`reference_cache` `val_raw_rows` `compute_gap_recall_impact`
    consumes. `gap_lookup`: the SAME `(tic_id, sector, seed, case) -> TransitCoverageResult` map
    `compute_gap_recall_impact` takes, pre-built by `build_coverage_lookup_for_rows` -- each row's
    transit geometry computed FRESH from that row's own real `seed` and real `injected_rp_rs`, so
    coverage is 100% by construction.

    DELIBERATELY NOT sourced from persisted `quality_gap_checks` rows. Two independent reasons,
    either one fatal: (1) since PR #114, `data/quality_gaps.py::_persist_star_check` writes every
    row with `seed=None`/`case_label=None` and no transit-count fields at all -- such a lookup
    would key on `(tic_id, sector, None, None)`, match nothing; (2) even the pre-#114 rows that do
    carry a count were computed for ONE hardcoded injection seed while real scoring uses 8 per-item
    seeds -- the ~1-in-8 coverage bug the original PR #110/#112 redesign existed to fix.

    Only INJECTED rows in `DISPLAY_CASES` participate: control/`real_far` rows carry no injected
    transit, so "how much transit coverage was observed" is not a meaningful question for them.
    `tau` is computed ONCE over the FULL, unfiltered `rows` via `matched_fpr_threshold` -- the same
    "one shared threshold, never refit per subgroup" rule `compute_gap_recall_impact` follows.

    ONE CONTINUOUS NUMBER, not a bracket (roadmap 6.0.8): each row's `N_eff` (coverage-weighted
    effective transit count, `quality_gaps.py::compute_transit_coverage`) is bucketed via
    `stratum_label_for` into few-transit / many-transit. `N_eff` is defined so `sqrt(N_eff)` is the
    relative SNR versus a fully-sampled star -- the sqrt only ever appears when converting to an
    SNR statement, never in this bucketing arithmetic, and coverage never multiplies a depth
    anywhere (see `quality_gaps.py`'s module docstring). This replaces the original 6.0.4 report's
    two-basis bracket (nominal/gap-corrected epoch counts, which on the real PR #122 production run
    bracketed the few-transit share 5.7%-62.3% -- too wide to be useful).

    N_eff-VS-EPOCH-COUNT DIVERGENCE: the window-function literature this bucketing follows counts
    *epochs*; the SNR literature this report's recovery rate is driven by sums *coverage*. These can
    legitimately disagree (e.g. 3 epochs at 60% coverage each -> `N_eff=1.8`, few-transit by SNR,
    but 3 distinct epochs -- relevant to the SEPARATE period-degeneracy argument behind the
    roadmap's ~50-60% ceiling). `NBucketStats.mean_epochs_with_any_coverage` is carried alongside
    `mean_n_effective_transits` so this divergence is visible, never averaged into one number: this
    report tracks the statistical (SNR) driver only, not the physical period-degeneracy one.

    Both buckets' CIs are ROW-level Wilson intervals and are anti-conservative (rows within a star
    are correlated); every printed CI says so. A star-resampled bootstrap of the few-vs-many
    difference is deliberately NOT computed here: unlike `bootstrap_recovery_rate_difference`'s
    affected/unaffected split, this report's job is the POPULATION MIX (what fraction of the
    benchmark is even in the few-transit regime), and the per-bucket rate is context for that mix,
    not a significance claim.

    PROVISIONAL/UNCALIBRATED (roadmap 6.0.8 disclosure, must travel with every printed report):
    validated against synthetic fixtures plus one production run (seed=42); not validated against a
    second independent seed or dataset. This is a precision change (one number instead of a
    bracket), not an accuracy/calibration change -- no calibrated absolute few-transit share is
    claimed anywhere."""
    tau = matched_fpr_threshold(rows, q)

    injected_rows = [
        row
        for row in rows
        if row.get("injected_rp_rs") is not None and row.get("case") in DISPLAY_CASES
    ]

    return BenchmarkNMixReport(
        detector_name=detector_name,
        seed=seed,
        q=q,
        tau=tau,
        overall=_build_n_mix_scope(None, injected_rows, gap_lookup, tau),
        per_case=[
            _build_n_mix_scope(
                case, [r for r in injected_rows if r.get("case") == case], gap_lookup, tau
            )
            for case in DISPLAY_CASES
        ],
    )


def format_benchmark_n_mix_report(report: BenchmarkNMixReport) -> str:
    """Operator-facing text form (same quarantine rules as everything else in this module: never
    formatted into a prompt-facing string). Roadmap 6.0.8: one continuous N_eff-basis share, no
    bracket."""
    from meridia.evaluation.completeness_regimes import (
        BENCHMARK_REGIME_CAVEAT,
        FEW_EVENT_CEILING_HIGH,
        FEW_EVENT_CEILING_LOW,
        FEW_EVENT_MAX_N,
    )

    provisional_disclosure = (
        "PROVISIONAL/UNCALIBRATED: validated against synthetic fixtures plus one production run "
        "(seed=42); not validated against a second independent seed or dataset. This is a "
        "precision change (one number instead of a bracket), not an accuracy/calibration change."
    )

    def _bucket_line(bucket: NBucketStats) -> str:
        frac = (
            "n/a"
            if bucket.fraction_of_bucketed_rows is None
            else f"{bucket.fraction_of_bucketed_rows:.1%}"
        )
        rate = "n/a" if bucket.recovery_rate is None else f"{bucket.recovery_rate:.3f}"
        ci = "n/a" if bucket.ci_lower is None else f"[{bucket.ci_lower:.3f},{bucket.ci_upper:.3f}]"
        recovered = "n/a" if bucket.n_recovered is None else str(bucket.n_recovered)
        mean_n_eff = (
            "n/a"
            if bucket.mean_n_effective_transits is None
            else f"{bucket.mean_n_effective_transits:.2f}"
        )
        mean_epochs = (
            "n/a"
            if bucket.mean_epochs_with_any_coverage is None
            else f"{bucket.mean_epochs_with_any_coverage:.2f}"
        )
        return (
            f"    {bucket.label:<12} rows={bucket.n_rows:<6} share={frac:>7}  "
            f"stars={bucket.n_unique_stars:<4} recovered={recovered:<6} "
            f"recovery_rate={rate:>6} wilson95={ci} mean_N_eff={mean_n_eff:>6} "
            f"mean_epochs_with_any_coverage={mean_epochs:>6}"
        )

    def _scope_block(scope: NMixScope) -> list[str]:
        name = "OVERALL (all injected tiers)" if scope.case is None else f"case={scope.case}"
        return [
            f"  {name}: {scope.n_rows_total} injected rows "
            f"({scope.n_rows_no_n_data} with no N_eff data, "
            f"{scope.n_rows_zero_transits} with N_eff=0 / no usable coverage at all)",
            _bucket_line(scope.few),
            _bucket_line(scope.many),
        ]

    def _share(scope: NMixScope) -> str:
        frac = scope.few.fraction_of_bucketed_rows
        return "n/a" if frac is None else f"{frac:.1%}"

    lines = [
        f"Benchmark N-mix calibration (roadmap 6.0.4/6.0.8): detector={report.detector_name} "
        f"seed={report.seed} q={report.q} "
        f"tau={'n/a' if report.tau is None else f'{report.tau:.6g}'}",
        f"  Buckets use the same N<={FEW_EVENT_MAX_N} threshold as the real-planet-recall band "
        f"(~{FEW_EVENT_CEILING_LOW:.0%}-{FEW_EVENT_CEILING_HIGH:.0%} achievable completeness "
        f"ceiling at N<={FEW_EVENT_MAX_N}), now applied to N_eff (a continuous, coverage-weighted "
        "effective transit count) rather than a raw epoch count.",
        "  'share' is of rows that HAVE a measurable N_eff > 0; wilson95 is a ROW-level interval "
        "and is ANTI-CONSERVATIVE (rows within a star are correlated) -- read it as scale-of-noise, "
        "not as a significance claim.",
        f"  HEADLINE -- share of injected rows in the few-transit (N_eff<={FEW_EVENT_MAX_N}) regime "
        f"is {_share(report.overall)}. This replaces the earlier two-basis bracket "
        "(nominal/gap-corrected epoch counts) with one continuous number.",
        "  N_eff-VS-EPOCH-COUNT DIVERGENCE: N_eff (SNR-driven, this report's bucketing key) and the "
        "raw epoch count (window-function/period-degeneracy driven) can legitimately disagree -- "
        "see mean_N_eff vs mean_epochs_with_any_coverage per bucket below. This report tracks the "
        "SNR-driven few-transit ceiling only, never averaged with the physical period-degeneracy "
        "driver.",
        f"  {provisional_disclosure}",
        "",
        "OVERALL AND PER-CASE N_eff MIX:",
        *_scope_block(report.overall),
    ]
    lines.extend(line for scope in report.per_case for line in _scope_block(scope))
    lines.append("")
    lines.append(BENCHMARK_REGIME_CAVEAT)
    return "\n".join(lines)


def _row_recovered_safe(row: dict, tau: float) -> bool:
    """Thin wrapper around `fitness.py::_row_recovered`, called once per row (not in a hot
    bootstrap loop, unlike `_downweighted_recall`'s use of the module-top-level import) -- imports
    lazily purely to keep this module's public surface free of a private fitness.py symbol under
    its own name; behavior is identical, this is not a reimplementation."""
    from meridia.evolution.fitness import _row_recovered

    return _row_recovered(row, tau)

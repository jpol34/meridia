"""Offline analysis (NOT a live scoring change): measures how much BLS/TLS-reference recall
would shift if injected-transit items whose ground-truth transit window overlaps a quality-mask
data gap (`data/quality_gaps.py`) were excluded or down-weighted from scoring. Follow-up to PR
#110's quality-gap diagnostic, which found 76-79% of stars have >=50% of observed transits
gap-affected on the real dataset -- this module turns that finding into a NUMBER (a go/no-go
input for a later, separate decision about whether to build a real scoring-path fix), by joining
`quality_gap_checks` rows against an already-computed BLS/TLS reference row set and recomputing
recall under an "exclude gap-affected items" and a "down-weight by 1 - fraction_affected" variant.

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

from dataclasses import dataclass, field

from meridia.data.quality_gaps import DEFAULT_AGGREGATE_FLAG_FRACTION
from meridia.evolution.fitness import (
    DISPLAY_CASES,
    FITNESS_CASES,
    matched_fpr_threshold,
    thresholded_recall_by_case,
)
from meridia.evolution.statistics import bootstrap_recall_ci

# Verdict thresholds on |delta| = |recall_excluded - recall_baseline|.
DELTA_NOISE_THRESHOLD = 0.02  # 2 percentage points
DELTA_MATERIAL_THRESHOLD = 0.08  # 8 percentage points
# Roughly a third of the promotion gate's real working scale (n=46 unique stars) -- below this,
# a case tier's excluded-variant recall is treated as too small-N to trust, regardless of delta
# size (see _verdict's precedence rule).
MIN_UNIQUE_STARS_SOFT_WARNING = 15


def _row_key(row: dict, *, sector_field: str, case_field: str) -> tuple[str, int | None, int, str]:
    """(tic_id, resolved_sector, seed, case) -- the join key shared between baseline/reference
    cache rows (own column names `sector`/`case`) and `quality_gap_checks` rows (own column names
    `resolved_sector`/`case_label`). `sector_field`/`case_field` name which of the two naming
    conventions `row` uses, so this one function builds a consistent key from BOTH sides of the
    join -- callers pass `sector_field="sector", case_field="case"` for baseline/reference rows
    and `sector_field="resolved_sector", case_field="case_label"` for quality_gap_checks rows (see
    `compute_gap_recall_impact`)."""
    return (
        row.get("tic_id"),
        row.get(sector_field),
        row.get("seed"),
        row.get(case_field),
    )


def _build_gap_lookup(quality_gap_rows: list[dict]) -> dict[tuple, dict]:
    """quality_gap_checks rows keyed by `_row_key` (resolved_sector/case_label naming). Rows with
    `case_label IS NULL` (the gap-interval-only row `_persist_star_check` writes per star) are
    excluded -- they carry no `fraction_transits_affected` at all and would collide with a real
    per-case row's key only by accident (case_label None vs a real case string never matches
    anyway), included here only for clarity."""
    lookup: dict[tuple, dict] = {}
    for row in quality_gap_rows:
        if row.get("case_label") is None:
            continue
        key = _row_key(row, sector_field="resolved_sector", case_field="case_label")
        lookup[key] = row
    return lookup


def _exclude_gap_affected(
    rows: list[dict],
    gap_lookup: dict[tuple, dict],
    min_fraction_to_exclude: float,
) -> tuple[list[dict], int, int]:
    """Returns `(filtered_rows, n_no_gap_data, n_zero_transits_observed)`.

    A row with no matching `quality_gap_checks` entry passes through UNCHANGED (not dropped, not
    treated as excluded) -- counted in `n_no_gap_data`, not silently absorbed into the excluded or
    kept count without a trace. A row whose matching entry has `fraction_transits_affected is
    None` (i.e. `n_transits_observed == 0` in the gap check) ALSO passes through unchanged,
    counted separately in `n_zero_transits_observed` -- `None` is NOT the same as `0.0` and must
    never be treated as "not affected" (that would silently keep a row this diagnostic has no
    actual overlap measurement for, as if it had been checked and cleared)."""
    filtered: list[dict] = []
    n_no_gap_data = 0
    n_zero_transits_observed = 0
    for row in rows:
        key = _row_key(row, sector_field="sector", case_field="case")
        gap_row = gap_lookup.get(key)
        if gap_row is None:
            n_no_gap_data += 1
            filtered.append(row)
            continue
        fraction = gap_row.get("fraction_transits_affected")
        if fraction is None:
            n_zero_transits_observed += 1
            filtered.append(row)
            continue
        if fraction >= min_fraction_to_exclude:
            continue  # excluded
        filtered.append(row)
    return filtered, n_no_gap_data, n_zero_transits_observed


def _downweighted_recall(
    case_rows: list[dict],
    gap_lookup: dict[tuple, dict],
    tau: float,
) -> float | None:
    """Weighted recall over `case_rows`, weight = `1 - fraction_transits_affected` per row. A row
    with no matching `quality_gap_checks` entry, or whose match has `fraction_transits_affected
    is None`, gets weight 1.0 -- conservative: it does not invent an exclusion/down-weight for an
    item this diagnostic has no actual overlap measurement for. Returns `None` if total weight is
    0 (every row's weight collapsed to 0, i.e. every row is fully gap-affected)."""
    from meridia.evolution.fitness import _row_recovered

    total_weight = 0.0
    recovered_weight = 0.0
    for row in case_rows:
        key = _row_key(row, sector_field="sector", case_field="case")
        gap_row = gap_lookup.get(key)
        fraction = None if gap_row is None else gap_row.get("fraction_transits_affected")
        weight = 1.0 if fraction is None else max(0.0, 1.0 - fraction)
        total_weight += weight
        if _row_recovered(row, tau):
            recovered_weight += weight
    if total_weight == 0.0:
        return None
    return recovered_weight / total_weight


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
    n_zero_transits_observed: int  # rows where fraction_transits_affected is None (not 0.0!)
    recall_baseline: float | None
    recall_excluded: float | None
    recall_downweighted: float | None
    delta: float | None  # recall_excluded - recall_baseline
    n_unique_stars_baseline: int
    n_unique_stars_excluded: int
    bootstrap_viable: bool  # n_unique_stars_excluded >= 2
    bootstrap_ci_baseline: tuple[float, float] | None
    verdict: str  # "noise" | "modest" | "material", or "down-weight-only (small-N override)"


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
    quality_gap_rows: list[dict],
    q: float,
    detector_name: str,
    seed: int,
    min_fraction_to_exclude: float = DEFAULT_AGGREGATE_FLAG_FRACTION,
) -> GapRecallImpactStats:
    """Pure function -- no I/O. `rows`: baseline_cache or reference_cache `val_raw_rows`, already
    loaded by the caller. `quality_gap_rows`: `store.iter_quality_gap_checks(seed=...)` rows,
    already loaded by the caller.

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
    gap_lookup = _build_gap_lookup(quality_gap_rows)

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

        excluded_rows, n_no_gap_data, n_zero_transits_observed = _exclude_gap_affected(
            case_rows, gap_lookup, min_fraction_to_exclude
        )
        n_excluded = n_baseline - len(excluded_rows)
        n_unique_stars_excluded = _unique_stars(excluded_rows)

        if tau is not None and excluded_rows:
            recovered = sum(1 for row in excluded_rows if _row_recovered_safe(row, tau))
            recall_excluded = recovered / len(excluded_rows)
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
            )
        )

    return GapRecallImpactStats(
        detector_name=detector_name,
        seed=seed,
        min_fraction_to_exclude=min_fraction_to_exclude,
        per_case=per_case,
    )


def _row_recovered_safe(row: dict, tau: float) -> bool:
    """Thin wrapper around `fitness.py::_row_recovered` -- imported lazily inside
    `compute_gap_recall_impact`/`_downweighted_recall` (not at module top-level) purely to keep
    this module's public surface free of a private fitness.py symbol in its own namespace;
    behavior is identical, this is not a reimplementation."""
    from meridia.evolution.fitness import _row_recovered

    return _row_recovered(row, tau)

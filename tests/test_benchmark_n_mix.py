"""Tests for roadmap 6.0.4/6.0.8's benchmark N-mix calibration report
(`evolution/gap_recall_impact.py::compute_benchmark_n_mix`).

Exercised entirely against hand-built rows and hand-built `TransitCoverageResult` lookups --
deliberately NOT against any real `evolve.db`, which in this repo has no populated benchmark rows
(those only ever come from a real Railway run). The point is that the join key and the N_eff
bucketing are provably right BEFORE a human runs the command against real state.

ROADMAP 6.0.8: replaced the original 6.0.4 report's binary two-basis bracket (nominal/gap-corrected
epoch counts, which the real PR #122 production run showed bracketed the few-transit share
5.7%-62.3% -- too wide to be useful) with ONE continuous number, `N_eff` (coverage-weighted
effective transit count, `quality_gaps.py::compute_transit_coverage`). `NOMINAL_BASIS`/
`GAP_CORRECTED_BASIS`/`NMixView` and the bracket-formatting logic are gone entirely -- this file
tests the single-basis replacement. See `test_pr122_endpoints_are_documented_as_named_constants`
below for how the old bracket's real numbers are preserved for human comparison, not deleted.

NOTE ON WHY THERE IS NO `quality_gap_checks` FIXTURE HERE: an earlier draft of this report offered
a `--source quality-gap-checks` path and tested it against a fixture table populated with
seed/case_label/n_transits_observed values. That test passed while the feature was dead --
`data/quality_gaps.py::_persist_star_check` has written those three columns as NULL since PR #114,
so no such row exists in reality. The path was removed rather than documented, and its
false-assurance fixture with it."""

from __future__ import annotations

import pytest

from meridia.data.quality_gaps import TransitCoverageResult
from meridia.evaluation.completeness_regimes import (
    FEW_EVENT_LABEL,
    FEW_EVENT_MAX_N,
    MANY_EVENT_LABEL,
    wilson_interval,
)
from meridia.evolution.gap_recall_impact import (
    compute_benchmark_n_mix,
    format_benchmark_n_mix_report,
)

# Threshold arithmetic for the fixtures below. With q=0.5 and control scores [0.0, 1.0],
# matched_fpr_threshold sorts descending and takes index floor(0.5*2)=1 -> tau = 0.0. So an
# injected row with status "exact" and top_score > 0.0 is recovered; top_score == 0.0 is not
# (the comparison is strict).
Q = 0.5
_CONTROLS = [
    {"tic_id": "c0", "sector": 1, "seed": 0, "case": "control", "top_score": 0.0, "status": "none"},
    {"tic_id": "c1", "sector": 1, "seed": 0, "case": "control", "top_score": 1.0, "status": "none"},
]


def _row(tic_id, sector, seed, case, *, recovered, rp_rs=0.025):
    return {
        "tic_id": tic_id,
        "sector": sector,
        "seed": seed,
        "case": case,
        "top_score": 5.0 if recovered else 0.0,
        "status": "exact",
        "injected_rp_rs": rp_rs,
    }


def _coverage(n_effective_transits, n_epochs_with_any_coverage=None, case_label="weak"):
    """A `TransitCoverageResult` shaped exactly as `compute_transit_coverage` builds one, with
    `n_effective_transits` set directly (the N_eff this report buckets on). `n_epochs` is set equal
    to `ceil(n_effective_transits)` when not overridden -- irrelevant to bucketing itself (which
    reads `n_effective_transits` only), but kept internally consistent for the
    `mean_epochs_with_any_coverage` divergence fields."""
    import math

    if n_effective_transits is None:
        n_epochs = 0
        coverage_fractions: list[float] = []
    else:
        n_epochs = max(1, math.ceil(n_effective_transits))
        coverage_fractions = [n_effective_transits / n_epochs] * n_epochs
    if n_epochs_with_any_coverage is None:
        n_epochs_with_any_coverage = sum(1 for c in coverage_fractions if c > 0.0)
    return TransitCoverageResult(
        case_label=case_label,
        rp_rs=0.025,
        duration_days=0.1,
        n_epochs=n_epochs,
        epoch_coverage_fractions=coverage_fractions,
        n_effective_transits=n_effective_transits,
        mean_coverage_fraction=(
            None
            if n_effective_transits is None or n_epochs == 0
            else n_effective_transits / n_epochs
        ),
        n_epochs_with_any_coverage=n_epochs_with_any_coverage,
        n_epochs_unmeasurable=0,
        n_epochs_touching_gap_window=0,
        overlap_threshold_transit_durations=2.0,
    )


# --- N_eff bucketing (roadmap 6.0.8) -------------------------------------------------------------


def test_partial_coverage_moves_a_row_from_many_to_few():
    """The bias 6.0.8 exists to fix: a row with 4 enumerated epochs at low coverage has a small
    N_eff (few-transit by SNR) even though the raw epoch count alone (the old 'nominal' basis)
    would have called it many-transit."""
    rows = list(_CONTROLS) + [_row("s0", 5, 1, "weak", recovered=True)]
    # 4 epochs, coverage 0.25 each -> N_eff = 1.0 (few-transit), but n_epochs_with_any_coverage = 4.
    gap_lookup = {("s0", 5, 1, "weak"): _coverage(1.0, n_epochs_with_any_coverage=4)}
    report = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42)

    assert report.overall.few.n_rows == 1
    assert report.overall.many.n_rows == 0
    assert report.overall.few.mean_n_effective_transits == pytest.approx(1.0)
    assert report.overall.few.mean_epochs_with_any_coverage == pytest.approx(4.0)


def test_full_coverage_many_epochs_is_many_transit():
    rows = list(_CONTROLS) + [_row("s0", 5, 1, "weak", recovered=True)]
    gap_lookup = {("s0", 5, 1, "weak"): _coverage(6.0)}
    report = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42)
    assert report.overall.many.n_rows == 1
    assert report.overall.few.n_rows == 0


def test_zero_effective_transits_is_reported_separately_not_a_few_transit_bucket_member():
    """N_eff == 0 (every epoch fully gap-covered) is NOT a few-transit data point; it must not
    inflate that bucket's denominator."""
    rows = list(_CONTROLS) + [_row("s0", 5, 1, "weak", recovered=False)]
    gap_lookup = {("s0", 5, 1, "weak"): _coverage(0.0, n_epochs_with_any_coverage=0)}
    report = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42)
    assert report.overall.n_rows_zero_transits == 1
    assert report.overall.few.n_rows == 0
    assert report.overall.many.n_rows == 0


def test_unmeasurable_n_eff_is_no_n_data_not_zero():
    """`n_effective_transits is None` (unmeasurable) is distinct from `== 0.0` (measured as zero
    coverage) -- must land in `n_rows_no_n_data`, never silently treated as zero."""
    rows = list(_CONTROLS) + [_row("s0", 5, 1, "weak", recovered=True)]
    gap_lookup = {("s0", 5, 1, "weak"): _coverage(None)}
    report = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42)
    assert report.overall.n_rows_no_n_data == 1
    assert report.overall.n_rows_zero_transits == 0
    assert report.overall.few.n_rows == 0
    assert report.overall.many.n_rows == 0


def test_bucket_boundary_is_few_event_max_n_on_n_eff():
    rows = list(_CONTROLS) + [
        _row("s0", 5, 1, "weak", recovered=True),
        _row("s1", 5, 1, "weak", recovered=True),
    ]
    gap_lookup = {
        ("s0", 5, 1, "weak"): _coverage(float(FEW_EVENT_MAX_N)),
        ("s1", 5, 1, "weak"): _coverage(float(FEW_EVENT_MAX_N) + 0.01),
    }
    overall = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42).overall
    assert overall.few.n_rows == 1
    assert overall.many.n_rows == 1


# --- population mix ---------------------------------------------------------------------------


def _fixture_rows_and_lookup():
    """6 few-transit rows (N_eff <= 2, 4 recovered) and 4 many-transit rows (N_eff >= 3, 1
    recovered), all 'weak', spread over 5 stars, plus the two control rows tau is fit from. Full
    coverage everywhere (N_eff == epoch count), so this fixture exercises the population-mix
    bookkeeping without also exercising the partial-coverage divergence (covered above)."""
    spec = [
        # (tic, seed, n_eff, recovered)
        ("s0", 1, 1.0, True),
        ("s0", 2, 2.0, True),
        ("s1", 1, 2.0, True),
        ("s1", 2, 2.0, True),
        ("s2", 1, 1.0, False),
        ("s2", 2, 2.0, False),
        ("s3", 1, 5.0, True),
        ("s3", 2, 8.0, False),
        ("s4", 1, 3.0, False),
        ("s4", 2, 12.0, False),
    ]
    rows = list(_CONTROLS)
    gap_lookup = {}
    for tic, seed, n_eff, recovered in spec:
        rows.append(_row(tic, 5, seed, "weak", recovered=recovered))
        gap_lookup[(tic, 5, seed, "weak")] = _coverage(n_eff)
    return rows, gap_lookup


def test_population_mix_fraction_and_recovery_rate_by_bucket():
    rows, gap_lookup = _fixture_rows_and_lookup()
    overall = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42).overall

    assert overall.n_rows_total == 10  # controls excluded, injected rows only
    assert overall.n_rows_no_n_data == 0
    assert overall.n_rows_zero_transits == 0

    assert overall.few.label == FEW_EVENT_LABEL
    assert overall.few.n_rows == 6
    assert overall.few.fraction_of_bucketed_rows == pytest.approx(0.6)
    assert overall.few.n_unique_stars == 3
    assert overall.few.n_recovered == 4
    assert overall.few.recovery_rate == pytest.approx(4 / 6)

    assert overall.many.label == MANY_EVENT_LABEL
    assert overall.many.n_rows == 4
    assert overall.many.fraction_of_bucketed_rows == pytest.approx(0.4)
    assert overall.many.n_unique_stars == 2
    assert overall.many.n_recovered == 1
    assert overall.many.recovery_rate == pytest.approx(0.25)

    assert overall.few.fraction_of_bucketed_rows + overall.many.fraction_of_bucketed_rows == (
        pytest.approx(1.0)
    )


def test_bucket_wilson_cis_match_the_shared_helper_exactly():
    rows, gap_lookup = _fixture_rows_and_lookup()
    overall = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42).overall
    for bucket, (successes, n) in ((overall.few, (4, 6)), (overall.many, (1, 4))):
        expected = wilson_interval(successes, n)
        assert bucket.ci_lower == pytest.approx(expected[0])
        assert bucket.ci_upper == pytest.approx(expected[1])
        assert bucket.ci_lower <= bucket.recovery_rate <= bucket.ci_upper


def test_rows_with_no_gap_entry_are_counted_separately_never_folded_into_a_bucket():
    rows = list(_CONTROLS) + [
        _row("s0", 5, 1, "weak", recovered=True),
        _row("s1", 5, 1, "weak", recovered=True),
    ]
    gap_lookup = {("s0", 5, 1, "weak"): _coverage(2.0)}  # s1 absent entirely
    overall = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42).overall
    assert overall.n_rows_total == 2
    assert overall.n_rows_no_n_data == 1
    assert overall.few.n_rows == 1
    assert overall.many.n_rows == 0
    assert overall.few.fraction_of_bucketed_rows == pytest.approx(1.0)


def test_control_and_non_display_case_rows_never_enter_the_mix():
    rows = list(_CONTROLS) + [
        _row("s0", 5, 1, "weak", recovered=True),
        {**_row("s1", 5, 1, "real_far", recovered=True), "injected_rp_rs": None},
    ]
    gap_lookup = {
        ("s0", 5, 1, "weak"): _coverage(2.0),
        ("s1", 5, 1, "real_far"): _coverage(2.0),
        ("c0", 1, 0, "control"): _coverage(2.0),
    }
    overall = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42).overall
    assert overall.n_rows_total == 1
    assert overall.few.n_rows == 1


def test_per_case_scopes_partition_the_overall_scope():
    rows = list(_CONTROLS) + [
        _row("s0", 5, 1, "weak", recovered=True),
        _row("s0", 5, 1, "moderate", recovered=False),
        _row("s0", 5, 1, "easy", recovered=True),
    ]
    gap_lookup = {
        ("s0", 5, 1, "weak"): _coverage(1.0),
        ("s0", 5, 1, "moderate"): _coverage(2.0),
        ("s0", 5, 1, "easy"): _coverage(7.0),
    }
    report = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42)
    assert [s.case for s in report.per_case] == ["weak", "moderate", "easy"]
    assert sum(s.n_rows_total for s in report.per_case) == report.overall.n_rows_total
    by_case = {s.case: s for s in report.per_case}
    assert by_case["weak"].few.n_rows == 1 and by_case["weak"].many.n_rows == 0
    assert by_case["easy"].few.n_rows == 0 and by_case["easy"].many.n_rows == 1


def test_undefined_tau_yields_no_recovery_numbers_but_still_reports_the_mix():
    """No control rows -> matched_fpr_threshold is None. The POPULATION MIX is still the point of
    this report and must survive; the recovery rates simply go None rather than being invented."""
    rows = [_row("s0", 5, 1, "weak", recovered=True), _row("s1", 5, 1, "weak", recovered=False)]
    gap_lookup = {("s0", 5, 1, "weak"): _coverage(2.0), ("s1", 5, 1, "weak"): _coverage(9.0)}
    report = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42)
    assert report.tau is None
    overall = report.overall
    assert overall.few.n_rows == 1
    assert overall.few.fraction_of_bucketed_rows == pytest.approx(0.5)
    assert overall.few.recovery_rate is None
    assert overall.few.n_recovered is None
    assert overall.few.ci_lower is None


def test_empty_rows_do_not_raise_and_report_no_mix():
    report = compute_benchmark_n_mix([], {}, Q, "baseline", 42)
    assert report.overall.n_rows_total == 0
    assert report.overall.few.fraction_of_bucketed_rows is None
    assert report.overall.few.recovery_rate is None


# --- formatting -------------------------------------------------------------------------------


def test_formatted_report_states_a_single_headline_and_the_caveats():
    rows, gap_lookup = _fixture_rows_and_lookup()
    text = format_benchmark_n_mix_report(
        compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42)
    )
    assert "Benchmark N-mix calibration" in text
    assert FEW_EVENT_LABEL in text and MANY_EVENT_LABEL in text
    assert "ANTI-CONSERVATIVE" in text
    assert "HEADLINE" in text
    assert "60.0%" in text  # the single N_eff-basis share for this fixture (6/10)
    # No bracket-reporting language survives from the old two-basis report (a passing historical
    # mention of "nominal"/"gap-corrected" epoch counts, in the divergence note's prose, is fine --
    # what must be gone is the BASIS/BRACKETED structure itself).
    assert "BRACKETED between" not in text
    assert "BASIS:" not in text
    # The N_eff-vs-epoch-count divergence note and the provisional-calibration disclosure are both
    # present, per roadmap 6.0.8's calibration-honesty requirement.
    assert "N_eff-VS-EPOCH-COUNT DIVERGENCE" in text
    assert "PROVISIONAL/UNCALIBRATED" in text
    assert "not validated against a second independent seed or dataset" in text
    # The honest UNDEFINED finding travels with the report (from BENCHMARK_REGIME_CAVEAT).
    assert "UNDEFINED" in text
    assert "not PASS" in text


def test_formatted_headline_reflects_partial_coverage_not_raw_epoch_count():
    """Regression guard for the bias itself: a heavily-gap-affected row must read as few-transit
    (low N_eff) in the printed headline, even though its raw epoch count alone is high."""
    rows = list(_CONTROLS)
    gap_lookup = {}
    for i in range(6):
        rows.append(_row(f"s{i}", 5, 1, "weak", recovered=True))
        # 4 epochs, coverage 0.25 each -> N_eff = 1.0 (few-transit).
        gap_lookup[(f"s{i}", 5, 1, "weak")] = _coverage(1.0, n_epochs_with_any_coverage=4)
    report = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42)
    assert report.overall.few.fraction_of_bucketed_rows == pytest.approx(1.0)
    text = format_benchmark_n_mix_report(report)
    assert "100.0%" in text
    assert "mean_epochs_with_any_coverage=  4.00" in text


# --- PR #122 production-run endpoints (roadmap 6.0.8) --------------------------------------------

# Pinned from the archived `nmix-results` GitHub release asset
# (benchmark-n-mix-railway-nmix-20260910191428.json), the real production run under the OLD
# two-basis bracket report (roadmap 6.0.4 closeout, ROADMAP.md). Kept as named constants purely for
# human comparison against the new single N_eff-basis number -- NOT recomputed from a fixture here
# (the archived release asset contains only aggregated per-bucket statistics, no per-row/per-star/
# per-epoch data, so a recomputation-from-fixture test is not buildable), and NOT asserted as a
# containment/bound on anything this module computes now (the old bracket's basis no longer exists
# in this codebase for a test to compare against structurally).
PR122_NOMINAL_FEW_TRANSIT_SHARE = 0.057
PR122_GAP_CORRECTED_FEW_TRANSIT_SHARE = 0.623
PR122_N_ROWS = 1104


def test_pr122_endpoints_are_documented_as_named_constants():
    """Pins the archived PR #122 production run's bracket endpoints as named constants (see the
    comment above) -- a human-readable anchor for comparing the new single N_eff-basis number
    against the old bracket, not a computed assertion against this session's code."""
    assert PR122_NOMINAL_FEW_TRANSIT_SHARE < PR122_GAP_CORRECTED_FEW_TRANSIT_SHARE
    assert PR122_N_ROWS == 1104

"""Tests for roadmap 6.0.4's benchmark N-mix calibration report
(`evolution/gap_recall_impact.py::compute_benchmark_n_mix`).

Exercised entirely against hand-built rows and hand-built `TransitGapOverlapResult` lookups --
deliberately NOT against any real `evolve.db`, which in this repo has no populated benchmark rows
(those only ever come from a real Railway run). The point is that the join key, the two counting
bases and the bucketing are provably right BEFORE a human runs the command against real state.

NOTE ON WHY THERE IS NO `quality_gap_checks` FIXTURE HERE: an earlier draft of this report offered
a `--source quality-gap-checks` path and tested it against a fixture table populated with
seed/case_label/n_transits_observed values. That test passed while the feature was dead --
`data/quality_gaps.py::_persist_star_check` has written those three columns as NULL since PR #114,
so no such row exists in reality. The path was removed rather than documented, and its
false-assurance fixture with it."""

from __future__ import annotations

import pytest

from meridia.data.quality_gaps import TransitGapOverlapResult
from meridia.evaluation.completeness_regimes import (
    FEW_EVENT_LABEL,
    FEW_EVENT_MAX_N,
    MANY_EVENT_LABEL,
    wilson_interval,
)
from meridia.evolution.gap_recall_impact import (
    GAP_CORRECTED_BASIS,
    NOMINAL_BASIS,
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


def _gap(n_observed, n_overlapping=0, case_label="weak"):
    """A `TransitGapOverlapResult` shaped exactly as `compute_transit_gap_overlap` builds one:
    `n_transits_observed` counts EVERY enumerated epoch, and `n_transits_overlapping_gap` is a
    SUBSET of it (not a separate population) -- which is the whole reason the report carries two
    counting bases."""
    assert n_overlapping <= n_observed
    return TransitGapOverlapResult(
        case_label=case_label,
        rp_rs=0.025,
        duration_days=0.1,
        n_transits_observed=n_observed,
        n_transits_overlapping_gap=n_overlapping,
        fraction_transits_affected=(None if n_observed == 0 else n_overlapping / n_observed),
        overlap_threshold_transit_durations=2.0,
    )


# --- the two counting bases -------------------------------------------------------------------


def test_gap_affected_epochs_are_counted_in_nominal_and_removed_in_gap_corrected():
    """The bias this bracket exists to expose: a row with 4 enumerated epochs of which 3 are
    gap-affected has ONE usable transit, but nominal N counts it as a 4-transit (many) row."""
    rows = list(_CONTROLS) + [_row("s0", 5, 1, "weak", recovered=True)]
    gap_lookup = {("s0", 5, 1, "weak"): _gap(4, 3)}
    report = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42)

    assert report.nominal.basis == NOMINAL_BASIS
    assert report.nominal.overall.many.n_rows == 1
    assert report.nominal.overall.few.n_rows == 0

    assert report.gap_corrected.basis == GAP_CORRECTED_BASIS
    assert report.gap_corrected.overall.few.n_rows == 1
    assert report.gap_corrected.overall.many.n_rows == 0


def test_gap_corrected_share_is_never_below_the_nominal_share():
    """Subtracting a subset can only move rows from many -> few, so the gap-corrected few-transit
    share brackets the nominal one from above. Asserted as an invariant, not a single example."""
    spec = [(1, 0), (2, 1), (3, 1), (4, 3), (6, 0), (9, 5), (12, 11), (5, 2)]
    rows = list(_CONTROLS)
    gap_lookup = {}
    for i, (n_obs, n_ovl) in enumerate(spec):
        rows.append(_row(f"s{i}", 5, 1, "weak", recovered=i % 2 == 0))
        gap_lookup[(f"s{i}", 5, 1, "weak")] = _gap(n_obs, n_ovl)
    report = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42)
    assert (
        report.gap_corrected.overall.few.fraction_of_bucketed_rows
        >= report.nominal.overall.few.fraction_of_bucketed_rows
    )


def test_fully_gap_affected_row_is_zero_transits_on_the_corrected_basis_not_few_transit():
    """All epochs gap-affected -> no usable transit at all. That is not a few-transit data point
    and must not inflate the few bucket's denominator; it goes on the N=0 line."""
    rows = list(_CONTROLS) + [_row("s0", 5, 1, "weak", recovered=False)]
    gap_lookup = {("s0", 5, 1, "weak"): _gap(3, 3)}
    report = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42)
    assert report.nominal.overall.many.n_rows == 1
    assert report.gap_corrected.overall.n_rows_zero_transits == 1
    assert report.gap_corrected.overall.few.n_rows == 0
    assert report.gap_corrected.overall.many.n_rows == 0


# --- population mix ---------------------------------------------------------------------------


def _fixture_rows_and_lookup():
    """6 few-transit rows (4 recovered) and 4 many-transit rows (1 recovered), all 'weak',
    spread over 5 stars, plus the two control rows tau is fit from. No gap overlap anywhere, so
    both bases agree -- the bases are exercised separately above."""
    spec = [
        # (tic, seed, n_transits, recovered)
        ("s0", 1, 1, True),
        ("s0", 2, 2, True),
        ("s1", 1, 2, True),
        ("s1", 2, 2, True),
        ("s2", 1, 1, False),
        ("s2", 2, 2, False),
        ("s3", 1, 5, True),
        ("s3", 2, 8, False),
        ("s4", 1, 3, False),
        ("s4", 2, 12, False),
    ]
    rows = list(_CONTROLS)
    gap_lookup = {}
    for tic, seed, n_transits, recovered in spec:
        rows.append(_row(tic, 5, seed, "weak", recovered=recovered))
        gap_lookup[(tic, 5, seed, "weak")] = _gap(n_transits)
    return rows, gap_lookup


def test_population_mix_fraction_and_recovery_rate_by_bucket():
    rows, gap_lookup = _fixture_rows_and_lookup()
    overall = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42).nominal.overall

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
    overall = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42).nominal.overall
    for bucket, (successes, n) in ((overall.few, (4, 6)), (overall.many, (1, 4))):
        expected = wilson_interval(successes, n)
        assert bucket.ci_lower == pytest.approx(expected[0])
        assert bucket.ci_upper == pytest.approx(expected[1])
        assert bucket.ci_lower <= bucket.recovery_rate <= bucket.ci_upper


def test_bucket_boundary_is_few_event_max_n():
    rows = list(_CONTROLS) + [
        _row("s0", 5, 1, "weak", recovered=True),
        _row("s1", 5, 1, "weak", recovered=True),
    ]
    gap_lookup = {
        ("s0", 5, 1, "weak"): _gap(FEW_EVENT_MAX_N),
        ("s1", 5, 1, "weak"): _gap(FEW_EVENT_MAX_N + 1),
    }
    overall = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42).nominal.overall
    assert overall.few.n_rows == 1
    assert overall.many.n_rows == 1


def test_rows_with_no_gap_entry_are_counted_separately_never_folded_into_a_bucket():
    rows = list(_CONTROLS) + [
        _row("s0", 5, 1, "weak", recovered=True),
        _row("s1", 5, 1, "weak", recovered=True),
    ]
    gap_lookup = {("s0", 5, 1, "weak"): _gap(2)}  # s1 absent entirely
    overall = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42).nominal.overall
    assert overall.n_rows_total == 2
    assert overall.n_rows_no_n_data == 1
    assert overall.few.n_rows == 1
    assert overall.many.n_rows == 0
    assert overall.few.fraction_of_bucketed_rows == pytest.approx(1.0)


def test_zero_transit_rows_are_excluded_from_both_buckets_and_reported_on_their_own():
    """N == 0 nominal means the injected transit never fell in the observation window. Not a
    few-transit detection data point; must not inflate that bucket's denominator."""
    rows = list(_CONTROLS) + [
        _row("s0", 5, 1, "weak", recovered=False),
        _row("s1", 5, 1, "weak", recovered=True),
    ]
    gap_lookup = {("s0", 5, 1, "weak"): _gap(0), ("s1", 5, 1, "weak"): _gap(2)}
    overall = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42).nominal.overall
    assert overall.n_rows_zero_transits == 1
    assert overall.few.n_rows == 1
    assert overall.few.recovery_rate == pytest.approx(1.0)
    assert overall.many.n_rows == 0


def test_control_and_non_display_case_rows_never_enter_the_mix():
    rows = list(_CONTROLS) + [
        _row("s0", 5, 1, "weak", recovered=True),
        {**_row("s1", 5, 1, "real_far", recovered=True), "injected_rp_rs": None},
    ]
    gap_lookup = {
        ("s0", 5, 1, "weak"): _gap(2),
        ("s1", 5, 1, "real_far"): _gap(2),
        ("c0", 1, 0, "control"): _gap(2),
    }
    overall = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42).nominal.overall
    assert overall.n_rows_total == 1
    assert overall.few.n_rows == 1


def test_per_case_scopes_partition_the_overall_scope():
    rows = list(_CONTROLS) + [
        _row("s0", 5, 1, "weak", recovered=True),
        _row("s0", 5, 1, "moderate", recovered=False),
        _row("s0", 5, 1, "easy", recovered=True),
    ]
    gap_lookup = {
        ("s0", 5, 1, "weak"): _gap(1),
        ("s0", 5, 1, "moderate"): _gap(2),
        ("s0", 5, 1, "easy"): _gap(7),
    }
    view = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42).nominal
    assert [s.case for s in view.per_case] == ["weak", "moderate", "easy"]
    assert sum(s.n_rows_total for s in view.per_case) == view.overall.n_rows_total
    by_case = {s.case: s for s in view.per_case}
    assert by_case["weak"].few.n_rows == 1 and by_case["weak"].many.n_rows == 0
    assert by_case["easy"].few.n_rows == 0 and by_case["easy"].many.n_rows == 1


def test_undefined_tau_yields_no_recovery_numbers_but_still_reports_the_mix():
    """No control rows -> matched_fpr_threshold is None. The POPULATION MIX is still the point of
    this report and must survive; the recovery rates simply go None rather than being invented."""
    rows = [_row("s0", 5, 1, "weak", recovered=True), _row("s1", 5, 1, "weak", recovered=False)]
    gap_lookup = {("s0", 5, 1, "weak"): _gap(2), ("s1", 5, 1, "weak"): _gap(9)}
    report = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42)
    assert report.tau is None
    overall = report.nominal.overall
    assert overall.few.n_rows == 1
    assert overall.few.fraction_of_bucketed_rows == pytest.approx(0.5)
    assert overall.few.recovery_rate is None
    assert overall.few.n_recovered is None
    assert overall.few.ci_lower is None


def test_empty_rows_do_not_raise_and_report_no_mix():
    report = compute_benchmark_n_mix([], {}, Q, "baseline", 42)
    for view in (report.nominal, report.gap_corrected):
        assert view.overall.n_rows_total == 0
        assert view.overall.few.fraction_of_bucketed_rows is None
        assert view.overall.few.recovery_rate is None


# --- formatting -------------------------------------------------------------------------------


def test_formatted_report_brackets_the_share_and_states_the_caveats():
    rows, gap_lookup = _fixture_rows_and_lookup()
    text = format_benchmark_n_mix_report(
        compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42)
    )
    assert "Benchmark N-mix calibration" in text
    assert FEW_EVENT_LABEL in text and MANY_EVENT_LABEL in text
    assert "ANTI-CONSERVATIVE" in text
    # Both bases present, and the headline states a bracket rather than one number.
    assert f"BASIS: {NOMINAL_BASIS}" in text
    assert f"BASIS: {GAP_CORRECTED_BASIS}" in text
    assert "BRACKETED between" in text
    assert "Neither endpoint is 'the' answer" in text
    # The honest UNDEFINED finding travels with the report.
    assert "UNDEFINED" in text
    assert "not PASS" in text


def test_formatted_headline_reports_a_real_spread_when_gaps_bite():
    """Regression guard for the bias itself: with heavily gap-affected rows the two bases must
    produce DIFFERENT headline shares, so the bracket is informative rather than decorative."""
    rows = list(_CONTROLS)
    gap_lookup = {}
    for i in range(6):
        rows.append(_row(f"s{i}", 5, 1, "weak", recovered=True))
        gap_lookup[(f"s{i}", 5, 1, "weak")] = _gap(4, 3)
    report = compute_benchmark_n_mix(rows, gap_lookup, Q, "baseline", 42)
    assert report.nominal.overall.few.fraction_of_bucketed_rows == pytest.approx(0.0)
    assert report.gap_corrected.overall.few.fraction_of_bucketed_rows == pytest.approx(1.0)
    assert "BRACKETED between 0.0% (nominal basis) and 100.0% (gap-corrected basis)" in (
        format_benchmark_n_mix_report(report)
    )

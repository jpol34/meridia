from __future__ import annotations

import numpy as np
import pytest

from meridia.data.quality_gaps import (
    PIPELINE_EFFECTIVE_BITMASK,
    QualityGapIntervals,
    TransitCoverageResult,
)
from meridia.evolution.gap_recall_impact import (
    DELTA_MATERIAL_THRESHOLD,
    DELTA_NOISE_THRESHOLD,
    CaseTierImpact,
    GapRecallImpactStats,
    StarGapContext,
    _downweighted_recall,
    _exclude_gap_affected,
    _gap_touching_fraction,
    _row_key,
    _verdict,
    bootstrap_recovery_rate_difference,
    bootstrap_weighted_recall_ci,
    build_coverage_lookup_for_rows,
    compute_gap_recall_impact,
    compute_row_transit_coverage,
)
from meridia.evolution.store import EvolutionStore


def _bench_row(tic_id, sector, seed, case, top_score, status="exact", injected_rp_rs=0.025):
    return {
        "tic_id": tic_id,
        "sector": sector,
        "seed": seed,
        "case": case,
        "top_score": top_score,
        "status": status,
        "injected_rp_rs": injected_rp_rs,
    }


def _gap_result(fraction_transits_affected, case_label="weak", rp_rs=0.025):
    """Builds a `TransitCoverageResult` shaped so the RETAINED `_gap_touching_fraction` (what
    `_exclude_gap_affected`/`_downweighted_recall` actually read, unchanged by roadmap 6.0.8)
    reproduces the given `fraction_transits_affected`-style value exactly. `n_epochs=20` gives
    exact reproduction for every fraction these tests use (multiples of 0.05). These tests exercise
    that retained quantity only -- the new fine-grained coverage fields
    (`epoch_coverage_fractions`/`n_effective_transits`/`mean_coverage_fraction`) are exercised
    separately in `test_quality_gaps.py` and set to an arbitrary-but-consistent full-coverage
    placeholder here."""
    if fraction_transits_affected is None:
        n_epochs = 0
        n_touching = 0
    else:
        n_epochs = 20
        n_touching = round(n_epochs * fraction_transits_affected)
    return TransitCoverageResult(
        case_label=case_label,
        rp_rs=rp_rs,
        duration_days=0.1,
        n_epochs=n_epochs,
        epoch_coverage_fractions=[1.0] * n_epochs,
        n_effective_transits=(float(n_epochs) if n_epochs else None),
        mean_coverage_fraction=(1.0 if n_epochs else None),
        n_epochs_with_any_coverage=n_epochs,
        n_epochs_unmeasurable=0,
        n_epochs_touching_gap_window=n_touching,
        overlap_threshold_transit_durations=2.0,
    )


def _make_gap_lookup(entries):
    """entries: iterable of (tic_id, sector, seed, case_label, fraction_transits_affected)."""
    lookup = {}
    for tic_id, sector, seed, case_label, fraction in entries:
        lookup[(tic_id, sector, seed, case_label)] = _gap_result(fraction, case_label=case_label)
    return lookup


# --- _row_key / join correctness -----------------------------------------------------------


def test_row_key_matches_across_naming_conventions_for_same_star():
    bench = _bench_row("t0", 5, 42, "weak", 1.0)
    gap_key_direct = ("t0", 5, 42, "weak")
    bench_key = _row_key(bench, sector_field="sector", case_field="case")
    assert bench_key == gap_key_direct


def test_row_key_mismatched_sector_does_not_join():
    bench = _bench_row("t0", 5, 42, "weak", 1.0)
    gap_key_direct = ("t0", 6, 42, "weak")
    bench_key = _row_key(bench, sector_field="sector", case_field="case")
    assert bench_key != gap_key_direct


def test_no_gap_data_row_passes_through_unchanged_and_is_counted():
    rows = [_bench_row("t0", 5, 42, "weak", 1.0)]
    gap_lookup = {}  # no matching gap-overlap entry at all
    unaffected, affected, n_no_gap_data, n_zero = _exclude_gap_affected(rows, gap_lookup, 0.5)
    assert unaffected == rows  # NOT dropped
    assert affected == []
    assert n_no_gap_data == 1
    assert n_zero == 0


# --- retained gap-touching fraction is None handling -----------------------------------------


def test_none_fraction_counted_as_zero_transits_not_zero_point_zero():
    rows = [_bench_row("t0", 5, 42, "weak", 1.0)]
    gap_lookup = _make_gap_lookup([("t0", 5, 42, "weak", None)])
    unaffected, affected, n_no_gap_data, n_zero = _exclude_gap_affected(rows, gap_lookup, 0.5)
    assert unaffected == rows  # passes through unchanged, not excluded
    assert affected == []
    assert n_no_gap_data == 0
    assert n_zero == 1


# --- _exclude_gap_affected ---------------------------------------------------------------------


def test_exclude_gap_affected_above_threshold_excluded_below_kept():
    rows = [
        _bench_row("above", 5, 42, "weak", 1.0),
        _bench_row("below", 5, 42, "weak", 1.0),
        _bench_row("equal", 5, 42, "weak", 1.0),
    ]
    gap_lookup = _make_gap_lookup(
        [
            ("above", 5, 42, "weak", 0.9),
            ("below", 5, 42, "weak", 0.1),
            ("equal", 5, 42, "weak", 0.5),  # exactly at threshold -- excluded (>=)
        ]
    )
    unaffected, affected, n_no_gap_data, n_zero = _exclude_gap_affected(rows, gap_lookup, 0.5)
    assert {r["tic_id"] for r in unaffected} == {"below"}
    # affected_rows now actually RETAINS the excluded items (not just a count) -- the real fix
    # this session's adversarial review found (a bare `continue` used to discard them).
    assert {r["tic_id"] for r in affected} == {"above", "equal"}
    assert all(r["case"] == "weak" for r in affected)
    assert n_no_gap_data == 0
    assert n_zero == 0


def test_exclude_gap_affected_no_gap_data_rows_pass_through_unchanged():
    rows = [
        _bench_row("known", 5, 42, "weak", 1.0),
        _bench_row("unknown", 5, 42, "weak", 1.0),
    ]
    gap_lookup = _make_gap_lookup([("known", 5, 42, "weak", 0.9)])  # excluded
    unaffected, affected, n_no_gap_data, n_zero = _exclude_gap_affected(rows, gap_lookup, 0.5)
    assert {r["tic_id"] for r in unaffected} == {"unknown"}
    assert {r["tic_id"] for r in affected} == {"known"}
    assert n_no_gap_data == 1
    assert n_zero == 0


# --- _downweighted_recall -----------------------------------------------------------------------


def test_downweighted_recall_hand_computed():
    # tau = 0.5 (arbitrary threshold for this unit test).
    tau = 0.5
    rows = [
        _bench_row("t0", 5, 42, "weak", 1.0, status="exact"),  # recovered, weight 1-0.2=0.8
        _bench_row("t1", 5, 42, "weak", 1.0, status="exact"),  # recovered, weight 1-0.6=0.4
        _bench_row(
            "t2", 5, 42, "weak", 0.1, status="miss"
        ),  # not recovered, weight 1.0 (no gap data)
    ]
    gap_lookup = _make_gap_lookup(
        [
            ("t0", 5, 42, "weak", 0.2),
            ("t1", 5, 42, "weak", 0.6),
        ]
    )
    # recovered_weight = 0.8 + 0.4 = 1.2; total_weight = 0.8 + 0.4 + 1.0 = 2.2
    result = _downweighted_recall(rows, gap_lookup, tau)
    assert result == pytest.approx(1.2 / 2.2)


def test_downweighted_recall_none_when_total_weight_zero():
    rows = [_bench_row("t0", 5, 42, "weak", 1.0, status="exact")]
    gap_lookup = _make_gap_lookup([("t0", 5, 42, "weak", 1.0)])  # weight = 1 - 1.0 = 0
    assert _downweighted_recall(rows, gap_lookup, 0.5) is None


def test_downweighted_recall_unmatched_row_gets_full_weight():
    rows = [_bench_row("t0", 5, 42, "weak", 1.0, status="exact")]
    result = _downweighted_recall(rows, {}, tau=0.5)
    assert result == pytest.approx(1.0)


# --- bootstrap_recovery_rate_difference ------------------------------------------------------


def _recovery_row(tic_id, seed, recovered):
    return _bench_row(
        tic_id, 5, seed, "weak", top_score=(1.0 if recovered else 0.0), status="exact"
    )


def test_bootstrap_recovery_rate_difference_detects_known_clear_difference():
    """Affected group is mostly-not-recovered, unaffected group is mostly-recovered -- a large,
    unambiguous true difference. The returned CI's sign must match the true direction
    (recovery_rate_unaffected > recovery_rate_affected, i.e. a positive difference) and must
    exclude 0 (significant). Stars are deliberately HETEROGENEOUS (each star's own recovered
    fraction varies by star index) -- if every star had an identical row composition, resampling
    stars with replacement would produce the exact same ratio on every draw (duplication scales
    numerator and denominator together), collapsing the CI to a single point regardless of real
    star-to-star sampling variance; real data is never that uniform."""
    tau = 0.5
    affected_rows = []
    unaffected_rows = []
    # 12 stars, each contributing 3 affected + 3 unaffected rows -- affected rows recover on
    # average ~1/6 of the time, unaffected rows recover on average ~5/6, with the exact fraction
    # varying by star so resampling produces real variance.
    for i in range(12):
        tic_id = f"star{i}"
        for j, seed in enumerate((1, 2, 3)):
            recovered = (i + j) % 6 == 0  # ~1/6 recovered
            affected_rows.append(_recovery_row(tic_id, seed, recovered))
        for j, seed in enumerate((11, 12, 13)):
            recovered = (i + j) % 6 != 0  # ~5/6 recovered
            unaffected_rows.append(_recovery_row(tic_id, seed, recovered))

    result = bootstrap_recovery_rate_difference(affected_rows, unaffected_rows, tau, seed=0)
    assert result is not None
    ci_low, ci_high = result
    assert ci_low > 0.0  # excludes 0 -- significant
    assert ci_low <= ci_high


def test_bootstrap_recovery_rate_difference_similar_rates_not_significant():
    """Both groups have near-identical recovery rates -- the CI must be centered near 0 and must
    NOT reliably exclude 0 (not significant). Fixed seed keeps this deterministic."""
    tau = 0.5
    affected_rows = []
    unaffected_rows = []
    for i in range(10):
        tic_id = f"star{i}"
        for j, seed in enumerate((1, 2, 3, 4)):
            recovered = (i + j) % 2 == 0  # 50% recovered, varies by star
            affected_rows.append(_recovery_row(tic_id, seed, recovered))
        for j, seed in enumerate((11, 12, 13, 14)):
            recovered = (i + j) % 2 == 0  # 50% recovered -- same rate as affected
            unaffected_rows.append(_recovery_row(tic_id, seed, recovered))

    result = bootstrap_recovery_rate_difference(affected_rows, unaffected_rows, tau, seed=0)
    assert result is not None
    ci_low, ci_high = result
    assert ci_low <= 0.0 <= ci_high  # CI does not exclude 0 -- not significant
    assert abs((ci_low + ci_high) / 2.0) < 0.3  # centered near 0


def test_bootstrap_recovery_rate_difference_none_below_two_stars_in_a_group():
    """Mirrors bootstrap_recall_ci's existing None-below-2-stars convention -- here checked
    per-group (fewer than 2 unique stars in EITHER group -> None)."""
    tau = 0.5
    affected_rows = [_recovery_row("only_star", 1, False)]  # 1 unique star in affected group
    unaffected_rows = [
        _recovery_row("star_a", 1, True),
        _recovery_row("star_b", 1, True),
    ]
    assert bootstrap_recovery_rate_difference(affected_rows, unaffected_rows, tau) is None
    # symmetric check: too few stars in the OTHER group also returns None.
    assert bootstrap_recovery_rate_difference(unaffected_rows, affected_rows, tau) is None


def test_bootstrap_recovery_rate_difference_none_when_a_group_is_empty():
    tau = 0.5
    rows = [_recovery_row("t0", 1, True), _recovery_row("t1", 1, True)]
    assert bootstrap_recovery_rate_difference([], rows, tau) is None
    assert bootstrap_recovery_rate_difference(rows, [], tau) is None


# --- bootstrap_weighted_recall_ci ------------------------------------------------------------


def test_bootstrap_weighted_recall_ci_equal_weights_reduces_to_unweighted():
    """With every row's gap-lookup fraction equal (or absent -> weight 1.0 uniformly), the weighted
    recall == the plain recovery rate, and the bootstrap CI should be centered near that rate."""
    tau = 0.5
    rows = []
    for i in range(10):
        tic_id = f"star{i}"
        for j, seed in enumerate((1, 2, 3, 4)):
            recovered = (i + j) % 2 == 0  # 50% recovered
            rows.append(_recovery_row(tic_id, seed, recovered))
    gap_lookup: dict = {}  # no gap data anywhere -> every row gets weight 1.0

    point_estimate = _downweighted_recall(rows, gap_lookup, tau)
    result = bootstrap_weighted_recall_ci(rows, gap_lookup, tau, point_estimate, seed=0)
    assert result is not None
    ci_low, ci_high = result
    assert ci_low <= point_estimate <= ci_high


def test_bootstrap_weighted_recall_ci_known_constructed_rate():
    """A hand-constructed set of stars/weights whose point estimate is known exactly -- the CI must
    bracket it."""
    tau = 0.5
    rows = []
    gap_lookup = {}
    # 6 stars, each with one recovered and one not-recovered row, alternating fractions so weights
    # vary by star (real star-to-star sampling variance, not a degenerate uniform draw).
    for i in range(6):
        tic_id = f"star{i}"
        fraction = 0.1 * i  # 0.0, 0.1, ..., 0.5
        rows.append(_bench_row(tic_id, 5, 1, "weak", 1.0, status="exact"))  # recovered
        rows.append(_bench_row(tic_id, 5, 2, "weak", 0.1, status="miss"))  # not recovered
        gap_lookup[(tic_id, 5, 1, "weak")] = _gap_result(fraction)
        gap_lookup[(tic_id, 5, 2, "weak")] = _gap_result(fraction)

    point_estimate = _downweighted_recall(rows, gap_lookup, tau)
    assert point_estimate is not None
    result = bootstrap_weighted_recall_ci(rows, gap_lookup, tau, point_estimate, seed=0)
    assert result is not None
    ci_low, ci_high = result
    assert ci_low <= point_estimate <= ci_high


def test_bootstrap_weighted_recall_ci_none_below_two_stars():
    tau = 0.5
    rows = [_recovery_row("only_star", 1, True), _recovery_row("only_star", 2, False)]
    point_estimate = _downweighted_recall(rows, {}, tau)
    assert bootstrap_weighted_recall_ci(rows, {}, tau, point_estimate) is None


def test_bootstrap_weighted_recall_ci_none_when_point_estimate_is_none():
    """Every row for every star has weight 0 (fraction_transits_affected == 1.0) -- the point
    estimate itself is None (no finite weighted recall exists), so the CI is None too, rather than
    silently computing a CI from a degenerate all-zero-weight population."""
    tau = 0.5
    rows = [_recovery_row(f"star{i}", 1, i % 2 == 0) for i in range(4)]
    gap_lookup = {(f"star{i}", 5, 1, "weak"): _gap_result(1.0) for i in range(4)}
    point_estimate = _downweighted_recall(rows, gap_lookup, tau)
    assert point_estimate is None
    assert bootstrap_weighted_recall_ci(rows, gap_lookup, tau, point_estimate) is None


def test_bootstrap_weighted_recall_ci_drops_degenerate_resamples_not_point_estimate():
    """Regression for a real bug found by /code-review: an earlier version substituted the POINT
    ESTIMATE for any resample whose total weight collapsed to 0 (every drawn row fully
    gap-affected) -- correct for `bootstrap_recovery_rate_difference`'s DIFFERENCE statistic
    (0.0 = "no difference" is a genuinely neutral value there), but wrong for this function's RATIO
    statistic: substituting the point estimate artificially narrows the CI toward it. The fix
    drops degenerate resamples from the percentile distribution entirely.

    Builds a 3-star fixture with a real (non-trivial) probability of an all-zero-weight resample
    draw (one "trap" star, weight 0 on every row) alongside two real stars with OPPOSITE recovery
    outcomes (so there is genuine resample-to-resample variability, not a single deterministic
    value) -- then independently recomputes the intended algorithm (star-resample with the SAME rng
    sequence, dropping degenerate draws, percentile) and asserts the function under test matches it
    exactly. This would fail under the old point-estimate-substitution bug: that version's array of
    resampled values would differ (same length every time, degenerate draws replaced rather than
    excluded), producing different percentiles-and, in particular, collapsing towards the point
    estimate rather than reflecting the real spread asserted below."""
    tau = 0.5
    rows = [
        _bench_row("trap", 5, 1, "weak", 1.0, status="exact"),  # weight 0 -- never contributes
        _bench_row("allrec", 5, 1, "weak", 1.0, status="exact"),  # full weight, recovered
        _bench_row("nonerec", 5, 1, "weak", 0.1, status="miss"),  # full weight, not recovered
    ]
    gap_lookup = {
        ("trap", 5, 1, "weak"): _gap_result(1.0),
        ("allrec", 5, 1, "weak"): _gap_result(0.0),
        ("nonerec", 5, 1, "weak"): _gap_result(0.0),
    }

    point_estimate = _downweighted_recall(rows, gap_lookup, tau)
    assert point_estimate == pytest.approx(0.5)  # trap contributes 0; allrec/nonerec split evenly

    seed = 123
    result = bootstrap_weighted_recall_ci(rows, gap_lookup, tau, point_estimate, seed=seed)
    assert result is not None

    # Independent reference implementation of the INTENDED algorithm (drop degenerate resamples),
    # using the identical rng sequence -- not a copy-paste of the function under test's source, but
    # an explicit re-derivation from this test's own understanding of the correct behavior.
    by_star: dict[str, list[dict]] = {}
    for row in rows:
        by_star.setdefault(row["tic_id"], []).append(row)
    all_stars = np.array(sorted(by_star.keys(), key=str))
    rng = np.random.default_rng(seed)
    reference_values = []
    for _ in range(4000):
        drawn = rng.choice(all_stars, size=len(all_stars), replace=True)
        resampled_rows = [row for star_id in drawn for row in by_star[star_id]]
        rate = _downweighted_recall(resampled_rows, gap_lookup, tau)
        if rate is not None:
            reference_values.append(rate)
    expected_low = float(np.percentile(reference_values, 2.5))
    expected_high = float(np.percentile(reference_values, 97.5))

    assert result[0] == pytest.approx(expected_low)
    assert result[1] == pytest.approx(expected_high)
    # The real behavioral signature of the fix: genuine spread, not a CI collapsed onto the point
    # estimate (which is what universally substituting the point estimate for degenerate draws
    # would produce here, since ~3.7% of draws are the degenerate all-trap case).
    assert not (
        result[0] == pytest.approx(point_estimate) and result[1] == pytest.approx(point_estimate)
    )


# --- _verdict -------------------------------------------------------------------------------


def test_verdict_small_n_override_fires_regardless_of_large_delta():
    assert _verdict(delta=0.5, bootstrap_viable=False) == "down-weight-only (small-N override)"
    assert _verdict(delta=-0.9, bootstrap_viable=False) == "down-weight-only (small-N override)"


def test_verdict_noise_below_threshold():
    assert _verdict(delta=0.0, bootstrap_viable=True) == "noise"
    assert _verdict(delta=0.019, bootstrap_viable=True) == "noise"
    assert _verdict(delta=-0.019, bootstrap_viable=True) == "noise"


def test_verdict_boundary_at_noise_threshold_is_not_noise():
    # abs(delta) < 0.02 is noise; exactly 0.02 falls through to modest.
    assert _verdict(delta=DELTA_NOISE_THRESHOLD, bootstrap_viable=True) == "modest"
    assert _verdict(delta=-DELTA_NOISE_THRESHOLD, bootstrap_viable=True) == "modest"


def test_verdict_modest_range():
    assert _verdict(delta=0.05, bootstrap_viable=True) == "modest"
    assert _verdict(delta=DELTA_MATERIAL_THRESHOLD, bootstrap_viable=True) == "modest"


def test_verdict_boundary_at_material_threshold_is_material():
    # abs(delta) <= 0.08 is modest; anything above is material.
    assert _verdict(delta=DELTA_MATERIAL_THRESHOLD + 1e-9, bootstrap_viable=True) == "material"
    assert _verdict(delta=0.5, bootstrap_viable=True) == "material"


def test_verdict_none_delta_falls_back_to_small_n_label():
    assert _verdict(delta=None, bootstrap_viable=True) == "down-weight-only (small-N override)"


# --- compute_row_transit_coverage (pure) --------------------------------------------------------------


def _star_gap_context(time_clean, gap_start=None, gap_end=None):
    if gap_start is None:
        gap_start_times = np.array([])
        gap_end_times = np.array([])
        total_gap_days = 0.0
    else:
        gap_start_times = np.array([gap_start])
        gap_end_times = np.array([gap_end])
        total_gap_days = gap_end - gap_start
    gaps = QualityGapIntervals(
        bitmask=PIPELINE_EFFECTIVE_BITMASK,
        n_cadences_total=len(time_clean),
        n_cadences_excluded=0,
        gap_start_times=gap_start_times,
        gap_end_times=gap_end_times,
        total_gap_days=total_gap_days,
    )
    return StarGapContext(tic_id="123456", resolved_sector=7, time_clean=time_clean, gaps=gaps)


def test_compute_row_transit_coverage_hand_computed_against_known_seed(monkeypatch):
    """Pure test with a hand-built StarGapContext spanning >=2 periods and a known gap interval --
    known seed/case/rp_rs must produce a hand-computable coverage result."""
    from meridia.injection.inject import InjectionParams

    time_clean = np.arange(0.0, 30.0, 0.02)  # 30-day baseline

    fixed_params = InjectionParams(
        period_days=10.0,
        rp_rs=0.1,  # placeholder, always overridden by compute_row_transit_coverage's own rp_rs arg
        t0_btjd=0.0,  # transits at t=0, 10, 20 (3 observed within [0, 30))
        inclination_deg=89.0,
        a_rs=10.0,
        ecc=0.0,
        w_deg=90.0,
        seed=42,
    )
    monkeypatch.setattr(
        "meridia.evolution.gap_recall_impact.sample_base_params",
        lambda tic_id, time, seed: fixed_params,
    )

    # Gap surrounds only the transit at epoch 10, wide enough (+/-1 day) to fully swallow its
    # in-transit window regardless of the exact (sub-day) duration compute_row_transit_coverage
    # derives from these physical params.
    ctx = _star_gap_context(time_clean, gap_start=9.0, gap_end=11.0)

    result = compute_row_transit_coverage(ctx, seed=42, case_label="weak", rp_rs=0.025)

    assert result.case_label == "weak"
    assert result.rp_rs == pytest.approx(0.025)
    assert result.n_epochs == 3
    assert result.n_epochs_touching_gap_window == 1
    assert _gap_touching_fraction(result) == pytest.approx(1.0 / 3.0)
    # Epoch 10's in-transit window fully swallowed by the (wide) gap -> c=0.0; epochs 0/20 are far
    # (10 days away) from any gap -> c=1.0 each. N_eff = 0 + 1 + 1 = 2.0.
    assert result.n_effective_transits == pytest.approx(2.0)
    assert result.mean_coverage_fraction == pytest.approx(2.0 / 3.0)


def test_compute_row_transit_coverage_uses_time_clean_bounds_not_a_wider_bound(monkeypatch):
    """Regression: observation window MUST be ctx.time_clean[0]/ctx.time_clean[-1] -- a
    wrongly-wider bound would count a transit epoch outside the real (cleaned) observation window
    as observed. Construct a StarGapContext whose time_clean spans a NARROWER range than a
    plausible wider/raw bound would, and confirm only the epochs truly inside time_clean's own
    bounds are counted."""
    from meridia.injection.inject import InjectionParams

    # time_clean spans [10, 40] -- deliberately narrower than a hypothetical raw array [0, 50).
    time_clean = np.arange(10.0, 40.0, 0.02)

    fixed_params = InjectionParams(
        period_days=1000.0,  # large enough that only t0 itself is a plausible epoch nearby
        rp_rs=0.1,
        t0_btjd=2.0,  # OUTSIDE time_clean's [10, 40] range (would be inside a wider [0, 50) bound)
        inclination_deg=89.0,
        a_rs=10.0,
        ecc=0.0,
        w_deg=90.0,
        seed=42,
    )
    monkeypatch.setattr(
        "meridia.evolution.gap_recall_impact.sample_base_params",
        lambda tic_id, time, seed: fixed_params,
    )

    ctx = _star_gap_context(time_clean)  # no gaps

    result = compute_row_transit_coverage(ctx, seed=42, case_label="weak", rp_rs=0.025)

    # FIXED: t0=2.0 falls outside time_clean's real observation window -- must not be observed.
    # A wrongly-wider (e.g. raw [0, 50)) bound would have counted this epoch as observed.
    assert result.n_epochs == 0
    assert _gap_touching_fraction(result) is None
    assert result.n_effective_transits is None


# --- build_coverage_lookup_for_rows -------------------------------------------------------------------


def test_build_coverage_lookup_for_rows_skips_control_rows(monkeypatch, tmp_path):
    """Control rows (injected_rp_rs is None) have no injected transit to check overlap for --
    must be skipped, not looked up."""
    from meridia.evolution import gap_recall_impact as gri

    def fake_load_ctx(tic_id, sector, manifest, cache_dir):
        return _star_gap_context(np.arange(0.0, 30.0, 0.02))

    monkeypatch.setattr(gri, "load_star_gap_context", fake_load_ctx)
    monkeypatch.setattr(
        gri,
        "compute_row_transit_coverage",
        lambda ctx, seed, case_label, rp_rs, overlap_threshold_transit_durations=2.0: _gap_result(
            0.3, case_label=case_label, rp_rs=rp_rs
        ),
    )

    rows = [
        _bench_row("t0", 5, 42, "control", 0.1, injected_rp_rs=None),
        _bench_row("t0", 5, 42, "weak", 1.0, injected_rp_rs=0.025),
    ]
    lookup = build_coverage_lookup_for_rows(rows, tmp_path)
    assert set(lookup.keys()) == {("t0", 5, 42, "weak")}


def test_build_coverage_lookup_for_rows_one_entry_per_non_control_row_correctly_keyed(
    monkeypatch, tmp_path
):
    """Monkeypatches `load_star_gap_context` with a test double (mirroring quality_gaps.py's own
    established monkeypatch-the-cache/FITS-reader test pattern). Asserts one lookup entry per
    non-control row, correctly keyed by (tic_id, sector, seed, case)."""
    from meridia.evolution import gap_recall_impact as gri

    load_calls = []

    def fake_load_ctx(tic_id, sector, manifest, cache_dir):
        load_calls.append((tic_id, sector))
        return _star_gap_context(np.arange(0.0, 30.0, 0.02))

    monkeypatch.setattr(gri, "load_star_gap_context", fake_load_ctx)
    monkeypatch.setattr(
        gri,
        "compute_row_transit_coverage",
        lambda ctx, seed, case_label, rp_rs, overlap_threshold_transit_durations=2.0: _gap_result(
            0.3, case_label=case_label, rp_rs=rp_rs
        ),
    )

    rows = [
        _bench_row("t0", 5, 42, "weak", 1.0),
        _bench_row("t0", 5, 42, "moderate", 1.0),
        _bench_row("t1", 6, 42, "weak", 1.0),
    ]
    lookup = build_coverage_lookup_for_rows(rows, tmp_path)

    assert set(lookup.keys()) == {
        ("t0", 5, 42, "weak"),
        ("t0", 5, 42, "moderate"),
        ("t1", 6, 42, "weak"),
    }
    # Star context loaded once per unique (tic_id, sector), not once per row.
    assert sorted(load_calls) == [("t0", 5), ("t1", 6)]


def test_build_coverage_lookup_for_rows_logs_and_skips_stars_that_fail_to_load(
    monkeypatch, tmp_path
):
    from meridia.evolution import gap_recall_impact as gri

    monkeypatch.setattr(gri, "load_star_gap_context", lambda *a, **k: None)

    rows = [_bench_row("t0", 5, 42, "weak", 1.0)]
    logs: list[str] = []
    lookup = build_coverage_lookup_for_rows(rows, tmp_path, log=logs.append)

    assert lookup == {}
    assert any("t0" in msg for msg in logs)


def test_build_coverage_lookup_for_rows_regression_all_eight_real_per_item_seeds_covered(
    monkeypatch, tmp_path
):
    """THE regression test for this whole redesign -- the load-bearing one for the PR #110/#112
    coverage bug. Real stage3 scoring evaluates each star/case with 8 different per-item seeds
    (`seed + 1000*i for i in range(funnel_config.stage3_injection_seeds)`); the OLD design joined
    against a `quality_gap_checks` table computed under exactly ONE hardcoded seed (42), so only
    the seed=42 row ever matched -- 7 of 8 read as "no gap data". This test constructs 8 rows for
    the SAME star/case, one per real per-item seed, and asserts:

      1. All 8 (tic_id, sector, seed, case) keys are present in the returned lookup -- not just
         the one matching seed=42. This is what actually regresses without the fix.
      2. The 8 seeds produce AT LEAST 2 DISTINCT fraction_transits_affected values -- guards
         against a subtler bug where the same `sample_base_params` call gets accidentally reused
         for all 8 despite different input seeds (a test that only checks "keys present" would not
         catch that)."""
    from meridia.evolution import gap_recall_impact as gri
    from meridia.injection.sampling import sample_base_params as real_sample_base_params

    time_clean = np.arange(0.0, 27.0, 0.02)
    # A real, non-trivial gap so different sampled geometries can plausibly land differently.
    ctx = _star_gap_context(time_clean, gap_start=12.0, gap_end=13.0)

    monkeypatch.setattr(gri, "load_star_gap_context", lambda *a, **k: ctx)
    # Use the REAL sample_base_params (not a fixed monkeypatch) so seed actually drives the
    # sampled geometry -- this is what makes check #2 meaningful.
    monkeypatch.setattr(gri, "sample_base_params", real_sample_base_params)

    real_seeds = [42 + 1000 * i for i in range(8)]
    rows = [_bench_row("t0", 5, sd, "weak", 1.0) for sd in real_seeds]

    lookup = build_coverage_lookup_for_rows(rows, tmp_path)

    expected_keys = {("t0", 5, sd, "weak") for sd in real_seeds}
    assert set(lookup.keys()) == expected_keys  # (1) all 8 seeds covered, not just seed=42

    fractions = {_gap_touching_fraction(lookup[key]) for key in expected_keys}
    assert len(fractions) >= 2, (
        f"expected at least 2 distinct fraction_transits_affected values across 8 real "
        f"per-item seeds, got {fractions} -- sample_base_params may not actually be varying "
        f"with seed"
    )


# --- compute_gap_recall_impact (integration-ish, pure) -----------------------------------------


def _make_row(tic_id, sector, seed, case, top_score, status):
    return {
        "tic_id": tic_id,
        "sector": sector,
        "seed": seed,
        "case": case,
        "top_score": top_score,
        "status": status,
        # bootstrap_recall_ci's cross-check (statistics.py -> baseline_benchmark.recall_by_case)
        # needs true_period_days: non-null for injected cases, null for control.
        "true_period_days": None if case == "control" else 5.0,
    }


def test_compute_gap_recall_impact_basic_shape():
    rows = []
    for i in range(6):
        rows.append(_make_row(f"t{i}", 1, 42, "control", 0.1, "none"))
    for i in range(6):
        rows.append(_make_row(f"t{i}", 1, 42, "weak", 1.0, "exact"))
    for i in range(6):
        rows.append(_make_row(f"t{i}", 1, 42, "moderate", 1.0, "exact"))

    gap_lookup = _make_gap_lookup([(f"t{i}", 1, 42, "weak", 0.9) for i in range(3)])
    gap_lookup.update(_make_gap_lookup([(f"t{i}", 1, 42, "weak", 0.1) for i in range(3, 6)]))

    stats = compute_gap_recall_impact(rows, gap_lookup, q=0.5, detector_name="baseline", seed=42)
    assert isinstance(stats, GapRecallImpactStats)
    assert stats.detector_name == "baseline"
    assert stats.seed == 42
    cases = {tier.case: tier for tier in stats.per_case}
    assert "weak" in cases and "moderate" in cases and "easy" in cases
    weak = cases["weak"]
    assert isinstance(weak, CaseTierImpact)
    assert weak.n_baseline == 6
    assert weak.n_excluded == 3  # the 3 rows with fraction 0.9 >= 0.5


def test_compute_gap_recall_impact_recovery_rate_fields_zero_denominator_guard():
    """A case tier with NO gap-affected rows (n_affected == 0) must report None for every
    recovery-rate field derived from that denominator, not raise ZeroDivisionError."""
    rows = [_make_row(f"c{i}", 1, 42, "control", 0.1, "none") for i in range(6)]
    rows += [_make_row(f"t{i}", 1, 42, "weak", 1.0, "exact") for i in range(6)]
    # every row's fraction is well below the exclude threshold -- nothing is gap-affected.
    gap_lookup = _make_gap_lookup([(f"t{i}", 1, 42, "weak", 0.05) for i in range(6)])

    stats = compute_gap_recall_impact(rows, gap_lookup, q=0.5, detector_name="baseline", seed=42)
    weak = {tier.case: tier for tier in stats.per_case}["weak"]
    assert weak.n_affected == 0
    assert weak.n_unaffected == 6
    assert weak.n_recovered_affected is None
    assert weak.recovery_rate_affected is None
    assert weak.rate_difference is None
    assert weak.rate_difference_ci is None
    assert weak.significant is None
    # unaffected side is well-defined and non-degenerate.
    assert weak.n_recovered_unaffected == 6
    assert weak.recovery_rate_unaffected == pytest.approx(1.0)


def test_compute_gap_recall_impact_recovery_rate_fields_populated_when_both_groups_present():
    rows = [_make_row(f"c{i}", 1, 42, "control", 0.1, "none") for i in range(6)]
    rows += [_make_row(f"t{i}", 1, 42, "weak", 1.0, "exact") for i in range(6)]
    gap_lookup = _make_gap_lookup([(f"t{i}", 1, 42, "weak", 0.9) for i in range(3)])
    gap_lookup.update(_make_gap_lookup([(f"t{i}", 1, 42, "weak", 0.1) for i in range(3, 6)]))

    stats = compute_gap_recall_impact(rows, gap_lookup, q=0.5, detector_name="baseline", seed=42)
    weak = {tier.case: tier for tier in stats.per_case}["weak"]
    assert weak.n_affected == 3
    assert weak.n_unaffected == 3
    assert weak.recovery_rate_affected == pytest.approx(1.0)
    assert weak.recovery_rate_unaffected == pytest.approx(1.0)
    assert weak.rate_difference == pytest.approx(0.0)
    # only 1 unique star per row here would be needed for a real CI, but this fixture has enough
    # stars per group (3 each) for bootstrap_recovery_rate_difference to return a real CI.
    assert weak.rate_difference_ci is not None
    assert weak.significant is not None


def test_compute_gap_recall_impact_mean_coverage_fraction_is_epoch_weighted():
    """Regression for a real bug found by /code-review: the tier-level `mean_coverage_fraction`
    used to be an UNWEIGHTED mean of each row's own `mean_coverage_fraction`, so a row with 1
    measured epoch counted the same as a row with many. Fixed to weight by each row's own measured
    epoch count -- equivalent to `sum(n_effective_transits) / sum(measured_epoch_count)`, a direct
    coverage-weighted average over every measured epoch, not just over rows."""
    from meridia.data.quality_gaps import TransitCoverageResult

    def _coverage_result(n_effective_transits, n_measured_epochs):
        return TransitCoverageResult(
            case_label="weak",
            rp_rs=0.025,
            duration_days=0.1,
            n_epochs=n_measured_epochs,
            epoch_coverage_fractions=[n_effective_transits / n_measured_epochs] * n_measured_epochs,
            n_effective_transits=n_effective_transits,
            mean_coverage_fraction=n_effective_transits / n_measured_epochs,
            n_epochs_with_any_coverage=n_measured_epochs,
            n_epochs_unmeasurable=0,
            n_epochs_touching_gap_window=0,
            overlap_threshold_transit_durations=2.0,
        )

    rows = [_make_row(f"t{i}", 1, 42, "weak", 1.0, "exact") for i in range(2)]
    gap_lookup = {
        # Row 0: 1 measured epoch at coverage 0.0 (fully gap-affected).
        ("t0", 1, 42, "weak"): _coverage_result(0.0, 1),
        # Row 1: 19 measured epochs at coverage 1.0 (fully covered).
        ("t1", 1, 42, "weak"): _coverage_result(19.0, 19),
    }

    stats = compute_gap_recall_impact(rows, gap_lookup, q=0.5, detector_name="baseline", seed=42)
    weak = {tier.case: tier for tier in stats.per_case}["weak"]

    # Unweighted mean-of-row-means would give (0.0 + 1.0) / 2 = 0.5. Epoch-weighted gives
    # (0*1 + 19*1) / (1 + 19) = 19/20 = 0.95 -- correctly dominated by the 19-epoch row.
    assert weak.mean_coverage_fraction == pytest.approx(19.0 / 20.0)
    assert weak.mean_coverage_fraction != pytest.approx(0.5)
    assert weak.n_rows_coverage_measured == 2


def test_bootstrap_ci_is_none_for_easy_tier_not_degenerate_zero():
    """Regression test for a real bug found by /code-review: bootstrap_recall_ci's internal
    scorer (funnel.py::recall_score_from_recall_by_case) only understands case names
    "weak"/"moderate" and silently returns 0.0 for anything else, so calling it on "easy"-only
    rows produced a degenerate (0.0, 0.0) CI on every resample regardless of real data. easy's
    bootstrap_ci_baseline must be None (matching this module's own "n/a (display only)"
    output convention), not a fake (0.0, 0.0) interval."""
    rows = [_make_row(f"t{i}", 1, 42, "easy", 1.0, "exact") for i in range(6)]
    gap_lookup = _make_gap_lookup([(f"t{i}", 1, 42, "easy", 0.1) for i in range(6)])

    stats = compute_gap_recall_impact(rows, gap_lookup, q=0.5, detector_name="baseline", seed=42)
    cases = {tier.case: tier for tier in stats.per_case}
    assert cases["easy"].bootstrap_ci_baseline is None
    # weak/moderate are the cases recall_score_from_recall_by_case actually understands -- confirm
    # those still get a real (non-None) CI when there's data, i.e. the fix didn't over-broadly
    # disable the cross-check everywhere.
    weak_rows = [_make_row(f"t{i}", 1, 42, "weak", 1.0, "exact") for i in range(6)]
    weak_gap_lookup = _make_gap_lookup([(f"t{i}", 1, 42, "weak", 0.1) for i in range(6)])
    weak_stats = compute_gap_recall_impact(
        weak_rows, weak_gap_lookup, q=0.5, detector_name="baseline", seed=42
    )
    weak_cases = {tier.case: tier for tier in weak_stats.per_case}
    assert weak_cases["weak"].bootstrap_ci_baseline is not None


def test_no_test_references_deleted_build_gap_lookup():
    """`_build_gap_lookup` (the old precomputed-`quality_gap_checks`-rows lookup builder) was
    deleted entirely -- replaced by `build_coverage_lookup_for_rows`. Confirm it's really gone."""
    from meridia.evolution import gap_recall_impact as gri

    assert not hasattr(gri, "_build_gap_lookup")


# --- Store round-trip -------------------------------------------------------------------------


@pytest.fixture
def store(tmp_path):
    s = EvolutionStore(tmp_path / "evolve.db")
    s.init_schema()
    yield s
    s.close()


def test_insert_and_iter_gap_recall_impact_checks_round_trip(store):
    check_id = store.insert_gap_recall_impact_check(
        detector_name="baseline",
        seed=42,
        min_fraction_to_exclude=0.5,
        manifest_hash="mhash",
        funnel_config_hash="fhash",
        case="weak",
        n_baseline=10,
        n_excluded=3,
        n_no_gap_data=1,
        n_zero_transits_observed=2,
        recall_baseline=0.7,
        recall_excluded=0.6,
        recall_downweighted=0.65,
        delta=-0.1,
        n_unique_stars_baseline=8,
        n_unique_stars_excluded=6,
        bootstrap_viable=True,
        bootstrap_ci_low=0.5,
        bootstrap_ci_high=0.8,
        verdict="modest",
        n_affected=4,
        n_unaffected=6,
        n_recovered_affected=1,
        n_recovered_unaffected=5,
        recovery_rate_affected=0.25,
        recovery_rate_unaffected=5.0 / 6.0,
        rate_difference=5.0 / 6.0 - 0.25,
        rate_difference_ci_low=0.1,
        rate_difference_ci_high=0.6,
        significant=True,
        recall_downweighted_ci_low=0.55,
        recall_downweighted_ci_high=0.75,
        mean_coverage_fraction=0.82,
        n_rows_coverage_measured=9,
    )
    assert check_id > 0

    rows = store.iter_gap_recall_impact_checks(seed=42)
    assert len(rows) == 1
    row = rows[0]
    assert row["detector_name"] == "baseline"
    assert row["seed"] == 42
    assert row["min_fraction_to_exclude"] == pytest.approx(0.5)
    assert row["manifest_hash"] == "mhash"
    assert row["funnel_config_hash"] == "fhash"
    assert row["case"] == "weak"
    assert row["n_baseline"] == 10
    assert row["n_excluded"] == 3
    assert row["n_no_gap_data"] == 1
    assert row["n_zero_transits_observed"] == 2
    assert row["recall_baseline"] == pytest.approx(0.7)
    assert row["recall_excluded"] == pytest.approx(0.6)
    assert row["recall_downweighted"] == pytest.approx(0.65)
    assert row["delta"] == pytest.approx(-0.1)
    assert row["n_unique_stars_baseline"] == 8
    assert row["n_unique_stars_excluded"] == 6
    assert bool(row["bootstrap_viable"]) is True
    assert row["bootstrap_ci_low"] == pytest.approx(0.5)
    assert row["bootstrap_ci_high"] == pytest.approx(0.8)
    assert row["verdict"] == "modest"
    assert row["n_affected"] == 4
    assert row["n_unaffected"] == 6
    assert row["n_recovered_affected"] == 1
    assert row["n_recovered_unaffected"] == 5
    assert row["recovery_rate_affected"] == pytest.approx(0.25)
    assert row["recovery_rate_unaffected"] == pytest.approx(5.0 / 6.0)
    assert row["rate_difference"] == pytest.approx(5.0 / 6.0 - 0.25)
    assert row["rate_difference_ci_low"] == pytest.approx(0.1)
    assert row["rate_difference_ci_high"] == pytest.approx(0.6)
    assert row["significant"] is True
    assert row["recall_downweighted_ci_low"] == pytest.approx(0.55)
    assert row["recall_downweighted_ci_high"] == pytest.approx(0.75)
    assert row["mean_coverage_fraction"] == pytest.approx(0.82)
    assert row["n_rows_coverage_measured"] == 9


def test_insert_gap_recall_impact_check_roadmap_6_0_8_fields_default_to_none(store):
    """Roadmap 6.0.8's new columns (`recall_downweighted_ci_low/high`, `mean_coverage_fraction`,
    `n_rows_coverage_measured`) all default to None when the caller omits them -- an existing
    caller that predates these fields must keep working unchanged."""
    store.insert_gap_recall_impact_check(
        detector_name="baseline",
        seed=7,
        min_fraction_to_exclude=0.5,
        manifest_hash=None,
        funnel_config_hash=None,
        case="weak",
        n_baseline=1,
        n_excluded=0,
        n_no_gap_data=0,
        n_zero_transits_observed=0,
        recall_baseline=None,
        recall_excluded=None,
        recall_downweighted=None,
        delta=None,
        n_unique_stars_baseline=1,
        n_unique_stars_excluded=1,
        bootstrap_viable=False,
        bootstrap_ci_low=None,
        bootstrap_ci_high=None,
        verdict="down-weight-only (small-N override)",
    )
    rows = store.iter_gap_recall_impact_checks(seed=7)
    assert len(rows) == 1
    row = rows[0]
    assert row["recall_downweighted_ci_low"] is None
    assert row["recall_downweighted_ci_high"] is None
    assert row["mean_coverage_fraction"] is None
    assert row["n_rows_coverage_measured"] is None


def test_insert_gap_recall_impact_check_new_fields_none_round_trip(store):
    """A row with `significant=None` (CI undefined, e.g. <2 stars in a group) round-trips as
    None, not as False/0 -- a real tri-state, not a bool-coerced int."""
    store.insert_gap_recall_impact_check(
        detector_name="baseline",
        seed=99,
        min_fraction_to_exclude=0.5,
        manifest_hash=None,
        funnel_config_hash=None,
        case="weak",
        n_baseline=1,
        n_excluded=0,
        n_no_gap_data=0,
        n_zero_transits_observed=0,
        recall_baseline=None,
        recall_excluded=None,
        recall_downweighted=None,
        delta=None,
        n_unique_stars_baseline=1,
        n_unique_stars_excluded=1,
        bootstrap_viable=False,
        bootstrap_ci_low=None,
        bootstrap_ci_high=None,
        verdict="down-weight-only (small-N override)",
        n_affected=0,
        n_unaffected=1,
        n_recovered_affected=None,
        n_recovered_unaffected=1,
        recovery_rate_affected=None,
        recovery_rate_unaffected=1.0,
        rate_difference=None,
        rate_difference_ci_low=None,
        rate_difference_ci_high=None,
        significant=None,
    )
    rows = store.iter_gap_recall_impact_checks(seed=99)
    assert len(rows) == 1
    row = rows[0]
    assert row["n_affected"] == 0
    assert row["n_recovered_affected"] is None
    assert row["recovery_rate_affected"] is None
    assert row["rate_difference"] is None
    assert row["rate_difference_ci_low"] is None
    assert row["significant"] is None


def test_iter_gap_recall_impact_checks_filters_by_seed_and_detector(store):
    store.insert_gap_recall_impact_check(
        detector_name="baseline",
        seed=1,
        min_fraction_to_exclude=0.5,
        manifest_hash=None,
        funnel_config_hash=None,
        case="weak",
        n_baseline=1,
        n_excluded=0,
        n_no_gap_data=0,
        n_zero_transits_observed=0,
        recall_baseline=None,
        recall_excluded=None,
        recall_downweighted=None,
        delta=None,
        n_unique_stars_baseline=1,
        n_unique_stars_excluded=1,
        bootstrap_viable=False,
        bootstrap_ci_low=None,
        bootstrap_ci_high=None,
        verdict="down-weight-only (small-N override)",
    )
    store.insert_gap_recall_impact_check(
        detector_name="tls",
        seed=2,
        min_fraction_to_exclude=0.5,
        manifest_hash=None,
        funnel_config_hash=None,
        case="weak",
        n_baseline=1,
        n_excluded=0,
        n_no_gap_data=0,
        n_zero_transits_observed=0,
        recall_baseline=None,
        recall_excluded=None,
        recall_downweighted=None,
        delta=None,
        n_unique_stars_baseline=1,
        n_unique_stars_excluded=1,
        bootstrap_viable=False,
        bootstrap_ci_low=None,
        bootstrap_ci_high=None,
        verdict="down-weight-only (small-N override)",
    )

    assert len(store.iter_gap_recall_impact_checks()) == 2
    assert len(store.iter_gap_recall_impact_checks(seed=1)) == 1
    assert len(store.iter_gap_recall_impact_checks(detector_name="tls")) == 1
    assert len(store.iter_gap_recall_impact_checks(seed=2, detector_name="tls")) == 1
    assert len(store.iter_gap_recall_impact_checks(seed=1, detector_name="tls")) == 0

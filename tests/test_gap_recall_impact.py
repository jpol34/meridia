from __future__ import annotations

import pytest

from meridia.evolution.gap_recall_impact import (
    DELTA_MATERIAL_THRESHOLD,
    DELTA_NOISE_THRESHOLD,
    CaseTierImpact,
    GapRecallImpactStats,
    _build_gap_lookup,
    _downweighted_recall,
    _exclude_gap_affected,
    _row_key,
    _verdict,
    compute_gap_recall_impact,
)
from meridia.evolution.store import EvolutionStore


def _bench_row(tic_id, sector, seed, case, top_score, status="exact"):
    return {
        "tic_id": tic_id,
        "sector": sector,
        "seed": seed,
        "case": case,
        "top_score": top_score,
        "status": status,
    }


def _gap_row(tic_id, resolved_sector, seed, case_label, fraction_transits_affected):
    return {
        "tic_id": tic_id,
        "resolved_sector": resolved_sector,
        "seed": seed,
        "case_label": case_label,
        "fraction_transits_affected": fraction_transits_affected,
    }


# --- _row_key / join correctness -----------------------------------------------------------


def test_row_key_matches_across_naming_conventions_for_same_star():
    bench = _bench_row("t0", 5, 42, "weak", 1.0)
    gap = _gap_row("t0", 5, 42, "weak", 0.3)
    bench_key = _row_key(bench, sector_field="sector", case_field="case")
    gap_key = _row_key(gap, sector_field="resolved_sector", case_field="case_label")
    assert bench_key == gap_key == ("t0", 5, 42, "weak")


def test_row_key_mismatched_sector_does_not_join():
    bench = _bench_row("t0", 5, 42, "weak", 1.0)
    gap = _gap_row("t0", 6, 42, "weak", 0.3)
    bench_key = _row_key(bench, sector_field="sector", case_field="case")
    gap_key = _row_key(gap, sector_field="resolved_sector", case_field="case_label")
    assert bench_key != gap_key


def test_no_gap_data_row_passes_through_unchanged_and_is_counted():
    rows = [_bench_row("t0", 5, 42, "weak", 1.0)]
    gap_lookup = {}  # no matching quality_gap_checks entry at all
    filtered, n_no_gap_data, n_zero = _exclude_gap_affected(rows, gap_lookup, 0.5)
    assert filtered == rows  # NOT dropped
    assert n_no_gap_data == 1
    assert n_zero == 0


# --- fraction_transits_affected is None handling --------------------------------------------


def test_none_fraction_counted_as_zero_transits_not_zero_point_zero():
    rows = [_bench_row("t0", 5, 42, "weak", 1.0)]
    gap_row = _gap_row("t0", 5, 42, "weak", None)
    gap_lookup = _build_gap_lookup([gap_row])
    filtered, n_no_gap_data, n_zero = _exclude_gap_affected(rows, gap_lookup, 0.5)
    assert filtered == rows  # passes through unchanged, not excluded
    assert n_no_gap_data == 0
    assert n_zero == 1


def test_build_gap_lookup_skips_case_label_none_rows():
    """The gap-interval-only row _persist_star_check writes per star (case_label NULL) must not
    pollute the lookup used for per-case joins."""
    rows = [_gap_row("t0", 5, 42, None, None)]
    lookup = _build_gap_lookup(rows)
    assert lookup == {}


# --- _exclude_gap_affected ---------------------------------------------------------------------


def test_exclude_gap_affected_above_threshold_excluded_below_kept():
    rows = [
        _bench_row("above", 5, 42, "weak", 1.0),
        _bench_row("below", 5, 42, "weak", 1.0),
        _bench_row("equal", 5, 42, "weak", 1.0),
    ]
    gap_lookup = _build_gap_lookup(
        [
            _gap_row("above", 5, 42, "weak", 0.9),
            _gap_row("below", 5, 42, "weak", 0.1),
            _gap_row("equal", 5, 42, "weak", 0.5),  # exactly at threshold -- excluded (>=)
        ]
    )
    filtered, n_no_gap_data, n_zero = _exclude_gap_affected(rows, gap_lookup, 0.5)
    assert {r["tic_id"] for r in filtered} == {"below"}
    assert n_no_gap_data == 0
    assert n_zero == 0


def test_exclude_gap_affected_no_gap_data_rows_pass_through_unchanged():
    rows = [
        _bench_row("known", 5, 42, "weak", 1.0),
        _bench_row("unknown", 5, 42, "weak", 1.0),
    ]
    gap_lookup = _build_gap_lookup([_gap_row("known", 5, 42, "weak", 0.9)])  # excluded
    filtered, n_no_gap_data, n_zero = _exclude_gap_affected(rows, gap_lookup, 0.5)
    assert {r["tic_id"] for r in filtered} == {"unknown"}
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
    gap_lookup = _build_gap_lookup(
        [
            _gap_row("t0", 5, 42, "weak", 0.2),
            _gap_row("t1", 5, 42, "weak", 0.6),
        ]
    )
    # recovered_weight = 0.8 + 0.4 = 1.2; total_weight = 0.8 + 0.4 + 1.0 = 2.2
    result = _downweighted_recall(rows, gap_lookup, tau)
    assert result == pytest.approx(1.2 / 2.2)


def test_downweighted_recall_none_when_total_weight_zero():
    rows = [_bench_row("t0", 5, 42, "weak", 1.0, status="exact")]
    gap_lookup = _build_gap_lookup([_gap_row("t0", 5, 42, "weak", 1.0)])  # weight = 1 - 1.0 = 0
    assert _downweighted_recall(rows, gap_lookup, 0.5) is None


def test_downweighted_recall_unmatched_row_gets_full_weight():
    rows = [_bench_row("t0", 5, 42, "weak", 1.0, status="exact")]
    result = _downweighted_recall(rows, {}, tau=0.5)
    assert result == pytest.approx(1.0)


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

    quality_gap_rows = [_gap_row(f"t{i}", 1, 42, "weak", 0.9) for i in range(3)]
    quality_gap_rows += [_gap_row(f"t{i}", 1, 42, "weak", 0.1) for i in range(3, 6)]

    stats = compute_gap_recall_impact(
        rows, quality_gap_rows, q=0.5, detector_name="baseline", seed=42
    )
    assert isinstance(stats, GapRecallImpactStats)
    assert stats.detector_name == "baseline"
    assert stats.seed == 42
    cases = {tier.case: tier for tier in stats.per_case}
    assert "weak" in cases and "moderate" in cases and "easy" in cases
    weak = cases["weak"]
    assert isinstance(weak, CaseTierImpact)
    assert weak.n_baseline == 6
    assert weak.n_excluded == 3  # the 3 rows with fraction 0.9 >= 0.5


def test_bootstrap_ci_is_none_for_easy_tier_not_degenerate_zero():
    """Regression test for a real bug found by /code-review: bootstrap_recall_ci's internal
    scorer (funnel.py::recall_score_from_recall_by_case) only understands case names
    "weak"/"moderate" and silently returns 0.0 for anything else, so calling it on "easy"-only
    rows produced a degenerate (0.0, 0.0) CI on every resample regardless of real data. easy's
    bootstrap_ci_baseline must be None (matching this module's own "n/a (display only)"
    output convention), not a fake (0.0, 0.0) interval."""
    rows = [_make_row(f"t{i}", 1, 42, "easy", 1.0, "exact") for i in range(6)]
    quality_gap_rows = [_gap_row(f"t{i}", 1, 42, "easy", 0.1) for i in range(6)]

    stats = compute_gap_recall_impact(
        rows, quality_gap_rows, q=0.5, detector_name="baseline", seed=42
    )
    cases = {tier.case: tier for tier in stats.per_case}
    assert cases["easy"].bootstrap_ci_baseline is None
    # weak/moderate are the cases recall_score_from_recall_by_case actually understands -- confirm
    # those still get a real (non-None) CI when there's data, i.e. the fix didn't over-broadly
    # disable the cross-check everywhere.
    weak_rows = [_make_row(f"t{i}", 1, 42, "weak", 1.0, "exact") for i in range(6)]
    weak_gap_rows = [_gap_row(f"t{i}", 1, 42, "weak", 0.1) for i in range(6)]
    weak_stats = compute_gap_recall_impact(
        weak_rows, weak_gap_rows, q=0.5, detector_name="baseline", seed=42
    )
    weak_cases = {tier.case: tier for tier in weak_stats.per_case}
    assert weak_cases["weak"].bootstrap_ci_baseline is not None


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

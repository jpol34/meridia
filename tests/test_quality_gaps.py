from __future__ import annotations

import numpy as np
import pytest

from meridia.data.quality_gaps import (
    PIPELINE_EFFECTIVE_BITMASK,
    QualityGapIntervals,
    compute_quality_gap_intervals,
    compute_transit_gap_overlap,
    run_quality_gap_check_for_star,
)
from meridia.evaluation.benchmark import DEFAULT_CASES
from meridia.injection.inject import InjectionParams

_INJECTED_CASE_LABELS = [c.label for c in DEFAULT_CASES if c.rp_rs is not None]
_INJECTED_RP_RS = {c.label: c.rp_rs for c in DEFAULT_CASES if c.rp_rs is not None}


# --- compute_quality_gap_intervals --------------------------------------------------------------


def test_compute_quality_gap_intervals_no_exclusions_gives_zero_intervals():
    time = np.arange(10, dtype=float)
    quality = np.zeros(10, dtype=int)
    gaps = compute_quality_gap_intervals(time, quality)
    assert isinstance(gaps, QualityGapIntervals)
    assert gaps.n_cadences_total == 10
    assert gaps.n_cadences_excluded == 0
    assert len(gaps.gap_start_times) == 0
    assert len(gaps.gap_end_times) == 0
    assert gaps.total_gap_days == 0.0


def test_compute_quality_gap_intervals_single_contiguous_run():
    time = np.arange(10, dtype=float)
    quality = np.zeros(10, dtype=int)
    quality[3:6] = 1  # cadences 3, 4, 5
    gaps = compute_quality_gap_intervals(time, quality)
    assert gaps.n_cadences_excluded == 3
    assert len(gaps.gap_start_times) == 1
    assert gaps.gap_start_times[0] == pytest.approx(3.0)
    assert gaps.gap_end_times[0] == pytest.approx(5.0)
    assert gaps.total_gap_days == pytest.approx(2.0)


def test_compute_quality_gap_intervals_two_separated_runs_not_merged():
    time = np.arange(20, dtype=float)
    quality = np.zeros(20, dtype=int)
    quality[2:4] = 1  # run A: cadences 2,3
    quality[10:13] = 1  # run B: cadences 10,11,12
    gaps = compute_quality_gap_intervals(time, quality)
    assert gaps.n_cadences_excluded == 5
    assert len(gaps.gap_start_times) == 2
    assert gaps.gap_start_times[0] == pytest.approx(2.0)
    assert gaps.gap_end_times[0] == pytest.approx(3.0)
    assert gaps.gap_start_times[1] == pytest.approx(10.0)
    assert gaps.gap_end_times[1] == pytest.approx(12.0)


def test_compute_quality_gap_intervals_adjacent_cadences_merged_not_one_per_cadence():
    time = np.arange(10, dtype=float)
    quality = np.zeros(10, dtype=int)
    quality[3] = 1
    quality[4] = 2
    quality[5] = 4
    gaps = compute_quality_gap_intervals(time, quality)
    # Three adjacent excluded cadences (3, 4, 5), each with a DIFFERENT bit set -- must still
    # merge into ONE interval (merging is by array-index adjacency, not by which bit is set).
    assert gaps.n_cadences_excluded == 3
    assert len(gaps.gap_start_times) == 1
    assert gaps.gap_start_times[0] == pytest.approx(3.0)
    assert gaps.gap_end_times[0] == pytest.approx(5.0)


def test_compute_quality_gap_intervals_all_excluded_degenerate_case():
    time = np.arange(5, dtype=float)
    quality = np.ones(5, dtype=int)
    gaps = compute_quality_gap_intervals(time, quality)
    assert gaps.n_cadences_excluded == 5
    assert len(gaps.gap_start_times) == 1
    assert gaps.gap_start_times[0] == pytest.approx(0.0)
    assert gaps.gap_end_times[0] == pytest.approx(4.0)
    assert gaps.total_gap_days == pytest.approx(4.0)


def test_compute_quality_gap_intervals_bitmask_selectivity():
    """A quality bit outside the given bitmask must NOT be treated as excluded -- the function
    must honor a narrower bitmask param correctly (needed for the optional library-default-17087
    comparison), even though PIPELINE_EFFECTIVE_BITMASK=65535 makes the primary/default usage
    equivalent to a bare `!= 0` check."""
    time = np.arange(5, dtype=float)
    quality = np.array([0, 8192, 0, 0, 0], dtype=int)  # bit 8192 = PlanetSearchExclude

    # Under the pipeline's real, effective bitmask (65535 -- ANY bit), this IS excluded.
    gaps_effective = compute_quality_gap_intervals(
        time, quality, bitmask=PIPELINE_EFFECTIVE_BITMASK
    )
    assert gaps_effective.n_cadences_excluded == 1

    # Under a narrower bitmask that does NOT cover bit 8192 (e.g. lightkurve's own "default"
    # 17087 -- 8192 is one of the bits it deliberately omits, per this module's docstring), the
    # same cadence must NOT be treated as excluded.
    narrow_bitmask = 17087
    assert (narrow_bitmask & 8192) == 0  # sanity: confirms the bit really is outside this mask
    gaps_narrow = compute_quality_gap_intervals(time, quality, bitmask=narrow_bitmask)
    assert gaps_narrow.n_cadences_excluded == 0
    assert len(gaps_narrow.gap_start_times) == 0


# --- compute_transit_gap_overlap ----------------------------------------------------------------


def _gaps_with_one_interval(start: float, end: float) -> QualityGapIntervals:
    return QualityGapIntervals(
        bitmask=PIPELINE_EFFECTIVE_BITMASK,
        n_cadences_total=100,
        n_cadences_excluded=5,
        gap_start_times=np.array([start]),
        gap_end_times=np.array([end]),
        total_gap_days=end - start,
    )


def test_compute_transit_gap_overlap_transit_far_from_gap_not_overlapping():
    gaps = _gaps_with_one_interval(50.0, 51.0)
    result = compute_transit_gap_overlap(
        gaps,
        observation_start_btjd=0.0,
        observation_end_btjd=10.0,
        t0_btjd=5.0,
        period_days=100.0,  # single transit at t0=5, window nowhere near the gap at 50-51
        duration_days=0.1,
        case_label="weak",
        rp_rs=0.025,
    )
    assert result.n_transits_observed == 1
    assert result.n_transits_overlapping_gap == 0
    assert result.fraction_transits_affected == pytest.approx(0.0)


def test_compute_transit_gap_overlap_transit_inside_gap_overlapping():
    gaps = _gaps_with_one_interval(4.9, 5.1)
    result = compute_transit_gap_overlap(
        gaps,
        observation_start_btjd=0.0,
        observation_end_btjd=10.0,
        t0_btjd=5.0,
        period_days=100.0,
        duration_days=0.1,
        case_label="weak",
        rp_rs=0.025,
    )
    assert result.n_transits_observed == 1
    assert result.n_transits_overlapping_gap == 1
    assert result.fraction_transits_affected == pytest.approx(1.0)


def test_compute_transit_gap_overlap_boundary_exactly_at_threshold_is_inclusive():
    """Pin down the inclusive/exclusive convention at exactly threshold*duration from a gap edge:
    a window edge landing EXACTLY on a gap edge counts as overlapping (inclusive)."""
    duration = 0.1
    threshold = 2.0  # half_window = threshold * duration = 0.2
    t0 = 5.0
    # Window is [t0 - half_window, t0 + half_window] = [4.8, 5.2]. Place the gap so its start is
    # EXACTLY at the window's right edge (5.2) -- the inclusive boundary case.
    gaps = _gaps_with_one_interval(5.2, 5.3)
    result = compute_transit_gap_overlap(
        gaps,
        observation_start_btjd=0.0,
        observation_end_btjd=10.0,
        t0_btjd=t0,
        period_days=100.0,
        duration_days=duration,
        case_label="weak",
        rp_rs=0.025,
        overlap_threshold_transit_durations=threshold,
    )
    assert result.n_transits_overlapping_gap == 1  # inclusive: edge-touching counts as overlap

    # Move the gap just barely past the boundary -- must now NOT overlap.
    gaps_just_past = _gaps_with_one_interval(5.2 + 1e-6, 5.3)
    result_just_past = compute_transit_gap_overlap(
        gaps_just_past,
        observation_start_btjd=0.0,
        observation_end_btjd=10.0,
        t0_btjd=t0,
        period_days=100.0,
        duration_days=duration,
        case_label="weak",
        rp_rs=0.025,
        overlap_threshold_transit_durations=threshold,
    )
    assert result_just_past.n_transits_overlapping_gap == 0


def test_compute_transit_gap_overlap_multiple_transits_mixed_fraction():
    gaps = _gaps_with_one_interval(19.9, 20.1)  # overlaps only the transit at epoch 20
    result = compute_transit_gap_overlap(
        gaps,
        observation_start_btjd=0.0,
        observation_end_btjd=35.0,
        t0_btjd=0.0,
        period_days=10.0,  # epochs at 0, 10, 20, 30
        duration_days=0.05,
        case_label="weak",
        rp_rs=0.025,
    )
    assert result.n_transits_observed == 4
    assert result.n_transits_overlapping_gap == 1
    assert result.fraction_transits_affected == pytest.approx(0.25)


def test_compute_transit_gap_overlap_t0_before_observation_start_correct_epoch_enumeration():
    """t0_btjd preceding observation_start_btjd (sample_base_params allows this) must not cause
    an off-by-one in which epochs get enumerated."""
    gaps = _gaps_with_one_interval(1000.0, 1001.0)  # far away -- no overlap expected
    result = compute_transit_gap_overlap(
        gaps,
        observation_start_btjd=100.0,
        observation_end_btjd=125.0,
        t0_btjd=-5.0,  # well before observation_start_btjd
        period_days=10.0,
        duration_days=0.05,
        case_label="weak",
        rp_rs=0.025,
    )
    # Epochs from t0=-5, period=10: ..., 95, 105, 115, 125, 135, ... Within [100, 125]: 105, 115, 125.
    assert result.n_transits_observed == 3


def test_compute_transit_gap_overlap_zero_observed_transits_fraction_is_none_not_zero():
    gaps = _gaps_with_one_interval(1000.0, 1001.0)
    result = compute_transit_gap_overlap(
        gaps,
        observation_start_btjd=0.0,
        observation_end_btjd=5.0,
        t0_btjd=100.0,  # period far larger than the whole observation window and outside it
        period_days=1000.0,
        duration_days=0.05,
        case_label="weak",
        rp_rs=0.025,
    )
    assert result.n_transits_observed == 0
    assert result.n_transits_overlapping_gap == 0
    assert result.fraction_transits_affected is None


# --- run_quality_gap_check_for_star -------------------------------------------------------------


def test_run_quality_gap_check_for_star_hand_worked_example_grazing_case_sensitivity(monkeypatch):
    """A hand-worked example: a small synthetic lightkurve.LightCurve with a known quality gap,
    and a monkeypatched sample_base_params returning a GRAZING configuration (b close to 1.0) so
    duration differs meaningfully across DEFAULT_CASES' actual rp_rs values -- proving the
    per-case computation isn't just going through the motions (a single representative rp_rs would
    collapse these to near-identical numbers)."""
    import lightkurve as lk

    time = np.arange(0.0, 20.0, 0.02)  # 0.02-day cadence, 1000 points, 20-day baseline
    quality = np.zeros(len(time), dtype=int)
    # A quality gap surrounding the transit at epoch t0 + period (around t=15.0).
    gap_mask = (time >= 14.95) & (time <= 15.05)
    quality[gap_mask] = 1
    flux = np.ones(len(time))

    lc_raw = lk.LightCurve(time=time, flux=flux, quality=quality)

    monkeypatch.setattr(
        "meridia.data.quality_gaps.load_raw_quality_lightcurve", lambda local_path: lc_raw
    )

    # a_rs, inclination chosen so impact parameter b ~= 0.95 (grazing: sampling.py allows b up to
    # 1.0 by construction) via b = a_rs * cos(i) at ecc=0.
    a_rs = 10.0
    b_target = 0.95
    inclination_deg = float(np.degrees(np.arccos(b_target / a_rs)))
    fixed_params = InjectionParams(
        period_days=5.0,
        rp_rs=0.1,  # placeholder, always overridden per case
        t0_btjd=5.0,  # transits at t=5, 10, 15
        inclination_deg=inclination_deg,
        a_rs=a_rs,
        ecc=0.0,
        w_deg=90.0,
        seed=42,
    )
    monkeypatch.setattr(
        "meridia.data.quality_gaps.sample_base_params",
        lambda tic_id, time_clean, seed: fixed_params,
    )

    time_clean = time  # PREPROCESSING_VERSION-tagged clean time array (unused by the monkeypatch,
    # but required together with seed per this function's contract)
    result = run_quality_gap_check_for_star(
        "123456",
        7,
        "unused-local-path",
        seed=42,
        time_clean=time_clean,
        preprocessing_version="1.0.0",
    )

    assert result.gaps.n_cadences_excluded == int(gap_mask.sum())
    assert len(result.per_case) == len(_INJECTED_CASE_LABELS)

    durations_by_case = {r.case_label: r.duration_days for r in result.per_case}
    # Grazing sensitivity: the "easy" tier's larger rp_rs (0.12) must give a MEANINGFULLY longer
    # duration than "weak"'s smaller rp_rs (0.025) at this near-grazing b -- not approximately
    # equal, which is what a single-representative-rp_rs shortcut would produce.
    assert durations_by_case["easy"] > durations_by_case["weak"]
    ratio = durations_by_case["easy"] / durations_by_case["weak"]
    assert ratio > 1.2, f"expected grazing-case duration sensitivity, got ratio {ratio:.3f}"

    # The transit at t=15 sits inside the injected quality gap for every case (the gap's fixed
    # width comfortably exceeds even the largest per-case window) -- overlap must be detected.
    overlap_by_case = {r.case_label: r.n_transits_overlapping_gap for r in result.per_case}
    assert all(n >= 1 for n in overlap_by_case.values())


def test_run_quality_gap_check_for_star_seed_none_skips_injection_entirely(monkeypatch):
    import lightkurve as lk

    time = np.arange(0.0, 5.0, 0.1)
    quality = np.zeros(len(time), dtype=int)
    lc_raw = lk.LightCurve(time=time, flux=np.ones(len(time)), quality=quality)
    monkeypatch.setattr(
        "meridia.data.quality_gaps.load_raw_quality_lightcurve", lambda local_path: lc_raw
    )

    result = run_quality_gap_check_for_star("123456", 7, "unused-local-path")
    assert result.per_case == []
    assert result.gaps.n_cadences_total == len(time)


def test_run_quality_gap_check_for_star_requires_time_clean_and_preprocessing_version_together():
    with pytest.raises(ValueError):
        run_quality_gap_check_for_star("123456", 7, "unused-local-path", seed=42)
    with pytest.raises(ValueError):
        run_quality_gap_check_for_star("123456", 7, "unused-local-path", time_clean=np.arange(5.0))

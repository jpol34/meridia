from __future__ import annotations

import numpy as np
import pytest

from meridia.data.quality_gaps import (
    PIPELINE_EFFECTIVE_BITMASK,
    QualityGapIntervals,
    compute_quality_gap_intervals,
    compute_transit_coverage,
    run_quality_gap_check_for_star,
    window_coverage_fraction,
    window_gap_overlap_duration,
)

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


# --- window_gap_overlap_duration / window_coverage_fraction -------------------------------------


def _gaps_with_one_interval(start: float, end: float) -> QualityGapIntervals:
    return QualityGapIntervals(
        bitmask=PIPELINE_EFFECTIVE_BITMASK,
        n_cadences_total=100,
        n_cadences_excluded=5,
        gap_start_times=np.array([start]),
        gap_end_times=np.array([end]),
        total_gap_days=end - start,
    )


def test_window_gap_overlap_duration_no_overlap_is_zero():
    gaps = _gaps_with_one_interval(50.0, 51.0)
    assert window_gap_overlap_duration(gaps, 0.0, 10.0) == pytest.approx(0.0)


def test_window_gap_overlap_duration_partial_overlap():
    gaps = _gaps_with_one_interval(4.5, 5.5)
    # Window [4.9, 5.1] sits entirely inside the gap -- overlap == the window's own width.
    assert window_gap_overlap_duration(gaps, 4.9, 5.1) == pytest.approx(0.2)
    # Window straddling only the gap's right edge: [5.2, 6.0] overlaps [5.2, 5.5] == 0.3 days.
    assert window_gap_overlap_duration(gaps, 5.2, 6.0) == pytest.approx(0.3)


def test_window_coverage_fraction_full_gap_is_zero_coverage():
    gaps = _gaps_with_one_interval(4.9, 5.1)
    assert window_coverage_fraction(gaps, 4.9, 5.1) == pytest.approx(0.0)


def test_window_coverage_fraction_no_gap_is_full_coverage():
    gaps = _gaps_with_one_interval(50.0, 51.0)
    assert window_coverage_fraction(gaps, 0.0, 10.0) == pytest.approx(1.0)


def test_window_coverage_fraction_half_covered_is_one_half():
    gaps = _gaps_with_one_interval(5.0, 5.1)  # covers exactly half of [4.9, 5.1]
    assert window_coverage_fraction(gaps, 4.9, 5.1) == pytest.approx(0.5)


def test_window_coverage_fraction_degenerate_window_is_none_not_zero():
    """[Regression discipline] A zero/negative-width window has no coverage fraction to measure --
    must be None, never 0.0 (which would read as "fully gap-affected", a different, false claim)."""
    gaps = _gaps_with_one_interval(50.0, 51.0)
    assert window_coverage_fraction(gaps, 5.0, 5.0) is None
    assert window_coverage_fraction(gaps, 5.0, 4.9) is None


# --- compute_transit_coverage -------------------------------------------------------------------


def test_compute_transit_coverage_transit_far_from_gap_full_coverage():
    gaps = _gaps_with_one_interval(50.0, 51.0)
    result = compute_transit_coverage(
        gaps,
        observation_start_btjd=0.0,
        observation_end_btjd=10.0,
        t0_btjd=5.0,
        period_days=100.0,  # single transit at t0=5, window nowhere near the gap at 50-51
        duration_days=0.1,
        case_label="weak",
        rp_rs=0.025,
    )
    assert result.n_epochs == 1
    assert result.n_epochs_touching_gap_window == 0
    assert result.n_effective_transits == pytest.approx(1.0)
    assert result.mean_coverage_fraction == pytest.approx(1.0)
    assert result.n_epochs_with_any_coverage == 1
    assert result.n_epochs_unmeasurable == 0


def test_compute_transit_coverage_transit_inside_gap_zero_coverage():
    gaps = _gaps_with_one_interval(4.9, 5.1)
    result = compute_transit_coverage(
        gaps,
        observation_start_btjd=0.0,
        observation_end_btjd=10.0,
        t0_btjd=5.0,
        period_days=100.0,
        duration_days=0.1,
        case_label="weak",
        rp_rs=0.025,
    )
    assert result.n_epochs == 1
    assert result.n_epochs_touching_gap_window == 1
    assert result.n_effective_transits == pytest.approx(0.0)
    assert result.mean_coverage_fraction == pytest.approx(0.0)
    assert result.n_epochs_with_any_coverage == 0


def test_compute_transit_coverage_boundary_exactly_at_threshold_is_inclusive():
    """Pin down the inclusive/exclusive convention at exactly threshold*duration from a gap edge,
    for the RETAINED `n_epochs_touching_gap_window` count -- unchanged from the old
    `compute_transit_gap_overlap` behavior: a window edge landing EXACTLY on a gap edge counts as
    overlapping (inclusive)."""
    duration = 0.1
    threshold = 2.0  # half_window = threshold * duration = 0.2
    t0 = 5.0
    # Window is [t0 - half_window, t0 + half_window] = [4.8, 5.2]. Place the gap so its start is
    # EXACTLY at the window's right edge (5.2) -- the inclusive boundary case.
    gaps = _gaps_with_one_interval(5.2, 5.3)
    result = compute_transit_coverage(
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
    assert result.n_epochs_touching_gap_window == 1  # inclusive: edge-touching counts

    # Move the gap just barely past the boundary -- must now NOT touch.
    gaps_just_past = _gaps_with_one_interval(5.2 + 1e-6, 5.3)
    result_just_past = compute_transit_coverage(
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
    assert result_just_past.n_epochs_touching_gap_window == 0


def test_compute_transit_coverage_multiple_transits_mixed_coverage():
    gaps = _gaps_with_one_interval(19.9, 20.1)  # touches only the transit at epoch 20
    result = compute_transit_coverage(
        gaps,
        observation_start_btjd=0.0,
        observation_end_btjd=35.0,
        t0_btjd=0.0,
        period_days=10.0,  # epochs at 0, 10, 20, 30
        duration_days=0.05,
        case_label="weak",
        rp_rs=0.025,
    )
    assert result.n_epochs == 4
    assert result.n_epochs_touching_gap_window == 1
    # Epoch 20's window [19.975, 20.025] is fully inside the gap [19.9, 20.1] -> c=0.0; the other
    # three epochs are untouched -> c=1.0 each. N_eff = 0+1+1+1 = 3.0.
    assert result.n_effective_transits == pytest.approx(3.0)
    assert result.mean_coverage_fraction == pytest.approx(0.75)


def test_compute_transit_coverage_t0_before_observation_start_correct_epoch_enumeration():
    """t0_btjd preceding observation_start_btjd (sample_base_params allows this) must not cause
    an off-by-one in which epochs get enumerated."""
    gaps = _gaps_with_one_interval(1000.0, 1001.0)  # far away -- no overlap expected
    result = compute_transit_coverage(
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
    assert result.n_epochs == 3


def test_compute_transit_coverage_zero_observed_transits_is_none_not_zero():
    """[None-not-zero regression] No enumerated epochs at all -- `n_effective_transits`/
    `mean_coverage_fraction` must be None, never 0.0 (0.0 would read as "observed but fully
    gap-affected", a different, false claim from "nothing was ever observed")."""
    gaps = _gaps_with_one_interval(1000.0, 1001.0)
    result = compute_transit_coverage(
        gaps,
        observation_start_btjd=0.0,
        observation_end_btjd=5.0,
        t0_btjd=100.0,  # period far larger than the whole observation window and outside it
        period_days=1000.0,
        duration_days=0.05,
        case_label="weak",
        rp_rs=0.025,
    )
    assert result.n_epochs == 0
    assert result.n_epochs_touching_gap_window == 0
    assert result.n_effective_transits is None
    assert result.mean_coverage_fraction is None


def test_full_coverage_reproduces_the_old_gap_corrected_count():
    """c_i == 1.0 for every epoch (no gaps at all) => N_eff == n_epochs exactly -- the model's
    reduction to a plain epoch count in the gap-free limit."""
    gaps = QualityGapIntervals(
        bitmask=PIPELINE_EFFECTIVE_BITMASK,
        n_cadences_total=100,
        n_cadences_excluded=0,
        gap_start_times=np.array([]),
        gap_end_times=np.array([]),
        total_gap_days=0.0,
    )
    result = compute_transit_coverage(
        gaps,
        observation_start_btjd=0.0,
        observation_end_btjd=35.0,
        t0_btjd=0.0,
        period_days=10.0,  # epochs at 0, 10, 20, 30
        duration_days=0.05,
        case_label="weak",
        rp_rs=0.025,
    )
    assert result.n_effective_transits == pytest.approx(float(result.n_epochs))
    assert result.n_epochs == 4


def test_coverage_fraction_scales_snr_as_sqrt_not_depth():
    """Direct test for the depth-vs-SNR conflation risk (roadmap 6.0.8): half of one epoch's
    in-transit window removed by a gap -> c_i == 0.5, and sqrt(N_eff)'s ratio against the
    full-coverage case is sqrt(0.5) ~= 0.707 -- a pure SNR/point-count effect. No depth/`rp_rs`
    field is altered anywhere by this computation."""
    import math

    duration = 0.1
    t0 = 5.0
    # Gap covers exactly the first half of the transit window [t0-0.05, t0+0.05) -> [4.95, 5.0).
    gaps = _gaps_with_one_interval(4.95, 5.0)
    result = compute_transit_coverage(
        gaps,
        observation_start_btjd=0.0,
        observation_end_btjd=10.0,
        t0_btjd=t0,
        period_days=100.0,
        duration_days=duration,
        case_label="weak",
        rp_rs=0.025,
    )
    assert result.epoch_coverage_fractions == [pytest.approx(0.5)]
    assert result.n_effective_transits == pytest.approx(0.5)
    assert result.rp_rs == pytest.approx(0.025)  # depth untouched by the coverage computation

    full_coverage_n_eff = 1.0  # a fully-covered single epoch
    ratio = math.sqrt(result.n_effective_transits) / math.sqrt(full_coverage_n_eff)
    assert ratio == pytest.approx(math.sqrt(0.5))


def test_unmeasurable_coverage_is_none_never_zero_or_one():
    """A degenerate (zero-duration) transit window is UNMEASURABLE, not 0.0 or 1.0 coverage --
    `n_epochs_unmeasurable` must count it and it must not contribute to
    `epoch_coverage_fractions`/`n_effective_transits`."""
    gaps = _gaps_with_one_interval(50.0, 51.0)
    result = compute_transit_coverage(
        gaps,
        observation_start_btjd=0.0,
        observation_end_btjd=10.0,
        t0_btjd=5.0,
        period_days=100.0,
        duration_days=0.0,  # degenerate: half_duration == 0 -> a zero-width window every epoch
        case_label="weak",
        rp_rs=0.025,
    )
    assert result.n_epochs == 1
    assert result.n_epochs_unmeasurable == 1
    assert result.epoch_coverage_fractions == []
    assert result.n_effective_transits is None
    assert result.mean_coverage_fraction is None


# --- run_quality_gap_check_for_star (gap-interval-only, post PR #110/#112 redesign) --------------


def test_run_quality_gap_check_for_star_computes_gap_intervals_only(monkeypatch):
    """New, trimmed signature: no seed/time_clean/preprocessing_version, no per-case transit-
    overlap computation at all -- purely `load_raw_quality_lightcurve` -> `compute_quality_gap_
    intervals`."""
    time = np.arange(0.0, 5.0, 0.1)
    quality = np.zeros(len(time), dtype=int)
    quality[10:15] = 1
    monkeypatch.setattr(
        "meridia.data.quality_gaps.load_raw_quality_lightcurve",
        lambda local_path: (time, quality),
    )

    result = run_quality_gap_check_for_star("123456", 7, "unused-local-path")

    assert result.tic_id == "123456"
    assert result.resolved_sector == 7
    assert result.gaps.n_cadences_total == len(time)
    assert result.gaps.n_cadences_excluded == 5
    assert not hasattr(result, "per_case")
    assert not hasattr(result, "seed")
    assert not hasattr(result, "preprocessing_version")


def test_run_quality_gap_check_for_star_respects_bitmask_override(monkeypatch):
    time = np.arange(5, dtype=float)
    quality = np.array([0, 8192, 0, 0, 0], dtype=int)
    monkeypatch.setattr(
        "meridia.data.quality_gaps.load_raw_quality_lightcurve",
        lambda local_path: (time, quality),
    )

    result = run_quality_gap_check_for_star("123456", 7, "unused-local-path", bitmask=17087)
    assert result.gaps.n_cadences_excluded == 0  # 8192 not covered by 17087


# --- Regression tests: /code-review medium findings on PR #110 ----------------------------------


def test_compute_quality_gap_intervals_counts_nan_time_rows_as_excluded():
    """[Finding 1, HIGH] Regression for the undercount bug: `lightkurve.read(local_path,
    quality_bitmask=0)` used to silently drop NaN-TIME rows before this function ever saw them,
    even though on real TESS files those rows are also quality-flagged. Simulates the OLD buggy
    behavior (NaN-TIME rows pre-filtered out, as lightkurve used to do) against the FIXED
    behavior (full raw array, NaN-TIME rows included) -- the two must disagree."""
    n = 20
    time = np.arange(n, dtype=float)
    quality = np.zeros(n, dtype=int)
    nan_idx = np.array([5, 6, 7, 15])
    time[nan_idx] = np.nan
    quality[nan_idx] = 1  # on real TESS files, NaN-TIME rows are also quality-flagged
    quality[[2, 3]] = 1  # a couple more excluded rows unrelated to NaN TIME

    gaps_fixed = compute_quality_gap_intervals(time, quality)
    assert gaps_fixed.n_cadences_total == n
    assert gaps_fixed.n_cadences_excluded == len(nan_idx) + 2

    # OLD buggy behavior: NaN-TIME rows silently dropped before this function ever runs.
    valid = ~np.isnan(time)
    gaps_buggy_simulation = compute_quality_gap_intervals(time[valid], quality[valid])
    assert gaps_buggy_simulation.n_cadences_total == n - len(nan_idx)
    assert gaps_buggy_simulation.n_cadences_excluded == 2

    assert gaps_fixed.n_cadences_total != gaps_buggy_simulation.n_cadences_total
    assert gaps_fixed.n_cadences_excluded != gaps_buggy_simulation.n_cadences_excluded


def test_load_raw_quality_lightcurve_reads_full_raw_rows_including_nan_time(tmp_path):
    """[Finding 1, HIGH] `load_raw_quality_lightcurve` must recover ALL raw rows directly off the
    FITS HDU (via astropy, bypassing lightkurve's own row-dropping), including rows with NaN
    TIME -- exactly what `lightkurve.read(..., quality_bitmask=0)` used to silently drop."""
    from astropy.io import fits

    from meridia.data.quality_gaps import load_raw_quality_lightcurve

    n = 20
    time_expected = np.arange(n, dtype=float)
    quality = np.zeros(n, dtype=np.int32)
    nan_idx = [5, 6, 7, 15]
    for idx in nan_idx:
        time_expected[idx] = np.nan
        quality[idx] = 1

    col_time = fits.Column(name="TIME", format="D", array=time_expected)
    col_quality = fits.Column(name="QUALITY", format="J", array=quality)
    hdu = fits.BinTableHDU.from_columns([col_time, col_quality])
    hdul = fits.HDUList([fits.PrimaryHDU(), hdu])
    path = tmp_path / "raw.fits"
    hdul.writeto(str(path))

    time_raw, quality_raw = load_raw_quality_lightcurve(str(path))
    assert len(time_raw) == n
    assert len(quality_raw) == n
    assert np.isnan(time_raw[nan_idx]).all()
    non_nan_mask = np.ones(n, dtype=bool)
    non_nan_mask[nan_idx] = False
    assert np.allclose(time_raw[non_nan_mask], time_expected[non_nan_mask])
    assert np.array_equal(quality_raw, quality)


def test_run_quality_gap_sweep_continues_after_persist_failure(tmp_path):
    """[Finding 2, HIGH] A single star's DB persist failure (e.g. a concurrent `evolve` run
    holding the write lock) must not abort the whole sweep -- contradicts the PR's own stated
    guarantee otherwise. Star "TIC2"'s persist raises; "TIC1" and "TIC3" must still be
    checked/persisted/returned, proving the sweep survives past the failing star."""
    import sqlite3

    from meridia.data import quality_gaps as qg

    fake_gaps = qg.QualityGapIntervals(
        bitmask=qg.PIPELINE_EFFECTIVE_BITMASK,
        n_cadences_total=10,
        n_cadences_excluded=0,
        gap_start_times=np.array([]),
        gap_end_times=np.array([]),
        total_gap_days=0.0,
    )

    def fake_check_one_star(tic_id, resolved_sector, manifest, log):
        return qg.StarQualityGapCheck(
            tic_id=tic_id,
            resolved_sector=resolved_sector,
            cache_dir="fake",
            local_path="fake.fits",
            result=qg.QualityGapCheckResult(
                tic_id=tic_id,
                resolved_sector=resolved_sector,
                gaps=fake_gaps,
            ),
        )

    class FakeEntry:
        def __init__(self, tic_id):
            self.tic_id = tic_id
            self.resolved_sector = 1

    class FakeStore:
        def insert_quality_gap_check(self, **kwargs):
            if kwargs["tic_id"] == "TIC2":
                raise sqlite3.OperationalError("database is locked")

    original = qg.__dict__["_check_one_star"]
    try:
        qg.__dict__["_check_one_star"] = fake_check_one_star
        entries = [FakeEntry("TIC1"), FakeEntry("TIC2"), FakeEntry("TIC3")]
        logs: list[str] = []
        checks = qg.run_quality_gap_sweep(
            entries,
            tmp_path,
            store=FakeStore(),
            log=logs.append,
        )
    finally:
        qg.__dict__["_check_one_star"] = original

    assert [c.tic_id for c in checks] == ["TIC1", "TIC3"]
    assert any("SKIP-PERSIST" in msg and "TIC2" in msg for msg in logs)


def test_compute_quality_gap_intervals_single_cadence_gap_nonzero_duration():
    """[Finding 3, MEDIUM-HIGH] Regression: a single isolated excluded cadence used to contribute
    exactly 0.0 to `total_gap_days` (`time_raw[j] - time_raw[i]` with i == j), so a star with many
    such single-cadence gaps read a near-zero `total_gap_days` even with `n_cadences_excluded` in
    the hundreds. Must now fall back to a non-zero estimate."""
    n = 50
    time = np.arange(n, dtype=float) * 0.5  # 0.5-day cadence spacing
    quality = np.zeros(n, dtype=int)
    single_idx = [3, 10, 20, 30, 40]  # isolated, non-adjacent excluded cadences
    quality[single_idx] = 1

    gaps = compute_quality_gap_intervals(time, quality)
    assert gaps.n_cadences_excluded == len(single_idx)
    assert len(gaps.gap_start_times) == len(single_idx)  # each stays its own interval

    # OLD buggy behavior: total_gap_days == 0.0 (every interval's own start == end). FIXED: must
    # be meaningfully non-zero, roughly n_single_cadence_gaps * cadence_spacing.
    assert gaps.total_gap_days > 0.0
    assert gaps.total_gap_days == pytest.approx(len(single_idx) * 0.5, rel=0.2)


def test_check_one_star_resolved_sector_none_gives_distinct_message(tmp_path):
    """[Finding 6, LOW-MEDIUM] `resolved_sector=None` is a real, different condition from "cache
    entry genuinely missing" (`DatasetStarEntry.resolved_sector` is legitimately `int | None`) --
    must produce a message that says so, not one blaming a missing prewarm run."""
    from meridia.data import quality_gaps as qg
    from meridia.data.cache import CacheManifest

    manifest = CacheManifest(tmp_path)
    logs: list[str] = []
    result = qg._check_one_star("TIC1", None, manifest, logs.append)

    assert result is None
    assert len(logs) == 1
    assert "resolved_sector is None" in logs[0]
    assert "no cache entry found" not in logs[0]  # must not use the missing-cache-entry wording


def test_check_one_star_missing_cache_entry_gives_different_message_than_none_sector(tmp_path):
    """[Finding 6, LOW-MEDIUM] Companion to the above: a resolved sector with a genuinely missing
    manifest entry must still get the original "no cache entry found" / prewarm-pointing message,
    distinct from the resolved_sector=None message."""
    from meridia.data import quality_gaps as qg
    from meridia.data.cache import CacheManifest

    manifest = CacheManifest(tmp_path)  # empty manifest -- no entries at all
    logs: list[str] = []
    result = qg._check_one_star("TIC1", 5, manifest, logs.append)

    assert result is None
    assert len(logs) == 1
    assert "no cache entry found" in logs[0]
    assert "resolved_sector is None" not in logs[0]


def test_run_quality_gap_sweep_constructs_cache_manifest_once(tmp_path):
    """[Finding 8, LOW/perf] `CacheManifest` used to be constructed once PER STAR inside
    `_check_one_star`, each construction acquiring a cross-process advisory file lock and
    re-parsing `manifest.json`. Over a sweep of many stars this was hundreds of redundant
    lock/parse cycles. Must now be constructed exactly once for the whole sweep."""
    from meridia.data import quality_gaps as qg
    from meridia.data.cache import CacheManifest

    construction_count = {"n": 0}
    real_init = CacheManifest.__init__

    def counting_init(self, cache_dir):
        construction_count["n"] += 1
        real_init(self, cache_dir)

    original_init = CacheManifest.__init__
    CacheManifest.__init__ = counting_init
    try:

        class FakeEntry:
            def __init__(self, tic_id):
                self.tic_id = tic_id
                self.resolved_sector = None  # short-circuits before any manifest.find lookup

        entries = [FakeEntry("TIC1"), FakeEntry("TIC2"), FakeEntry("TIC3")]
        logs: list[str] = []
        qg.run_quality_gap_sweep(
            entries,
            tmp_path,
            store=None,
            log=logs.append,
        )
    finally:
        CacheManifest.__init__ = original_init

    assert construction_count["n"] == 1

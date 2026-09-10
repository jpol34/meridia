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
    time = np.arange(0.0, 20.0, 0.02)  # 0.02-day cadence, 1000 points, 20-day baseline
    quality = np.zeros(len(time), dtype=int)
    # A quality gap surrounding the transit at epoch t0 + period (around t=15.0).
    gap_mask = (time >= 14.95) & (time <= 15.05)
    quality[gap_mask] = 1

    monkeypatch.setattr(
        "meridia.data.quality_gaps.load_raw_quality_lightcurve",
        lambda local_path: (time, quality),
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
    time = np.arange(0.0, 5.0, 0.1)
    quality = np.zeros(len(time), dtype=int)
    monkeypatch.setattr(
        "meridia.data.quality_gaps.load_raw_quality_lightcurve",
        lambda local_path: (time, quality),
    )

    result = run_quality_gap_check_for_star("123456", 7, "unused-local-path")
    assert result.per_case == []
    assert result.gaps.n_cadences_total == len(time)


def test_run_quality_gap_check_for_star_requires_time_clean_and_preprocessing_version_together():
    with pytest.raises(ValueError):
        run_quality_gap_check_for_star("123456", 7, "unused-local-path", seed=42)
    with pytest.raises(ValueError):
        run_quality_gap_check_for_star("123456", 7, "unused-local-path", time_clean=np.arange(5.0))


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

    def fake_check_one_star(tic_id, resolved_sector, manifest, seed, overlap_threshold, log):
        return qg.StarQualityGapCheck(
            tic_id=tic_id,
            resolved_sector=resolved_sector,
            cache_dir="fake",
            local_path="fake.fits",
            result=qg.QualityGapCheckResult(
                tic_id=tic_id,
                resolved_sector=resolved_sector,
                gaps=fake_gaps,
                per_case=[],
                seed=seed,
                preprocessing_version="1.0.0",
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
            seed=42,
            overlap_threshold_transit_durations=2.0,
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


def test_run_quality_gap_check_for_star_uses_cleaned_time_window_not_raw(monkeypatch):
    """[Finding 4, MEDIUM-HIGH] Regression: the epoch-enumeration observation window must use
    `time_clean`'s bounds (what `sample_base_params`/the real detector actually observe), not
    `time_raw`'s wider bounds. A transit epoch placed inside `time_raw`'s margin but OUTSIDE
    `time_clean`'s range must NOT be counted as observed -- the old buggy `time_raw`-based window
    would have counted it."""
    time_raw = np.arange(0.0, 50.0, 0.02)
    quality_raw = np.zeros(len(time_raw), dtype=int)
    time_clean = time_raw[(time_raw >= 10.0) & (time_raw <= 40.0)]

    monkeypatch.setattr(
        "meridia.data.quality_gaps.load_raw_quality_lightcurve",
        lambda local_path: (time_raw, quality_raw),
    )

    fixed_params = InjectionParams(
        period_days=1000.0,  # large enough that only t0 itself falls in any plausible window
        rp_rs=0.1,
        t0_btjd=2.0,  # inside time_raw's [0, 50) range but OUTSIDE time_clean's [10, 40]
        inclination_deg=89.0,
        a_rs=10.0,
        ecc=0.0,
        w_deg=90.0,
        seed=42,
    )
    monkeypatch.setattr(
        "meridia.data.quality_gaps.sample_base_params",
        lambda tic_id, time_clean_arg, seed: fixed_params,
    )

    result = run_quality_gap_check_for_star(
        "123456",
        7,
        "unused-local-path",
        seed=42,
        time_clean=time_clean,
        preprocessing_version="1.0.0",
    )

    # FIXED: t0=2.0 is outside time_clean's real observation window -- must not be observed.
    for case_result in result.per_case:
        assert case_result.n_transits_observed == 0
        assert case_result.fraction_transits_affected is None


def test_check_one_star_resolved_sector_none_gives_distinct_message(tmp_path):
    """[Finding 6, LOW-MEDIUM] `resolved_sector=None` is a real, different condition from "cache
    entry genuinely missing" (`DatasetStarEntry.resolved_sector` is legitimately `int | None`) --
    must produce a message that says so, not one blaming a missing prewarm run."""
    from meridia.data import quality_gaps as qg
    from meridia.data.cache import CacheManifest

    manifest = CacheManifest(tmp_path)
    logs: list[str] = []
    result = qg._check_one_star("TIC1", None, manifest, 42, 2.0, logs.append)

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
    result = qg._check_one_star("TIC1", 5, manifest, 42, 2.0, logs.append)

    assert result is None
    assert len(logs) == 1
    assert "no cache entry found" in logs[0]
    assert "resolved_sector is None" not in logs[0]


def test_run_quality_gap_check_for_star_dispatches_on_casekind_not_rp_rs_none(monkeypatch):
    """[Finding 7, LOW-MEDIUM] Regression for the anti-pattern `benchmark.py`'s `CaseKind` enum
    was introduced to eliminate: dispatch must check `case.kind is CaseKind.INJECTED`, not
    `case.rp_rs is None`. A case with `kind=CONTROL` but a non-None `rp_rs` (the exact shape the
    old bug depended on) must be skipped by the fixed kind-based dispatch -- the OLD
    `rp_rs is None` check would have treated it as injected (rp_rs is not None) and produced a
    per_case entry for it."""
    from meridia.evaluation.benchmark import BenchmarkCase, CaseKind

    time = np.arange(0.0, 5.0, 0.1)
    quality = np.zeros(len(time), dtype=int)
    monkeypatch.setattr(
        "meridia.data.quality_gaps.load_raw_quality_lightcurve",
        lambda local_path: (time, quality),
    )
    bogus_control_with_rp_rs = BenchmarkCase(
        label="bogus_control", rp_rs=0.05, kind=CaseKind.CONTROL
    )
    monkeypatch.setattr("meridia.data.quality_gaps.DEFAULT_CASES", (bogus_control_with_rp_rs,))

    fixed_params = InjectionParams(
        period_days=1.0,
        rp_rs=0.1,
        t0_btjd=0.1,
        inclination_deg=89.0,
        a_rs=10.0,
        ecc=0.0,
        w_deg=90.0,
        seed=42,
    )
    monkeypatch.setattr(
        "meridia.data.quality_gaps.sample_base_params",
        lambda tic_id, time_clean, seed: fixed_params,
    )

    result = run_quality_gap_check_for_star(
        "123456", 7, "unused-local-path", seed=42, time_clean=time, preprocessing_version="1.0.0"
    )

    # FIXED (kind-based): must never process a non-INJECTED case, regardless of its rp_rs value.
    assert result.per_case == []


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
            seed=42,
            overlap_threshold_transit_durations=2.0,
            store=None,
            log=logs.append,
        )
    finally:
        CacheManifest.__init__ = original_init

    assert construction_count["n"] == 1

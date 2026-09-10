from __future__ import annotations

import threading
from concurrent.futures import Future
from datetime import UTC, datetime

import numpy as np
import pytest

from meridia.data.dataset_manifest import DatasetManifest, DatasetStarEntry
from meridia.data.splits import SplitName, SplitRatios
from meridia.detectors.base import Candidate, DetectionResult
from meridia.evaluation.benchmark import DEFAULT_CASES
from meridia.evaluation.controls import control_realization_seeds, real_far_realization_seeds
from meridia.evolution import funnel as fn_module
from meridia.evolution.fitness import real_far_rate
from meridia.evolution.funnel import (
    FunnelConfig,
    _PreparedStarCache,
    real_far_stars,
    run_funnel,
)
from meridia.evolution.property_checks import PropertyCheckConfig
from meridia.injection.inject import InjectionParams
from meridia.preprocessing.clean import CleaningReport
from meridia.sandbox.runner import SandboxResult

_VALID_CANDIDATE_SOURCE = """
from meridia.detectors.base import Candidate, DetectionResult

class MyDetector:
    name = "test"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        return DetectionResult(
            detector_name=self.name, detector_version=self.version,
            candidates=[], runtime_seconds=0.0, metadata={},
        )

DETECTOR = MyDetector()
"""

_INVALID_CANDIDATE_SOURCE = "import os\nDETECTOR = None\n"

_FIXED_PERIOD = 3.5


def _manifest(dev_ids, validation_ids, holdout_ids=()):
    entries = []
    for tic in dev_ids:
        entries.append(
            DatasetStarEntry(
                tic_id=tic, sector=1, resolved_sector=1, split=SplitName.DEV, status="ok"
            )
        )
    for tic in validation_ids:
        entries.append(
            DatasetStarEntry(
                tic_id=tic, sector=1, resolved_sector=1, split=SplitName.VALIDATION, status="ok"
            )
        )
    for tic in holdout_ids:
        entries.append(
            DatasetStarEntry(
                tic_id=tic, sector=1, resolved_sector=1, split=SplitName.HOLDOUT, status="ok"
            )
        )
    return DatasetManifest(
        dataset_name="test",
        config_path="configs/test.yaml",
        seed=1,
        split_ratios=SplitRatios(),
        created_at=datetime.now(UTC),
        entries=entries,
    )


def _patch_data_layer(monkeypatch, make_synthetic_light_curve, call_log=None):
    def fake_download(tic_id, cache_dir, sector=None):
        if call_log is not None:
            call_log.append(tic_id)
        return tic_id, None

    def fake_clean(lc_tic_id, sigma=5.0):
        time, flux, flux_err = make_synthetic_light_curve(
            offset_days=0.0, noise_seed=hash(lc_tic_id) % 1000
        )
        return (
            time,
            flux,
            flux_err,
            CleaningReport(
                version="1.0.0",
                n_points_in=len(time),
                n_points_out=len(time),
                n_nan_removed=0,
                n_sigma_clipped=0,
                normalization="median",
            ),
        )

    def fake_sample_base_params(tic_id, time, seed):
        return InjectionParams(
            period_days=_FIXED_PERIOD,
            rp_rs=0.1,
            t0_btjd=float(time[0]) + 0.5,
            inclination_deg=89.0,
            a_rs=10.0,
            seed=seed,
        )

    monkeypatch.setattr(fn_module, "download_light_curve", fake_download)
    monkeypatch.setattr(fn_module, "clean_light_curve", fake_clean)
    monkeypatch.setattr(fn_module, "sample_base_params", fake_sample_base_params)


def _fake_sandbox_always_correct(source, time, flux, flux_err, timeout_seconds, **kwargs):
    candidate = Candidate(
        period_days=_FIXED_PERIOD,
        epoch_btjd=0.0,
        duration_days=0.1,
        depth_ppm=100.0,
        score=1.0,
        rank=1,
    )
    result = DetectionResult(
        detector_name="fake",
        detector_version="0.1",
        candidates=[candidate],
        runtime_seconds=0.0,
        metadata={},
    )
    return SandboxResult(result, None, False, False, 0.01)


def _fake_sandbox_always_wrong(source, time, flux, flux_err, timeout_seconds, **kwargs):
    candidate = Candidate(
        period_days=_FIXED_PERIOD * 7,
        epoch_btjd=0.0,
        duration_days=0.1,
        depth_ppm=100.0,
        score=1.0,
        rank=1,
    )
    result = DetectionResult(
        detector_name="fake",
        detector_version="0.1",
        candidates=[candidate],
        runtime_seconds=0.0,
        metadata={},
    )
    return SandboxResult(result, None, False, False, 0.01)


def _fake_sandbox_crash(source, time, flux, flux_err, timeout_seconds, **kwargs):
    return SandboxResult(None, "boom", False, False, 0.01)


class _FakeDeadWorkerPool:
    """Mimics CandidateWorkerPool's dead-worker/timeout resolution (sandbox/pool.py's
    _handle_dead_worker and _monitor_loop): resolves with case_flux_result=None, paired with a
    SandboxResult carrying an error. This is the real trigger for a live-run crash --
    `AttributeError: 'NoneType' object has no attribute 'true_period_days'` -- in _run_stage's
    consumer loop before it accounted for this case; `_InlineSandboxPool` (the default,
    thread-based fallback every other test here exercises) never produces this combination, so it
    can only be reproduced with a fake pool shaped like the real subprocess pool's contract."""

    def submit(self, item, prepare_fn, timeout_seconds, *, timeout_resolver=None):
        entry, case, sd = item
        future = Future()
        future.set_result(
            (
                entry,
                case,
                sd,
                None,
                SandboxResult(
                    None, "sandbox worker died (timed out or crashed)", True, False, 0.01
                ),
            )
        )
        return future

    def cancel_pending(self) -> None:
        pass


def test_stage_survives_dead_worker_with_no_case_flux_result(
    monkeypatch, make_synthetic_light_curve
):
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    manifest = _manifest(["d1"], [])
    star_cache = _PreparedStarCache()

    outcome = fn_module._run_stage(
        _VALID_CANDIDATE_SOURCE,
        manifest.stars_in_split(SplitName.DEV),
        ".",
        1,
        FunnelConfig(),
        300.0,
        star_cache,
        _FakeDeadWorkerPool(),
        crash_tolerant=True,
        stage_name="stage2",
    )

    # A single dev star means 1/1 items crash -- exceeds max_crash_fraction, so the stage is
    # reported as crashed. The point of this test is that reaching this return at all (rather than
    # an unhandled AttributeError) proves the None case_flux_result is now handled.
    assert outcome.crashed is True
    assert "crash rate" in outcome.crash_error
    assert outcome.rows == []


def test_stage0_rejects_invalid_static_source():
    result = run_funnel(
        _INVALID_CANDIDATE_SOURCE, _manifest(["d1"], ["v1"]), ".", 1, FunnelConfig(), 300.0, None
    )
    assert result.stage_reached == "stage0"
    assert result.passed is False
    assert result.static_violations


def test_stage1_crash_rejects_candidate(monkeypatch, make_synthetic_light_curve):
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _fake_sandbox_crash)

    manifest = _manifest(["d1", "d2", "d3", "d4"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE, manifest, ".", 1, FunnelConfig(stage1_n_dev_stars=2), 300.0, None
    )

    assert result.stage_reached == "stage1"
    assert result.passed is False


def _make_indexed_crash_sandbox(crash_indices: set):
    """A fake run_candidate_in_sandbox that crashes on exactly len(crash_indices) calls out of
    however many happen within a stage, and succeeds otherwise. Since _run_stage now dispatches a
    stage's star/case evaluations concurrently (see max_concurrent_evaluations_per_candidate),
    which specific call lands on which counter value is no longer deterministic -- but stage
    boundaries stay strictly sequential (one stage's _run_stage call fully completes before the
    next starts), so the *total* crash count within a given stage's index range is still exactly
    what the caller asked for. Tests here only assert on aggregate crash count/ratio outcomes, not
    on which specific star/case crashed, so index-set membership remains a valid way to control
    "how many crash in this stage" -- it just requires the counter itself to be thread-safe, which
    it wasn't before concurrency made that a real race."""
    counter = {"i": 0}
    lock = threading.Lock()

    def _fake(source, time, flux, flux_err, timeout_seconds, **kwargs):
        with lock:
            i = counter["i"]
            counter["i"] += 1
        if i in crash_indices:
            return SandboxResult(None, "boom", False, False, 0.01)
        candidate = Candidate(
            period_days=_FIXED_PERIOD,
            epoch_btjd=0.0,
            duration_days=0.1,
            depth_ppm=100.0,
            score=1.0,
            rank=1,
        )
        result = DetectionResult(
            detector_name="fake",
            detector_version="0.1",
            candidates=[candidate],
            runtime_seconds=0.0,
            metadata={},
        )
        return SandboxResult(result, None, False, False, 0.01)

    return _fake


def _make_indexed_crash_sandbox_with_output(crash_indices):
    """Same as `_make_indexed_crash_sandbox` but each crashing call returns distinguishable
    stdout/stderr (tagged with its own call index) so tests can assert exactly WHICH crashing
    invocation's output survived into `CandidateFunnelResult.error_stdout`/`error_stderr`."""
    counter = {"i": 0}
    lock = threading.Lock()

    def _fake(source, time, flux, flux_err, timeout_seconds, **kwargs):
        with lock:
            i = counter["i"]
            counter["i"] += 1
        if i in crash_indices:
            return SandboxResult(
                None, "boom", False, False, 0.01, stdout=f"stdout-{i}", stderr=f"stderr-{i}"
            )
        candidate = Candidate(
            period_days=_FIXED_PERIOD,
            epoch_btjd=0.0,
            duration_days=0.1,
            depth_ppm=100.0,
            score=1.0,
            rank=1,
        )
        result = DetectionResult(
            detector_name="fake",
            detector_version="0.1",
            candidates=[candidate],
            runtime_seconds=0.0,
            metadata={},
        )
        return SandboxResult(result, None, False, False, 0.01)

    return _fake


def test_stage1_intolerant_crash_captures_first_crash_output(
    monkeypatch, make_synthetic_light_curve
):
    """Stage1 has zero crash tolerance and aborts on the FIRST crash it sees (`intolerant_crash_
    error` in funnel.py) -- captured stdout/stderr must come from that same first-crashing
    invocation, not a later one, even when multiple crashes are seeded."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(
        fn_module, "run_candidate_in_sandbox", _make_indexed_crash_sandbox_with_output({1, 4})
    )

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE, manifest, ".", 1, FunnelConfig(), 300.0, champion_recall_score=None
    )

    assert result.stage_reached == "stage1"
    assert result.passed is False
    assert result.error_stdout == "stdout-1"
    assert result.error_stderr == "stderr-1"


def test_stage2_crash_tolerant_captures_last_crash_output(monkeypatch, make_synthetic_light_curve):
    """Stage2/3 are crash-tolerant (`last_crash_error` in funnel.py, overwritten on every crash) --
    when the crash rate still triggers rejection, captured stdout/stderr must come from the LAST
    crashing invocation seen (batch-order-last), not the first."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(
        fn_module,
        "run_candidate_in_sandbox",
        _make_indexed_crash_sandbox_with_output({4, 5, 6, 7, 8, 9, 10}),
    )

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=1),
        300.0,
        champion_recall_score=None,
    )

    assert result.stage_reached == "stage2"
    assert result.passed is False
    assert result.error_stdout == "stdout-10"
    assert result.error_stderr == "stderr-10"


def test_stage2_tolerates_crash_rate_below_max_crash_fraction(
    monkeypatch, make_synthetic_light_curve
):
    """Regression test for the crash-tolerance fix: a single star/case crash out of 12 stage2
    evaluations (well under the default 0.5 max_crash_fraction) should NOT reject the whole
    candidate -- unlike stage1, which has zero tolerance."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    # With skip_control_before_stage3 (default True), stage1/stage2 run 3 cases (easy/moderate/
    # weak), single-seed: index 0-2 = stage1 (1 dev star x 3 cases, must be crash-free); index 4 =
    # one stage2 crash out of 9 (indices 3-11, 3 dev stars x 3 cases). Stage3 (indices 12+, 2
    # validation stars x 4 cases x default stage3_injection_seeds=2 = 16 evals) is crash-free.
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _make_indexed_crash_sandbox({4}))

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=1),
        300.0,
        champion_recall_score=None,
    )

    assert result.stage_reached == "stage3"
    assert result.passed is True


def test_stage2_rejects_when_crash_rate_exceeds_max_crash_fraction(
    monkeypatch, make_synthetic_light_curve
):
    """7 of 9 stage2 evaluations crashing (rate ~0.78, with skip_control_before_stage3's reduced
    3-case battery) exceeds the default 0.5 max_crash_fraction -- the candidate should still be
    rejected as too unstable, not scored on the 2 evaluations that happened to succeed."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(
        fn_module, "run_candidate_in_sandbox", _make_indexed_crash_sandbox({4, 5, 6, 7, 8, 9, 10})
    )

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=1),
        300.0,
        champion_recall_score=None,
    )

    assert result.stage_reached == "stage2"
    assert result.passed is False
    assert "crash rate" in result.error


def test_max_crash_fraction_is_a_tunable_dial(monkeypatch, make_synthetic_light_curve):
    """The same 7/9 (~0.78) crash rate that gets rejected at the default 0.5 threshold should
    be tolerated when max_crash_fraction is raised past it -- confirms this is a real config
    dial, not just a hardcoded policy with a config-shaped wrapper."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(
        fn_module, "run_candidate_in_sandbox", _make_indexed_crash_sandbox({4, 5, 6, 7, 8, 9, 10})
    )

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=1, max_crash_fraction=0.9),
        300.0,
        champion_recall_score=None,
    )

    assert result.stage_reached == "stage3"
    assert result.passed is True


def _counting_sandbox_always_correct():
    count = {"n": 0}

    def _fake(source, time, flux, flux_err, timeout_seconds, **kwargs):
        count["n"] += 1
        return _fake_sandbox_always_correct(source, time, flux, flux_err, timeout_seconds)

    return _fake, count


def test_skip_control_before_stage3_reduces_eval_count_but_keeps_easy(
    monkeypatch, make_synthetic_light_curve
):
    """With the default dial on: stage1 (2 stars) + stage2 (3 dev stars) each run only 3 cases
    (easy/moderate/weak, dropping control), single-seed; stage3 (2 validation stars) runs the 3
    injected cases x default stage3_injection_seeds=2 plus the control case x default
    stage3_control_seeds=8 realizations, PLUS Phase 5.5-F's real_far sub-pass over the DEV stars
    (real_far_n_stars=20 exceeds this manifest's 3 dev stars, so all 3 are drawn) x 2
    realizations -- total evals = 2*3 + 3*3 + 2*(3*2 + 8) + 3*2 = 49. 'easy'
    (which feeds monotonicity_warning) must still show up in stage2's recall_by_case."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    fake, count = _counting_sandbox_always_correct()
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", fake)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2),
        300.0,
        champion_recall_score=0.5,
    )

    assert count["n"] == 49
    stage2_cases = {row["case"] for row in result.recall_by_case["stage2"]}
    assert "easy" in stage2_cases


def test_skip_control_before_stage3_dial_off_preserves_full_battery(
    monkeypatch, make_synthetic_light_curve
):
    """skip_control_before_stage3=False should run the full 4-case battery at every stage:
    stage1/stage2 controls are single-realization (control realizations are a stage3-only dial),
    so 2*4 + 3*4 + 2*(3*2 + 8) = 48 evals, plus real_far's 3*2 = 54 -- confirms this is a real,
    reversible dial independent of the seed-count dials."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    fake, count = _counting_sandbox_always_correct()
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", fake)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2, skip_control_before_stage3=False),
        300.0,
        champion_recall_score=0.5,
    )

    assert count["n"] == 54


def test_stage2_promotion_passes_above_threshold(monkeypatch, make_synthetic_light_curve):
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _fake_sandbox_always_correct)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2),
        300.0,
        champion_recall_score=0.5,
    )

    assert result.stage_reached == "stage3"
    assert result.passed is True
    assert result.recall_score == pytest.approx(1.0)


def test_stage2_promotion_rejects_below_threshold(monkeypatch, make_synthetic_light_curve):
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _fake_sandbox_always_wrong)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2),
        300.0,
        champion_recall_score=0.5,
    )

    assert result.stage_reached == "stage2"
    assert result.passed is False
    assert result.recall_score == pytest.approx(0.0)


# --- 5.5-A: detector metadata threaded into row dicts -----------------------------------------


def _fake_sandbox_with_fallback_metadata(source, time, flux, flux_err, timeout_seconds, **kwargs):
    candidate = Candidate(
        period_days=_FIXED_PERIOD,
        epoch_btjd=0.0,
        duration_days=0.1,
        depth_ppm=100.0,
        score=1.0,
        rank=1,
    )
    result = DetectionResult(
        detector_name="fake",
        detector_version="0.1",
        candidates=[candidate],
        runtime_seconds=0.0,
        metadata={"fallback": True, "reason": "grid_defaults"},
    )
    return SandboxResult(result, None, False, False, 0.01)


def test_stage3_rows_carry_detector_metadata(monkeypatch, make_synthetic_light_curve):
    """Regression test for docs/ROADMAP.md 5.5-A: `DetectionResult.metadata` was correctly
    transported across the sandbox boundary but silently dropped when `_run_stage` built its row
    dicts -- this asserts it now reaches `CandidateFunnelResult.stage3_raw_rows`."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _fake_sandbox_with_fallback_metadata)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2),
        300.0,
        champion_recall_score=0.5,
    )

    assert result.stage_reached == "stage3"
    assert result.stage3_raw_rows
    assert any(
        row.get("metadata") == {"fallback": True, "reason": "grid_defaults"}
        for row in result.stage3_raw_rows
    )


def test_candidate_runtime_budget_exceeded_stops_advancing(monkeypatch, make_synthetic_light_curve):
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)

    def slow_sandbox(source, time, flux, flux_err, timeout_seconds, **kwargs):
        candidate = Candidate(
            period_days=_FIXED_PERIOD,
            epoch_btjd=0.0,
            duration_days=0.1,
            depth_ppm=100.0,
            score=1.0,
            rank=1,
        )
        result = DetectionResult(
            detector_name="fake",
            detector_version="0.1",
            candidates=[candidate],
            runtime_seconds=0.0,
            metadata={},
        )
        return SandboxResult(result, None, False, False, elapsed_seconds=1000.0)

    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", slow_sandbox)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2),
        max_candidate_runtime_seconds=10.0,
        champion_recall_score=None,
    )

    assert result.runtime_exceeded is True
    assert result.passed is False


def test_holdout_split_never_touched(monkeypatch, make_synthetic_light_curve):
    call_log = []
    _patch_data_layer(monkeypatch, make_synthetic_light_curve, call_log=call_log)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _fake_sandbox_always_correct)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"], holdout_ids=["h1", "h2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2),
        300.0,
        champion_recall_score=None,
    )

    assert "h1" not in call_log
    assert "h2" not in call_log
    assert result.stage_reached == "stage3"
    assert result.passed is True


def _patch_data_layer_with_prep_counter(monkeypatch, make_synthetic_light_curve):
    """Like _patch_data_layer, but counts clean_light_curve calls per tic_id so cache-hit
    reduction can be asserted directly."""
    prep_calls: dict[str, int] = {}

    def fake_download(tic_id, cache_dir, sector=None):
        return tic_id, None

    def fake_clean(lc_tic_id, sigma=5.0):
        prep_calls[lc_tic_id] = prep_calls.get(lc_tic_id, 0) + 1
        time, flux, flux_err = make_synthetic_light_curve(
            offset_days=0.0, noise_seed=hash(lc_tic_id) % 1000
        )
        return (
            time,
            flux,
            flux_err,
            CleaningReport(
                version="1.0.0",
                n_points_in=len(time),
                n_points_out=len(time),
                n_nan_removed=0,
                n_sigma_clipped=0,
                normalization="median",
            ),
        )

    def fake_sample_base_params(tic_id, time, seed):
        return InjectionParams(
            period_days=_FIXED_PERIOD,
            rp_rs=0.1,
            t0_btjd=float(time[0]) + 0.5,
            inclination_deg=89.0,
            a_rs=10.0,
            seed=seed,
        )

    monkeypatch.setattr(fn_module, "download_light_curve", fake_download)
    monkeypatch.setattr(fn_module, "clean_light_curve", fake_clean)
    monkeypatch.setattr(fn_module, "sample_base_params", fake_sample_base_params)
    return prep_calls


def test_star_cache_reused_across_stage1_and_stage2_within_one_candidate(
    monkeypatch, make_synthetic_light_curve
):
    """Stage1's stars are a strict prefix of stage2's dev-star list -- without caching, those
    overlapping stars get cleaned twice within a single candidate's own funnel run. Confirm each
    star is only prepared once even though it's touched by both stages."""
    prep_calls = _patch_data_layer_with_prep_counter(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _fake_sandbox_always_correct)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2),
        300.0,
        champion_recall_score=0.5,
    )

    # d1 and d2 are in both stage1 (first 2 dev stars) and stage2 (all 3 dev stars) -- each
    # should only be prepared once, not twice. v1/v2 were ALSO 2 each until P3-2 (once per stage3
    # seed, because the cache key included the seed); the seed-independent inner layer is exactly
    # what drops them to 1, so this counter is the direct measure of that change. On the real
    # smoke manifest the same factor is 8 seeds x ~46 validation stars.
    assert prep_calls == {"d1": 1, "d2": 1, "d3": 1, "v1": 1, "v2": 1}


def test_star_cache_reused_across_two_candidates_sharing_one_instance(
    monkeypatch, make_synthetic_light_curve
):
    """A shared star_cache passed to two separate run_funnel calls (simulating two candidates in
    the same generation touching the same stars) should only prepare each star once total, not
    once per candidate."""
    prep_calls = _patch_data_layer_with_prep_counter(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _fake_sandbox_always_correct)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    shared_cache = _PreparedStarCache()

    run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2),
        300.0,
        champion_recall_score=0.5,
        star_cache=shared_cache,
    )
    run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2),
        300.0,
        champion_recall_score=0.5,
        star_cache=shared_cache,
    )

    # Every star prepared exactly once on the first run_funnel call; the second call hits the
    # shared cache entirely, adding nothing. (v1/v2 were 2 each before P3-2 split the seed out of
    # the preparation key -- see the sibling test above.)
    assert prep_calls == {"d1": 1, "d2": 1, "d3": 1, "v1": 1, "v2": 1}


def test_star_cache_get_or_prepare_raises_on_download_timeout(monkeypatch):
    """Regression test: a live `evolve --resume` run was found stuck indefinitely because
    `download_light_curve` hung inside `get_or_prepare`'s lock, permanently occupying a worker
    thread. A timed-out attempt must raise DownloadError (which `_eval_one`'s existing
    `except Exception` already treats as a skippable per-star infra failure) instead of blocking
    forever, and must not leave the lock held for other stars."""
    from meridia.data.download import DownloadError

    cache = _PreparedStarCache()
    cache._PREPARE_TIMEOUT_SECONDS = 0.05

    release = threading.Event()

    def hanging_download(tic_id, cache_dir, sector=None):
        release.wait(timeout=5.0)  # simulates a MAST call that never returns in time
        return tic_id, None

    monkeypatch.setattr(fn_module, "download_light_curve", hanging_download)

    entry = DatasetStarEntry(
        tic_id="stuck-star", sector=1, resolved_sector=1, split=SplitName.VALIDATION, status="ok"
    )
    try:
        with pytest.raises(DownloadError, match="timed out"):
            cache.get_or_prepare(entry, ".", 1)
    finally:
        release.set()  # let the abandoned background thread finish so it doesn't outlive the test


def _star_entry(tic_id: str) -> DatasetStarEntry:
    return DatasetStarEntry(
        tic_id=tic_id, sector=1, resolved_sector=1, split=SplitName.VALIDATION, status="ok"
    )


def test_star_cache_same_key_racers_compute_once(monkeypatch, make_synthetic_light_curve):
    """Two threads first-touching the SAME star concurrently must still result in exactly one
    prepare (the per-key lock serializes them; the loser hits the cached fast path)."""
    _patch_data_layer_with_prep_counter(monkeypatch, make_synthetic_light_curve)
    started = threading.Event()
    proceed = threading.Event()
    calls: list[str] = []

    def blocking_download(tic_id, cache_dir, sector=None):
        calls.append(tic_id)
        started.set()
        proceed.wait(timeout=5.0)
        return tic_id, None

    monkeypatch.setattr(fn_module, "download_light_curve", blocking_download)

    cache = _PreparedStarCache()
    entry = _star_entry("race-star")
    results: list[tuple] = []

    threads = [
        threading.Thread(target=lambda: results.append(cache.get_or_prepare(entry, ".", 1)))
        for _ in range(2)
    ]
    for t in threads:
        t.start()
    assert started.wait(timeout=5.0)  # one racer is inside the (single) compute
    proceed.set()
    for t in threads:
        t.join(timeout=10.0)

    assert len(results) == 2
    assert calls == ["race-star"]  # exactly one prepare despite two racers
    # Since P3-2 the returned 5-tuple is assembled per call from two cache layers, so it is no
    # longer the same tuple OBJECT -- but every element must still be the identical cached object,
    # which is the property that actually matters (one computation, shared result).
    assert all(a is b for a, b in zip(results[0], results[1], strict=True))


def test_star_cache_unrelated_stars_do_not_serialize(monkeypatch, make_synthetic_light_curve):
    """The 500-star readiness property this change adds: star B's first-touch completes while
    star A's download is still in flight. Under the old single global lock this would deadlock
    the test (B could not start until A finished)."""
    _patch_data_layer_with_prep_counter(monkeypatch, make_synthetic_light_curve)
    a_started = threading.Event()
    a_release = threading.Event()

    def download(tic_id, cache_dir, sector=None):
        if tic_id == "star-a":
            a_started.set()
            a_release.wait(timeout=10.0)
        return tic_id, None

    monkeypatch.setattr(fn_module, "download_light_curve", download)

    cache = _PreparedStarCache()
    b_done = threading.Event()

    thread_a = threading.Thread(target=lambda: cache.get_or_prepare(_star_entry("star-a"), ".", 1))
    thread_a.start()
    try:
        assert a_started.wait(timeout=5.0)  # A is mid-download, holding only ITS key lock

        def prepare_b():
            cache.get_or_prepare(_star_entry("star-b"), ".", 1)
            b_done.set()

        thread_b = threading.Thread(target=prepare_b)
        thread_b.start()
        assert b_done.wait(timeout=5.0), "star B serialized behind star A's in-flight download"
        thread_b.join(timeout=5.0)
    finally:
        a_release.set()
        thread_a.join(timeout=5.0)


def test_star_cache_timeout_leaves_key_retryable_and_others_unblocked(monkeypatch):
    """A timed-out star stays uncached (retryable) and does not block other stars -- the hang's
    blast radius is confined to its own key."""
    from meridia.data.download import DownloadError

    cache = _PreparedStarCache()
    cache._PREPARE_TIMEOUT_SECONDS = 0.05

    hang_release = threading.Event()
    hang_mode = threading.Event()
    hang_mode.set()

    def download(tic_id, cache_dir, sector=None):
        if tic_id == "hung-star" and hang_mode.is_set():
            hang_release.wait(timeout=10.0)
        raise RuntimeError("prepared far enough for this test")

    monkeypatch.setattr(fn_module, "download_light_curve", download)

    try:
        with pytest.raises(DownloadError, match="timed out"):
            cache.get_or_prepare(_star_entry("hung-star"), ".", 1)

        # Another star proceeds immediately (its own key lock, its own compute).
        with pytest.raises(RuntimeError, match="far enough"):
            cache.get_or_prepare(_star_entry("healthy-star"), ".", 1)

        # The hung key itself is retryable: nothing cached, next attempt runs the compute again
        # (now un-hung, so its ordinary error surfaces instead of a timeout).
        hang_mode.clear()
        with pytest.raises(RuntimeError, match="far enough"):
            cache.get_or_prepare(_star_entry("hung-star"), ".", 1)
    finally:
        hang_release.set()


def test_star_cache_shared_arrays_survive_a_full_seed_sweep_bitwise(
    monkeypatch, make_synthetic_light_curve
):
    """P3-2's required aliasing regression test.

    Splitting the cache means every seed of a star now receives the SAME `time`/`flux`/`flux_err`
    array objects instead of its own copies. That is only safe because every consumer on this path
    is non-mutating (`inject_transit` returns a new array; `scramble_control_flux` returns a
    `.copy()` or a fresh `np.concatenate`). Audit findings rot; this test does not.

    Sweep all 8 stage3 seeds through both `get_or_prepare` and `get_or_prepare_case_flux` -- the
    injected and control paths both -- and assert the cached arrays are bitwise unchanged
    afterwards. A consumer that ever starts mutating in place fails HERE, rather than by silently
    corrupting every subsequent seed's inputs in a live gate arm."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)

    cache = _PreparedStarCache()
    entry = _star_entry("alias-star")
    seed = 42
    control_seeds = tuple(seed + 500_000 * i for i in range(8))

    time_arr, flux_arr, flux_err, _params, _noise = cache.get_or_prepare(entry, ".", seed)
    time_before = time_arr.copy()
    flux_before = flux_arr.copy()
    flux_err_before = flux_err.copy()

    injected_case = next(c for c in DEFAULT_CASES if c.rp_rs is not None)
    control_case = next(c for c in DEFAULT_CASES if c.rp_rs is None)

    for sd in control_seeds:
        for case in (injected_case, control_case):
            cache.get_or_prepare_case_flux(entry, case, sd, seed, ".", control_seeds)
        # Injection seeds use the stage3 stride, not the control one -- sweep both so the
        # seed-dependent base_params layer is exercised with more than one key too.
        cache.get_or_prepare(entry, ".", seed + 1000 * (sd % 8))

    # Same objects still handed out (the point of the shared inner layer)...
    t_after, f_after, e_after, _p, _n = cache.get_or_prepare(entry, ".", seed)
    assert t_after is time_arr
    assert f_after is flux_arr
    assert e_after is flux_err

    # ...and bitwise untouched by the whole sweep.
    assert np.array_equal(time_arr, time_before)
    assert np.array_equal(flux_arr, flux_before)
    assert np.array_equal(flux_err, flux_err_before)


def test_star_cache_base_params_still_vary_per_seed(monkeypatch, make_synthetic_light_curve):
    """The other half of the split: sharing the star layer must NOT accidentally share the
    seed-dependent part. Two seeds for one star must still get their own `base_params` (this is
    what makes stage3's realizations distinct), while the arrays stay shared."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)

    cache = _PreparedStarCache()
    entry = _star_entry("seeded-star")

    t1, f1, e1, params_1, n1 = cache.get_or_prepare(entry, ".", 1)
    t2, f2, e2, params_2, n2 = cache.get_or_prepare(entry, ".", 2)

    assert (t1 is t2) and (f1 is f2) and (e1 is e2) and n1 == n2
    assert params_1.seed == 1
    assert params_2.seed == 2
    assert params_1 is not params_2


def test_concurrent_evaluations_produce_no_lost_or_duplicated_rows(
    monkeypatch, make_synthetic_light_curve
):
    """With max_concurrent_evaluations > 1, star/case evals within a stage dispatch in batches via
    a thread pool instead of one at a time. Confirm the total row count and per-case counts end up
    identical to the fully-sequential (max_concurrent_evaluations=1) result -- concurrency must not
    lose or duplicate any evaluation."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _fake_sandbox_always_correct)

    manifest = _manifest(["d1", "d2", "d3", "d4", "d5"], ["v1", "v2", "v3"])

    sequential = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2),
        300.0,
        champion_recall_score=0.5,
        max_concurrent_evaluations=1,
    )
    concurrent = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2),
        300.0,
        champion_recall_score=0.5,
        max_concurrent_evaluations=4,
    )

    assert concurrent.stage_reached == sequential.stage_reached == "stage3"
    assert concurrent.passed is True
    for stage in ("stage2", "stage3"):
        seq_cases = sorted(row["case"] for row in sequential.recall_by_case[stage])
        conc_cases = sorted(row["case"] for row in concurrent.recall_by_case[stage])
        assert conc_cases == seq_cases


def test_concurrent_evaluations_crash_rate_still_computed_correctly(
    monkeypatch, make_synthetic_light_curve
):
    """The same 7/9 (~0.78) crash-rate-exceeds-threshold scenario as
    test_stage2_rejects_when_crash_rate_exceeds_max_crash_fraction, but dispatched concurrently --
    the crash count/ratio must come out identical regardless of batching, since stage boundaries
    stay sequential and the fake's counter is now thread-safe."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(
        fn_module, "run_candidate_in_sandbox", _make_indexed_crash_sandbox({4, 5, 6, 7, 8, 9, 10})
    )

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=1),
        300.0,
        champion_recall_score=None,
        max_concurrent_evaluations=3,
    )

    assert result.stage_reached == "stage2"
    assert result.passed is False
    assert "crash rate" in result.error


def test_concurrent_evaluations_runtime_budget_still_bounded(
    monkeypatch, make_synthetic_light_curve
):
    """Runtime-budget overshoot under concurrency is bounded by (batch_size - 1) evals' worth of
    elapsed time, not unbounded -- with a slow-but-finite per-eval cost and a tight budget, the
    candidate must still stop with runtime_exceeded, not run to completion."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)

    def slow_sandbox(source, time, flux, flux_err, timeout_seconds, **kwargs):
        candidate = Candidate(
            period_days=_FIXED_PERIOD,
            epoch_btjd=0.0,
            duration_days=0.1,
            depth_ppm=100.0,
            score=1.0,
            rank=1,
        )
        result = DetectionResult(
            detector_name="fake",
            detector_version="0.1",
            candidates=[candidate],
            runtime_seconds=0.0,
            metadata={},
        )
        return SandboxResult(result, None, False, False, elapsed_seconds=50.0)

    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", slow_sandbox)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2),
        max_candidate_runtime_seconds=120.0,
        champion_recall_score=None,
        max_concurrent_evaluations=3,
    )

    assert result.runtime_exceeded is True
    assert result.passed is False


def test_stage3_injection_seeds_dial_controls_eval_count(monkeypatch, make_synthetic_light_curve):
    """stage3_injection_seeds is a real, tunable dial -- 1 vs 3 seeds should scale stage3's
    injected-case eval count linearly (2 validation stars x 3 injected cases x seeds, plus the
    control realizations at their own fixed dial of 8), with stage1/stage2 unaffected. The
    real_far sub-pass (3 dev stars x 2 realizations = 6) is a FIXED addend under both settings --
    it is deliberately independent of the injection-seed dial."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    fake, count = _counting_sandbox_always_correct()
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", fake)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2, stage3_injection_seeds=1),
        300.0,
        champion_recall_score=0.5,
    )
    assert count["n"] == 6 + 9 + 22 + 6  # stage1 + stage2 + stage3(2*(3*1 + 8)) + real_far(3*2)

    fake3, count3 = _counting_sandbox_always_correct()
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", fake3)
    run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2, stage3_injection_seeds=3),
        300.0,
        champion_recall_score=0.5,
    )
    assert count3["n"] == 6 + 9 + 34 + 6  # stage1 + stage2 + stage3(2*(3*3 + 8)) + real_far(3*2)


def test_stage3_rows_carry_tic_id_and_seed_identity(monkeypatch, make_synthetic_light_curve):
    """Stage3 rows (and stage3_raw_rows) must carry tic_id/seed per row so
    statistics.py::paired_bootstrap_delta can pair candidate results against the champion's by
    (tic_id, seed, case) identity."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _fake_sandbox_always_correct)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2, stage3_injection_seeds=2),
        300.0,
        champion_recall_score=0.5,
    )

    assert result.stage3_raw_rows is not None
    # Allowlist, not `!= "control"` -- real_far rows are also non-control (Phase 5.5-F).
    injected_keys = {
        (row["tic_id"], row["seed"])
        for row in result.stage3_raw_rows
        if row["case"] in ("easy", "moderate", "weak")
    }
    assert injected_keys == {("v1", 1), ("v1", 1001), ("v2", 1), ("v2", 1001)}
    # Control rows carry their own realization seeds (identity first, then scrambled variants).
    control_seeds_seen = {row["seed"] for row in result.stage3_raw_rows if row["case"] == "control"}
    assert control_seeds_seen == {1 + 500_000 * i for i in range(8)}
    # real_far rows come from the DEV stars (NOT v1/v2) and carry the two 900_000-strided
    # realization seeds -- distinct, so the (tic_id, case_label, seed) resume key can tell the
    # "inverted" and "inverted_scrambled" realizations apart under one case label.
    real_far_rows = [row for row in result.stage3_raw_rows if row["case"] == "real_far"]
    assert {row["tic_id"] for row in real_far_rows} == {"d1", "d2", "d3"}
    assert {row["seed"] for row in real_far_rows} == {1 + 900_000, 1 + 1_800_000}
    assert len(real_far_rows) == 6
    # No collision with the control stride, and none with the injection seeds.
    assert not {row["seed"] for row in real_far_rows} & control_seeds_seen


def test_stage3_rows_carry_geometry_and_star_noise_fields(monkeypatch, make_synthetic_light_curve):
    """Phase 2.4 (B3 prerequisite): stage3_raw_rows must carry inclination_deg/a_rs/duration_days
    (already computed by CaseFluxResult, previously discarded before this PR -- see
    docs/phase2_plan.md's corrected B3 gap analysis) and star_noise_ppm (genuinely new) for every
    row -- non-control rows get real injected-geometry values, control rows get star_noise_ppm
    but None geometry (no injection -> no orbit)."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _fake_sandbox_always_correct)

    manifest = _manifest(["d1", "d2"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2, stage3_injection_seeds=2),
        300.0,
        champion_recall_score=0.5,
    )
    assert result.stage3_raw_rows is not None

    injected_rows = [
        row for row in result.stage3_raw_rows if row["case"] in ("easy", "moderate", "weak")
    ]
    control_rows = [row for row in result.stage3_raw_rows if row["case"] == "control"]
    assert injected_rows and control_rows

    for row in injected_rows:
        assert row["inclination_deg"] == pytest.approx(89.0)
        assert row["a_rs"] == pytest.approx(10.0)
        assert row["duration_days"] is not None and row["duration_days"] > 0
        assert row["star_noise_ppm"] is not None and row["star_noise_ppm"] >= 0

    for row in control_rows:
        assert row["inclination_deg"] is None
        assert row["a_rs"] is None
        assert row["duration_days"] is None
        # star_noise_ppm IS populated for control rows -- it's a property of the star, not of
        # whether a transit was injected.
        assert row["star_noise_ppm"] is not None and row["star_noise_ppm"] >= 0


def test_estimate_star_noise_ppm_basic_properties():
    import numpy as np

    from meridia.evolution.funnel import _estimate_star_noise_ppm

    rng = np.random.default_rng(0)
    quiet_flux = 1.0 + rng.normal(0, 0.0001, size=2000)
    noisy_flux = 1.0 + rng.normal(0, 0.001, size=2000)

    quiet_ppm = _estimate_star_noise_ppm(quiet_flux)
    noisy_ppm = _estimate_star_noise_ppm(noisy_flux)
    assert quiet_ppm is not None and noisy_ppm is not None
    assert noisy_ppm > quiet_ppm  # noisier flux -> larger noise estimate

    assert _estimate_star_noise_ppm(np.array([])) is None
    assert _estimate_star_noise_ppm(np.array([np.nan, np.nan])) is None


def test_stage3_crash_error_is_seed_diagnosable(monkeypatch, make_synthetic_light_curve):
    """A crash on one (star, case, seed) item's error text must include the seed, so two crashes
    on the same star/case differing only by seed stay distinguishable without a manual re-run."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _fake_sandbox_crash)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=1, max_crash_fraction=0.0),
        300.0,
        champion_recall_score=None,
    )

    assert result.stage_reached == "stage1"
    assert "seed" in result.error


def test_run_funnel_signature_has_no_holdout_parameter():
    import inspect

    params = inspect.signature(run_funnel).parameters
    assert not any("holdout" in name.lower() for name in params)


def test_run_funnel_signature_on_evaluation_defaults_to_none():
    import inspect

    params = inspect.signature(run_funnel).parameters
    assert "on_evaluation" in params
    assert params["on_evaluation"].default is None


def test_stage_runtimes_are_per_stage_not_cumulative(monkeypatch, make_synthetic_light_curve):
    """Each stage's persisted runtime must be that stage's own elapsed time, not a running total
    across stages -- stage3's runtime must not include stage1+stage2 time."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _fake_sandbox_always_correct)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2, stage3_injection_seeds=2),
        300.0,
        champion_recall_score=0.5,
    )

    assert result.stage_reached == "stage3"
    assert set(result.stage_runtimes) == {"stage1", "stage2", "stage3", "stage3_real_far"}
    # stage1: 2 stars x 3 cases (control skipped pre-stage3) x 0.01s = 0.06s
    assert result.stage_runtimes["stage1"] == pytest.approx(0.06)
    # stage2: 3 stars x 3 cases x 0.01s = 0.09s
    assert result.stage_runtimes["stage2"] == pytest.approx(0.09)
    # stage3: 2 stars x (3 injected cases x 2 seeds + 8 control realizations) x 0.01s = 0.28s
    # -- NOT stage1+stage2+stage3 summed
    assert result.stage_runtimes["stage3"] == pytest.approx(0.28)
    # Phase 5.5-F: the real_far pass gets its OWN key rather than being folded into "stage3", so
    # stage3's number stays comparable with every run recorded before this feature existed.
    # 3 dev stars x 2 realizations x 0.01s = 0.06s
    assert result.stage_runtimes["stage3_real_far"] == pytest.approx(0.06)


def test_on_evaluation_emits_one_event_per_work_item(monkeypatch, make_synthetic_light_curve):
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _fake_sandbox_always_correct)

    events = []
    manifest = _manifest(["d1", "d2"], ["v1"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=1, stage3_injection_seeds=1, stage3_control_seeds=1),
        300.0,
        champion_recall_score=0.5,
        on_evaluation=events.append,
    )

    assert result.stage_reached == "stage3"
    # stage1: 1 star x 3 cases = 3; stage2: 2 stars x 3 cases = 6;
    # stage3: 1 star x (3 injected cases x 1 seed + 1 control realization) = 4,
    #   plus real_far's 2 dev stars x 2 realizations = 4. Same "stage3" stage name deliberately,
    #   so both passes' rows land in one resume bucket -- see run_funnel's real_far sub-pass.
    assert len(events) == 3 + 6 + 4 + 4
    assert all(e.stage in ("stage1", "stage2", "stage3") for e in events)
    stage_counts = {}
    for e in events:
        stage_counts[e.stage] = stage_counts.get(e.stage, 0) + 1
    assert stage_counts == {"stage1": 3, "stage2": 6, "stage3": 8}
    # every injected-case event under the always-correct fake sandbox recovers exactly
    assert all(e.status == "exact" for e in events if e.case in ("easy", "moderate", "weak"))
    # real_far events carry no ground truth at all, so no recovery status.
    assert all(e.status is None for e in events if e.case == "real_far")
    # injected cases carry the full orbital geometry computed alongside true_period_days;
    # control cases (no injection -> no orbit) leave all three None, same as true_period_days
    for e in events:
        if e.case in ("control", "real_far"):
            assert e.inclination_deg is None
            assert e.a_rs is None
            assert e.duration_days is None
        else:
            assert e.inclination_deg is not None
            assert e.a_rs is not None
            assert e.duration_days is not None


def test_on_evaluation_emits_crashed_status_on_crash_path(monkeypatch, make_synthetic_light_curve):
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _fake_sandbox_crash)

    events = []
    manifest = _manifest(["d1", "d2"], ["v1"])
    run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=1),
        300.0,
        champion_recall_score=None,
        on_evaluation=events.append,
    )

    assert len(events) >= 1
    assert all(e.status == "crashed" for e in events)


def test_on_evaluation_defaults_to_none_and_run_funnel_still_works(
    monkeypatch, make_synthetic_light_curve
):
    """Backward-compatible default -- every existing `run_funnel(...)` call in this test suite
    doesn't pass `on_evaluation` and must keep working unchanged."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _fake_sandbox_always_correct)

    manifest = _manifest(["d1"], ["v1"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=1),
        300.0,
        champion_recall_score=0.5,
    )

    assert result.stage_reached == "stage3"


# --- Per-evaluation idempotent resume (`completed_by_stage`) -----------------------------


def _events_by_stage(events: list) -> dict[str, dict[tuple[str, str, int], dict]]:
    by_stage: dict[str, dict[tuple[str, str, int], dict]] = {}
    for e in events:
        by_stage.setdefault(e.stage, {})[(e.tic_id, e.case, e.seed)] = {
            "tic_id": e.tic_id,
            "case_label": e.case,
            "seed": e.seed,
            "status": e.status,
            "score": e.score,
            "elapsed_seconds": e.elapsed_seconds,
            "injected_rp_rs": e.injected_rp_rs,
            "true_period_days": e.true_period_days,
            "recovered_period_days": e.recovered_period_days,
        }
    return by_stage


def test_run_funnel_resume_skips_sandbox_for_already_completed_stages(
    monkeypatch, make_synthetic_light_curve
):
    """A resumed candidate whose stage1+stage2 are 100% covered by history must not invoke the
    sandbox at all for those stages -- only stage3's fresh work should hit it."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    fake1, count1 = _counting_sandbox_always_correct()
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", fake1)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    config = FunnelConfig(stage1_n_dev_stars=1)
    collected: list = []
    first_result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        config,
        300.0,
        champion_recall_score=None,
        on_evaluation=collected.append,
    )
    assert first_result.passed is True
    assert count1["n"] > 0
    by_stage = _events_by_stage(collected)
    assert set(by_stage) == {"stage1", "stage2", "stage3"}

    fake2, count2 = _counting_sandbox_always_correct()
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", fake2)
    resumed_result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        config,
        300.0,
        champion_recall_score=None,
        completed_by_stage={"stage1": by_stage["stage1"], "stage2": by_stage["stage2"]},
    )

    assert resumed_result.passed is True
    assert resumed_result.recall_score == pytest.approx(first_result.recall_score)
    # Only stage3's work items should have hit the sandbox fresh -- stage1/stage2 fully skipped.
    assert count2["n"] == len(by_stage["stage3"])


def test_resuming_a_fully_completed_stage3_does_not_double_count_rows(
    monkeypatch, make_synthetic_light_curve
):
    """Phase 5.5-F regression. stage3 is TWO `_run_stage` calls (the recall pass and the real_far
    pass) sharing ONE resume bucket, and `_run_stage`'s resume path folds in the WHOLE
    `completed_rows` dict it is handed -- not just the entries matching its own work items. So
    the stage3 history has to be partitioned by case label before either call sees it; handing
    both the same unpartitioned dict replays every completed row TWICE, silently doubling the
    stage so that recall and far_real are computed over duplicated data and the runtime budget is
    charged twice for work done once."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    fake1, _count1 = _counting_sandbox_always_correct()
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", fake1)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    config = FunnelConfig(stage1_n_dev_stars=1)
    collected: list = []
    first = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        config,
        300.0,
        champion_recall_score=None,
        on_evaluation=collected.append,
    )
    assert first.passed is True
    by_stage = _events_by_stage(collected)
    assert first.stage3_raw_rows is not None
    # The history genuinely spans BOTH sub-passes, or this test proves nothing.
    assert {"real_far"} < {key[1] for key in by_stage["stage3"]}

    fake2, count2 = _counting_sandbox_always_correct()
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", fake2)
    resumed = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        config,
        300.0,
        champion_recall_score=None,
        completed_by_stage=by_stage,
    )

    assert resumed.passed is True
    assert resumed.stage3_raw_rows is not None
    # Nothing left to run: every stage was fully covered by history.
    assert count2["n"] == 0
    # The row count must MATCH the original, not double it.
    assert len(resumed.stage3_raw_rows) == len(first.stage3_raw_rows)
    for case in ("weak", "moderate", "control", "real_far"):
        assert len([r for r in resumed.stage3_raw_rows if r["case"] == case]) == len(
            [r for r in first.stage3_raw_rows if r["case"] == case]
        ), case
    # And the derived numbers are unchanged, which is what the duplication would have corrupted.
    assert resumed.recall_score == pytest.approx(first.recall_score)
    assert real_far_rate(resumed.stage3_raw_rows, 0.1) == pytest.approx(
        real_far_rate(first.stage3_raw_rows, 0.1)
    )


def test_run_stage_crash_tolerant_counts_preloaded_crashes_toward_max_crash_fraction(
    monkeypatch, make_synthetic_light_curve
):
    """Preloaded (already-recorded) crashes must count toward `max_crash_fraction` exactly like a
    live crash would -- otherwise a resumed candidate could silently dodge a rejection its crash
    history actually earns."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _fake_sandbox_always_correct)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    # Stage2 work items = 3 dev stars x 3 pre-stage3 cases (easy/moderate/weak), single seed=1.
    # Mark 5 of the 9 as already-crashed -- combined with the 4 remaining fresh (successful) evals
    # that's a 5/9 (~0.556) crash rate, over the default 0.5 max_crash_fraction.
    crashed_keys = [
        ("d1", "easy", 1),
        ("d1", "moderate", 1),
        ("d1", "weak", 1),
        ("d2", "easy", 1),
        ("d2", "moderate", 1),
    ]
    completed_stage2 = {
        key: {
            "tic_id": key[0],
            "case_label": key[1],
            "seed": key[2],
            "status": "crashed",
            "score": None,
            "elapsed_seconds": 1.0,
            "injected_rp_rs": 0.1,
            "true_period_days": _FIXED_PERIOD,
            "recovered_period_days": None,
        }
        for key in crashed_keys
    }

    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=1),
        300.0,
        champion_recall_score=None,
        completed_by_stage={"stage2": completed_stage2},
    )

    assert result.stage_reached == "stage2"
    assert result.passed is False
    assert "crash rate" in result.error


def test_run_funnel_stage1_rejects_immediately_on_a_preloaded_crash_without_sandbox_calls(
    monkeypatch, make_synthetic_light_curve
):
    """Stage1 is `crash_tolerant=False` -- replaying a preloaded crash for it must reject the
    candidate immediately, exactly as a live stage1 crash would, without invoking the sandbox for
    anything (not even other stage1 items, matching the live intolerant-crash fast-abort)."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    fake, count = _counting_sandbox_always_correct()
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", fake)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    # Stage1 (stage1_n_dev_stars=1) work items = d1 x 3 pre-stage3 cases, single seed=1.
    completed_stage1 = {
        ("d1", "easy", 1): {
            "tic_id": "d1",
            "case_label": "easy",
            "seed": 1,
            "status": "crashed",
            "score": None,
            "elapsed_seconds": 1.0,
            "injected_rp_rs": 0.12,
            "true_period_days": _FIXED_PERIOD,
            "recovered_period_days": None,
        },
        ("d1", "moderate", 1): {
            "tic_id": "d1",
            "case_label": "moderate",
            "seed": 1,
            "status": "exact",
            "score": 0.9,
            "elapsed_seconds": 1.0,
            "injected_rp_rs": 0.06,
            "true_period_days": _FIXED_PERIOD,
            "recovered_period_days": _FIXED_PERIOD,
        },
        ("d1", "weak", 1): {
            "tic_id": "d1",
            "case_label": "weak",
            "seed": 1,
            "status": "exact",
            "score": 0.9,
            "elapsed_seconds": 1.0,
            "injected_rp_rs": 0.025,
            "true_period_days": _FIXED_PERIOD,
            "recovered_period_days": _FIXED_PERIOD,
        },
    }

    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=1),
        300.0,
        champion_recall_score=None,
        completed_by_stage={"stage1": completed_stage1},
    )

    assert result.stage_reached == "stage1"
    assert result.passed is False
    assert count["n"] == 0


# --- Phase 1.1: "crashed" row marker (docs/phase1_plan_draft.md section 1.1, review A.7) --------


def test_crash_tolerant_live_path_marks_row_crashed(monkeypatch, make_synthetic_light_curve):
    """An in-worker sandbox exception (case_flux prep succeeded, the sandbox call itself raised)
    appends a row carrying `"crashed": True` -- the marker `evolution/fitness.py::classify_miss`
    reads to distinguish an in-worker crash from a genuine "no candidate returned" outcome."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    manifest = _manifest(["d1"], [])
    star_cache = _PreparedStarCache()

    with fn_module._InlineSandboxPool(_VALID_CANDIDATE_SOURCE, 1, _fake_sandbox_crash) as pool:
        outcome = fn_module._run_stage(
            _VALID_CANDIDATE_SOURCE,
            manifest.stars_in_split(SplitName.DEV),
            ".",
            1,
            FunnelConfig(),
            300.0,
            star_cache,
            pool,
            crash_tolerant=True,
            stage_name="stage2",
        )

    assert outcome.rows  # case_flux prep succeeded -> a row was appended, not silently dropped
    assert all(row["crashed"] is True for row in outcome.rows)
    assert all(row["top_score"] is None for row in outcome.rows)


def test_crash_tolerant_resume_path_marks_row_crashed(monkeypatch, make_synthetic_light_curve):
    """The resume-reconstruction path (`completed_rows`, from a prior attempt's persisted
    `evaluation_events`) must carry the same `"crashed": True` marker for a row whose prior status
    was 'crashed' -- both row-append sites need it, not just the live one."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    manifest = _manifest(["d1"], [])
    star_cache = _PreparedStarCache()

    completed_rows = {
        ("d1", "easy", 1): {
            "status": "crashed",
            "elapsed_seconds": 1.0,
            "injected_rp_rs": 0.1,
            "true_period_days": _FIXED_PERIOD,
            "recovered_period_days": None,
        }
    }

    with fn_module._InlineSandboxPool(
        _VALID_CANDIDATE_SOURCE, 1, _fake_sandbox_always_correct
    ) as pool:
        outcome = fn_module._run_stage(
            _VALID_CANDIDATE_SOURCE,
            manifest.stars_in_split(SplitName.DEV),
            ".",
            1,
            FunnelConfig(),
            300.0,
            star_cache,
            pool,
            crash_tolerant=True,
            cases=(fn_module.DEFAULT_CASES[0],),
            seeds=(1,),
            stage_name="stage2",
            completed_rows=completed_rows,
        )

    assert len(outcome.rows) == 1
    assert outcome.rows[0]["crashed"] is True
    assert outcome.rows[0]["top_score"] is None


def test_normal_row_does_not_carry_crashed_key(monkeypatch, make_synthetic_light_curve):
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    manifest = _manifest(["d1"], [])
    star_cache = _PreparedStarCache()

    with fn_module._InlineSandboxPool(
        _VALID_CANDIDATE_SOURCE, 1, _fake_sandbox_always_correct
    ) as pool:
        outcome = fn_module._run_stage(
            _VALID_CANDIDATE_SOURCE,
            manifest.stars_in_split(SplitName.DEV),
            ".",
            1,
            FunnelConfig(),
            300.0,
            star_cache,
            pool,
            crash_tolerant=True,
            stage_name="stage2",
        )

    assert outcome.rows
    assert all("crashed" not in row for row in outcome.rows)


def test_run_funnel_crash_tolerant_stage3_row_carries_marker_and_replay_still_works(
    monkeypatch, make_synthetic_light_curve
):
    """End-to-end via `run_funnel`: a single tolerated stage3 crash lands in the persisted
    `stage3_raw_rows` with the marker, alongside normal rows lacking it -- and existing consumers
    that index by name (recall_score_from_recall_by_case, control_scores/partial_auc) still work
    with the extra key present."""
    from meridia.evolution.fitness import control_scores, partial_auc

    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _make_indexed_crash_sandbox({12}))

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=1),
        300.0,
        champion_recall_score=None,
    )

    assert result.stage_reached == "stage3"
    assert result.passed is True
    crashed_rows = [r for r in result.stage3_raw_rows if r.get("crashed")]
    normal_rows = [r for r in result.stage3_raw_rows if not r.get("crashed")]
    assert len(crashed_rows) == 1
    assert normal_rows  # most rows are unaffected
    assert all("crashed" not in row for row in normal_rows)
    # Downstream consumers index by name -- must tolerate the extra key without error.
    assert control_scores(result.stage3_raw_rows) is not None
    assert partial_auc(result.stage3_raw_rows, 0.5) is not None


# --- Phase 3 (docs/ROADMAP.md item 3.2): property/invariant checks ---------------------------


def _fake_sandbox_constant_score(source, time, flux, flux_err, timeout_seconds, **kwargs):
    candidate = Candidate(
        period_days=_FIXED_PERIOD,
        epoch_btjd=0.0,
        duration_days=0.1,
        depth_ppm=100.0,
        score=0.5,
        rank=1,
    )
    result = DetectionResult(
        detector_name="fake",
        detector_version="0.1",
        candidates=[candidate],
        runtime_seconds=0.0,
        metadata={},
    )
    return SandboxResult(result, None, False, False, 0.01)


def _fake_sandbox_period_depends_on_time0(source, time, flux, flux_err, timeout_seconds, **kwargs):
    candidate = Candidate(
        period_days=_FIXED_PERIOD + float(time[0]),
        epoch_btjd=0.0,
        duration_days=0.1,
        depth_ppm=100.0,
        score=0.9,
        rank=1,
    )
    result = DetectionResult(
        detector_name="fake",
        detector_version="0.1",
        candidates=[candidate],
        runtime_seconds=0.0,
        metadata={},
    )
    return SandboxResult(result, None, False, False, 0.01)


def _fake_sandbox_nondeterministic_score(source, time, flux, flux_err, timeout_seconds, **kwargs):
    import random as _random

    candidate = Candidate(
        period_days=_FIXED_PERIOD,
        epoch_btjd=0.0,
        duration_days=0.1,
        depth_ppm=100.0,
        score=_random.random(),
        rank=1,
    )
    result = DetectionResult(
        detector_name="fake",
        detector_version="0.1",
        candidates=[candidate],
        runtime_seconds=0.0,
        metadata={},
    )
    return SandboxResult(result, None, False, False, 0.01)


def _fake_sandbox_well_behaved(source, time, flux, flux_err, timeout_seconds, **kwargs):
    """Deterministic, time-shift-invariant, and genuinely varying by case (score derives from the
    injected transit depth via the flux array's minimum, which differs meaningfully across
    easy/moderate/weak -- unlike `_fake_sandbox_always_correct`'s flat score=1.0, which would
    itself trip `check_constant_score`)."""
    depth_signal = float(np.min(flux))
    score = max(0.05, min(1.0, 1.0 - (1.0 - depth_signal) * 2.0))
    candidate = Candidate(
        period_days=_FIXED_PERIOD,
        epoch_btjd=0.0,
        duration_days=0.1,
        depth_ppm=100.0,
        score=score,
        rank=1,
    )
    result = DetectionResult(
        detector_name="fake",
        detector_version="0.1",
        candidates=[candidate],
        runtime_seconds=0.0,
        metadata={},
    )
    return SandboxResult(result, None, False, False, 0.01)


def test_property_config_none_is_a_byte_identical_noop(monkeypatch, make_synthetic_light_curve):
    """Default (`property_config` omitted) vs. an explicit `property_config=None`: not just the
    same sandbox call count, but a bit-for-bit identical `CandidateFunnelResult` (compared via
    `dataclasses.asdict`) -- proving no field anywhere on the result silently differs, not only the
    call-count proxy."""
    import dataclasses

    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])

    fake, count = _counting_sandbox_always_correct()
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", fake)
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2),
        300.0,
        champion_recall_score=0.5,
    )
    assert count["n"] == 49  # same total as test_skip_control_before_stage3_reduces_eval_count...

    fake2, count2 = _counting_sandbox_always_correct()
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", fake2)
    result2 = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2),
        300.0,
        champion_recall_score=0.5,
        property_config=None,
    )
    assert count2["n"] == 49
    assert dataclasses.asdict(result) == dataclasses.asdict(result2)
    assert result.property_violations is None


def test_property_check_disabled_config_is_also_a_noop(monkeypatch, make_synthetic_light_curve):
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    fake, count = _counting_sandbox_always_correct()
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", fake)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2),
        300.0,
        champion_recall_score=0.5,
        property_config=PropertyCheckConfig(enabled=False),
    )
    assert count["n"] == 49


def test_timeout_scaling_disabled_by_default_is_a_noop_on_the_effective_timeout(
    monkeypatch, make_synthetic_light_curve
):
    """Off by default -- confirms the resolver-plumbed-through-run_funnel path is a genuine no-op
    end to end (not just at the pure-function level, see test_timeout_scaling.py), by recording
    the ACTUAL timeout_seconds every sandbox call receives and asserting it's always exactly the
    flat FunnelConfig.per_star_timeout_seconds, regardless of each star's array length."""
    seen_timeouts = []

    def fake_clean(lc_tic_id, sigma=5.0):
        # "long" gets an array 6x the length of "short" -- the fast-cadence ratio found live.
        n = 118_000 if lc_tic_id == "long" else 20_000
        time = np.arange(0.0, 27.0, 27.0 / n)
        flux = np.ones_like(time)
        flux_err = np.full_like(time, 0.0005)
        return (
            time,
            flux,
            flux_err,
            CleaningReport(
                version="1.0.0",
                n_points_in=len(time),
                n_points_out=len(time),
                n_nan_removed=0,
                n_sigma_clipped=0,
                normalization="median",
            ),
        )

    def fake_sandbox(source, time, flux, flux_err, timeout_seconds, **kwargs):
        seen_timeouts.append((len(time), timeout_seconds))
        candidate = Candidate(
            period_days=_FIXED_PERIOD,
            epoch_btjd=0.0,
            duration_days=0.1,
            depth_ppm=100.0,
            score=1.0,
            rank=1,
        )
        result = DetectionResult(
            detector_name="fake",
            detector_version="0.1",
            candidates=[candidate],
            runtime_seconds=0.0,
            metadata={},
        )
        return SandboxResult(result, None, False, False, 0.01)

    def fake_sample_base_params(tic_id, time, seed):
        return InjectionParams(
            period_days=_FIXED_PERIOD,
            rp_rs=0.1,
            t0_btjd=float(time[0]) + 0.5,
            inclination_deg=89.0,
            a_rs=10.0,
            seed=seed,
        )

    monkeypatch.setattr(
        fn_module, "download_light_curve", lambda tic_id, cache_dir, sector=None: (tic_id, None)
    )
    monkeypatch.setattr(fn_module, "clean_light_curve", fake_clean)
    monkeypatch.setattr(fn_module, "sample_base_params", fake_sample_base_params)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", fake_sandbox)

    manifest = _manifest(["short", "long"], ["short", "long"])
    run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2, per_star_timeout_seconds=20.0),
        300.0,
        champion_recall_score=None,
    )

    assert seen_timeouts, "no sandbox calls recorded"
    assert {t for _n, t in seen_timeouts} == {20.0}  # every call, regardless of array length


def test_timeout_scaling_enabled_gives_the_long_array_a_larger_timeout(
    monkeypatch, make_synthetic_light_curve
):
    """The positive case: with timeout_scaling.enabled=True, the "long" (fast-cadence-like) star's
    sandbox calls get a larger timeout_seconds than the "short" star's, and the short star's stays
    at exactly the flat base (floor behavior)."""
    from meridia.evolution.timeout_scaling import TimeoutScalingConfig

    seen_timeouts = []

    def fake_clean(lc_tic_id, sigma=5.0):
        n = 118_000 if lc_tic_id == "long" else 20_000
        time = np.arange(0.0, 27.0, 27.0 / n)
        flux = np.ones_like(time)
        flux_err = np.full_like(time, 0.0005)
        return (
            time,
            flux,
            flux_err,
            CleaningReport(
                version="1.0.0",
                n_points_in=len(time),
                n_points_out=len(time),
                n_nan_removed=0,
                n_sigma_clipped=0,
                normalization="median",
            ),
        )

    def fake_sandbox(source, time, flux, flux_err, timeout_seconds, **kwargs):
        seen_timeouts.append((len(time), timeout_seconds))
        candidate = Candidate(
            period_days=_FIXED_PERIOD,
            epoch_btjd=0.0,
            duration_days=0.1,
            depth_ppm=100.0,
            score=1.0,
            rank=1,
        )
        result = DetectionResult(
            detector_name="fake",
            detector_version="0.1",
            candidates=[candidate],
            runtime_seconds=0.0,
            metadata={},
        )
        return SandboxResult(result, None, False, False, 0.01)

    def fake_sample_base_params(tic_id, time, seed):
        return InjectionParams(
            period_days=_FIXED_PERIOD,
            rp_rs=0.1,
            t0_btjd=float(time[0]) + 0.5,
            inclination_deg=89.0,
            a_rs=10.0,
            seed=seed,
        )

    monkeypatch.setattr(
        fn_module, "download_light_curve", lambda tic_id, cache_dir, sector=None: (tic_id, None)
    )
    monkeypatch.setattr(fn_module, "clean_light_curve", fake_clean)
    monkeypatch.setattr(fn_module, "sample_base_params", fake_sample_base_params)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", fake_sandbox)

    manifest = _manifest(["short", "long"], ["short", "long"])
    funnel_config = FunnelConfig(
        stage1_n_dev_stars=2,
        per_star_timeout_seconds=20.0,
        timeout_scaling=TimeoutScalingConfig(
            enabled=True, reference_samples=20_000, max_timeout_seconds=150.0
        ),
    )
    run_funnel(
        _VALID_CANDIDATE_SOURCE, manifest, ".", 1, funnel_config, 300.0, champion_recall_score=None
    )

    assert seen_timeouts
    short_timeouts = {t for n, t in seen_timeouts if n == 20_000}
    long_timeouts = {t for n, t in seen_timeouts if n == 118_000}
    assert short_timeouts == {20.0}
    assert long_timeouts
    assert all(t > 20.0 for t in long_timeouts)
    assert all(t == pytest.approx(118.0) for t in long_timeouts)


def test_constant_score_rejects_at_stage1_and_stage2_never_invoked(
    monkeypatch, make_synthetic_light_curve
):
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    fake, count = _counting_sandbox_always_correct()

    def _counting_constant(source, time, flux, flux_err, timeout_seconds, **kwargs):
        count["n"] += 1
        return _fake_sandbox_constant_score(source, time, flux, flux_err, timeout_seconds)

    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _counting_constant)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=3),
        300.0,
        champion_recall_score=None,
        property_config=PropertyCheckConfig(enabled=True),
    )

    assert result.stage_reached == "stage1"
    assert result.passed is False
    assert result.property_violations == ["constant_score"]
    assert "property check failed" in result.error
    # stage1 (3 stars x 3 injected cases) + exactly 2 probe calls (shift + repeat); stage2 (which
    # would add 3 more stars x 3 cases) never runs.
    assert count["n"] == 9 + 2


def test_time_shift_variance_detected_when_period_depends_on_time_offset(
    monkeypatch, make_synthetic_light_curve
):
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(
        fn_module, "run_candidate_in_sandbox", _fake_sandbox_period_depends_on_time0
    )

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=3),
        300.0,
        champion_recall_score=None,
        property_config=PropertyCheckConfig(
            enabled=True, constant_score_enabled=False, determinism_enabled=False
        ),
    )

    assert result.stage_reached == "stage1"
    assert result.passed is False
    assert result.property_violations == ["time_shift_variance"]


def test_nondeterminism_detected_for_unseeded_random_score(monkeypatch, make_synthetic_light_curve):
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _fake_sandbox_nondeterministic_score)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=3),
        300.0,
        champion_recall_score=None,
        property_config=PropertyCheckConfig(
            enabled=True, constant_score_enabled=False, time_shift_enabled=False
        ),
    )

    assert result.stage_reached == "stage1"
    assert result.passed is False
    assert result.property_violations == ["nondeterministic"]


def test_well_behaved_candidate_passes_property_checks_unchanged(
    monkeypatch, make_synthetic_light_curve
):
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _fake_sandbox_well_behaved)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=3),
        300.0,
        champion_recall_score=0.0,
        property_config=PropertyCheckConfig(enabled=True),
    )

    assert result.stage_reached == "stage3"
    assert result.passed is True
    assert result.property_violations is None


def test_shift_probe_npz_cache_key_differs_from_real_easy_case_key():
    """The shift probe's synthetic case label must produce a distinct shared-.npz cache key from
    the real 'easy' case's key (sandbox/pool.py's `_shared_npz_key`, keyed on
    `(tic_id, resolved_sector, case.label, seed)`, NOT array contents) -- otherwise a future
    config change to `time_shift_days` could silently serve a stale cached array."""
    from dataclasses import replace as _dc_replace

    from meridia.data.dataset_manifest import DatasetStarEntry
    from meridia.sandbox.pool import CandidateWorkerPool

    entry = DatasetStarEntry(
        tic_id="d1", sector=1, resolved_sector=1, split=SplitName.DEV, status="ok"
    )
    easy_case = next(c for c in DEFAULT_CASES if c.label == "easy")
    cfg = PropertyCheckConfig()
    shift_case = _dc_replace(easy_case, label=f"easy__propshift_{cfg.time_shift_days:g}")
    repeat_case = _dc_replace(easy_case, label="easy__proprepeat")

    real_key = CandidateWorkerPool._shared_npz_key((entry, easy_case, 1))
    shift_key = CandidateWorkerPool._shared_npz_key((entry, shift_case, 1))
    repeat_key = CandidateWorkerPool._shared_npz_key((entry, repeat_case, 1))

    assert len({real_key, shift_key, repeat_key}) == 3


def test_property_probes_emit_no_evaluation_event_or_completed_row(
    monkeypatch, make_synthetic_light_curve
):
    """The two synthetic probe items must never appear in the `on_evaluation` event stream -- a
    resumed run reconstructs `completed_rows` from persisted `evaluation_events` keyed by
    `(tic_id, case_label, seed)`, and a persisted probe row would be replayed as phantom stage1
    work on the next resume attempt."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _fake_sandbox_well_behaved)

    events = []
    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=3),
        300.0,
        champion_recall_score=0.0,
        property_config=PropertyCheckConfig(enabled=True),
        on_evaluation=events.append,
    )

    assert events  # sanity: normal stage1/2/3 events were emitted
    assert not any("__prop" in e.case for e in events)


class _RecordingProbePool:
    """Records every item submitted to it (so a test can assert WHICH star/case a probe actually
    targeted) and resolves each with a fixed successful sandbox result, without touching a real
    sandbox/pool.py implementation."""

    def __init__(self):
        self.submitted_items: list[tuple] = []

    def submit(self, item, prepare_fn, timeout_seconds, *, timeout_resolver=None):
        self.submitted_items.append(item)
        entry, case, sd = item
        _time_arr, _case_flux, _flux_err, case_flux_result = prepare_fn(item)
        candidate = Candidate(
            period_days=_FIXED_PERIOD,
            epoch_btjd=0.0,
            duration_days=0.1,
            depth_ppm=100.0,
            score=0.9,
            rank=1,
        )
        detection = DetectionResult(
            detector_name="fake",
            detector_version="0.1",
            candidates=[candidate],
            runtime_seconds=0.0,
            metadata={},
        )
        future: Future = Future()
        future.set_result(
            (entry, case, sd, case_flux_result, SandboxResult(detection, None, False, False, 0.01))
        )
        return future

    def cancel_pending(self) -> None:
        pass


def test_probe_falls_back_to_first_stage1_star_with_an_easy_row(
    monkeypatch, make_synthetic_light_curve
):
    """If `stage1_stars[0]`'s "easy" row is missing from `stage1_rows` (e.g. a download/clean
    infra skip), the probe must fall back to the next stage1 star that DOES have one, instead of
    silently giving up on both probes for the whole run."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    manifest = _manifest(["d1", "d2"], [])
    star_cache = fn_module._PreparedStarCache()
    stage1_stars = manifest.stars_in_split(SplitName.DEV)

    # d1 has no "easy" row at all (simulating an infra skip); d2 does.
    stage1_rows = [
        {
            "tic_id": "d2",
            "case": "easy",
            "seed": 1,
            "recovered_period_days": _FIXED_PERIOD,
            "top_score": 0.9,
            "injected_rp_rs": 0.12,
        },
    ]

    pool = _RecordingProbePool()
    violations, elapsed = fn_module._run_property_probes(
        pool,
        star_cache,
        ".",
        1,
        stage1_stars,
        DEFAULT_CASES,
        FunnelConfig(),
        PropertyCheckConfig(enabled=True, constant_score_enabled=False),
        stage1_rows,
        300.0,
    )

    assert violations == []
    assert elapsed > 0.0
    assert pool.submitted_items  # probes were actually dispatched, not silently skipped
    assert all(item[0].tic_id == "d2" for item in pool.submitted_items)


def test_probes_skipped_entirely_when_no_remaining_budget(monkeypatch, make_synthetic_light_curve):
    """`remaining_budget_seconds <= 0` must skip probe dispatch entirely (zero sandbox calls) --
    dispatching anyway would let the overshoot get misattributed to stage2's own budget check."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    manifest = _manifest(["d1"], [])
    star_cache = fn_module._PreparedStarCache()
    stage1_stars = manifest.stars_in_split(SplitName.DEV)
    stage1_rows = [
        {
            "tic_id": "d1",
            "case": "easy",
            "seed": 1,
            "recovered_period_days": _FIXED_PERIOD,
            "top_score": 0.9,
            "injected_rp_rs": 0.12,
        },
    ]

    pool = _RecordingProbePool()
    violations, elapsed = fn_module._run_property_probes(
        pool,
        star_cache,
        ".",
        1,
        stage1_stars,
        DEFAULT_CASES,
        FunnelConfig(),
        PropertyCheckConfig(enabled=True, constant_score_enabled=False),
        stage1_rows,
        0.0,  # no budget left
    )

    assert violations == []
    assert elapsed == 0.0
    assert pool.submitted_items == []


def test_property_probe_overshoot_attributed_to_stage1_not_stage2(
    monkeypatch, make_synthetic_light_curve
):
    """A candidate whose stage1 evaluations already consumed almost the entire runtime budget,
    such that the property probes' own elapsed time pushes it over, must be rejected as a STAGE1
    runtime-budget-exceeded result -- not fall through to stage2's own pre-dispatch budget check
    (which would misreport the SAME overshoot as a stage2 rejection)."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _fake_sandbox_always_correct)

    manifest = _manifest(["d1", "d2"], ["v1"])
    # Stage1 (2 stars x 3 pre-stage3 cases, each fake call reporting elapsed_seconds=0.01) uses
    # exactly 0.06s, leaving 0.005s of budget -- not enough for the two 0.01s probes without
    # overshooting.
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2),
        0.065,
        champion_recall_score=None,
        property_config=PropertyCheckConfig(enabled=True),
    )

    assert result.stage_reached == "stage1"
    assert result.passed is False
    assert result.runtime_exceeded is True
    assert result.error == "candidate runtime budget exceeded"


# --- Phase 5.5-F: the real_far sub-pass --------------------------------------------------------


def test_real_far_stars_is_a_pure_function_of_run_seed_and_manifest():
    """Load-bearing in three places: --resume must rebuild the identical list or its stored rows
    stop matching the work items; separate processes must agree; and the set must be FIXED for a
    whole run, because far_penalty is compared across archive entries from different generations
    and a rotating star list would make those numbers incomparable."""
    manifest = _manifest([f"d{i}" for i in range(40)], ["v1", "v2"])

    first = [e.tic_id for e in real_far_stars(manifest, 42, 20)]
    assert len(first) == 20
    # Repeatable within a process...
    assert [e.tic_id for e in real_far_stars(manifest, 42, 20)] == first
    # ...and independent of the manifest's own entry ORDER (only of which stars are in DEV).
    shuffled = _manifest(list(reversed([f"d{i}" for i in range(40)])), ["v1", "v2"])
    assert [e.tic_id for e in real_far_stars(shuffled, 42, 20)] == first
    # A different run seed draws a genuinely different set.
    assert [e.tic_id for e in real_far_stars(manifest, 43, 20)] != first
    # Only DEV stars are ever eligible.
    assert all(tic.startswith("d") for tic in first)


def test_real_far_stars_returns_every_dev_star_when_k_exceeds_the_split():
    """K=20 against this project's smaller test manifests (and any dataset with fewer than K dev
    stars) must degrade to "all of them", not raise or silently truncate."""
    manifest = _manifest(["d1", "d2", "d3"], ["v1"])
    assert [e.tic_id for e in real_far_stars(manifest, 42, 20)] == ["d1", "d2", "d3"]


def test_real_far_realization_seeds_are_distinct_and_disjoint_from_control():
    """Both realizations live under ONE case label, so the (tic_id, case_label, seed) resume key
    and the store's unique index can only tell them apart via distinct seeds. Sharing a seed
    would silently halve the axis to 20 rows on every --resume."""
    inverted, inverted_scrambled = real_far_realization_seeds(42)
    assert inverted != inverted_scrambled
    controls = set(control_realization_seeds(42, 8))
    assert inverted not in controls and inverted_scrambled not in controls
    # And disjoint from stage3's injection seeds (seed + 1000*i).
    injections = {42 + 1000 * i for i in range(8)}
    assert not {inverted, inverted_scrambled} & injections


def test_real_far_crash_rows_are_emitted_not_suppressed(monkeypatch, make_synthetic_light_curve):
    """A crashed real_far row MUST reach stage3_raw_rows. Crashing on inverted flux (2.0 - flux,
    values > 1) is a real failure on real data and counts as an alarm -- suppressing the row
    would let such a candidate show ZERO real_far rows and therefore zero penalty, which is the
    silent-exemption hole this whole item exists to close."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)

    # Tag the real_far realizations with an unmistakable sentinel value so the fake sandbox can
    # crash on exactly those and nothing else. (Real inverted flux is `2.0 - flux` on a
    # median-1.0 curve, so it has the SAME median as its source and cannot be told apart by a
    # simple statistic -- hence an explicit marker rather than a heuristic.)
    _SENTINEL = 12345.0

    def _sentinel_realizations(time, flux, tic_id, seed, warn_identity=True):
        return {
            "inverted": np.full_like(np.asarray(flux, dtype=float), _SENTINEL),
            "inverted_scrambled": np.full_like(np.asarray(flux, dtype=float), _SENTINEL),
        }

    monkeypatch.setattr(fn_module, "real_far_realizations", _sentinel_realizations)

    def _crash_on_real_far_only(source, time, flux, flux_err, timeout_seconds, **kwargs):
        if float(flux[0]) == _SENTINEL:
            return _fake_sandbox_crash(source, time, flux, flux_err, timeout_seconds, **kwargs)
        return _fake_sandbox_always_correct(source, time, flux, flux_err, timeout_seconds)

    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _crash_on_real_far_only)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2),
        300.0,
        champion_recall_score=0.5,
    )

    assert result.stage3_raw_rows is not None
    real_far_rows = [r for r in result.stage3_raw_rows if r["case"] == "real_far"]
    # All 6 rows present (3 dev stars x 2 realizations), every one marked crashed.
    assert len(real_far_rows) == 6
    assert all(r["crashed"] for r in real_far_rows)
    assert all(r["top_score"] is None for r in real_far_rows)
    # status is None, NOT "not_recovered" -- a real_far row has no ground truth to miss.
    assert all(r["status"] is None for r in real_far_rows)
    assert all(r["true_period_days"] is None for r in real_far_rows)
    assert all(r["injected_rp_rs"] is None for r in real_far_rows)

    # And the axis reads a full 1.0 -- measured and failed, not silently unmeasured.
    assert real_far_rate(result.stage3_raw_rows, 0.1) == pytest.approx(1.0)
    # Reported separately from the main stage3 crash fraction, so a candidate crashing ONLY on
    # inverted flux cannot hide inside the pooled 0.5 max_crash_fraction denominator.
    assert result.real_far_crash_fraction == pytest.approx(1.0)
    # It must NOT be smuggled into recall_by_case: that dict is {stage_name: [records]} and
    # loop.py builds a DataFrame per value, so a bare float there is a crash on the
    # metrics-persistence path rather than a display quirk.
    assert "real_far_crash_fraction" not in result.recall_by_case


def test_real_far_disabled_produces_no_rows_and_no_runtime_key(
    monkeypatch, make_synthetic_light_curve
):
    """The flag is a real off switch: with it off the funnel is byte-identical to pre-5.5-F."""
    _patch_data_layer(monkeypatch, make_synthetic_light_curve)
    monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", _fake_sandbox_always_correct)

    manifest = _manifest(["d1", "d2", "d3"], ["v1", "v2"])
    result = run_funnel(
        _VALID_CANDIDATE_SOURCE,
        manifest,
        ".",
        1,
        FunnelConfig(stage1_n_dev_stars=2, real_far_enabled=False),
        300.0,
        champion_recall_score=0.5,
    )
    assert result.stage3_raw_rows is not None
    assert not [r for r in result.stage3_raw_rows if r["case"] == "real_far"]
    assert "stage3_real_far" not in result.stage_runtimes

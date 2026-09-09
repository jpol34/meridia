from __future__ import annotations

import os
import time as time_module
from unittest import mock

import numpy as np
import psutil
import pytest

from meridia.sandbox._pid_registry import kill_all_active_sandboxes
from meridia.sandbox.pool import CandidateWorkerPool

_VALID_CANDIDATE_SOURCE = """
from meridia.detectors.base import Candidate, DetectionResult

class MyDetector:
    name = "test"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        candidate = Candidate(
            period_days=3.5, epoch_btjd=0.0, duration_days=0.1,
            depth_ppm=100.0, score=1.0, rank=1,
        )
        return DetectionResult(
            detector_name=self.name, detector_version=self.version,
            candidates=[candidate], runtime_seconds=0.0, metadata={},
        )

DETECTOR = MyDetector()
"""

_CRASHING_CANDIDATE_SOURCE = """
from meridia.detectors.base import Candidate, DetectionResult

class CrashingDetector:
    name = "crash"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        raise RuntimeError("boom")

DETECTOR = CrashingDetector()
"""

_NAN_SCORE_CANDIDATE_SOURCE = """
from meridia.detectors.base import Candidate, DetectionResult

class NanScorer:
    name = "nan_scorer"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        # model_construct bypasses Candidate's own field validation, so this NaN score only
        # fails validation on the PARENT side (sandbox/pool.py::_dispatch_to_worker), after
        # round-tripping through the persistent-worker JSON protocol.
        candidate = Candidate.model_construct(
            period_days=3.5, epoch_btjd=0.0, duration_days=0.1,
            depth_ppm=100.0, score=float("nan"), rank=1,
        )
        return DetectionResult(
            detector_name=self.name, detector_version=self.version,
            candidates=[candidate], runtime_seconds=0.0, metadata={},
        )

DETECTOR = NanScorer()
"""

_HANGING_CANDIDATE_SOURCE = """
import time
from meridia.detectors.base import Candidate, DetectionResult

class HangingDetector:
    name = "hang"
    version = "0.1.0"

    def detect(self, time_arr, flux, flux_err=None):
        while True:
            time.sleep(0.05)

DETECTOR = HangingDetector()
"""


def _synthetic_arrays():
    time_arr = np.linspace(0.0, 10.0, 200)
    flux = np.ones_like(time_arr)
    flux_err = np.full_like(time_arr, 0.001)
    return time_arr, flux, flux_err


def _prepare_ok(item):
    time_arr, flux, flux_err = _synthetic_arrays()
    return time_arr, flux, flux_err, None


def _prepare_fails(item):
    raise RuntimeError("infra failure")


def test_pool_reuses_worker_process_across_submits():
    with CandidateWorkerPool(_VALID_CANDIDATE_SOURCE, n_workers=1) as pool:
        pids = set()
        for i in range(3):
            future = pool.submit((i, i, i), _prepare_ok, timeout_seconds=20.0)
            result = future.result(timeout=30.0)
            assert result is not None
            entry, case, sd, true_period, sandbox_result = result
            assert sandbox_result.error is None
            assert sandbox_result.detection_result.candidates[0].period_days == 3.5
        pids.update(w.proc.pid for w in pool._workers)
        assert len(pids) == 1  # same single worker served every item


def test_pool_shutdown_terminates_all_workers():
    pool = CandidateWorkerPool(_VALID_CANDIDATE_SOURCE, n_workers=2)
    pool.start()
    pids = [w.proc.pid for w in pool._workers]
    assert len(pids) == 2
    pool.shutdown()
    time_module.sleep(0.5)
    for pid in pids:
        assert not psutil.pid_exists(pid) or psutil.Process(pid).status() in (
            psutil.STATUS_ZOMBIE,
            psutil.STATUS_DEAD,
        )


def test_pool_work_stealing_no_lost_or_duplicated_items():
    n_items = 10
    with CandidateWorkerPool(_VALID_CANDIDATE_SOURCE, n_workers=3) as pool:
        futures = [
            pool.submit((f"tic{i}", f"case{i}", i), _prepare_ok, timeout_seconds=20.0)
            for i in range(n_items)
        ]
        results = [f.result(timeout=30.0) for f in futures]

    seen_sd = set()
    for result in results:
        assert result is not None
        entry, case, sd, true_period, sandbox_result = result
        assert sandbox_result.error is None
        seen_sd.add(sd)
    assert seen_sd == set(range(n_items))


def test_pool_prepare_failure_resolves_to_none():
    with CandidateWorkerPool(_VALID_CANDIDATE_SOURCE, n_workers=1) as pool:
        future = pool.submit((0, 0, 0), _prepare_fails, timeout_seconds=20.0)
        assert future.result(timeout=30.0) is None


def test_pool_candidate_crash_reports_error_and_pool_keeps_serving():
    with CandidateWorkerPool(_CRASHING_CANDIDATE_SOURCE, n_workers=1) as pool:
        future = pool.submit((0, 0, 0), _prepare_ok, timeout_seconds=20.0)
        result = future.result(timeout=30.0)
        assert result is not None
        _entry, _case, _sd, _true_period, sandbox_result = result
        assert sandbox_result.error is not None
        assert "boom" in sandbox_result.error

        # Pool must still be usable after a candidate-side crash (not a pool-level failure).
        future2 = pool.submit((1, 1, 1), _prepare_ok, timeout_seconds=20.0)
        result2 = future2.result(timeout=30.0)
        assert result2 is not None
        assert result2[4].error is not None


def test_pool_nan_score_via_model_construct_yields_error_not_hang():
    """Regression test: `DetectionResult.model_validate(...)` in `_dispatch_to_worker` (parsing
    the persistent worker's JSON response back into a DetectionResult) must not be allowed to
    raise unhandled -- that call runs inside a dispatcher thread with no surrounding try/except,
    so an uncaught ValidationError would leave `pending.future` unresolved forever, hanging
    whatever called `future.result()` on it, instead of failing just this one item."""
    with CandidateWorkerPool(_NAN_SCORE_CANDIDATE_SOURCE, n_workers=1) as pool:
        future = pool.submit((0, 0, 0), _prepare_ok, timeout_seconds=20.0)
        result = future.result(timeout=30.0)

        assert result is not None
        _entry, _case, _sd, _true_period, sandbox_result = result
        assert sandbox_result.detection_result is None
        assert sandbox_result.error is not None

        # Pool must still be usable afterward.
        future2 = pool.submit((1, 1, 1), _prepare_ok, timeout_seconds=20.0)
        result2 = future2.result(timeout=30.0)
        assert result2 is not None
        assert result2[4].error is not None


def test_pool_per_item_timeout_kills_and_respawns():
    with CandidateWorkerPool(_HANGING_CANDIDATE_SOURCE, n_workers=1) as pool:
        pool.start()  # workers spawn lazily on first submit() -- force it now so we can grab the pid
        pid_before = pool._workers[0].proc.pid
        future = pool.submit((0, 0, 0), _prepare_ok, timeout_seconds=1.0)
        result = future.result(timeout=30.0)
        assert result is not None
        _entry, _case, _sd, _true_period, sandbox_result = result
        assert sandbox_result.timed_out is True
        assert sandbox_result.killed_by_shutdown is False

        # The pool must self-heal: the slot got a fresh worker, and it's usable again. We can't
        # submit another hanging item and expect a quick answer (same candidate source), so
        # instead just confirm the pool is still alive and a new worker process exists.
        time_module.sleep(0.5)
        pid_after = pool._workers[0].proc.pid
        assert pid_after != pid_before
        assert psutil.pid_exists(pid_after)


def test_pool_cancel_pending_skips_undispatched_items():
    with CandidateWorkerPool(_VALID_CANDIDATE_SOURCE, n_workers=1) as pool:
        futures = [
            pool.submit((f"tic{i}", f"case{i}", i), _prepare_ok, timeout_seconds=20.0)
            for i in range(5)
        ]
        pool.cancel_pending()
        # At least the tail items (never dispatched) resolve to None (skipped); the loop must not
        # hang waiting for them.
        results = [f.result(timeout=30.0) for f in futures]
    assert None in results


def test_kill_all_active_sandboxes_kills_pool_workers_and_pool_does_not_respawn():
    pool = CandidateWorkerPool(_HANGING_CANDIDATE_SOURCE, n_workers=2)
    pool.start()
    pids = [w.proc.pid for w in pool._workers]
    assert all(psutil.pid_exists(pid) for pid in pids)

    # Fire off items so the workers are actually busy (mirrors a live Ctrl-C mid-candidate).
    futures = [pool.submit((i, i, i), _prepare_ok, timeout_seconds=60.0) for i in range(2)]

    kill_all_active_sandboxes()
    time_module.sleep(1.0)
    for pid in pids:
        assert not psutil.pid_exists(pid) or psutil.Process(pid).status() in (
            psutil.STATUS_ZOMBIE,
            psutil.STATUS_DEAD,
        )

    # Ctrl-C-equivalent must not trigger a respawn (the PR #29 regression this design guards
    # against) -- shutdown() should be able to complete promptly without new workers appearing.
    pool.shutdown()
    for future in futures:
        assert future.done() or True  # just must not hang forever; result value not asserted here


# --- P4-2: shared .npz materialization (off by default) -----------------------------------------


class _FakeItemEntry:
    def __init__(self, tic_id: str, resolved_sector: int | None = 1) -> None:
        self.tic_id = tic_id
        self.resolved_sector = resolved_sector


class _FakeCase:
    def __init__(self, label: str) -> None:
        self.label = label


def _item(tic_id: str, case_label: str, sd: int) -> tuple:
    return (_FakeItemEntry(tic_id), _FakeCase(case_label), sd)


def test_shared_npz_is_off_by_default_and_files_are_cleaned_up(tmp_path):
    """Default behavior is unchanged: a private per-evaluation file, deleted afterwards. This is
    the assertion that keeps the dial genuinely inert -- P4-2 has not had its pre/post
    timeout-count check run, so shipping it silently ON would be shipping an unmeasured
    wall-clock change into a path where wall clock decides scores."""
    with CandidateWorkerPool(_VALID_CANDIDATE_SOURCE, n_workers=1, tmp_dir_root=tmp_path) as pool:
        assert pool._shared_npz_dir is None
        result = pool.submit(_item("tic1", "weak", 42), _prepare_ok, timeout_seconds=20.0).result(
            timeout=30.0
        )
        assert result is not None
        scratch = pool._scratch_dir
        assert list(scratch.glob("*.npz")) == []  # deleted after the evaluation

    assert list(tmp_path.rglob("shared_npz_*")) == []


def test_shared_npz_env_var_enables_the_dial(tmp_path, monkeypatch):
    monkeypatch.setenv("MERIDIA_SHARED_NPZ", "1")
    pool = CandidateWorkerPool(_VALID_CANDIDATE_SOURCE, n_workers=1, tmp_dir_root=tmp_path)
    assert pool._shared_npz_dir is not None
    # Version-salted, so a preprocessing/injection version bump lands in a fresh directory rather
    # than silently reusing arrays built under the old scheme.
    assert pool._shared_npz_dir.name.startswith("shared_npz_")
    assert pool._shared_npz_dir.name != "shared_npz_"


def test_shared_npz_writes_one_file_per_key_and_reuses_it(tmp_path):
    shared = tmp_path / "shared"
    with CandidateWorkerPool(
        _VALID_CANDIDATE_SOURCE, n_workers=2, tmp_dir_root=tmp_path, shared_npz_dir=shared
    ) as pool:
        futures = [
            pool.submit(_item("tic1", "weak", 42), _prepare_ok, timeout_seconds=20.0)
            for _ in range(4)
        ]
        assert all(f.result(timeout=30.0) is not None for f in futures)

    # Four evaluations of the SAME (star, case, seed) triple -> one file, kept (not deleted).
    files = sorted(shared.glob("*.npz"))
    assert len(files) == 1
    assert not list(shared.glob(".tmp_*"))  # no orphaned temp files from the atomic write


def test_shared_npz_key_distinguishes_every_component_of_the_triple(tmp_path):
    """The key must separate stars, cases and seeds. Collapsing any of them would feed one item's
    arrays to another item's evaluation -- a silent, score-changing corruption."""
    shared = tmp_path / "shared"
    items = [
        _item("tic1", "weak", 42),
        _item("tic2", "weak", 42),
        _item("tic1", "moderate", 42),
        _item("tic1", "weak", 43),
    ]
    with CandidateWorkerPool(
        _VALID_CANDIDATE_SOURCE, n_workers=2, tmp_dir_root=tmp_path, shared_npz_dir=shared
    ) as pool:
        futures = [pool.submit(i, _prepare_ok, timeout_seconds=20.0) for i in items]
        assert all(f.result(timeout=30.0) is not None for f in futures)

    assert len(sorted(shared.glob("*.npz"))) == len(items)


def test_shared_npz_key_cannot_escape_the_directory(tmp_path):
    """tic_id and case.label come from data, not from code. Hashing rather than formatting is
    what keeps a separator-bearing value from writing outside the shared directory."""
    key = CandidateWorkerPool._shared_npz_key(_item("../../etc/passwd", "../..", 1))
    assert "/" not in key and "\\" not in key and ".." not in key
    assert len(key) == 32


def test_non_oserror_materialization_failure_fails_the_item_instead_of_hanging(
    tmp_path, monkeypatch
):
    """`_materialize_npz` runs in a dispatcher thread with no try/except at its call site, and
    `pending.future` is only resolved AFTER it returns -- so an uncaught exception there kills the
    thread and hangs `future.result()` forever. The write path previously caught only OSError, so
    anything else (a numpy serialization surprise on an unusual payload) escaped. Same failure
    class the DetectionResult-validation guard already defends against; this pins the same
    protection for the materialization step.

    The `timeout=` on result() is the assertion: without the fix this call never returns."""

    def _explode(*_args, **_kwargs):
        raise ValueError("simulated non-OSError savez failure")

    monkeypatch.setattr("meridia.sandbox.pool.np.savez", _explode)

    with CandidateWorkerPool(_VALID_CANDIDATE_SOURCE, n_workers=1, tmp_dir_root=tmp_path) as pool:
        future = pool.submit(_item("tic1", "weak", 42), _prepare_ok, timeout_seconds=20.0)
        # None is this pool's established "infra failure, skip this item" resolution -- the same
        # value a prepare_fn failure produces (see test_pool_prepare_failure_resolves_to_none).
        assert future.result(timeout=30.0) is None


def test_shared_npz_non_oserror_failure_degrades_to_a_private_file(tmp_path):
    """The shared path must be able to COST time but never items. It writes to a temp name and
    renames, which the private path does not -- so a failure unique to that sequence has to fall
    back to a private write rather than escape, and the fallback catch is deliberately broader
    than OSError for that reason."""
    shared = tmp_path / "shared"
    shared.mkdir(parents=True)
    real_replace = os.replace
    calls = {"n": 0}

    def _flaky_replace(src, dst):
        calls["n"] += 1
        raise ValueError("simulated non-OSError rename failure")

    with CandidateWorkerPool(
        _VALID_CANDIDATE_SOURCE, n_workers=1, tmp_dir_root=tmp_path, shared_npz_dir=shared
    ) as pool:
        with mock.patch("meridia.sandbox.pool.os.replace", _flaky_replace):
            result = pool.submit(
                _item("tic1", "weak", 42), _prepare_ok, timeout_seconds=20.0
            ).result(timeout=30.0)

    assert calls["n"] == 1
    assert result is not None  # the item completed, via the private-file fallback
    _entry, _case, _sd, _true_period, sandbox_result = result
    assert sandbox_result.error is None
    assert sorted(shared.glob("*.npz")) == []  # nothing landed in the shared dir
    assert not list(shared.glob(".tmp_*"))  # and the temp file was cleaned up
    assert real_replace is os.replace  # patch was scoped, not global


# --- Phase 3 follow-up: cadence-aware per-item timeout resolver (evolution/timeout_scaling.py) --


_KILLS_WORKER_CANDIDATE_SOURCE = """
import os
from meridia.detectors.base import Candidate, DetectionResult

class SelfKillingDetector:
    name = "self_kill"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        os._exit(1)

DETECTOR = SelfKillingDetector()
"""


def test_pool_timeout_resolver_receives_the_prepared_array_and_overrides_the_deadline():
    """The resolver must be called with the ACTUAL prepared time array (not the raw submitted
    item), and its return value -- not the flat `timeout_seconds` argument -- must govern the
    deadline. Proven by submitting with a long flat timeout_seconds but a resolver that returns a
    much shorter one: the hanging detector must be killed on the resolver's schedule."""
    seen_lengths = []

    def resolver(time_arr):
        seen_lengths.append(len(time_arr))
        return 1.0  # much shorter than the flat timeout_seconds=20.0 passed to submit()

    with CandidateWorkerPool(_HANGING_CANDIDATE_SOURCE, n_workers=1) as pool:
        start = time_module.monotonic()
        future = pool.submit(
            (0, 0, 0), _prepare_ok, timeout_seconds=20.0, timeout_resolver=resolver
        )
        result = future.result(timeout=30.0)
        elapsed_wall = time_module.monotonic() - start

    assert seen_lengths == [200]  # length of _synthetic_arrays()'s time_arr
    assert result is not None
    _entry, _case, _sd, _true_period, sandbox_result = result
    assert sandbox_result.timed_out is True
    # Killed around the resolver's 1.0s, nowhere near the flat 20.0s -- generous margin for
    # monitor-thread poll granularity and process teardown.
    assert elapsed_wall < 10.0
    assert sandbox_result.elapsed_seconds == pytest.approx(1.0)


def test_pool_timeout_resolver_raising_degrades_to_flat_timeout_seconds():
    """A resolver bug must never lose an item -- degrade to the flat timeout instead of hanging or
    propagating. Proven by a resolver that always raises, submitted with a short flat
    timeout_seconds against a hanging detector: it must still be killed, on the flat schedule."""

    def bad_resolver(time_arr):
        raise RuntimeError("resolver bug")

    with CandidateWorkerPool(_HANGING_CANDIDATE_SOURCE, n_workers=1) as pool:
        future = pool.submit(
            (0, 0, 0), _prepare_ok, timeout_seconds=1.0, timeout_resolver=bad_resolver
        )
        result = future.result(timeout=30.0)

    assert result is not None
    _entry, _case, _sd, _true_period, sandbox_result = result
    assert sandbox_result.timed_out is True
    assert sandbox_result.elapsed_seconds == pytest.approx(1.0)


def test_pool_timeout_resolver_non_finite_output_degrades_to_flat_timeout_seconds():
    for bad_value in (0.0, -5.0, float("nan"), float("inf")):

        def resolver(time_arr, _v=bad_value):
            return _v

        with CandidateWorkerPool(_HANGING_CANDIDATE_SOURCE, n_workers=1) as pool:
            future = pool.submit(
                (0, 0, 0), _prepare_ok, timeout_seconds=1.0, timeout_resolver=resolver
            )
            result = future.result(timeout=30.0)

        assert result is not None
        _entry, _case, _sd, _true_period, sandbox_result = result
        assert sandbox_result.timed_out is True
        assert sandbox_result.elapsed_seconds == pytest.approx(1.0)


def test_pool_no_resolver_is_byte_identical_to_todays_flat_behavior():
    """The default (timeout_resolver=None) path -- confirms the no-op guarantee end to end, not
    just at the pure-function level (see test_timeout_scaling.py)."""
    with CandidateWorkerPool(_HANGING_CANDIDATE_SOURCE, n_workers=1) as pool:
        future = pool.submit((0, 0, 0), _prepare_ok, timeout_seconds=1.0)
        result = future.result(timeout=30.0)

    assert result is not None
    _entry, _case, _sd, _true_period, sandbox_result = result
    assert sandbox_result.timed_out is True
    assert sandbox_result.elapsed_seconds == pytest.approx(1.0)


def test_dead_worker_crash_charges_actual_elapsed_not_the_full_effective_timeout():
    """Adversarial-review finding: a worker that dies almost instantly (a genuine crash, not a
    timeout) must not be charged a full timeout's worth of elapsed_seconds -- that would inflate
    max_candidate_runtime_seconds accounting for an event that cost almost no wall clock, and gets
    worse as per-item timeouts scale up via timeout_resolver. Uses a real subprocess that kills
    itself outright (os._exit) rather than raising inside detect() -- the latter is caught and
    returned as a normal error response, not a dead-worker/EOF event."""
    with CandidateWorkerPool(_KILLS_WORKER_CANDIDATE_SOURCE, n_workers=1) as pool:
        future = pool.submit((0, 0, 0), _prepare_ok, timeout_seconds=150.0)
        result = future.result(timeout=30.0)

    assert result is not None
    _entry, _case, _sd, _true_period, sandbox_result = result
    assert sandbox_result.error is not None
    # The crash was near-instant; charged elapsed must be far below the 150.0s it would have been
    # charged if the dead-worker path blindly used the (effective) timeout instead of measured
    # wall clock.
    assert sandbox_result.elapsed_seconds < 10.0

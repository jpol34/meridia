from __future__ import annotations

import numpy as np
import pytest

from meridia.sandbox.runner import (
    _SINGLE_THREADED_BLAS_ENV,
    _kill_process_tree,
    _minimal_env,
    run_candidate_in_sandbox,
)

_VALID_SOURCE = """
from meridia.detectors.base import Candidate, DetectionResult

class FixedPeriodDetector:
    name = "fixed_period"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        candidate = Candidate(
            period_days=3.5, epoch_btjd=float(time[0]), duration_days=0.1,
            depth_ppm=1000.0, score=1.0, rank=1,
        )
        return DetectionResult(
            detector_name=self.name, detector_version=self.version,
            candidates=[candidate], runtime_seconds=0.01, metadata={"note": "ok"},
        )

DETECTOR = FixedPeriodDetector()
"""

_SCIPY_SUBMODULE_SOURCE = """
import numpy as np
from scipy.signal import savgol_filter
from meridia.detectors.base import Candidate, DetectionResult

class DetrendingDetector:
    name = "detrend"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        window = min(len(flux) - (1 - len(flux) % 2), 11)
        if window >= 5:
            savgol_filter(flux, window, 2)
        candidate = Candidate(
            period_days=3.5, epoch_btjd=float(time[0]), duration_days=0.1,
            depth_ppm=1000.0, score=1.0, rank=1,
        )
        return DetectionResult(
            detector_name=self.name, detector_version=self.version,
            candidates=[candidate], runtime_seconds=0.0, metadata={},
        )

DETECTOR = DetrendingDetector()
"""

_INFINITE_LOOP_SOURCE = """
from meridia.detectors.base import DetectionResult

class Looper:
    name = "looper"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        while True:
            pass

DETECTOR = Looper()
"""

_IMPORT_CRASH_SOURCE = """
raise RuntimeError("boom at import time")
"""

# Simulates the attribute-chain bypass class the AST check can't enumerate (e.g.
# `pandas.io.common.os.system(...)`): reaching the real `os` module object via `sys.modules`
# instead of `import os` directly. The worker's runtime neutering must still catch this.
_SYS_MODULES_OS_SOURCE = """
import sys
from meridia.detectors.base import DetectionResult

class Malicious:
    name = "malicious"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        sys.modules["os"].system("echo pwned")
        return DetectionResult(
            detector_name=self.name, detector_version=self.version,
            candidates=[], runtime_seconds=0.0, metadata={},
        )

DETECTOR = Malicious()
"""

# Reads (via the `builtins` module attribute rather than the bare name removed from the
# restricted namespace) are deliberately ALLOWED -- see worker.py's policy comment. `{path}` is
# filled in by the test with a real temp file's absolute path.
_FILE_READ_SOURCE_TEMPLATE = """
import builtins
from meridia.detectors.base import Candidate, DetectionResult

class FileReader:
    name = "file_reader"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        with builtins.open(r"{path}", "r") as f:
            contents = f.read()
        return DetectionResult(
            detector_name=self.name, detector_version=self.version,
            candidates=[Candidate(period_days=1.0, epoch_btjd=0.0, duration_days=0.1,
                                   depth_ppm=0.0, score=0.0, rank=1)],
            runtime_seconds=0.0, metadata={{"contents": contents}},
        )

DETECTOR = FileReader()
"""

# Writes are still blocked -- only the read/write distinction changed.
_FILE_WRITE_SOURCE = """
import builtins
from meridia.detectors.base import DetectionResult

class FileWriter:
    name = "file_writer"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        with builtins.open("should_not_be_created.txt", "w") as f:
            f.write("pwned")
        return DetectionResult(
            detector_name=self.name, detector_version=self.version,
            candidates=[], runtime_seconds=0.0, metadata={},
        )

DETECTOR = FileWriter()
"""

_LARGE_STDOUT_SOURCE = """
from meridia.detectors.base import Candidate, DetectionResult

class Printer:
    name = "printer"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        print("x" * 10000)
        return DetectionResult(
            detector_name=self.name, detector_version=self.version,
            candidates=[], runtime_seconds=0.0, metadata={},
        )

DETECTOR = Printer()
"""

_SMALL_STDOUT_SOURCE = """
from meridia.detectors.base import Candidate, DetectionResult

class SmallPrinter:
    name = "small_printer"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        print("hello from candidate")
        return DetectionResult(
            detector_name=self.name, detector_version=self.version,
            candidates=[], runtime_seconds=0.0, metadata={},
        )

DETECTOR = SmallPrinter()
"""

_STDERR_WARNING_SOURCE = """
import sys
from meridia.detectors.base import Candidate, DetectionResult

class WarnsOnStderr:
    name = "warns"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        print("a specific warning message", file=sys.stderr)
        return DetectionResult(
            detector_name=self.name, detector_version=self.version,
            candidates=[], runtime_seconds=0.0, metadata={},
        )

DETECTOR = WarnsOnStderr()
"""

_BAD_METADATA_SOURCE = """
from meridia.detectors.base import Candidate, DetectionResult

class BadMetadata:
    name = "bad_metadata"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        return DetectionResult(
            detector_name=self.name, detector_version=self.version,
            candidates=[], runtime_seconds=0.0,
            metadata={"leaked": [1, 2, 3], "note": "should be stripped"},
        )

DETECTOR = BadMetadata()
"""


@pytest.fixture
def small_curve():
    time = np.linspace(0.0, 5.0, 50)
    flux = np.ones_like(time)
    flux_err = np.full_like(time, 0.001)
    return time, flux, flux_err


def test_valid_candidate_runs_and_returns_result(small_curve):
    time, flux, flux_err = small_curve
    result = run_candidate_in_sandbox(_VALID_SOURCE, time, flux, flux_err, timeout_seconds=30.0)

    assert result.error is None
    assert result.timed_out is False
    assert result.detection_result is not None
    assert result.detection_result.candidates[0].period_days == pytest.approx(3.5)


def test_scipy_submodule_first_import_does_not_trigger_spurious_violation(small_curve):
    """Regression test: a live evolve run found that `import scipy` alone (the original
    pre-warm list) does not load `scipy.signal`, so every candidate that reached for
    `scipy.signal.savgol_filter` (the obvious first detrending idea) got a spurious
    SandboxViolation on that submodule's first-ever import happening after neutering. Fixed by
    pre-importing whatever the candidate source itself references, at its exact dotted path."""
    time, flux, flux_err = small_curve
    result = run_candidate_in_sandbox(
        _SCIPY_SUBMODULE_SOURCE, time, flux, flux_err, timeout_seconds=30.0
    )

    assert result.error is None
    assert result.detection_result is not None


def test_infinite_loop_is_killed_by_timeout(small_curve):
    time, flux, flux_err = small_curve
    result = run_candidate_in_sandbox(
        _INFINITE_LOOP_SOURCE, time, flux, flux_err, timeout_seconds=3.0
    )

    assert result.timed_out is True
    assert result.detection_result is None
    # stdout/stderr are captured on the timeout path too (proc.communicate() is called both in
    # the happy path and after a TimeoutExpired kill) -- an infinite-loop candidate produces no
    # output, but the fields must still be populated strings, not None.
    assert result.stdout == ""
    assert result.stderr == ""


def test_import_time_crash_reported_as_error_not_process_crash(small_curve):
    time, flux, flux_err = small_curve
    result = run_candidate_in_sandbox(
        _IMPORT_CRASH_SOURCE, time, flux, flux_err, timeout_seconds=30.0
    )

    assert result.error is not None
    assert result.timed_out is False
    assert result.detection_result is None
    # _run()'s try/except catches the candidate's exec() raising, so this crash is reported via
    # the structured `error` field, not a stderr traceback -- but stdout/stderr must still be
    # populated strings (not None) on this path, same as every other SandboxResult.
    assert result.stdout == ""
    assert result.stderr == ""


def test_attribute_chain_os_access_is_blocked(small_curve):
    time, flux, flux_err = small_curve
    result = run_candidate_in_sandbox(
        _SYS_MODULES_OS_SOURCE, time, flux, flux_err, timeout_seconds=30.0
    )

    assert result.detection_result is None
    assert result.error is not None
    assert "SandboxViolation" in result.error or "blocked" in result.error.lower()


def test_file_read_is_allowed(small_curve, tmp_path):
    """Policy: reads are allowed, writes are blocked -- a first implementation blocked all file
    access unconditionally, which is more secure on paper but broke real library behavior (e.g.
    scikit-learn's internal metadata reads during .fit()). See worker.py's policy comment for the
    full reasoning; this confirms reads actually work now."""
    secret_path = tmp_path / "readable.txt"
    secret_path.write_text("hello from outside the sandbox")
    source = _FILE_READ_SOURCE_TEMPLATE.format(path=str(secret_path))

    time, flux, flux_err = small_curve
    result = run_candidate_in_sandbox(source, time, flux, flux_err, timeout_seconds=30.0)

    assert result.error is None
    assert result.detection_result is not None
    assert result.detection_result.metadata["contents"] == "hello from outside the sandbox"


def test_file_write_is_still_blocked(small_curve):
    time, flux, flux_err = small_curve
    result = run_candidate_in_sandbox(
        _FILE_WRITE_SOURCE, time, flux, flux_err, timeout_seconds=30.0
    )

    assert result.detection_result is None
    assert result.error is not None
    assert "SandboxViolation" in result.error or "blocked" in result.error.lower()


def test_non_primitive_metadata_is_stripped_not_passed_through(small_curve):
    time, flux, flux_err = small_curve
    result = run_candidate_in_sandbox(
        _BAD_METADATA_SOURCE, time, flux, flux_err, timeout_seconds=30.0
    )

    assert result.error is None
    assert result.metadata_rejected is True
    # Non-primitive values are stripped; primitive ones are kept (unless the whole block is
    # oversized, in which case it's cleared entirely).
    assert "leaked" not in result.detection_result.metadata
    assert result.detection_result.metadata.get("note") == "should be stripped"


def test_large_stdout_is_captured_and_capped(small_curve):
    time, flux, flux_err = small_curve
    result = run_candidate_in_sandbox(
        _LARGE_STDOUT_SOURCE, time, flux, flux_err, timeout_seconds=30.0
    )

    assert result.error is None
    assert len(result.stdout) <= 4096
    assert result.stdout_truncated is True


def test_small_stdout_is_captured_in_full_not_truncated(small_curve):
    time, flux, flux_err = small_curve
    result = run_candidate_in_sandbox(
        _SMALL_STDOUT_SOURCE, time, flux, flux_err, timeout_seconds=30.0
    )

    assert result.error is None
    assert "hello from candidate" in result.stdout
    assert result.stdout_truncated is False


def test_stderr_is_captured(small_curve):
    time, flux, flux_err = small_curve
    result = run_candidate_in_sandbox(
        _STDERR_WARNING_SOURCE, time, flux, flux_err, timeout_seconds=30.0
    )

    assert result.error is None
    assert "a specific warning message" in result.stderr
    assert result.stderr_truncated is False


# Reads os.environ via sys.modules (same access path as _SYS_MODULES_OS_SOURCE above -- env
# READS are deliberately not neutered, only dangerous callables are) and echoes the BLAS cap
# back through metadata so the assertion sees what the subprocess actually saw.
_ENV_ECHO_SOURCE = """
import sys
from meridia.detectors.base import Candidate, DetectionResult

class EnvEcho:
    name = "env_echo"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        omp = sys.modules["os"].environ.get("OMP_NUM_THREADS", "unset")
        openblas = sys.modules["os"].environ.get("OPENBLAS_NUM_THREADS", "unset")
        return DetectionResult(
            detector_name=self.name, detector_version=self.version,
            candidates=[], runtime_seconds=0.0,
            metadata={"omp": omp, "openblas": openblas},
        )

DETECTOR = EnvEcho()
"""


def test_minimal_env_caps_blas_threads_and_still_excludes_secrets(monkeypatch):
    """The five BLAS/OpenMP thread-cap vars must all be "1", and adding them must not weaken
    the existing secret-isolation property of _minimal_env (no inherited API keys)."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-should-not-leak")
    env = _minimal_env()

    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        assert env[key] == "1"
    assert set(_SINGLE_THREADED_BLAS_ENV) <= set(env)
    assert "ANTHROPIC_API_KEY" not in env


def test_sandbox_subprocess_sees_single_threaded_blas_env(small_curve):
    """End-to-end: the caps reach the actual worker subprocess (env is applied at Popen, before
    the worker imports numpy, so OpenBLAS's pool is sized 1 from the start)."""
    time, flux, flux_err = small_curve
    result = run_candidate_in_sandbox(_ENV_ECHO_SOURCE, time, flux, flux_err, timeout_seconds=30.0)

    assert result.error is None
    assert result.detection_result.metadata["omp"] == "1"
    assert result.detection_result.metadata["openblas"] == "1"


def test_sandbox_subprocess_is_set_below_normal_priority(small_curve, monkeypatch):
    """The worker process gets below-normal priority right after spawn (keeps the dev machine
    usable while sandboxes saturate cores). Recorded via a wrapper rather than asserting the OS
    state of the short-lived real process."""
    import meridia.sandbox.runner as runner_module

    nice_calls: list[tuple[int, object]] = []
    real_process_cls = runner_module.psutil.Process

    class RecordingProcess(real_process_cls):
        def nice(self, value=None):
            if value is not None:
                nice_calls.append((self.pid, value))
            return super().nice(value)

    monkeypatch.setattr(runner_module.psutil, "Process", RecordingProcess)

    time, flux, flux_err = small_curve
    result = run_candidate_in_sandbox(_VALID_SOURCE, time, flux, flux_err, timeout_seconds=30.0)

    assert result.error is None
    assert len(nice_calls) == 1
    expected = getattr(runner_module.psutil, "BELOW_NORMAL_PRIORITY_CLASS", 5)
    assert nice_calls[0][1] == expected


def test_priority_call_failure_does_not_fail_the_evaluation(small_curve, monkeypatch):
    """A refused/raced priority call is swallowed -- the evaluation must proceed normally."""
    import psutil as psutil_module

    import meridia.sandbox.runner as runner_module

    real_process_cls = runner_module.psutil.Process

    class NiceRaises(real_process_cls):
        def nice(self, value=None):
            raise psutil_module.NoSuchProcess(self.pid)

    monkeypatch.setattr(runner_module.psutil, "Process", NiceRaises)

    time, flux, flux_err = small_curve
    result = run_candidate_in_sandbox(_VALID_SOURCE, time, flux, flux_err, timeout_seconds=30.0)

    assert result.error is None
    assert result.detection_result is not None


def _spawn_process_tree(depth: int):
    """Real 3-level `python -c ...` process tree (grandparent -> parent -> child), each level
    sleeping so all three are alive simultaneously. Returns the grandparent Popen handle; the
    tree self-terminates after 30s if the test somehow fails to clean it up."""
    import subprocess as _subprocess
    import sys as _sys

    script = (
        "import subprocess, sys, time; "
        "p = subprocess.Popen([sys.executable, '-c', "
        '"import subprocess, sys, time; '
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        'time.sleep(30)"]); '
        "time.sleep(30)"
    )
    return _subprocess.Popen([_sys.executable, "-c", script])


def test_kill_process_tree_kills_grandchildren_not_just_direct_child():
    """The exact failure mode this session traced a live `evolve` stall to: on this machine a
    sandbox invocation can spawn as a multi-level process tree (parent-relaunch behavior plus
    antivirus behavioral re-supervision), and `proc.kill()` alone only terminates the direct
    child, orphaning the rest to keep running/consuming resources indefinitely. Verifies all
    three levels of a real process tree are gone after `_kill_process_tree`, not just the one
    whose pid was passed in."""
    import time as _time

    import psutil as _psutil

    grandparent = _spawn_process_tree(depth=3)
    try:
        # Wait for the tree to actually materialize (each level's Popen call must run).
        deadline = _time.monotonic() + 10.0
        descendants = []
        while _time.monotonic() < deadline:
            try:
                descendants = _psutil.Process(grandparent.pid).children(recursive=True)
            except _psutil.NoSuchProcess:
                descendants = []
            if len(descendants) >= 2:  # child + grandchild both spawned
                break
            _time.sleep(0.2)
        assert len(descendants) >= 2, "process tree did not fully materialize in time"
        all_pids = [grandparent.pid] + [d.pid for d in descendants]

        _kill_process_tree(grandparent.pid)

        # A killed process is "dead" for this test's purposes once it's gone OR a zombie -- on
        # POSIX, a grandchild killed via psutil (not through this test's own subprocess.Popen)
        # gets re-parented to init once its immediate parent is also killed, and briefly shows
        # up as a zombie (still SIGKILL'd, consuming no CPU/memory, just not yet reaped by its
        # new parent) rather than vanishing from the process table instantly. Windows has no
        # zombie concept -- pid_exists() alone already goes False there.
        def _effectively_dead(pid: int) -> bool:
            if not _psutil.pid_exists(pid):
                return True
            try:
                return _psutil.Process(pid).status() == _psutil.STATUS_ZOMBIE
            except _psutil.NoSuchProcess:
                return True

        deadline = _time.monotonic() + 10.0
        while _time.monotonic() < deadline:
            if all(_effectively_dead(pid) for pid in all_pids):
                break
            _time.sleep(0.2)
        still_alive = [pid for pid in all_pids if not _effectively_dead(pid)]
        assert still_alive == [], f"process(es) survived _kill_process_tree: {still_alive}"
    finally:
        if grandparent.poll() is None:
            grandparent.kill()
        grandparent.wait(timeout=5.0)


def test_kill_process_tree_on_already_exited_pid_does_not_raise():
    """Race safety: a pid that's already gone by the time we try to enumerate/kill its children
    (NoSuchProcess) must be a silent no-op, not an exception -- this runs on the sandbox's
    timeout/memory-limit hot path and must never fail the evaluation itself."""
    import subprocess as _subprocess
    import sys as _sys

    proc = _subprocess.Popen([_sys.executable, "-c", "pass"])
    proc.wait(timeout=5.0)  # already exited
    _kill_process_tree(proc.pid)  # must not raise


def test_tmp_dir_root_places_scratch_dir_under_the_given_directory(small_curve, tmp_path):
    """`evolution/funnel.py` passes a dedicated `<cache_dir>/sandbox_tmp` so the antivirus
    exclusion added for this session's stall investigation can stay scoped to exactly where
    untrusted candidate code executes, instead of covering the whole OS temp folder."""
    import meridia.sandbox.runner as runner_module

    captured_dirs: list[str] = []
    real_tmpdir_cls = runner_module.tempfile.TemporaryDirectory

    class RecordingTemporaryDirectory(real_tmpdir_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured_dirs.append(self.name)

    monkeypatch_target = "tempfile.TemporaryDirectory"
    import unittest.mock as _mock

    with _mock.patch(monkeypatch_target, RecordingTemporaryDirectory):
        time, flux, flux_err = small_curve
        result = run_candidate_in_sandbox(
            _VALID_SOURCE, time, flux, flux_err, timeout_seconds=30.0, tmp_dir_root=tmp_path
        )

    assert result.error is None
    assert len(captured_dirs) == 1
    assert str(tmp_path) in captured_dirs[0]


_RNG_SOURCE = """
import random
import numpy as np
from meridia.detectors.base import Candidate, DetectionResult

class RngUser:
    name = "rng_user"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        keys = {"weak", "moderate", "easy", "control"}
        joined = ",".join(sorted(keys))  # sorted -> not itself a hash-order probe
        unsorted_joined = ",".join(keys)  # PYTHONHASHSEED-sensitive iteration order
        score = float(np.random.rand()) + random.random()
        candidate = Candidate(
            period_days=3.5, epoch_btjd=float(time[0]), duration_days=0.1,
            depth_ppm=1000.0, score=score, rank=1,
        )
        return DetectionResult(
            detector_name=self.name, detector_version=self.version,
            candidates=[candidate], runtime_seconds=0.0,
            metadata={"joined": joined, "unsorted_joined": unsorted_joined},
        )

DETECTOR = RngUser()
"""

_NAN_SCORE_SOURCE = """
from meridia.detectors.base import Candidate, DetectionResult

class NanScorer:
    name = "nan_scorer"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        candidate = Candidate.model_construct(
            period_days=3.5, epoch_btjd=float(time[0]), duration_days=0.1,
            depth_ppm=1000.0, score=float("{value}"), rank=1,
        )
        return DetectionResult(
            detector_name=self.name, detector_version=self.version,
            candidates=[candidate], runtime_seconds=0.0, metadata={{}},
        )

DETECTOR = NanScorer()
"""


def test_rng_and_hash_seeding_are_deterministic_across_runs(small_curve):
    """worker.py seeds both `random`/`numpy.random` and pins PYTHONHASHSEED per item -- two
    independent sandbox runs of the SAME candidate against the SAME input must be bit-identical,
    including a candidate's own RNG draws and its dict/set iteration order."""
    time, flux, flux_err = small_curve
    result_a = run_candidate_in_sandbox(_RNG_SOURCE, time, flux, flux_err, timeout_seconds=30.0)
    result_b = run_candidate_in_sandbox(_RNG_SOURCE, time, flux, flux_err, timeout_seconds=30.0)

    assert result_a.error is None
    assert result_b.error is None
    assert (
        result_a.detection_result.candidates[0].score
        == result_b.detection_result.candidates[0].score
    )
    assert (
        result_a.detection_result.metadata["unsorted_joined"]
        == result_b.detection_result.metadata["unsorted_joined"]
    )


def test_candidate_emitting_nan_score_via_model_construct_yields_error_not_hang(small_curve):
    """A candidate that bypasses Candidate's own validation (model_construct) to emit a NaN score
    only fails validation on the PARENT side, after round-tripping through JSON -- must come back
    as an error SandboxResult, not hang or raise out of run_candidate_in_sandbox."""
    time, flux, flux_err = small_curve
    source = _NAN_SCORE_SOURCE.format(value="nan")
    result = run_candidate_in_sandbox(source, time, flux, flux_err, timeout_seconds=30.0)

    assert result.detection_result is None
    assert result.error is not None
    assert result.timed_out is False


def test_candidate_emitting_inf_score_via_model_construct_yields_error_not_hang(small_curve):
    time, flux, flux_err = small_curve
    source = _NAN_SCORE_SOURCE.format(value="inf")
    result = run_candidate_in_sandbox(source, time, flux, flux_err, timeout_seconds=30.0)

    assert result.detection_result is None
    assert result.error is not None
    assert result.timed_out is False


def test_candidate_constructed_with_nan_score_in_process_raises_immediately():
    from pydantic import ValidationError

    from meridia.detectors.base import Candidate

    with pytest.raises(ValidationError):
        Candidate(
            period_days=3.5,
            epoch_btjd=0.0,
            duration_days=0.1,
            depth_ppm=1000.0,
            score=float("nan"),
            rank=1,
        )

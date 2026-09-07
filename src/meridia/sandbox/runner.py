from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time as time_module
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil
from pydantic import ValidationError

from meridia.detectors.base import DetectionResult
from meridia.sandbox._pid_registry import (
    _ACTIVE_PIDS,  # noqa: F401 -- re-exported for any existing external reference
    _ACTIVE_PIDS_LOCK,  # noqa: F401
    _SINGLE_THREADED_BLAS_ENV,  # noqa: F401 -- re-exported; tests/test_sandbox_runner.py imports this
    _kill_process_tree,
    apply_below_normal_priority,
    kill_all_active_sandboxes,  # noqa: F401 -- re-exported, cli/main.py imports this name
    minimal_env,
    register_pid,
    unregister_pid,
)

# Backward-compat alias -- tests/test_sandbox_runner.py imports the old private name directly.
_minimal_env = minimal_env

_DEFAULT_MEMORY_LIMIT_MB = 512.0


# Hard cap on captured stdout/stderr, applied unconditionally regardless of how much the
# candidate actually printed -- same "hard cap + truncation flag" shape as
# sandbox/worker.py's _MAX_METADATA_BYTES (2048), just roomier since this is free-text
# (tracebacks, print debugging) rather than curated primitives. This is a disclosed
# exfiltration/DoS mitigation, not just a size optimization: a candidate with file-read
# access (see worker.py's file-access-policy docstring) could attempt to print() file
# contents instead of stuffing them into DetectionResult.metadata, or try to print
# unbounded output to exhaust memory/disk on the orchestrator -- see README Limitations.
_MAX_CAPTURED_OUTPUT_BYTES = 4096


@dataclass
class SandboxResult:
    detection_result: DetectionResult | None
    error: str | None
    timed_out: bool
    memory_killed: bool
    elapsed_seconds: float
    metadata_rejected: bool = False
    stdout: str = ""
    stderr: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    # Set only by CandidateWorkerPool (sandbox/pool.py) when a worker is force-killed mid-item
    # because the POOL is shutting down (Ctrl-C, or the crash-fast-path's `pool.shutdown()`) --
    # NOT a real crash/timeout from the candidate's own code. `_run_stage` skips these entirely
    # (no on_evaluation emission, no crash-count contribution) so a pool teardown never inflates a
    # future resume's crash-fraction gate.
    killed_by_shutdown: bool = False


def _cap_output(data: bytes) -> tuple[str, bool]:
    truncated = len(data) > _MAX_CAPTURED_OUTPUT_BYTES
    text = data[:_MAX_CAPTURED_OUTPUT_BYTES].decode("utf-8", errors="replace")
    return text, truncated


def run_candidate_in_sandbox(
    source: str,
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray | None,
    timeout_seconds: float,
    memory_limit_mb: float = _DEFAULT_MEMORY_LIMIT_MB,
    tmp_dir_root: Path | None = None,
) -> SandboxResult:
    """Run a single candidate detector against one light curve, out of process. `timeout_seconds`
    is a per-invocation cap -- callers running a candidate across many stars/cases (see
    evolution/funnel.py) are responsible for their own cumulative budget.

    `tmp_dir_root`: directory the per-invocation scratch dir is created under (default `None` =
    the OS temp root, matching prior behavior -- used by direct callers/tests). `evolution/funnel.py`
    passes a dedicated `<cache_dir>/sandbox_tmp` so a targeted antivirus path exclusion (this
    session's live-hang investigation, 2026-08-23) can cover exactly where untrusted
    LLM-generated candidate code gets written and executed, instead of excluding the whole OS
    temp folder (a real security regression -- excludes everything else that lands there too)."""
    if tmp_dir_root is not None:
        tmp_dir_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_dir_root) as tmp_dir:
        tmp_path = Path(tmp_dir)
        candidate_path = tmp_path / "candidate.py"
        candidate_path.write_text(source, encoding="utf-8")

        input_path = tmp_path / "input.npz"
        np.savez(
            input_path,
            time=time,
            flux=flux,
            flux_err=flux_err if flux_err is not None else np.array([]),
        )
        output_path = tmp_path / "output.json"

        cmd = [
            sys.executable,
            "-m",
            "meridia.sandbox.worker",
            str(candidate_path),
            str(input_path),
            str(output_path),
        ]

        start = time_module.perf_counter()
        proc = subprocess.Popen(
            cmd,
            cwd=tmp_dir,
            env=minimal_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        register_pid(proc.pid)
        apply_below_normal_priority(proc.pid)

        memory_killed = False
        stop_event = threading.Event()

        def _watchdog() -> None:
            nonlocal memory_killed
            try:
                ps_proc = psutil.Process(proc.pid)
            except psutil.NoSuchProcess:
                return
            while not stop_event.wait(0.1):
                try:
                    rss_mb = ps_proc.memory_info().rss / (1024.0 * 1024.0)
                except psutil.NoSuchProcess:
                    return
                if rss_mb > memory_limit_mb:
                    memory_killed = True
                    _kill_process_tree(proc.pid)
                    return

        watchdog = threading.Thread(target=_watchdog, daemon=True)
        watchdog.start()

        timed_out = False
        try:
            stdout_bytes, stderr_bytes = proc.communicate(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_process_tree(proc.pid)
            stdout_bytes, stderr_bytes = proc.communicate()
        finally:
            stop_event.set()
            watchdog.join(timeout=1.0)
            unregister_pid(proc.pid)

        elapsed = time_module.perf_counter() - start
        stdout, stdout_truncated = _cap_output(stdout_bytes or b"")
        stderr, stderr_truncated = _cap_output(stderr_bytes or b"")

        if timed_out:
            return SandboxResult(
                None,
                "sandbox timed out",
                True,
                memory_killed,
                elapsed,
                stdout=stdout,
                stderr=stderr,
                stdout_truncated=stdout_truncated,
                stderr_truncated=stderr_truncated,
            )
        if memory_killed:
            return SandboxResult(
                None,
                "sandbox exceeded memory limit",
                False,
                True,
                elapsed,
                stdout=stdout,
                stderr=stderr,
                stdout_truncated=stdout_truncated,
                stderr_truncated=stderr_truncated,
            )
        if not output_path.exists():
            return SandboxResult(
                None,
                "sandbox produced no output (crashed)",
                False,
                False,
                elapsed,
                stdout=stdout,
                stderr=stderr,
                stdout_truncated=stdout_truncated,
                stderr_truncated=stderr_truncated,
            )

        payload = json.loads(output_path.read_text(encoding="utf-8"))
        if payload.get("status") != "ok":
            return SandboxResult(
                None,
                payload.get("error", "unknown sandbox error"),
                False,
                False,
                elapsed,
                stdout=stdout,
                stderr=stderr,
                stdout_truncated=stdout_truncated,
                stderr_truncated=stderr_truncated,
            )

        try:
            detection_result = DetectionResult.model_validate(payload["detection_result"])
        except ValidationError as exc:
            # A candidate that bypasses Candidate's own validation (e.g. via `model_construct`)
            # can hand back a NaN/inf score that only fails validation HERE, on the parent side,
            # after round-tripping through JSON (json.dumps emits a literal NaN token by default,
            # and json.loads accepts it back). Must not let this escape as an unhandled exception
            # -- there is no caller-side try/except around this function, so an uncaught raise
            # here would propagate into whatever thread called it with nothing to resolve a
            # pending future, hanging that item forever instead of failing it.
            return SandboxResult(
                None,
                f"invalid detection result: {exc}",
                False,
                False,
                elapsed,
                stdout=stdout,
                stderr=stderr,
                stdout_truncated=stdout_truncated,
                stderr_truncated=stderr_truncated,
            )
        return SandboxResult(
            detection_result,
            None,
            False,
            False,
            elapsed,
            metadata_rejected=bool(payload.get("metadata_rejected")),
            stdout=stdout,
            stderr=stderr,
            stdout_truncated=stdout_truncated,
            stderr_truncated=stderr_truncated,
        )

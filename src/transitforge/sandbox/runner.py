from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time as time_module
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil

from transitforge.detectors.base import DetectionResult

_DEFAULT_MEMORY_LIMIT_MB = 512.0

# Registry of currently in-flight sandbox subprocess PIDs (2026-08-23, Ctrl-C investigation).
# Python delivers SIGINT/KeyboardInterrupt to the main thread only; a worker thread blocked in
# `proc.communicate()` below is otherwise unreachable until its own `timeout_seconds` expires, no
# matter how many times Ctrl-C is pressed -- the observed "Ctrl-C looks like it worked but the
# process (and its sandbox children) are still alive" behavior. `evolve`'s CLI installs a real
# SIGINT handler (cli/main.py) that calls `kill_all_active_sandboxes()` synchronously, unblocking
# every pending `communicate()` immediately so shutdown is prompt instead of waiting out timeouts.
_ACTIVE_PIDS: set[int] = set()
_ACTIVE_PIDS_LOCK = threading.Lock()


def kill_all_active_sandboxes() -> None:
    """Force-kill every sandbox subprocess currently in flight. Best-effort, like
    `_kill_process_tree`: a PID that already exited is simply skipped."""
    with _ACTIVE_PIDS_LOCK:
        pids = list(_ACTIVE_PIDS)
    for pid in pids:
        _kill_process_tree(pid)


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


def _cap_output(data: bytes) -> tuple[str, bool]:
    truncated = len(data) > _MAX_CAPTURED_OUTPUT_BYTES
    text = data[:_MAX_CAPTURED_OUTPUT_BYTES].decode("utf-8", errors="replace")
    return text, truncated


def _kill_process_tree(pid: int) -> None:
    """Best-effort: kill `pid` and every descendant, not just the direct child.

    Live investigation (2026-08-23) found every `python -m transitforge.sandbox.worker`
    invocation on this machine actually spawns as a PARENT+CHILD pair of OS processes with an
    identical command line -- confirmed independent of this codebase (a venv-launcher artifact,
    likely compounded by antivirus real-time behavioral monitoring re-launching a supervised
    copy of a killed CPU-pinning process for ~15-20s before giving up). `proc.kill()` alone only
    terminates the direct child `subprocess.Popen` tracks, silently orphaning the real worker
    (and anything relaunched around it) to keep consuming CPU/process-creation resources
    indefinitely on every timeout/memory-limit kill -- the leading suspect for the live `evolve`
    stalls this session traced to sustained resource pressure rather than a code deadlock.
    Children are killed before the parent so nothing has a chance to be re-parented in between;
    every failure mode (already exited, access denied) is swallowed, matching this module's
    existing best-effort kill pattern -- a failed cleanup must never fail the evaluation."""
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    try:
        children = parent.children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    for child in children:
        try:
            child.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    try:
        parent.kill()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass


# BLAS/OpenMP thread pools capped to 1 per sandbox subprocess (2026-08-23). With up to
# max_concurrent_candidates x max_concurrent_evaluations_per_candidate sandboxes alive at once,
# each process's default cpu_count()-sized OpenBLAS/OpenMP pool could oversubscribe the CPU the
# moment a candidate leans on threaded numpy.linalg ops (matmul/svd/lstsq/eig); parallelism in
# this pipeline comes from process count, one single-threaded process per eval slot. Live
# measurement of a real run found current BLS-style candidates busy on exactly 1 of their 21
# threads (the other 20 an idle OpenBLAS pool), so today this is preventive, not curative --
# it pins down the concurrency model before a linalg-heavy candidate can thrash it.
# Deliberately hardcoded, not configurable: a knob reintroduces the pathology and adds a
# fidelity variable (threaded BLAS is also not bit-reproducible across thread counts).
_SINGLE_THREADED_BLAS_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}


def _minimal_env() -> dict:
    """Explicit minimal environment: no inherited secrets (ANTHROPIC_API_KEY etc.), just what's
    needed for a Python subprocess to start and for numpy/scipy/pandas/astropy to import cleanly
    on Windows (astropy resolves a per-user config directory via USERPROFILE/HOME at import
    time and raises if it can't), plus single-threaded BLAS/OpenMP caps (see
    _SINGLE_THREADED_BLAS_ENV above)."""
    env = {}
    for key in (
        "PATH",
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "APPDATA",
        "LOCALAPPDATA",
    ):
        value = os.environ.get(key)
        if value:
            env[key] = value
    env.update(_SINGLE_THREADED_BLAS_ENV)
    return env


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
            "transitforge.sandbox.worker",
            str(candidate_path),
            str(input_path),
            str(output_path),
        ]

        start = time_module.perf_counter()
        proc = subprocess.Popen(
            cmd,
            cwd=tmp_dir,
            env=_minimal_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        with _ACTIVE_PIDS_LOCK:
            _ACTIVE_PIDS.add(proc.pid)

        # Sandbox workers run below-normal priority (2026-08-23): with up to 6 of them saturating
        # cores, normal priority made the dev machine sluggish alongside a live run -- the
        # documented reason max_concurrent_candidates was lowered 4 -> 3 in budgets.yaml. Letting
        # the OS deprioritize them keeps the machine usable instead of paying for it in
        # throughput. Best-effort: a worker that crashed at startup is already gone (NoSuchProcess)
        # and a refused call must never fail the evaluation itself. BELOW_NORMAL_PRIORITY_CLASS
        # exists only on Windows; POSIX (the eventual rented-CPU 500-star environment) uses the
        # roughly equivalent niceness 5.
        try:
            psutil.Process(proc.pid).nice(
                psutil.BELOW_NORMAL_PRIORITY_CLASS
                if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS")
                else 5
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            pass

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
            with _ACTIVE_PIDS_LOCK:
                _ACTIVE_PIDS.discard(proc.pid)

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

        detection_result = DetectionResult.model_validate(payload["detection_result"])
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

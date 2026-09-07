"""Shared PID registry + process-tree kill helpers, used by BOTH one-shot sandbox invocations
(runner.py) and persistent candidate worker pools (pool.py). Hoisted out of runner.py
(2026-08-23, persistent-pool work) so a `CandidateWorkerPool`'s worker PIDs land in the exact
same registry the SIGINT handler already drains -- a second, separate registry here would
silently reintroduce the "Ctrl-C doesn't actually stop everything" bug PR #29 fixed, specifically
for the code path (persistent pools) about to become the majority of runtime.
"""

from __future__ import annotations

import os
import threading

import psutil

# Registry of currently in-flight sandbox subprocess PIDs (2026-08-23, Ctrl-C investigation).
# Python delivers SIGINT/KeyboardInterrupt to the main thread only; a worker thread blocked in a
# native wait (`proc.communicate()`, or a persistent worker's blocking protocol `readline()`) is
# otherwise unreachable until its own timeout expires, no matter how many times Ctrl-C is pressed
# -- the observed "Ctrl-C looks like it worked but the process (and its sandbox children) are
# still alive" behavior. `evolve`'s CLI installs a real SIGINT handler (cli/main.py) that calls
# `kill_all_active_sandboxes()` synchronously, unblocking every pending wait immediately so
# shutdown is prompt instead of waiting out timeouts.
_ACTIVE_PIDS: set[int] = set()
_ACTIVE_PIDS_LOCK = threading.Lock()


__all__ = [
    "register_pid",
    "unregister_pid",
    "kill_all_active_sandboxes",
    "minimal_env",
    "apply_below_normal_priority",
]


def register_pid(pid: int) -> None:
    with _ACTIVE_PIDS_LOCK:
        _ACTIVE_PIDS.add(pid)


def unregister_pid(pid: int) -> None:
    with _ACTIVE_PIDS_LOCK:
        _ACTIVE_PIDS.discard(pid)


def kill_all_active_sandboxes() -> None:
    """Force-kill every sandbox subprocess currently in flight (one-shot invocations AND
    persistent pool workers alike -- both register into this same set). Best-effort, like
    `_kill_process_tree`: a PID that already exited is simply skipped."""
    with _ACTIVE_PIDS_LOCK:
        pids = list(_ACTIVE_PIDS)
    for pid in pids:
        _kill_process_tree(pid)


def _kill_process_tree(pid: int) -> None:
    """Best-effort: kill `pid` and every descendant, not just the direct child.

    Live investigation (2026-08-23) found every `python -m meridia.sandbox.worker`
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

# Pinning str/bytes hash randomization (2026-09, determinism hardening): worker.py seeds
# `random`/`numpy.random` per item, but that alone does not make dict/set iteration order
# deterministic across worker processes -- CPython randomizes str/bytes hashing per-process by
# default (PYTHONHASHSEED unset = a fresh random seed each process start). A candidate iterating
# a `set`/`dict` keyed by strings would still observe different iteration order, and therefore
# potentially different output, across otherwise-identical worker processes without this.
_DETERMINISTIC_HASH_SEED_ENV = {"PYTHONHASHSEED": "0"}


def minimal_env() -> dict:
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
        "PYTHONPATH",
    ):
        value = os.environ.get(key)
        if value:
            env[key] = value
    env.update(_SINGLE_THREADED_BLAS_ENV)
    env.update(_DETERMINISTIC_HASH_SEED_ENV)
    return env


def apply_below_normal_priority(pid: int) -> None:
    """Sandbox workers run below-normal priority (2026-08-23): with several saturating cores,
    normal priority made the dev machine sluggish alongside a live run. Best-effort: a worker
    that crashed at startup is already gone (NoSuchProcess) and a refused call must never fail
    the evaluation itself. BELOW_NORMAL_PRIORITY_CLASS exists only on Windows; POSIX uses the
    roughly equivalent niceness 5."""
    try:
        psutil.Process(pid).nice(
            psutil.BELOW_NORMAL_PRIORITY_CLASS
            if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS")
            else 5
        )
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
        pass

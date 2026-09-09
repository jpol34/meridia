"""`CandidateWorkerPool` -- a pool of PERSISTENT worker subprocesses spawned ONCE per candidate,
replacing `run_candidate_in_sandbox`'s one-fresh-interpreter-per-evaluation model for the funnel's
hot path (evolution/funnel.py). See sandbox/worker.py's `--persistent` mode for the child side of
this protocol.

Isolation boundary: a worker may be reused across every (star, case, seed) evaluation of the SAME
candidate (that's the entire point -- it amortizes the ~0.9s/eval CPython-startup + numpy/scipy/
astropy import tax measured by scripts/benchmark_eval_throughput.py), but a `CandidateWorkerPool`
must NEVER be shared across two different candidates' LLM-generated code. Enforced structurally:
`evolution/loop.py` is the only place one is constructed, scoped to one `run_funnel(...)` call via
a `with` block.

Dispatch is work-stealing via a plain `queue.Queue` + one dedicated dispatcher thread per worker
subprocess: a worker that finishes immediately goes straight back to `queue.get()` and picks up
the next queued item, with no lock-step batch barrier. This IS the work-stealing property --
`queue.Queue` + N consumer threads gives it for free, no custom algorithm needed.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time as time_module
import uuid
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import psutil

from meridia.sandbox._pid_registry import (
    _kill_process_tree,
    apply_below_normal_priority,
    minimal_env,
    register_pid,
    unregister_pid,
)
from meridia.sandbox.runner import SandboxResult

_DEFAULT_MEMORY_LIMIT_MB = 512.0
_MONITOR_POLL_SECONDS = 0.1
_SHUTDOWN_GRACE_SECONDS = 2.0

# --- P4-2: shared .npz materialization (OFF by default) ------------------------------------------
# Today every item writes its own `.npz` into the candidate's private scratch dir and deletes it
# after the evaluation. But the file's CONTENT is a pure function of
# `(tic_id, resolved_sector, case.label, sd)` and is byte-identical across every candidate that
# evaluates the same triple -- so across a generation of 8 candidates the same arrays are
# serialized to disk 8 times and thrown away 8 times.
#
# Enabling this points every candidate at one shared, run-independent file per key, written once
# (write-to-temp + os.replace, so a concurrent reader sees whole-or-nothing) and NOT deleted after
# use. Two things that are genuinely different afterwards, neither of them free:
#
#   1. **The isolation boundary widens** from a per-candidate scratch dir to a directory shared by
#      every candidate in the run. Within the sandbox's existing policy -- worker.py blocks WRITES
#      and allows READS, deliberately (see its file-access policy comment) -- so a candidate can
#      read another candidate's input arrays, which are already derived from the same public MAST
#      data it is being scored on, and cannot write to them. It is still a wider surface than a
#      private directory, and it is stated here rather than left implicit.
#   2. **It shortens the measured in-worker `elapsed_seconds`** via a warmer page cache. That is
#      the same wall-clock mechanism P4-4 is gated on, in the favorable direction -- fewer items
#      near the timeout, not more. Favorable is not the same as neutral: an item that would have
#      timed out and now does not still changes recall_by_case -> F(q) -> pauc.
#
# Hence OFF by default. Turning it on requires the pre/post check described in
# docs/RAILWAY_JOBS.md ("Measuring throughput"): `at_or_above_timeout` must not increase, and the
# observed change must be recorded. The win is also not established -- if Railway's filesystem is
# already page-cache-backed, deduplicating the writes may buy nearly nothing. Measure, don't
# assume.
_SHARED_NPZ_ENV_VAR = "MERIDIA_SHARED_NPZ"


# Salts the shared directory's name. Without it, files cached under a key that does not mention
# the preprocessing/injection versions would silently go stale the moment either version changes
# -- exactly the hazard that rules out persisting the prepared-star cache to disk without
# version-aware keys. With it, a version bump lands in a fresh directory and the old one becomes
# inert garbage (safe to delete; bounded by the number of version bumps, not by the number of
# runs). Directory size is bounded by the manifest's item universe, since keys repeat across runs.
def _shared_npz_version_salt() -> str:
    from meridia.injection.sampling import INJECTION_SCHEME_VERSION
    from meridia.preprocessing.clean import PREPROCESSING_VERSION

    digest = hashlib.sha256(
        f"{PREPROCESSING_VERSION}:{INJECTION_SCHEME_VERSION}".encode()
    ).hexdigest()
    return digest[:12]


def shared_npz_enabled() -> bool:
    """Read at pool construction, not import, so the dial is togglable in a test without
    reloading the module."""
    return os.environ.get(_SHARED_NPZ_ENV_VAR, "0").strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class _PendingItem:
    item_id: int
    item: tuple
    prepare_fn: Callable[[tuple], tuple]
    timeout_seconds: float
    future: Future
    npz_path: Path | None = None
    # Phase 3 follow-up (evolution/timeout_scaling.py): optional, called exactly once per item in
    # the dispatcher thread AFTER prepare_fn returns and BEFORE the deadline is armed, so it can key
    # off the star's actual prepared array (e.g. its sample count). None (the default) means the
    # dial is off -- every downstream site falls back to `timeout_seconds` unchanged.
    timeout_resolver: Callable[[object], float] | None = None
    # The timeout actually enforced for this item, set once by the dispatcher/inline loop right
    # before dispatch. None until then. Use `effective_timeout()`, not this field directly, so a
    # caller can't forget the pre-resolution fallback.
    resolved_timeout_seconds: float | None = None

    def effective_timeout(self) -> float:
        return (
            self.resolved_timeout_seconds
            if self.resolved_timeout_seconds is not None
            else self.timeout_seconds
        )


def _resolve_effective_timeout(pending: _PendingItem, time_arr) -> float:
    """Shared between `CandidateWorkerPool._dispatch_loop` and `_InlineSandboxPool._loop` so the
    two pools cannot drift on this logic. Called once per item, after `prepare_fn` has produced
    `time_arr` and before a deadline is armed. A resolver bug (raising, or returning a non-finite/
    non-positive value) must never lose an item -- this runs with no enclosing try/except at its
    call sites, same lesson as `_materialize_npz`'s own comment -- so it degrades to the flat
    `pending.timeout_seconds` rather than propagating. Explicitly rejects +inf/-inf, not just NaN
    and non-positive values -- a resolver bug returning inf would otherwise arm a deadline that
    never fires, hanging whatever waits on this item's future indefinitely."""
    if pending.timeout_resolver is None:
        return pending.timeout_seconds
    try:
        resolved = float(pending.timeout_resolver(time_arr))
    except Exception:  # noqa: BLE001 -- degrade to the flat timeout, never lose the item
        return pending.timeout_seconds
    if not (0.0 < resolved < float("inf")):  # non-positive, NaN, or +-inf
        return pending.timeout_seconds
    return resolved


@dataclass
class _WorkerSlot:
    """One persistent worker subprocess + its dedicated dispatcher thread. `current` tracks the
    in-flight item (if any) so the monitor thread can enforce per-item timeout/RSS without a
    thread-per-item -- one shared monitor thread scans every slot's deadline each poll tick."""

    index: int
    proc: subprocess.Popen
    stdout_reader: object  # a TextIOWrapper over proc.stdout
    lock: threading.Lock = field(default_factory=threading.Lock)
    current: _PendingItem | None = None
    deadline: float | None = None


class CandidateWorkerPool:
    """Context manager: `__enter__` spawns `n_workers` persistent workers for `candidate_source`,
    `__exit__` tears them all down. Use exactly like the `ThreadPoolExecutor(...) as executor:`
    pattern it replaces in `evolution/funnel.py`."""

    def __init__(
        self,
        candidate_source: str,
        n_workers: int,
        memory_limit_mb: float = _DEFAULT_MEMORY_LIMIT_MB,
        tmp_dir_root: Path | None = None,
        shared_npz_dir: Path | None = None,
    ) -> None:
        self._candidate_source = candidate_source
        self._n_workers = max(1, n_workers)
        self._memory_limit_mb = memory_limit_mb
        self._tmp_dir_root = tmp_dir_root
        # P4-2, off unless MERIDIA_SHARED_NPZ is set (or a caller passes an explicit directory,
        # which tests do). See the module-level comment for the two things that change when it is
        # on, and for the pre/post timeout-count check owed before it is turned on for real.
        if shared_npz_dir is not None:
            self._shared_npz_dir: Path | None = Path(shared_npz_dir)
        elif tmp_dir_root is not None and shared_npz_enabled():
            self._shared_npz_dir = Path(tmp_dir_root) / f"shared_npz_{_shared_npz_version_salt()}"
        else:
            self._shared_npz_dir = None
        self._scratch_dir: Path | None = None
        self._queue: queue.Queue[_PendingItem | None] = queue.Queue()
        self._next_id = 0
        self._id_lock = threading.Lock()
        self._workers: list[_WorkerSlot] = []
        self._dispatcher_threads: list[threading.Thread] = []
        self._shutting_down = threading.Event()
        self._monitor_stop = threading.Event()
        self._monitor_thread: threading.Thread | None = None
        self._started = False
        self._start_lock = threading.Lock()

    def __enter__(self) -> CandidateWorkerPool:
        return self

    def __exit__(self, *exc_info) -> None:
        self.shutdown()

    def start(self) -> None:
        """Spawns every worker subprocess. Called LAZILY by `submit()` on first use, not eagerly
        by `__enter__`/`__init__` -- a candidate that never actually dispatches any work (e.g. a
        caller/test that stubs out `run_funnel` entirely, or a candidate rejected at stage0 before
        `_run_stage` ever calls `pool.submit`) pays zero subprocess-spawn cost. Safe to call
        directly too (idempotent, thread-safe) for callers that want workers warm ahead of the
        first real submission."""
        with self._start_lock:
            if self._started:
                return
            self._started = True
            self._start_workers()

    def _start_workers(self) -> None:
        if self._tmp_dir_root is not None:
            self._tmp_dir_root.mkdir(parents=True, exist_ok=True)
        self._scratch_dir = Path(tempfile.mkdtemp(prefix="pool_", dir=self._tmp_dir_root))
        candidate_path = self._scratch_dir / "candidate.py"
        candidate_path.write_text(self._candidate_source, encoding="utf-8")

        for i in range(self._n_workers):
            slot = self._spawn_worker(i, candidate_path)
            self._workers.append(slot)

        for slot in self._workers:
            t = threading.Thread(target=self._dispatch_loop, args=(slot,), daemon=True)
            t.start()
            self._dispatcher_threads.append(t)

        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()

    def _spawn_worker(self, index: int, candidate_path: Path) -> _WorkerSlot:
        cmd = [
            sys.executable,
            "-m",
            "meridia.sandbox.worker",
            "--persistent",
            str(candidate_path),
        ]
        proc = subprocess.Popen(
            cmd,
            cwd=str(self._scratch_dir),
            env=minimal_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        register_pid(proc.pid)
        apply_below_normal_priority(proc.pid)
        return _WorkerSlot(index=index, proc=proc, stdout_reader=proc.stdout)

    def submit(
        self,
        item: tuple,
        prepare_fn: Callable[[tuple], tuple],
        timeout_seconds: float,
        *,
        timeout_resolver: Callable[[object], float] | None = None,
    ) -> Future:
        """`item`: a (star_entry, case, sd) work item, opaque to the pool. `prepare_fn(item)` must
        return `(time_arr, case_flux, flux_err, case_flux_result)`, raising on infra failure
        (mirrors `_PreparedStarCache.get_or_prepare_case_flux` -- called lazily inside the
        dispatcher thread that actually claims this item, NOT here, so submitting hundreds of
        items up front doesn't serialize their flux preparation onto the calling thread before
        dispatch can overlap. Resolves to `(entry, case, sd, case_flux_result, sandbox_result)` on
        success/crash, or `None` on a prepare failure (skip -- same contract `_eval_one` used to
        return) or if the item never dispatches (pool shutting down).

        `timeout_resolver` (evolution/timeout_scaling.py): optional, `(time_arr) -> seconds`,
        called once per item after `prepare_fn` resolves and before the deadline is armed. None
        (the default) is the exact pre-existing behavior -- `timeout_seconds` is used unchanged."""
        self.start()  # lazy -- first real submit() is what actually spawns worker subprocesses
        with self._id_lock:
            self._next_id += 1
            item_id = self._next_id
        future: Future = Future()
        pending = _PendingItem(
            item_id, item, prepare_fn, timeout_seconds, future, timeout_resolver=timeout_resolver
        )
        self._queue.put(pending)
        return future

    def cancel_pending(self) -> None:
        """Drain any items still queued (not yet claimed by a dispatcher thread) and resolve them
        as skipped, without touching in-flight work or killing any worker. Used by `_run_stage`'s
        stage1 crash-fast-path (and the runtime-budget trip) so items already submitted but not
        yet dispatched don't run to completion after the stage has already decided to abort --
        bounds the overshoot to whatever was already in-flight (at most `n_workers` items) instead
        of the full remaining queue."""
        drained: list[_PendingItem | None] = []
        try:
            while True:
                drained.append(self._queue.get_nowait())
        except queue.Empty:
            pass
        for pending in drained:
            if pending is None:
                self._queue.put(None)  # put shutdown sentinels back
                continue
            if not pending.future.done():
                pending.future.set_result(None)

    def _dispatch_loop(self, slot: _WorkerSlot) -> None:
        while True:
            pending = self._queue.get()
            if pending is None:
                return  # shutdown sentinel

            if self._shutting_down.is_set():
                if not pending.future.done():
                    pending.future.set_result(None)
                continue

            entry, case, sd = pending.item
            try:
                time_arr, case_flux, flux_err, case_flux_result = pending.prepare_fn(pending.item)
            except Exception:  # noqa: BLE001 -- infra failure, skip this item (matches _eval_one)
                if not pending.future.done():
                    pending.future.set_result(None)
                continue

            try:
                npz_path, is_shared = self._materialize_npz(
                    slot, pending.item, time_arr, case_flux, flux_err
                )
            except Exception:  # noqa: BLE001 -- infra failure, skip this item (matches above)
                # This runs in a dispatcher thread with no enclosing try/except at its call site,
                # and `pending.future` is only resolved AFTER materialization succeeds -- so an
                # uncaught raise here kills the thread and hangs whoever called `future.result()`
                # on it, forever. Exactly the failure mode the DetectionResult validation guard
                # further down this file was added to prevent; the same protection belongs here.
                # _materialize_npz already degrades a shared-cache OSError to a private file, so
                # reaching this point means the private write failed too (a genuinely broken
                # scratch dir) or numpy refused the payload outright.
                if not pending.future.done():
                    pending.future.set_result(None)
                continue

            pending.resolved_timeout_seconds = _resolve_effective_timeout(pending, time_arr)

            with slot.lock:
                slot.current = pending
                slot.deadline = time_module.monotonic() + pending.effective_timeout()

            sandbox_result = self._dispatch_to_worker(slot, pending, npz_path)

            with slot.lock:
                slot.current = None
                slot.deadline = None
            if not is_shared:
                npz_path.unlink(missing_ok=True)

            if sandbox_result is None:
                # Worker died/was killed by the monitor thread; _handle_worker_death already
                # resolved (or is resolving) this item's future -- nothing more to do here.
                continue

            if not pending.future.done():
                pending.future.set_result((entry, case, sd, case_flux_result, sandbox_result))

    @staticmethod
    def _shared_npz_key(item: tuple) -> str:
        """The identity of an input file: `(tic_id, resolved_sector, case.label, sd)`. Notably NOT
        the candidate -- that is the whole point, the arrays are identical for every candidate
        evaluating this triple. Hashed rather than string-formatted so a tic_id or case label
        containing a path separator cannot escape the directory."""
        entry, case, sd = item
        raw = f"{entry.tic_id}|{entry.resolved_sector}|{case.label}|{sd}"
        return hashlib.sha256(raw.encode()).hexdigest()[:32]

    def _materialize_npz(
        self, slot: _WorkerSlot, item: tuple, time_arr, case_flux, flux_err
    ) -> tuple[Path, bool]:
        """Write this item's input arrays and return `(path, is_shared)`. `is_shared` tells the
        caller whether to delete the file afterwards -- a private file is per-evaluation garbage,
        a shared one is the point.

        The shared path is created write-to-temp-then-`os.replace`, which is a single filesystem
        metadata operation: a concurrent reader (another candidate's worker, dispatched from
        another thread of this same process) sees either the complete old file or the complete new
        one, never a half-written one. `np.savez` writes a zip, so a plain truncate-and-write here
        would be readable-but-invalid for a real window under 16-32-way concurrency."""
        payload = {
            "time": time_arr,
            "flux": case_flux,
            "flux_err": flux_err if flux_err is not None else np.array([]),
        }

        if self._shared_npz_dir is None:
            npz_path = self._scratch_dir / f"item_{slot.index}_{uuid.uuid4().hex}.npz"
            np.savez(npz_path, **payload)
            return npz_path, False

        shared_path = self._shared_npz_dir / f"{self._shared_npz_key(item)}.npz"
        if shared_path.exists():
            return shared_path, True

        self._shared_npz_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self._shared_npz_dir / f".tmp_{uuid.uuid4().hex}.npz"
        try:
            np.savez(tmp_path, **payload)
            os.replace(tmp_path, shared_path)
        except Exception:  # noqa: BLE001 -- ANY shared-path failure degrades to the private path
            # Fall back to a private file rather than failing the evaluation. A shared-cache
            # problem (full disk, a permissions surprise, a racing rename on a filesystem that
            # dislikes it) must degrade to today's behavior, not lose an item -- a lost item
            # becomes a crashed row that feeds the promotion statistics. Deliberately broader
            # than OSError: the point of the dial is that turning it ON can only cost time, never
            # items, so a non-OSError serialization surprise unique to this path (it writes to a
            # temp name and renames, which the private path does not) must land on the private
            # write too, not escape into the dispatcher thread.
            tmp_path.unlink(missing_ok=True)
            npz_path = self._scratch_dir / f"item_{slot.index}_{uuid.uuid4().hex}.npz"
            np.savez(npz_path, **payload)
            return npz_path, False
        return shared_path, True

    def _dispatch_to_worker(
        self, slot: _WorkerSlot, pending: _PendingItem, npz_path: Path
    ) -> SandboxResult | None:
        dispatch_start = time_module.monotonic()
        request = {"item_id": pending.item_id, "input_path": str(npz_path)}
        try:
            slot.proc.stdin.write(json.dumps(request) + "\n")
            slot.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            return self._handle_dead_worker(slot, pending, time_module.monotonic() - dispatch_start)

        start = time_module.monotonic()
        line = slot.stdout_reader.readline()
        if not line:
            # EOF: worker died (killed by the monitor thread on timeout/RSS breach, or crashed
            # on its own). The monitor thread's `_handle_dead_worker` may already have resolved
            # this future via the timeout path; guard against double-resolution there.
            return self._handle_dead_worker(slot, pending, time_module.monotonic() - dispatch_start)

        response = json.loads(line)
        elapsed = response.get("elapsed_seconds", time_module.monotonic() - start)
        if response["status"] == "ok":
            from pydantic import ValidationError

            from meridia.detectors.base import DetectionResult

            try:
                detection_result = DetectionResult.model_validate(response["detection_result"])
            except ValidationError as exc:
                # A candidate that bypasses Candidate's own validation (e.g. via
                # `model_construct`) can hand back a NaN/inf score that only fails validation
                # HERE, on the parent side, after round-tripping through JSON (json.dumps emits
                # a literal NaN token by default, json.loads accepts it back). This call runs
                # inside a dispatcher thread with no surrounding try/except -- an uncaught raise
                # here would kill the thread and leave `pending.future` unresolved forever,
                # hanging whatever called `future.result()` on it. Fail the item instead.
                return SandboxResult(
                    None,
                    f"invalid detection result: {exc}",
                    False,
                    False,
                    elapsed,
                    stdout=response.get("stdout", ""),
                    stderr=response.get("stderr", ""),
                    stdout_truncated=bool(response.get("stdout_truncated")),
                    stderr_truncated=bool(response.get("stderr_truncated")),
                )
            return SandboxResult(
                detection_result,
                None,
                False,
                False,
                elapsed,
                metadata_rejected=bool(response.get("metadata_rejected")),
                stdout=response.get("stdout", ""),
                stderr=response.get("stderr", ""),
                stdout_truncated=bool(response.get("stdout_truncated")),
                stderr_truncated=bool(response.get("stderr_truncated")),
            )
        return SandboxResult(
            None,
            response.get("error", "unknown sandbox error"),
            False,
            False,
            elapsed,
            stdout=response.get("stdout", ""),
            stderr=response.get("stderr", ""),
            stdout_truncated=bool(response.get("stdout_truncated")),
            stderr_truncated=bool(response.get("stderr_truncated")),
        )

    def _handle_dead_worker(
        self, slot: _WorkerSlot, pending: _PendingItem, elapsed_seconds: float
    ) -> None:
        """The worker behind `slot` is gone (killed by the monitor thread, or crashed on its
        own). Resolve `pending`'s future (idempotent -- the monitor thread's timeout handler may
        have already done this), then either respawn a replacement worker into this slot (pool
        must self-heal, not silently shrink -- stage3's ~540 items make a mid-candidate worker
        loss a real scenario) or, if the pool is shutting down, leave the slot dead so this
        dispatcher thread exits on its next sentinel. Respawn is gated on `_shutting_down`
        (must-fix from adversarial review): without this gate, `kill_all_active_sandboxes()`
        (Ctrl-C) kills every pool worker, every dispatcher observes death, and -- absent the
        gate -- every dispatcher would respawn a fresh worker, silently reintroducing the exact
        "Ctrl-C doesn't actually stop everything" bug PR #29 fixed.

        `elapsed_seconds` is the caller's own wall-clock measurement of how long THIS dispatch
        attempt actually took (from `_dispatch_to_worker`'s `dispatch_start`) -- reached via a
        genuine crash (broken pipe / EOF), which can die in a fraction of a second, not only via a
        real timeout. Reported as `min(pending.effective_timeout(), elapsed_seconds)`: bounded
        above by the item's own deadline (a monitor-thread-driven timeout kill's measured elapsed
        can very slightly exceed the deadline due to the poll interval, and the deadline is the
        more meaningful number in that case), but otherwise the real wall clock -- a fast crash no
        longer gets charged a full timeout's worth of runtime budget it never actually spent
        (found in adversarial review: with per-item timeouts now scaling up to 150s, blindly
        charging the full effective timeout on every crash would inflate `max_candidate_runtime_
        seconds` accounting far more than the pre-existing flat-20s version of this same
        approximation ever did)."""
        shutting_down = self._shutting_down.is_set()
        charged_seconds = min(pending.effective_timeout(), elapsed_seconds)
        if not pending.future.done():
            pending.future.set_result(
                (
                    pending.item[0],
                    pending.item[1],
                    pending.item[2],
                    None,
                    SandboxResult(
                        None,
                        "sandbox worker died (timed out or crashed)"
                        if not shutting_down
                        else "sandbox worker killed by pool shutdown",
                        not shutting_down,
                        False,
                        charged_seconds,
                        killed_by_shutdown=shutting_down,
                    ),
                )
            )
        try:
            slot.proc.stdin.close()
        except Exception:
            pass
        unregister_pid(slot.proc.pid)
        if not self._shutting_down.is_set():
            candidate_path = self._scratch_dir / "candidate.py"
            new_slot = self._spawn_worker(slot.index, candidate_path)
            slot.proc = new_slot.proc
            slot.stdout_reader = new_slot.stdout_reader
        return None

    def _monitor_loop(self) -> None:
        while not self._monitor_stop.wait(_MONITOR_POLL_SECONDS):
            now = time_module.monotonic()
            for slot in self._workers:
                with slot.lock:
                    pending = slot.current
                    deadline = slot.deadline
                    proc = slot.proc
                timed_out = pending is not None and deadline is not None and now > deadline
                rss_exceeded = False
                if not timed_out:
                    try:
                        rss_mb = psutil.Process(proc.pid).memory_info().rss / (1024.0 * 1024.0)
                        rss_exceeded = rss_mb > self._memory_limit_mb
                    except psutil.NoSuchProcess:
                        rss_exceeded = False
                if timed_out or rss_exceeded:
                    _kill_process_tree(proc.pid)
                    if pending is not None and not pending.future.done():
                        error = (
                            "sandbox timed out" if timed_out else "sandbox exceeded memory limit"
                        )
                        pending.future.set_result(
                            (
                                pending.item[0],
                                pending.item[1],
                                pending.item[2],
                                None,
                                SandboxResult(
                                    None,
                                    error,
                                    timed_out,
                                    rss_exceeded,
                                    pending.effective_timeout(),
                                ),
                            )
                        )

    def shutdown(self) -> None:
        if self._shutting_down.is_set():
            return
        self._shutting_down.set()
        for _ in self._workers:
            self._queue.put(None)

        for slot in self._workers:
            try:
                slot.proc.stdin.write(json.dumps({"cmd": "stop"}) + "\n")
                slot.proc.stdin.flush()
            except Exception:
                pass

        for t in self._dispatcher_threads:
            t.join(timeout=_SHUTDOWN_GRACE_SECONDS)

        deadline = time_module.monotonic() + _SHUTDOWN_GRACE_SECONDS
        for slot in self._workers:
            remaining = max(0.0, deadline - time_module.monotonic())
            try:
                slot.proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                pass
        for slot in self._workers:
            if slot.proc.poll() is None:
                _kill_process_tree(slot.proc.pid)
            unregister_pid(slot.proc.pid)

        self._monitor_stop.set()
        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=1.0)

        # Remove this candidate's scratch dir (candidate.py + any leftover per-item npz files) --
        # `tempfile.mkdtemp` in `start()` is NOT a context manager, so nothing else cleans this up.
        # Best-effort: a still-open file handle on Windows (a worker slow to actually exit despite
        # being killed above) must never fail teardown itself.
        if self._scratch_dir is not None:
            shutil.rmtree(self._scratch_dir, ignore_errors=True)


class _InlineSandboxPool:
    """Thread-based fallback pool used when no real `CandidateWorkerPool` is supplied to
    `run_funnel` (the historical/default path -- unit tests and any other direct `run_funnel`
    caller that doesn't want real persistent subprocesses). Dispatches to the module-level
    `run_candidate_in_sandbox` (still monkeypatchable by name, exactly as before this change) via
    a small `ThreadPoolExecutor`-equivalent worker pool -- this is functionally the OLD
    concurrent-batch dispatch mechanism, just repackaged behind the same `submit()` interface
    `CandidateWorkerPool` exposes, so `evolution/funnel.py`'s `_run_stage` has exactly one dispatch
    code path regardless of which pool backs it. Real subprocess-pool concurrency (the actual
    performance win) only happens when a caller explicitly constructs and passes a
    `CandidateWorkerPool` -- `evolution/loop.py` and `scripts/benchmark_eval_throughput.py` both
    do."""

    def __init__(
        self,
        candidate_source: str,
        n_workers: int,
        sandbox_fn: Callable,
        tmp_dir_root: Path | None = None,
        **_ignored,
    ) -> None:
        # `sandbox_fn` is passed in by the caller (funnel.py's `run_funnel`) rather than imported
        # fresh here -- it must resolve to funnel.py's OWN module-level `run_candidate_in_sandbox`
        # binding, which is exactly what ~30 tests in tests/test_funnel.py monkeypatch via
        # `monkeypatch.setattr(fn_module, "run_candidate_in_sandbox", fake)`. Importing it fresh
        # from sandbox.runner here would silently bypass every one of those monkeypatches.
        self._candidate_source = candidate_source
        self._n_workers = max(1, n_workers)
        self._sandbox_fn = sandbox_fn
        self._tmp_dir_root = tmp_dir_root
        self._queue: queue.Queue[_PendingItem | None] = queue.Queue()
        self._next_id = 0
        self._id_lock = threading.Lock()
        self._threads: list[threading.Thread] = []

    def __enter__(self) -> _InlineSandboxPool:
        for _ in range(self._n_workers):
            t = threading.Thread(target=self._loop, daemon=True)
            t.start()
            self._threads.append(t)
        return self

    def __exit__(self, *exc_info) -> None:
        self.shutdown()

    def submit(
        self,
        item: tuple,
        prepare_fn: Callable[[tuple], tuple],
        timeout_seconds: float,
        *,
        timeout_resolver: Callable[[object], float] | None = None,
    ) -> Future:
        with self._id_lock:
            self._next_id += 1
        future: Future = Future()
        pending = _PendingItem(
            self._next_id,
            item,
            prepare_fn,
            timeout_seconds,
            future,
            timeout_resolver=timeout_resolver,
        )
        self._queue.put(pending)
        return future

    def cancel_pending(self) -> None:
        """Drain any items still queued (not yet claimed by a worker thread) and resolve them as
        skipped, without touching in-flight work. See `CandidateWorkerPool.cancel_pending` --
        same contract, thread-based backend."""
        drained: list[_PendingItem | None] = []
        try:
            while True:
                drained.append(self._queue.get_nowait())
        except queue.Empty:
            pass
        for pending in drained:
            if pending is None:
                self._queue.put(None)  # put shutdown sentinels back
                continue
            if not pending.future.done():
                pending.future.set_result(None)

    def _loop(self) -> None:
        while True:
            pending = self._queue.get()
            if pending is None:
                return
            entry_obj, case, sd = pending.item
            try:
                time_arr, case_flux, flux_err, case_flux_result = pending.prepare_fn(pending.item)
            except Exception:  # noqa: BLE001 -- infra failure, skip
                if not pending.future.done():
                    pending.future.set_result(None)
                continue
            pending.resolved_timeout_seconds = _resolve_effective_timeout(pending, time_arr)
            sandbox_result = self._sandbox_fn(
                self._candidate_source,
                time_arr,
                case_flux,
                flux_err,
                timeout_seconds=pending.effective_timeout(),
                tmp_dir_root=self._tmp_dir_root,
            )
            if not pending.future.done():
                pending.future.set_result((entry_obj, case, sd, case_flux_result, sandbox_result))

    def shutdown(self) -> None:
        for _ in self._threads:
            self._queue.put(None)
        for t in self._threads:
            t.join(timeout=5.0)

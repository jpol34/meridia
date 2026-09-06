"""Shared helpers for the `O_CREAT | O_EXCL` advisory file-lock idiom used by both
`evolution/loop.py::_run_lock` and `data/cache.py::CacheManifest._locked` -- a lock file that
records its holder's PID so a process killed without running its `finally` (SIGKILL, OOM, power
loss) doesn't block every future lock acquisition forever. `psutil` is already a dependency
(`sandbox/_pid_registry.py`), and is more robust here than a hand-rolled `os.kill`/`ctypes` check:
it distinguishes a live process from a recycled/zombie PID via creation-time bookkeeping rather
than raw PID existence alone."""

from __future__ import annotations

from pathlib import Path

import psutil


def pid_is_alive(pid: int) -> bool:
    try:
        return psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def lock_is_stale(lock_path: Path) -> bool:
    """A lock file is stale if the PID recorded in it is no longer a live process. Only
    meaningful for a lock from THIS machine; unreadable/malformed content is treated as "not
    stale" (safe default: never steal a lock we can't verify)."""
    try:
        pid = int(lock_path.read_text().strip())
    except (OSError, ValueError):
        return False
    return not pid_is_alive(pid)

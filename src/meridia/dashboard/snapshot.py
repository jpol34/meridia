from __future__ import annotations

import sqlite3
import threading
from pathlib import Path


def snapshot_once(src: Path, dst: Path) -> None:
    """Hot-copy a live WAL-mode `evolve.db` to `dst` via SQLite's backup API.

    A raw file copy misses committed-but-not-yet-checkpointed rows that live in the
    `-wal` file, and direct WAL reads across a Docker Desktop bind mount throw
    `disk I/O error` (confirmed via the Phase 3a spike) -- `sqlite3.Connection.backup()`
    is the one approach confirmed to produce a cleanly readable snapshot in that setup.
    """
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    try:
        dst_conn = sqlite3.connect(dst)
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
    finally:
        src_conn.close()


def run_snapshot_loop(
    src: Path,
    dst: Path,
    interval_seconds: float = 15.0,
    stop_event: threading.Event | None = None,
) -> None:
    stop_event = stop_event or threading.Event()
    while not stop_event.is_set():
        try:
            snapshot_once(src, dst)
        except sqlite3.OperationalError:
            # Source may be mid-write or briefly locked; the next tick retries.
            pass
        stop_event.wait(interval_seconds)


def start_background_refresh(
    src: Path, dst: Path, interval_seconds: float = 15.0
) -> threading.Thread:
    thread = threading.Thread(
        target=run_snapshot_loop,
        args=(src, dst, interval_seconds),
        daemon=True,
        name="evolve-db-snapshot",
    )
    thread.start()
    return thread

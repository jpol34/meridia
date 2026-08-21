from __future__ import annotations

import sqlite3
import threading
import time

from transitforge.dashboard.snapshot import run_snapshot_loop, snapshot_once


def _write_row(db_path, value):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE IF NOT EXISTS t (v TEXT)")
    conn.execute("INSERT INTO t VALUES (?)", (value,))
    conn.commit()
    conn.close()


def test_snapshot_once_missing_source_is_noop(tmp_path):
    src = tmp_path / "missing.db"
    dst = tmp_path / "snapshot.db"

    snapshot_once(src, dst)

    assert not dst.exists()


def test_snapshot_once_folds_in_uncheckpointed_wal_content(tmp_path):
    src = tmp_path / "live.db"
    dst = tmp_path / "snapshot.db"
    _write_row(src, "hello")

    snapshot_once(src, dst)

    conn = sqlite3.connect(dst)
    rows = conn.execute("SELECT v FROM t").fetchall()
    conn.close()
    assert rows == [("hello",)]


def test_snapshot_once_overwrites_with_latest_state(tmp_path):
    src = tmp_path / "live.db"
    dst = tmp_path / "snapshot.db"
    _write_row(src, "first")
    snapshot_once(src, dst)

    _write_row(src, "second")
    snapshot_once(src, dst)

    conn = sqlite3.connect(dst)
    rows = conn.execute("SELECT v FROM t ORDER BY rowid").fetchall()
    conn.close()
    assert rows == [("first",), ("second",)]


def test_run_snapshot_loop_stops_on_event(tmp_path):
    src = tmp_path / "live.db"
    dst = tmp_path / "snapshot.db"
    _write_row(src, "hello")
    stop_event = threading.Event()

    thread = threading.Thread(
        target=run_snapshot_loop,
        args=(src, dst, 0.01, stop_event),
        daemon=True,
    )
    thread.start()
    time.sleep(0.1)
    stop_event.set()
    thread.join(timeout=2)

    assert not thread.is_alive()
    assert dst.exists()

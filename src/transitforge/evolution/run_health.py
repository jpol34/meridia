from __future__ import annotations

import sqlite3
from pathlib import Path

# Read-only queries computing deterministic run-health signals from the evolution DB, shared by
# `transitforge analyze-run` and the `watch` TUI so both report the same numbers from one
# implementation rather than two independently-drifting reimplementations.


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def count_anomalous_null_status(
    conn: sqlite3.Connection, run_id: str, generation: int | None = None
) -> int:
    """Count `evaluation_events` rows with `status IS NULL` on an INJECTED case
    (`injected_rp_rs IS NOT NULL`) -- a genuinely-anomalous unclassified row.

    Deliberately NOT bare `status IS NULL`: a control/no-injection case (`injected_rp_rs IS
    NULL`) has nothing to classify, so `funnel.py::_emit_event` intentionally leaves its status
    NULL while still recording score/elapsed_seconds. Verified against the real production DB
    (run 7341a59e758b4522878fcc80cf9b0a9d, 2026-08-23, see RESEARCH_LOG.md): 9,542 stage-3 rows
    match the control-case NULL shape and zero match this function's predicate. Using bare
    `status IS NULL` here would spuriously flag every one of those 9,542 legitimate rows."""
    query = (
        "SELECT COUNT(*) AS n FROM evaluation_events "
        "WHERE run_id = ? AND status IS NULL AND injected_rp_rs IS NOT NULL"
    )
    params: list = [run_id]
    if generation is not None:
        query += " AND generation = ?"
        params.append(generation)
    row = conn.execute(query, params).fetchone()
    return int(row["n"])

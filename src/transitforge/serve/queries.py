"""Read-only queries backing `transitforge serve`'s REST/WS endpoints. Opens its own connection
against the LIVE `evolve.db` -- never `EvolutionStore`'s write connection -- so `serve` can never
contend for the writer's internal lock (see `EvolutionStore`'s docstring in evolution/store.py).

Unlike `dashboard/queries.py::_connect` (ro-mode only, no busy_timeout -- fine for Streamlit's
occasional/cached polling), this module sets `PRAGMA busy_timeout` explicitly: the writer runs
`wal_checkpoint(TRUNCATE)` every 50 evaluation-event writes and on every reconnect (see
evolution/store.py), and `serve`'s tailer polls far more frequently than the dashboard does, so an
unprotected ro reader is more likely to catch a checkpoint in progress and hit SQLITE_BUSY.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from transitforge.evolution.state import effective_state

_BUSY_TIMEOUT_MS = 2000


def connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
    return conn


def list_runs(db_path: Path, limit: int = 20) -> list[dict]:
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT run_id, started_at, finished_at, dataset_name, model, generations_requested, "
            "generations_run, stop_reason, final_champion_recall_score "
            "FROM runs ORDER BY started_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_snapshot(db_path: Path, run_id: str) -> dict | None:
    """Full current state for one run: the run record, every candidate's effective state, every
    generation, and the two cursor ids a client needs to open the WS stream without a gap."""
    conn = connect(db_path)
    try:
        run = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if run is None:
            return None

        active_candidate_ids = {
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT candidate_id FROM evaluation_events WHERE run_id = ?", (run_id,)
            ).fetchall()
        }

        candidates = []
        for row in conn.execute(
            "SELECT id, generation, parent_id, status, created_at "
            "FROM candidates WHERE run_id = ? ORDER BY id",
            (run_id,),
        ).fetchall():
            state, stage = effective_state(row["status"], row["id"] in active_candidate_ids)
            candidates.append(
                {
                    "id": row["id"],
                    "generation": row["generation"],
                    "parent_id": row["parent_id"],
                    "state": state.value,
                    "stage": stage,
                    "created_at": row["created_at"],
                }
            )

        generations = [
            dict(row)
            for row in conn.execute(
                "SELECT generation, champion_candidate_id, champion_recall_score, promoted, "
                "candidates_tried FROM generations WHERE run_id = ? ORDER BY generation",
                (run_id,),
            ).fetchall()
        ]

        last_state_event_id = conn.execute(
            "SELECT MAX(id) FROM state_events WHERE run_id = ?", (run_id,)
        ).fetchone()[0]
        last_evaluation_event_id = conn.execute(
            "SELECT MAX(id) FROM evaluation_events WHERE run_id = ?", (run_id,)
        ).fetchone()[0]

        return {
            "run": dict(run),
            "candidates": candidates,
            "generations": generations,
            "last_state_event_id": last_state_event_id or 0,
            "last_evaluation_event_id": last_evaluation_event_id or 0,
        }
    finally:
        conn.close()


_EVALUATION_EVENT_COLUMNS = (
    "id, candidate_id, generation, stage, tic_id, case_label, seed, status, score, created_at, "
    "injected_rp_rs, true_period_days, recovered_period_days, "
    "inclination_deg, a_rs, duration_days"
)


def get_evaluation_events_for_candidate(db_path: Path, candidate_id: int) -> list[dict]:
    conn = connect(db_path)
    try:
        rows = conn.execute(
            f"SELECT {_EVALUATION_EVENT_COLUMNS} "
            "FROM evaluation_events WHERE candidate_id = ? ORDER BY id",
            (candidate_id,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_new_state_events(db_path: Path, run_id: str, after_id: int) -> list[dict]:
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, entity_type, entity_id, generation, from_state, to_state, stage, "
            "payload_json, created_at FROM state_events "
            "WHERE run_id = ? AND id > ? ORDER BY id",
            (run_id, after_id),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_new_evaluation_events(db_path: Path, run_id: str, after_id: int) -> list[dict]:
    conn = connect(db_path)
    try:
        rows = conn.execute(
            f"SELECT {_EVALUATION_EVENT_COLUMNS} "
            "FROM evaluation_events WHERE run_id = ? AND id > ? ORDER BY id",
            (run_id, after_id),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()

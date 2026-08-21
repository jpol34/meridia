from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    generation INTEGER NOT NULL,
    parent_id INTEGER,
    hypothesis TEXT,
    source_code TEXT,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS candidate_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL,
    stage TEXT NOT NULL,
    recall_by_case TEXT,
    recall_score REAL,
    runtime_seconds REAL,
    n_evaluations INTEGER,
    error TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (candidate_id) REFERENCES candidates (id)
);

CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER,
    generation INTEGER NOT NULL,
    model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    estimated_cost_usd REAL NOT NULL,
    created_at TEXT NOT NULL,
    run_id TEXT,
    FOREIGN KEY (candidate_id) REFERENCES candidates (id)
);
"""

# `run_id` was added after the original schema shipped -- CREATE TABLE IF NOT EXISTS above does
# nothing for a DB file that already has an `llm_calls` table without the column, so it's added
# via an idempotent ALTER TABLE instead. Needed because the DB is intentionally shared/persistent
# across separate `evolve` invocations (dedup and lineage want that continuity) -- but
# `max_llm_calls_per_generation` is a PER-RUN budget, and without `run_id` to scope it, a fresh
# invocation would inherit generation-1's already-exhausted call count from any prior invocation
# that happened to share this DB file and immediately refuse to make any new LLM calls at all
# (found via two separate live runs both mysteriously reporting zero evaluated candidates).
_MIGRATIONS = [
    "ALTER TABLE llm_calls ADD COLUMN run_id TEXT",
    # A candidate that fails to parse (status "llm_invalid_output") previously left NO trace of
    # what the LLM actually returned -- hypothesis/source_code are both NULL for that status, and
    # insert_llm_call only records token counts/cost, not text. Diagnosing a live run's repeated
    # parse failures required re-running to see the same failure again, or guessing. Same "persist
    # the actual reason, not just the fact of failure" fix already applied to stage0 rejections and
    # crash errors.
    "ALTER TABLE candidates ADD COLUMN raw_response_text TEXT",
]


class EvolutionStore:
    """Thin sqlite3 wrapper for candidate lineage, per-stage metrics, and LLM call cost/token
    accounting. Deliberately scoped to just these three tables -- dataset/star/injection state
    already lives in the existing JSON dataset manifest + cache.

    Thread-safe: `evolve` runs `population` candidates concurrently within a generation (see
    evolution/loop.py), and sqlite3 connections are not safe for concurrent use across threads by
    default. Opened with `check_same_thread=False` plus WAL mode, and every public method holds
    an internal lock for its full read-modify-write -- a single writer at a time, but callable
    from any thread."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._lock = threading.Lock()

    def init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(_SCHEMA)
            for migration in _MIGRATIONS:
                try:
                    self._conn.execute(migration)
                except sqlite3.OperationalError:
                    pass  # column already exists (DB predates this migration, or already migrated)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def insert_candidate(
        self,
        generation: int,
        parent_id: int | None,
        hypothesis: str | None,
        source_code: str | None,
        status: str,
        raw_response_text: str | None = None,
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO candidates (generation, parent_id, hypothesis, source_code, status, created_at, raw_response_text) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (generation, parent_id, hypothesis, source_code, status, datetime.now().isoformat(), raw_response_text),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def update_candidate_status(self, candidate_id: int, status: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE candidates SET status = ? WHERE id = ?", (status, candidate_id))
            self._conn.commit()

    def insert_metrics(
        self,
        candidate_id: int,
        stage: str,
        recall_by_case: dict | None,
        recall_score: float | None,
        runtime_seconds: float,
        n_evaluations: int,
        error: str | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO candidate_metrics "
                "(candidate_id, stage, recall_by_case, recall_score, runtime_seconds, n_evaluations, error, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    candidate_id,
                    stage,
                    json.dumps(recall_by_case) if recall_by_case is not None else None,
                    recall_score,
                    runtime_seconds,
                    n_evaluations,
                    error,
                    datetime.now().isoformat(),
                ),
            )
            self._conn.commit()

    def insert_llm_call(
        self,
        candidate_id: int | None,
        generation: int,
        model: str,
        input_tokens: int,
        output_tokens: int,
        estimated_cost_usd: float,
        run_id: str | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO llm_calls "
                "(candidate_id, generation, model, input_tokens, output_tokens, estimated_cost_usd, created_at, run_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    candidate_id,
                    generation,
                    model,
                    input_tokens,
                    output_tokens,
                    estimated_cost_usd,
                    datetime.now().isoformat(),
                    run_id,
                ),
            )
            self._conn.commit()

    def get_recent_candidates(self, n: int) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT c.id, c.generation, c.hypothesis, c.status, "
                "  (SELECT m.stage FROM candidate_metrics m WHERE m.candidate_id = c.id "
                "   ORDER BY m.id DESC LIMIT 1) AS last_stage, "
                "  (SELECT m.recall_score FROM candidate_metrics m WHERE m.candidate_id = c.id "
                "   ORDER BY m.id DESC LIMIT 1) AS last_recall_score "
                "FROM candidates c ORDER BY c.id DESC LIMIT ?",
                (n,),
            ).fetchall()
            return [dict(row) for row in rows]

    def total_cost_usd(self) -> float:
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(SUM(estimated_cost_usd), 0.0) AS total FROM llm_calls").fetchone()
            return float(row["total"])

    def total_llm_calls_this_generation(self, generation: int, run_id: str | None = None) -> int:
        """Scoped to `run_id` when given -- `max_llm_calls_per_generation` is a per-INVOCATION
        budget, but generation numbers restart at 1 every invocation while the DB itself is
        shared/persistent across invocations (dedup and lineage want that continuity). Without
        run_id scoping, a fresh `evolve` call would inherit generation-1's already-exhausted call
        count from any earlier invocation against the same DB file and refuse to make any new LLM
        calls at all -- omit run_id only for legacy/introspection queries across the whole DB."""
        with self._lock:
            if run_id is None:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS n FROM llm_calls WHERE generation = ?", (generation,)
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS n FROM llm_calls WHERE generation = ? AND run_id = ?", (generation, run_id)
                ).fetchone()
            return int(row["n"])

    def total_llm_calls(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM llm_calls").fetchone()
            return int(row["n"])

    def get_all_source_code(self) -> list[str]:
        """All non-null candidate source, across every generation/run sharing this DB file --
        used to seed duplicate-candidate detection so it also catches a repeat proposal against a
        prior run's history, not just the current process's in-memory state."""
        with self._lock:
            rows = self._conn.execute("SELECT source_code FROM candidates WHERE source_code IS NOT NULL").fetchall()
            return [row["source_code"] for row in rows]

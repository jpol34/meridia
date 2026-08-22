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

-- Dashboard entities (Milestone 4). One row per `evolve` invocation -- previously only captured
-- in output/evolve/evolve_summary.json, which is overwritten by the next invocation and unjoinable
-- against candidates/llm_calls.
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    generations_requested INTEGER,
    population INTEGER,
    model TEXT,
    dataset_name TEXT,
    seed INTEGER,
    generations_run INTEGER,
    total_cost_usd REAL,
    total_llm_calls INTEGER,
    stop_reason TEXT,
    final_champion_recall_score REAL
);

-- Persists GenerationRecord (previously only in-memory in loop.py's EvolutionSummary, lost on
-- process exit). champion_raw_rows is only populated when the champion actually changes
-- (promoted=True) or at generation 0 -- NOT on every row -- to avoid rewriting an unchanged
-- ~200-row JSON blob every generation; readers forward-fill from the most recent non-null row for
-- the same champion_candidate_id.
CREATE TABLE IF NOT EXISTS generations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    generation INTEGER NOT NULL,
    champion_candidate_id INTEGER,
    champion_recall_score REAL,
    champion_fpr REAL,
    promoted INTEGER NOT NULL,
    candidates_tried INTEGER NOT NULL,
    champion_raw_rows TEXT,
    created_at TEXT NOT NULL
);

-- Persists context.py::paired_significance_test results for every promotion attempt, including
-- near-misses (margin met but not significant, or margin not even met) -- previously only a log
-- line in loop.py, unrecoverable after the fact.
CREATE TABLE IF NOT EXISTS promotion_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    generation INTEGER NOT NULL,
    candidate_id INTEGER,
    champion_candidate_id_before INTEGER,
    candidate_score REAL,
    champion_score_before REAL,
    margin REAL,
    margin_required REAL,
    margin_met INTEGER NOT NULL,
    significant INTEGER,
    p_value REAL,
    n_discordant INTEGER,
    promoted INTEGER NOT NULL,
    created_at TEXT NOT NULL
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
    # FPR (false_positive_rate, context.py) needs the raw stage3 control-case rows, but
    # candidate_metrics.recall_by_case explicitly excludes control rows (it's the aggregated,
    # promotion-relevant recall only) -- so FPR is not recoverable from what's already stored.
    "ALTER TABLE candidate_metrics ADD COLUMN control_rows TEXT",
    # `candidates` had no run_id at all -- with more than one `evolve` run ever recorded against
    # the same DB file, dashboard queries that read every row in this table (e.g. `load_candidates`,
    # the Overview page's "experiments run" tile) silently mixed candidates from unrelated runs
    # together. Discovered live: a second run against an existing evolve.db showed the FIRST run's
    # candidate count/leftover metrics instead of the current run's.
    "ALTER TABLE candidates ADD COLUMN run_id TEXT",
    # Superseded control_rows: false_positive_rate (context.py) was rewritten to compare a control
    # row's top_score against this SAME candidate's own recovery floor (the lowest top_score among
    # its genuinely-recovered injected rows) instead of a raw existence check -- the old
    # control-only-filtered column no longer has enough information (needs injected rows too).
    # control_rows is left in place unused rather than dropped -- no live DB needs it preserved,
    # but SQLite's DROP COLUMN support is version-gated and not worth the risk for a column simply
    # going quiet.
    "ALTER TABLE candidate_metrics ADD COLUMN stage3_raw_rows TEXT",
]


class EvolutionStore:
    """Thin sqlite3 wrapper for candidate lineage, per-stage metrics, LLM call cost/token
    accounting, and (Milestone 4) run/generation/promotion-attempt records for dashboard
    consumption. Deliberately does NOT include dataset/star/injection state -- that stays in the
    existing JSON dataset manifest + cache. Read queries shaped for dashboard rendering (joins,
    DataFrames) belong in `dashboard/queries.py`'s own read-only connection, not here -- this
    class's own read methods serve the evolution loop itself (prompt-building, budget checks).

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
        run_id: str | None = None,
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO candidates (generation, parent_id, hypothesis, source_code, status, created_at, raw_response_text, run_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (generation, parent_id, hypothesis, source_code, status, datetime.now().isoformat(), raw_response_text, run_id),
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
        stage3_raw_rows: list[dict] | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO candidate_metrics "
                "(candidate_id, stage, recall_by_case, recall_score, runtime_seconds, n_evaluations, error, created_at, "
                " stage3_raw_rows) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    candidate_id,
                    stage,
                    json.dumps(recall_by_case) if recall_by_case is not None else None,
                    recall_score,
                    runtime_seconds,
                    n_evaluations,
                    error,
                    datetime.now().isoformat(),
                    json.dumps(stage3_raw_rows) if stage3_raw_rows is not None else None,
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

    def insert_run(
        self,
        run_id: str,
        started_at: str,
        generations_requested: int,
        population: int,
        model: str,
        dataset_name: str,
        seed: int,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO runs "
                "(run_id, started_at, generations_requested, population, model, dataset_name, seed) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (run_id, started_at, generations_requested, population, model, dataset_name, seed),
            )
            self._conn.commit()

    def finish_run(
        self,
        run_id: str,
        finished_at: str,
        generations_run: int,
        total_cost_usd: float,
        total_llm_calls: int,
        stop_reason: str,
        final_champion_recall_score: float | None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE runs SET finished_at = ?, generations_run = ?, total_cost_usd = ?, total_llm_calls = ?, "
                "stop_reason = ?, final_champion_recall_score = ? WHERE run_id = ?",
                (finished_at, generations_run, total_cost_usd, total_llm_calls, stop_reason, final_champion_recall_score, run_id),
            )
            self._conn.commit()

    def insert_generation(
        self,
        run_id: str,
        generation: int,
        champion_candidate_id: int | None,
        champion_recall_score: float | None,
        champion_fpr: float | None,
        promoted: bool,
        candidates_tried: int,
        champion_raw_rows: list[dict] | None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO generations "
                "(run_id, generation, champion_candidate_id, champion_recall_score, champion_fpr, promoted, "
                " candidates_tried, champion_raw_rows, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    generation,
                    champion_candidate_id,
                    champion_recall_score,
                    champion_fpr,
                    int(promoted),
                    candidates_tried,
                    json.dumps(champion_raw_rows) if champion_raw_rows is not None else None,
                    datetime.now().isoformat(),
                ),
            )
            self._conn.commit()

    def insert_promotion_attempt(
        self,
        run_id: str,
        generation: int,
        candidate_id: int | None,
        champion_candidate_id_before: int | None,
        candidate_score: float | None,
        champion_score_before: float | None,
        margin: float | None,
        margin_required: float | None,
        margin_met: bool,
        significant: bool | None,
        p_value: float | None,
        n_discordant: int | None,
        promoted: bool,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO promotion_attempts "
                "(run_id, generation, candidate_id, champion_candidate_id_before, candidate_score, champion_score_before, "
                " margin, margin_required, margin_met, significant, p_value, n_discordant, promoted, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    generation,
                    candidate_id,
                    champion_candidate_id_before,
                    candidate_score,
                    champion_score_before,
                    margin,
                    margin_required,
                    int(margin_met),
                    None if significant is None else int(significant),
                    p_value,
                    n_discordant,
                    int(promoted),
                    datetime.now().isoformat(),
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

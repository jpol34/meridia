from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

from meridia.evolution.archive import SelectionConfig
from meridia.evolution.fitness import partial_auc
from meridia.evolution.statistics import bootstrap_recall_ci

# All queries in this module are READ-ONLY against a separate connection from EvolutionStore's
# write connection (see EvolutionStore's docstring) -- opened `mode=ro` so this module can never
# accidentally write, and so it never contends for EvolutionStore's internal write lock. WAL mode
# (already enabled by EvolutionStore) makes this safe for concurrent reads while `evolve` is
# actively writing, when running natively on the same host (confirmed via Phase 3a's spike --
# this does NOT hold across a Docker Desktop bind-mount boundary; see data_sources.py).


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def load_run_summary(db_path: Path) -> dict | None:
    """The most recent `evolve` invocation's run-level record. Supersedes evolve_summary.json
    (which is still written by cli/main.py for non-dashboard consumers, but is now redundant here
    since Phase 1's `runs` table carries the same information and is queryable across every past
    invocation, not just the last one)."""
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT * FROM runs ORDER BY started_at DESC LIMIT 1").fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def _forward_fill_champion_raw_rows(rows: list[sqlite3.Row]) -> list[dict | None]:
    """champion_raw_rows is only written (Phase 1) when the champion actually changes
    (promoted=True) or at generation 0 -- forward-fill from the most recent non-null row for the
    same champion_candidate_id so every generation has its effective champion's raw rows
    available for pAUC/CI computation, without storing a duplicate blob on every row."""
    result = []
    last_by_champion: dict[object, list[dict]] = {}
    for row in rows:
        champ_id = row["champion_candidate_id"]
        if row["champion_raw_rows"] is not None:
            parsed = json.loads(row["champion_raw_rows"])
            last_by_champion[champ_id] = parsed
            result.append(parsed)
        else:
            result.append(last_by_champion.get(champ_id))
    return result


def load_generation_history(db_path: Path, run_id: str | None = None) -> pd.DataFrame:
    """One row per generation (across the most recent run by default), with champion_pauc and a
    bootstrap CI for champion_recall_score computed from the forward-filled raw rows. Columns:
    run_id, generation, champion_candidate_id, champion_recall_score, champion_pauc, promoted,
    candidates_tried, ci_lower, ci_upper."""
    conn = _connect(db_path)
    try:
        if run_id is None:
            run_id_row = conn.execute(
                "SELECT run_id FROM runs ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            run_id = run_id_row["run_id"] if run_id_row else None
        if run_id is None:
            return pd.DataFrame(
                columns=[
                    "run_id",
                    "generation",
                    "champion_candidate_id",
                    "champion_recall_score",
                    "champion_pauc",
                    "promoted",
                    "candidates_tried",
                    "ci_lower",
                    "ci_upper",
                ]
            )
        rows = conn.execute(
            "SELECT * FROM generations WHERE run_id = ? ORDER BY generation", (run_id,)
        ).fetchall()
    finally:
        conn.close()

    raw_rows_per_gen = _forward_fill_champion_raw_rows(rows)
    records = []
    for row, raw_rows in zip(rows, raw_rows_per_gen, strict=False):
        # n_resamples=500 (not the default 2000) -- this runs on every dashboard page load/poll
        # tick, once per generation; 2000 resamples on a ~200-row DataFrame measured ~9s/generation
        # (18s for 2 generations), too slow for an interactively-refreshing page. 500 is still a
        # reasonable percentile-CI sample size and cuts this to ~2s/generation.
        ci = bootstrap_recall_ci(raw_rows, n_resamples=500) if raw_rows else None
        records.append(
            {
                "run_id": row["run_id"],
                "generation": row["generation"],
                "champion_candidate_id": row["champion_candidate_id"],
                "champion_recall_score": row["champion_recall_score"],
                "champion_pauc": row["champion_pauc"],
                "promoted": bool(row["promoted"]),
                "candidates_tried": row["candidates_tried"],
                "ci_lower": ci[0] if ci else None,
                "ci_upper": ci[1] if ci else None,
            }
        )
    return pd.DataFrame(records)


_CANDIDATES_COLUMNS = [
    "id",
    "generation",
    "parent_id",
    "hypothesis",
    "status",
    "created_at",
    "last_stage",
    "last_recall_score",
    "total_runtime_seconds",
]


def load_candidates(db_path: Path, run_id: str | None = None) -> pd.DataFrame:
    """One row per candidate with its latest stage/score and duplicate flag, restricted to a
    single run (defaults to the most recent run in `runs`, same convention as
    `load_generation_history`/`load_promotion_attempts`). Candidates predating the `run_id`
    column (NULL) are excluded from every run's view rather than leaking into all of them.

    Always returns the full `_CANDIDATES_COLUMNS` set, even when zero rows match -- a bare
    `pd.DataFrame([])` for an empty result drops every column, which crashed
    `7_Light_Curve_Inspector.py`'s `candidates_df["last_stage"]` lookup the moment a real run's
    generation-0 baseline was still in progress and had proposed zero candidates yet (found via
    live use, not a unit test -- the existing dashboard tests always had >=1 candidate)."""
    conn = _connect(db_path)
    try:
        if run_id is None:
            run_id_row = conn.execute(
                "SELECT run_id FROM runs ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            run_id = run_id_row["run_id"] if run_id_row else None
        if run_id is None:
            return pd.DataFrame(columns=_CANDIDATES_COLUMNS)
        rows = conn.execute(
            "SELECT c.id, c.generation, c.parent_id, c.hypothesis, c.status, c.created_at, "
            "  (SELECT m.stage FROM candidate_metrics m WHERE m.candidate_id = c.id "
            "   ORDER BY m.id DESC LIMIT 1) AS last_stage, "
            "  (SELECT m.recall_score FROM candidate_metrics m WHERE m.candidate_id = c.id "
            "   ORDER BY m.id DESC LIMIT 1) AS last_recall_score, "
            "  (SELECT SUM(m.runtime_seconds) FROM candidate_metrics m WHERE m.candidate_id = c.id) "
            "   AS total_runtime_seconds "
            "FROM candidates c WHERE c.run_id = ? ORDER BY c.id",
            (run_id,),
        ).fetchall()
        if not rows:
            return pd.DataFrame(columns=_CANDIDATES_COLUMNS)
        return pd.DataFrame([dict(r) for r in rows])
    finally:
        conn.close()


def load_candidate_detail(db_path: Path, candidate_id: int) -> dict | None:
    """hypothesis, source, every stage's metrics (including pAUC(q) derived from stage3_raw_rows),
    and this candidate's LLM call cost/tokens -- everything the Candidate detail page needs.

    Known limitation, not introduced here: `llm_calls.candidate_id` is only ever populated as
    `None` by `loop.py::_evaluate_one_candidate` (the LLM call happens before the candidate row
    is even created, during generation/repair attempts) -- so `llm_calls`/`total_cost_usd` here
    will always read as empty/zero per candidate. Per-generation cost (Cost Efficiency page) is
    unaffected since it aggregates by `generation`, not `candidate_id`. Attributing repair-retry
    cost back to the specific candidate it produced would need a schema change in loop.py, not a
    query-layer fix -- out of scope for this dashboard pass."""
    conn = _connect(db_path)
    try:
        candidate = conn.execute(
            "SELECT * FROM candidates WHERE id = ?", (candidate_id,)
        ).fetchone()
        if candidate is None:
            return None
        metric_rows = conn.execute(
            "SELECT * FROM candidate_metrics WHERE candidate_id = ? ORDER BY id", (candidate_id,)
        ).fetchall()
        llm_rows = conn.execute(
            "SELECT model, input_tokens, output_tokens, estimated_cost_usd, created_at "
            "FROM llm_calls WHERE candidate_id = ? ORDER BY id",
            (candidate_id,),
        ).fetchall()
    finally:
        conn.close()

    default_q = SelectionConfig().q
    metrics = []
    for m in metric_rows:
        stage3_raw_rows = json.loads(m["stage3_raw_rows"]) if m["stage3_raw_rows"] else None
        # fitness_q is the q this candidate was actually scored under (persisted by
        # update_stage3_fitness); fall back to SelectionConfig's default for legacy rows that
        # predate that column (always NULL, never absent -- the column exists on every row).
        q = m["fitness_q"] if m["fitness_q"] is not None else default_q
        metrics.append(
            {
                "stage": m["stage"],
                "recall_by_case": json.loads(m["recall_by_case"]) if m["recall_by_case"] else None,
                "recall_score": m["recall_score"],
                "runtime_seconds": m["runtime_seconds"],
                "n_evaluations": m["n_evaluations"],
                "error": m["error"],
                "stdout": m["stdout"],
                "stderr": m["stderr"],
                "pauc": partial_auc(stage3_raw_rows, q) if stage3_raw_rows else None,
            }
        )

    return {
        "id": candidate["id"],
        "generation": candidate["generation"],
        "parent_id": candidate["parent_id"],
        "hypothesis": candidate["hypothesis"],
        "source_code": candidate["source_code"],
        "status": candidate["status"],
        "raw_response_text": candidate["raw_response_text"],
        "metrics": metrics,
        "llm_calls": [dict(r) for r in llm_rows],
        "total_cost_usd": sum(r["estimated_cost_usd"] for r in llm_rows),
    }


def load_lineage_edges(db_path: Path, run_id: str | None = None) -> pd.DataFrame:
    """candidate_id/parent_id/generation/status for every candidate in one run (defaults to the
    most recent run) -- the raw material for a lineage tree (Graphviz). parent_id is
    `champion_candidate_id` at proposal time (see loop.py::insert_candidate calls), not
    necessarily the candidate that directly authored this one's code, but the champion it was
    proposed against -- the intended "ancestry of champion algorithms" reading per the spec."""
    conn = _connect(db_path)
    try:
        if run_id is None:
            run_id_row = conn.execute(
                "SELECT run_id FROM runs ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            run_id = run_id_row["run_id"] if run_id_row else None
        if run_id is None:
            return pd.DataFrame(columns=["id", "parent_id", "generation", "status"])
        rows = conn.execute(
            "SELECT id, parent_id, generation, status FROM candidates WHERE run_id = ? ORDER BY id",
            (run_id,),
        ).fetchall()
        if not rows:
            return pd.DataFrame(columns=["id", "parent_id", "generation", "status"])
        return pd.DataFrame([dict(r) for r in rows])
    finally:
        conn.close()


_PROMOTION_ATTEMPTS_COLUMNS = [
    "id",
    "run_id",
    "generation",
    "candidate_id",
    "champion_candidate_id_before",
    "candidate_score",
    "champion_score_before",
    "margin",
    "margin_required",
    "margin_met",
    "significant",
    "p_value",
    "n_discordant",
    "promoted",
    "created_at",
]


def load_promotion_attempts(db_path: Path, run_id: str | None = None) -> pd.DataFrame:
    conn = _connect(db_path)
    try:
        if run_id is None:
            run_id_row = conn.execute(
                "SELECT run_id FROM runs ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            run_id = run_id_row["run_id"] if run_id_row else None
        if run_id is None:
            return pd.DataFrame(columns=_PROMOTION_ATTEMPTS_COLUMNS)
        rows = conn.execute(
            "SELECT * FROM promotion_attempts WHERE run_id = ? ORDER BY generation", (run_id,)
        ).fetchall()
        if not rows:
            return pd.DataFrame(columns=_PROMOTION_ATTEMPTS_COLUMNS)
        return pd.DataFrame([dict(r) for r in rows])
    finally:
        conn.close()


# A positive ALLOWLIST of injected difficulty cases, keyed to each one's injected depth. Note
# this already excludes Phase 5.5-F's `real_far` case for free, and would exclude any future
# non-injected case too -- `load_champion_recall_by_case` below skips any case not present here
# (`if case_row["case"] not in _CASE_RP_RS: continue`), so a real-noise false-alarm row can never
# be charted as if it were an injection-recall measurement. Kept as an allowlist deliberately;
# do not "simplify" it into an exclusion of "control".
_CASE_RP_RS = {"easy": 0.12, "moderate": 0.06, "weak": 0.025}


def load_champion_recall_by_case(db_path: Path, run_id: str | None = None) -> pd.DataFrame:
    """Per-generation champion's recall_by_case (stage3, falling back to stage2 for candidates
    that never reached stage3), joined against the known rp_rs depth for each difficulty case --
    the "Performance by difficulty" view's data source. Columns: generation, case, n, recall,
    rp_rs."""
    conn = _connect(db_path)
    try:
        if run_id is None:
            run_id_row = conn.execute(
                "SELECT run_id FROM runs ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            run_id = run_id_row["run_id"] if run_id_row else None
        if run_id is None:
            return pd.DataFrame(columns=["generation", "case", "n", "recall", "rp_rs"])
        gen_rows = conn.execute(
            "SELECT generation, champion_candidate_id FROM generations WHERE run_id = ? ORDER BY generation",
            (run_id,),
        ).fetchall()
        records = []
        for gen_row in gen_rows:
            champ_id = gen_row["champion_candidate_id"]
            if champ_id is None:
                continue
            metric_row = (
                conn.execute(
                    "SELECT recall_by_case FROM candidate_metrics WHERE candidate_id = ? AND stage = 'stage3'",
                    (champ_id,),
                ).fetchone()
                or conn.execute(
                    "SELECT recall_by_case FROM candidate_metrics WHERE candidate_id = ? AND stage = 'stage2'",
                    (champ_id,),
                ).fetchone()
            )
            if metric_row is None or metric_row["recall_by_case"] is None:
                continue
            for case_row in json.loads(metric_row["recall_by_case"]):
                if case_row["case"] not in _CASE_RP_RS:
                    continue
                records.append(
                    {
                        "generation": gen_row["generation"],
                        "case": case_row["case"],
                        "n": case_row["n"],
                        "recall": case_row["recall"],
                        "rp_rs": _CASE_RP_RS[case_row["case"]],
                    }
                )
        return pd.DataFrame(records)
    finally:
        conn.close()


def load_cost_efficiency(db_path: Path, run_id: str | None = None) -> pd.DataFrame:
    """Generation history with cumulative evaluations/runtime/spend added -- the "Cost
    efficiency" view's data source (improvement vs. evaluations / compute / spend)."""
    gen_history = load_generation_history(db_path, run_id)
    if gen_history.empty:
        return gen_history

    conn = _connect(db_path)
    try:
        run_id = gen_history.iloc[0]["run_id"]
        runtime_by_gen = dict(
            conn.execute(
                "SELECT c.generation, COALESCE(SUM(m.runtime_seconds), 0.0) AS total "
                "FROM candidates c LEFT JOIN candidate_metrics m ON m.candidate_id = c.id "
                "GROUP BY c.generation"
            ).fetchall()
        )
        cost_by_gen = dict(
            conn.execute(
                "SELECT generation, COALESCE(SUM(estimated_cost_usd), 0.0) AS total FROM llm_calls "
                "WHERE run_id = ? GROUP BY generation",
                (run_id,),
            ).fetchall()
        )
    finally:
        conn.close()

    gen_history = gen_history.copy()
    gen_history["gen_runtime_seconds"] = gen_history["generation"].map(runtime_by_gen).fillna(0.0)
    gen_history["gen_cost_usd"] = gen_history["generation"].map(cost_by_gen).fillna(0.0)
    gen_history["cumulative_evaluations"] = gen_history["candidates_tried"].cumsum()
    gen_history["cumulative_runtime_seconds"] = gen_history["gen_runtime_seconds"].cumsum()
    gen_history["cumulative_cost_usd"] = gen_history["gen_cost_usd"].cumsum()
    return gen_history


def load_recent_evaluation_events(
    db_path: Path, run_id: str | None = None, since_id: int = 0, limit: int = 500
) -> pd.DataFrame:
    """The most recent `limit` evaluation events newer than `since_id` (funnel.py::EvaluationEvent,
    persisted via EvolutionStore.insert_evaluation_event), in chronological order -- defaults to
    the most recent run, same convention as every other `load_*` function here. Columns: id,
    run_id, generation, candidate_id, tic_id, case_label, seed, stage, status, score,
    elapsed_seconds, created_at.

    Fetches by `ORDER BY id DESC LIMIT limit` (then reverses to chronological order) rather than
    `ASC LIMIT limit` -- with `since_id=0` (every caller today; watch.py polls this every tick with
    no incremental cursor), an ASC-ordered LIMIT always returns the FIRST `limit` events a run ever
    produced, not the most recent ones. A single candidate's stage3 pass alone can emit >500 events,
    so that ordering froze the "recent" view on ancient history the moment any run got that deep,
    never advancing again. DESC+reverse is correct for both this caller (since_id=0, wants "the
    tail") and a future incremental poller (since_id advancing between polls, wants "what's new,
    in order")."""
    conn = _connect(db_path)
    try:
        if run_id is None:
            run_id_row = conn.execute(
                "SELECT run_id FROM runs ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            run_id = run_id_row["run_id"] if run_id_row else None
        columns = [
            "id",
            "run_id",
            "generation",
            "candidate_id",
            "tic_id",
            "case_label",
            "seed",
            "stage",
            "status",
            "score",
            "elapsed_seconds",
            "created_at",
        ]
        if run_id is None:
            return pd.DataFrame(columns=columns)
        rows = conn.execute(
            "SELECT * FROM evaluation_events WHERE run_id = ? AND id > ? ORDER BY id DESC LIMIT ?",
            (run_id, since_id, limit),
        ).fetchall()
        if not rows:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame([dict(r) for r in reversed(rows)])
    finally:
        conn.close()


_IN_FLIGHT_CANDIDATES_COLUMNS = ["id", "generation", "parent_id", "hypothesis", "created_at"]

_REJECTED_CANDIDATES_COLUMNS = ["candidate_id", "generation", "status", "error", "fitness"]


def load_rejected_candidates(db_path: Path, run_id: str | None = None) -> pd.DataFrame:
    """Candidates that never reached a promotion attempt -- rejected mid-funnel
    (status='rejected_at_stageN'), discarded before evaluation ever started
    (status='llm_invalid_output'), or that passed the funnel but scored below the champion
    and so never became a promotion challenger (status='stage1'/'stage2'/'stage3' with no
    matching `promotion_attempts` row) -- with the most recent recorded error message, if any.
    `candidate_metrics.error` is only populated for a crash-tolerant rejection that actually ran
    (see evolution/loop.py), so `error` is None for e.g. `llm_invalid_output` or a non-challenger
    pass -- for that common case, `fitness` (F(q), persisted for every stage3 pass regardless of
    whether it became a challenger) gives a reason instead of a bare status. Still in-flight
    candidates (status='pending') are excluded -- see `load_in_flight_candidates`."""
    conn = _connect(db_path)
    try:
        if run_id is None:
            run_id_row = conn.execute(
                "SELECT run_id FROM runs ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            run_id = run_id_row["run_id"] if run_id_row else None
        if run_id is None:
            return pd.DataFrame(columns=_REJECTED_CANDIDATES_COLUMNS)
        rows = conn.execute(
            """
            SELECT c.id AS candidate_id, c.generation, c.status,
                   (SELECT cm.error FROM candidate_metrics cm
                    WHERE cm.candidate_id = c.id AND cm.error IS NOT NULL
                    ORDER BY cm.id DESC LIMIT 1) AS error,
                   (SELECT cm.fitness FROM candidate_metrics cm
                    WHERE cm.candidate_id = c.id AND cm.stage = 'stage3'
                    ORDER BY cm.id DESC LIMIT 1) AS fitness
            FROM candidates c
            WHERE c.run_id = ?
              AND c.status != 'pending'
              AND NOT EXISTS (
                  SELECT 1 FROM promotion_attempts pa WHERE pa.candidate_id = c.id
              )
            ORDER BY c.generation, c.id
            """,
            (run_id,),
        ).fetchall()
        if not rows:
            return pd.DataFrame(columns=_REJECTED_CANDIDATES_COLUMNS)
        return pd.DataFrame([dict(r) for r in rows])
    finally:
        conn.close()


def load_running_generation_best(
    db_path: Path, run_id: str, generation: int
) -> tuple[int, float] | None:
    """Best (candidate_id, recall_score) among candidates in `generation` with any recorded
    `candidate_metrics.recall_score` -- a live, provisional readout for a generation still in
    progress, when the true promotion-driving metric (F(q), only computed once the whole
    population's results are gathered -- see loop.py's post-ThreadPoolExecutor archive-insertion
    loop) isn't available yet. This is raw `recall_score`, NOT F(q) -- deliberately not conflated
    with it (see evolution/fitness.py's module docstring on why the two can disagree). Returns
    None if no candidate in this generation has any recall_score yet.

    Uses MAX(recall_score) per candidate, not "latest row by id": a candidate that scored
    normally at stage2 then crashed at stage3 gets a second, None-score terminal-marker row
    inserted after its real one (loop.py:541-561), which a naive "latest row" read would wrongly
    surface instead of the real score. No status filter -- `candidates.status` only ever reads
    'stageN' for a full stage3 PASS or 'rejected_at_stageN' otherwise (loop.py:563-568), so
    filtering on 'stage1'/'stage2'/'stage3' literally excluded every legitimately-scored but
    rejected candidate (e.g. a stage2 score rejection, which still records a real recall_score),
    which is exactly the data this readout exists to surface."""
    conn = _connect(db_path)
    try:
        row = conn.execute(
            """
            SELECT c.id AS candidate_id,
                   (SELECT MAX(m.recall_score) FROM candidate_metrics m
                    WHERE m.candidate_id = c.id) AS recall_score
            FROM candidates c
            WHERE c.run_id = ? AND c.generation = ?
            ORDER BY recall_score DESC
            LIMIT 1
            """,
            (run_id, generation),
        ).fetchone()
        if row is None or row["recall_score"] is None:
            return None
        return int(row["candidate_id"]), float(row["recall_score"])
    finally:
        conn.close()


def load_best_finished_candidate_by_generation(
    db_path: Path, run_id: str
) -> dict[int, tuple[int, float]]:
    """Best (candidate_id, recall_score) per generation -- same MAX(recall_score)-per-candidate
    approach as `load_running_generation_best` (see its docstring for why: no status filter, and
    MAX not "latest row", both needed to actually include score-rejected candidates instead of
    silently excluding them) -- but for every generation in one query. Used as a fallback readout
    for a generation that closed out with NO promotion_attempts row (e.g. every candidate crashed
    or was score-rejected before reaching a promotion comparison), so the watch TUI's Generations
    table doesn't have to show a bare '-' for a generation that actually produced usable results."""
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT c.generation AS generation, c.id AS candidate_id,
                   (SELECT MAX(m.recall_score) FROM candidate_metrics m
                    WHERE m.candidate_id = c.id) AS recall_score
            FROM candidates c
            WHERE c.run_id = ?
            """,
            (run_id,),
        ).fetchall()
    finally:
        conn.close()
    best: dict[int, tuple[int, float]] = {}
    for row in rows:
        if row["recall_score"] is None:
            continue
        gen = int(row["generation"])
        candidate_id, recall = int(row["candidate_id"]), float(row["recall_score"])
        current = best.get(gen)
        if current is None or recall > current[1]:
            best[gen] = (candidate_id, recall)
    return best


def load_in_flight_candidates(db_path: Path, run_id: str | None = None) -> pd.DataFrame:
    """Candidates currently mid-funnel-evaluation (status == 'pending') for a run, defaulting to
    the most recent run -- same convention as every other `load_*` function here. `status` is
    rewritten away from 'pending' the instant a candidate's funnel run finishes (see
    evolution/store.py::update_candidate_status), so this is the live "what's running right now"
    signal, distinct from `load_candidates`' `last_stage` (which lags a full stage behind since
    it's only written on stage completion)."""
    conn = _connect(db_path)
    try:
        if run_id is None:
            run_id_row = conn.execute(
                "SELECT run_id FROM runs ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            run_id = run_id_row["run_id"] if run_id_row else None
        if run_id is None:
            return pd.DataFrame(columns=_IN_FLIGHT_CANDIDATES_COLUMNS)
        rows = conn.execute(
            "SELECT id, generation, parent_id, hypothesis, created_at FROM candidates "
            "WHERE run_id = ? AND status = 'pending' ORDER BY id",
            (run_id,),
        ).fetchall()
        if not rows:
            return pd.DataFrame(columns=_IN_FLIGHT_CANDIDATES_COLUMNS)
        return pd.DataFrame([dict(r) for r in rows])
    finally:
        conn.close()


def load_archive(db_path: Path) -> pd.DataFrame:
    """Behavioral-signature archive clusters (evolution/archive.py), newest scope first --
    columns: scope_key, signature, candidate_id (NULL = BLS baseline), fitness F(q), q,
    threshold, per-case thresholded recalls, source_len, status, inserted_generation, plus the
    representative's hypothesis first line. Cluster membership beyond the representative comes
    from candidate_metrics.signature (load_archive_members)."""
    with _connect(db_path) as conn:
        try:
            rows = conn.execute(
                "SELECT a.scope_key, a.cluster_signature AS signature, a.candidate_id, a.fitness, "
                "       a.q, a.threshold, a.recall_weak, a.recall_moderate, a.source_len, a.status, "
                "       a.inserted_generation, a.run_id, c.hypothesis "
                "FROM archive a LEFT JOIN candidates c ON c.id = a.candidate_id "
                "ORDER BY a.scope_key, a.fitness DESC",
            ).fetchall()
        except sqlite3.OperationalError:
            return pd.DataFrame()  # legacy DB without the archive table
    return pd.DataFrame([dict(r) for r in rows])


def load_archive_members(db_path: Path, signature: str) -> pd.DataFrame:
    """Every candidate whose stage3 signature matches a cluster -- the full membership the
    archive table deliberately doesn't duplicate."""
    with _connect(db_path) as conn:
        try:
            rows = conn.execute(
                "SELECT c.id, c.generation, c.status, c.run_id, m.fitness, m.recall_score "
                "FROM candidate_metrics m JOIN candidates c ON c.id = m.candidate_id "
                "WHERE m.signature = ? ORDER BY c.id ASC",
                (signature,),
            ).fetchall()
        except sqlite3.OperationalError:
            return pd.DataFrame()
    return pd.DataFrame([dict(r) for r in rows])


def _cache_dir_size_bytes(cache_dir: Path) -> int:
    if not Path(cache_dir).exists():
        return 0
    return sum(f.stat().st_size for f in Path(cache_dir).rglob("*") if f.is_file())


def load_overview_metrics(db_path: Path, cache_dir: Path) -> dict:
    """Everything the Overview page's metric tiles need: baseline vs. current champion score/pAUC,
    relative improvement, experiment counts, cumulative spend/runtime, storage footprint."""
    gen_history = load_generation_history(db_path)
    candidates = load_candidates(db_path)
    run_summary = load_run_summary(db_path)

    if gen_history.empty:
        baseline_row = None
        champion_row = None
    else:
        baseline_row = gen_history.iloc[0]
        promoted = gen_history[gen_history["promoted"]]
        champion_row = promoted.iloc[-1] if not promoted.empty else baseline_row

    baseline_score = (
        float(baseline_row["champion_recall_score"]) if baseline_row is not None else None
    )
    champion_score = (
        float(champion_row["champion_recall_score"]) if champion_row is not None else None
    )
    relative_improvement = (
        (champion_score - baseline_score) / baseline_score
        if baseline_score not in (None, 0) and champion_score is not None
        else None
    )

    total_runtime_seconds = (
        float(candidates["total_runtime_seconds"].fillna(0.0).sum())
        if not candidates.empty
        else 0.0
    )

    return {
        "baseline_score": baseline_score,
        "champion_score": champion_score,
        "champion_ci": (champion_row["ci_lower"], champion_row["ci_upper"])
        if champion_row is not None
        else None,
        "relative_improvement": relative_improvement,
        "baseline_pauc": float(baseline_row["champion_pauc"])
        if baseline_row is not None and baseline_row["champion_pauc"] is not None
        else None,
        "champion_pauc": float(champion_row["champion_pauc"])
        if champion_row is not None and champion_row["champion_pauc"] is not None
        else None,
        "experiment_count": int(len(candidates)),
        "cumulative_llm_spend_usd": float(run_summary["total_cost_usd"])
        if run_summary and run_summary["total_cost_usd"] is not None
        else 0.0,
        "cumulative_detector_runtime_seconds": total_runtime_seconds,
        "storage_footprint_bytes": _cache_dir_size_bytes(cache_dir),
        "run_summary": run_summary,
    }

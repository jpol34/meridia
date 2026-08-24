"""Automated pass/fail check for the archive-redesign pilot run's preregistered success criteria
(docs/ROADMAP.md item 1): >=3 distinct behavioral clusters beyond baseline, >=1 archive member
with F(q) exceeding the baseline's, zero determinism violations, cost within budget. Exists so
judging the pilot is one deterministic command instead of manual archive/DB inspection -- same
motivation as run_health.py's report replacing manual SQL audits.

Read-only: opens a read-only connection for the archive/cost queries, and only opens a write-
capable EvolutionStore (via replay_history, same as the existing `replay` CLI command) to run the
determinism check, which is a pure function of already-stored rows."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from transitforge.dashboard.queries import _connect
from transitforge.evolution.replay import ScopeReport, replay_history
from transitforge.evolution.run_health import _total_cost_usd
from transitforge.evolution.store import EvolutionStore

MIN_ACTIVE_CLUSTERS_BEYOND_BASELINE = 3


@dataclass
class PilotCriteriaReport:
    run_id: str
    n_active_clusters: int
    clusters_pass: bool
    baseline_fitness: float | None
    best_active_fitness: float | None
    fitness_pass: bool
    determinism_pass: bool
    total_cost_usd: float
    max_external_spend_usd: float
    cost_pass: bool
    overall_pass: bool
    notes: list[str] = field(default_factory=list)


def _archive_rows(conn, run_id: str) -> list:
    return conn.execute(
        "SELECT cluster_signature, fitness, status FROM archive "
        "WHERE run_id = ? AND evicted_at IS NULL",
        (run_id,),
    ).fetchall()


def _reports_equal(a: list[ScopeReport], b: list[ScopeReport]) -> bool:
    """True iff two `replay_history` outputs agree on every scored (candidate_id, fitness,
    signature) triple -- the determinism criterion is about the scoring being a pure function of
    stored rows, not about incidental report-object identity or ordering already guaranteed by
    replay_history's own deterministic sort."""
    if len(a) != len(b):
        return False
    for scope_a, scope_b in zip(a, b, strict=True):
        if scope_a.scope_key != scope_b.scope_key or scope_a.n_items != scope_b.n_items:
            return False
        if len(scope_a.entries) != len(scope_b.entries):
            return False
        for entry_a, entry_b in zip(scope_a.entries, scope_b.entries, strict=True):
            if (entry_a.candidate_id, entry_a.fitness, entry_a.signature) != (
                entry_b.candidate_id,
                entry_b.fitness,
                entry_b.signature,
            ):
                return False
    return True


def _check_determinism(db_path: Path, q: float) -> bool:
    store = EvolutionStore(db_path)
    store.init_schema()
    try:
        first = replay_history(store, q=q)
        second = replay_history(store, q=q)
    finally:
        store.close()
    return _reports_equal(first, second)


def build_pilot_criteria_report(
    db_path: Path,
    run_id: str,
    max_external_spend_usd: float,
    q: float = 0.10,
) -> PilotCriteriaReport:
    conn = _connect(db_path)
    try:
        rows = _archive_rows(conn, run_id)
        total_cost_usd = _total_cost_usd(conn, run_id)
    finally:
        conn.close()

    active_signatures = {r["cluster_signature"] for r in rows if r["status"] == "active"}
    baseline_rows = [r for r in rows if r["status"] == "baseline"]
    active_fitnesses = [r["fitness"] for r in rows if r["status"] == "active"]

    baseline_fitness = baseline_rows[0]["fitness"] if baseline_rows else None
    best_active_fitness = max(active_fitnesses) if active_fitnesses else None

    notes = []
    if baseline_fitness is None:
        notes.append("no baseline archive entry found for this run_id")
    if not active_fitnesses:
        notes.append("no active archive entries found for this run_id")

    n_active_clusters = len(active_signatures)
    clusters_pass = n_active_clusters >= MIN_ACTIVE_CLUSTERS_BEYOND_BASELINE

    fitness_pass = (
        baseline_fitness is not None
        and best_active_fitness is not None
        and best_active_fitness > baseline_fitness
    )

    determinism_pass = _check_determinism(db_path, q)

    cost_pass = total_cost_usd <= max_external_spend_usd

    overall_pass = clusters_pass and fitness_pass and determinism_pass and cost_pass

    return PilotCriteriaReport(
        run_id=run_id,
        n_active_clusters=n_active_clusters,
        clusters_pass=clusters_pass,
        baseline_fitness=baseline_fitness,
        best_active_fitness=best_active_fitness,
        fitness_pass=fitness_pass,
        determinism_pass=determinism_pass,
        total_cost_usd=total_cost_usd,
        max_external_spend_usd=max_external_spend_usd,
        cost_pass=cost_pass,
        overall_pass=overall_pass,
        notes=notes,
    )


def format_pilot_criteria_report(report: PilotCriteriaReport) -> str:
    def _mark(passed: bool) -> str:
        return "PASS" if passed else "FAIL"

    lines = [
        f"Pilot success criteria: {report.run_id}",
        f"  [{_mark(report.clusters_pass)}] behavioral clusters beyond baseline: "
        f"{report.n_active_clusters} (need >= {MIN_ACTIVE_CLUSTERS_BEYOND_BASELINE})",
        f"  [{_mark(report.fitness_pass)}] best active F(q) "
        f"({report.best_active_fitness if report.best_active_fitness is not None else 'n/a'}) "
        f"> baseline F(q) "
        f"({report.baseline_fitness if report.baseline_fitness is not None else 'n/a'})",
        f"  [{_mark(report.determinism_pass)}] zero determinism violations (replay twice, "
        "identical scoring)",
        f"  [{_mark(report.cost_pass)}] cost ${report.total_cost_usd:.2f} within budget "
        f"${report.max_external_spend_usd:.2f}",
        f"Overall: {_mark(report.overall_pass)}",
    ]
    if report.notes:
        lines.append("Notes:")
        lines.extend(f"  - {n}" for n in report.notes)
    return "\n".join(lines)

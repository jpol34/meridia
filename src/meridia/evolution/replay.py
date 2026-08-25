"""Counterfactual re-scoring of stored evolution history under F(q) + behavioral signatures.

Reads every stage3-reaching candidate ever persisted to an evolve.db (their raw per-item rows
are stored even for rejected candidates), recomputes the threshold-matched fitness and signature
for each, clusters by exact signature equality, and prints the archive that WOULD exist under
the new selection rules -- all without spending a single LLM call. This is both the migration
sanity check (does the new metric see the history we already documented -- e.g. candidate 9's
weak/moderate trade landing in its own cluster?) and the standing determinism harness: replaying
the same DB twice must produce identical output, because everything here is a pure function of
stored rows.

Scoping: signatures are bit-vectors over a (tic_id, seed, case) item universe, so they are only
comparable between row sets produced under the same dataset manifest, funnel config, AND seed
(seed is part of the universe's identity too -- stage3's injection realizations, and thus the
`seed` component of every item, are derived from the ambient run seed). Row sets are grouped by
(manifest_hash, funnel_config_hash, seed) from the `runs` table; legacy rows whose run predates
the hash columns group under a shared 'legacy' scope regardless of seed (seed predates the hash
columns, so a pre-hash-migration row has no meaningful hash pairing to combine it with anyway).
Universes are the union of items seen in a scope -- a candidate missing an item scores 0 for it
(crash = not recovered)."""

from __future__ import annotations

from dataclasses import dataclass, field

from meridia.evolution.fitness import item_universe_from_rows, score_rows
from meridia.evolution.store import EvolutionStore

BASELINE_LABEL = "BLS baseline"


@dataclass
class ReplayEntry:
    candidate_id: int | None  # None = the BLS baseline row set
    generation: int | None
    run_id: str | None
    status: str | None
    hypothesis: str | None
    source_len: int | None
    fitness: float | None
    threshold: float | None
    signature: str | None
    recall_by_case: dict | None


@dataclass
class ReplayCluster:
    signature: str
    representative: ReplayEntry
    member_candidate_ids: list[int | None] = field(default_factory=list)


@dataclass
class ScopeReport:
    scope_key: str
    n_items: int
    entries: list[ReplayEntry] = field(default_factory=list)
    clusters: list[ReplayCluster] = field(default_factory=list)


def _scope_key(manifest_hash: str | None, funnel_config_hash: str | None, seed: int | None) -> str:
    if manifest_hash is None and funnel_config_hash is None:
        return "legacy"
    return f"{manifest_hash}:{funnel_config_hash}:{seed}"


def _representative_sort_key(entry: ReplayEntry) -> tuple:
    """Shortest source wins within a cluster; ties break to the lower candidate id (the baseline,
    with no source or id, sorts last -- it only ever represents its own cluster when alone)."""
    source_len = entry.source_len if entry.source_len is not None else float("inf")
    candidate_id = entry.candidate_id if entry.candidate_id is not None else float("inf")
    return (source_len, candidate_id)


def replay_history(store: EvolutionStore, q: float = 0.10) -> list[ScopeReport]:
    candidates = store.get_stage3_candidates()
    baselines = store.get_baseline_row_sets()

    scopes: dict[str, list[tuple[dict, bool]]] = {}
    for entry in baselines:
        key = _scope_key(entry["manifest_hash"], entry["funnel_config_hash"], entry["seed"])
        scopes.setdefault(key, []).append((entry, True))
    for entry in candidates:
        key = _scope_key(entry["manifest_hash"], entry["funnel_config_hash"], entry["seed"])
        scopes.setdefault(key, []).append((entry, False))

    reports = []
    for key in sorted(scopes):
        members = scopes[key]
        row_sets = [
            (entry["val_raw_rows"] if is_baseline else entry["stage3_raw_rows"])
            for entry, is_baseline in members
        ]
        universe = item_universe_from_rows(row_sets)
        report = ScopeReport(scope_key=key, n_items=len(universe))

        for (entry, is_baseline), rows in zip(members, row_sets, strict=False):
            scored = score_rows(rows, q, universe)
            report.entries.append(
                ReplayEntry(
                    candidate_id=None if is_baseline else entry["candidate_id"],
                    generation=None if is_baseline else entry["generation"],
                    run_id=None if is_baseline else entry["run_id"],
                    status="baseline" if is_baseline else entry["status"],
                    hypothesis=None if is_baseline else entry["hypothesis"],
                    source_len=None if is_baseline else len(entry["source_code"] or ""),
                    fitness=scored.fitness,
                    threshold=scored.threshold,
                    signature=scored.signature,
                    recall_by_case=scored.recall_by_case,
                )
            )

        by_signature: dict[str, list[ReplayEntry]] = {}
        for replay_entry in report.entries:
            if replay_entry.signature is not None:
                by_signature.setdefault(replay_entry.signature, []).append(replay_entry)

        clusters = []
        for signature, cluster_entries in by_signature.items():
            cluster_entries = sorted(cluster_entries, key=_representative_sort_key)
            clusters.append(
                ReplayCluster(
                    signature=signature,
                    representative=cluster_entries[0],
                    member_candidate_ids=[e.candidate_id for e in cluster_entries],
                )
            )
        # Highest fitness first; deterministic tie-break on signature (unique per cluster).
        report.clusters = sorted(
            clusters,
            key=lambda c: (-(c.representative.fitness or 0.0), c.signature),
        )
        reports.append(report)

    return reports


def format_report(reports: list[ScopeReport], q: float) -> str:
    lines = [f"Counterfactual archive under F(q={q}) -- exact-signature clusters, best first."]
    if not reports:
        lines.append("No stage3 candidates or cached baselines found in this database.")
        return "\n".join(lines)

    for report in reports:
        lines.append("")
        lines.append(f"Scope {report.scope_key} ({report.n_items} signature items):")
        if not report.clusters:
            lines.append("  no scoreable row sets (no control rows -> F(q) undefined)")
            continue
        for rank, cluster in enumerate(report.clusters, start=1):
            rep = cluster.representative
            label = BASELINE_LABEL if rep.candidate_id is None else f"candidate {rep.candidate_id}"
            per_case = ""
            if rep.recall_by_case:
                per_case = "  " + "  ".join(
                    f"{case}={entry['recall']:.3f}"
                    for case, entry in sorted(rep.recall_by_case.items())
                )
            members = ", ".join(
                BASELINE_LABEL if member is None else str(member)
                for member in cluster.member_candidate_ids
            )
            fitness_text = f"{rep.fitness:.4f}" if rep.fitness is not None else "n/a"
            lines.append(f"  #{rank} F={fitness_text}{per_case}  rep={label}  members=[{members}]")
            if rep.hypothesis:
                lines.append(f"      {rep.hypothesis.splitlines()[0][:160]}")

        unscored = [e for e in report.entries if e.signature is None]
        if unscored:
            ids = ", ".join(str(e.candidate_id) for e in unscored)
            lines.append(f"  unscoreable (no control rows): candidates {ids}")
    return "\n".join(lines)

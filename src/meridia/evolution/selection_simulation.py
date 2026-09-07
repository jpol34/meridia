from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from meridia.dashboard.queries import _connect
from meridia.evolution.archive import Archive, SelectionConfig, rank_softmax_probs
from meridia.evolution.fitness import ScoredRows
from meridia.evolution.store import EvolutionStore

# Answers "is the current SelectionConfig too greedy?" cheaply, over historical fitness data
# already in the `archive` table -- no LLM calls, no sandbox execution, no live run. Grew out of
# a 2026-08-23 audit finding candidates 52+51 got 61% of parent_samples draws under the (then)
# raw-fitness-softmax config.
#
# LIMITATION (explicitly disclosed, not hidden): this replays over the archive's point-in-time/
# final fitness snapshot for a run, not the live-evolving state the real run's RNG actually
# sampled against generation-by-generation. It's a directional check on how concentrated
# rank-softmax sampling WOULD be under an alternative config given the fitness spread that
# emerged, not a bit-exact replay of the real run's draws.
#
# Phase 2.4 (B2 -- rank-based softmax parent sampling) REDESIGNED this module's public surface,
# not just its internals (see docs/phase2_plan.md's "Revised per plan-critic" note under B2):
# `simulate_configs` used to take a bare `np.ndarray` of fitness values and a `generation` (for
# the now-deleted linear anneal schedule) and call `anneal_temperature`/`_softmax_probs` directly
# over raw fitness magnitude. Rank-softmax needs a consistent TIE-BREAK order to assign ranks
# (today `Archive.sampleable()` sorts by `(-fitness, signature)`, archive.py), which a bare
# fitness array cannot reconstruct -- two equal-fitness entries have no defined relative rank
# without their signatures. `ArchiveFitnessEntry` (below) carries the signature alongside the
# fitness so this module can replicate the exact same sort/tie-break the live sampler uses, and
# `simulate_configs` now calls `rank_softmax_probs` -- the SAME function `Archive.sample_parents`
# calls -- rather than reimplementing rank-softmax independently (see
# `tests/test_selection_simulation.py`'s load-bearing check for this).


@dataclass
class ArchiveFitnessEntry:
    """One archive representative's fitness + the signature needed to break rank ties the exact
    same way `Archive.sampleable()` does (`(-fitness, signature)`, ascending signature string) --
    see the module docstring for why a bare fitness array is not enough for rank-softmax."""

    fitness: float
    signature: str


def load_final_archive_entries(db_path: Path, run_id: str) -> list[ArchiveFitnessEntry]:
    """Fitness + signature of every non-evicted, non-reference archive entry (active + baseline)
    for a run -- i.e. the same pool `Archive.sampleable()` would draw from, at the final DB state.

    Archive entries are scoped by `f"{manifest_hash}:{funnel_config_hash}:{seed}"`
    (evolution/archive.py), NOT by run_id -- `seed_baseline` inserts the baseline once per scope
    under a synthetic run_id ('reference-benchmark' in production), and a resumed run's active
    clusters keep whichever run_id first inserted their representative, never a later resuming
    run's run_id. Filtering by run_id directly would silently miss the baseline and undercount
    the archive down to only clusters `run_id` happened to originate -- the same bug caught and
    fixed in pilot_criteria.py's report (see its `_scope_key_for_run` docstring). Resolve the
    run's scope from `runs` first, exactly as that fix does. `seed` is part of the scope key
    because the behavioral-signature universe itself is seed-derived (stage3's injection
    realizations come from the ambient run seed) -- two runs sharing a manifest+funnel but
    different seeds are not comparable and must not be pooled."""
    conn = _connect(db_path)
    try:
        run_row = conn.execute(
            "SELECT manifest_hash, funnel_config_hash, seed FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if (
            run_row is None
            or run_row["manifest_hash"] is None
            or run_row["funnel_config_hash"] is None
            or run_row["seed"] is None
        ):
            return []
        scope_key = f"{run_row['manifest_hash']}:{run_row['funnel_config_hash']}:{run_row['seed']}"
        rows = conn.execute(
            "SELECT fitness, cluster_signature FROM archive "
            "WHERE scope_key = ? AND status IN ('active', 'baseline') AND evicted_at IS NULL",
            (scope_key,),
        ).fetchall()
        return [
            ArchiveFitnessEntry(fitness=r["fitness"], signature=r["cluster_signature"])
            for r in rows
        ]
    finally:
        conn.close()


def load_final_archive_fitnesses(db_path: Path, run_id: str) -> np.ndarray:
    """Back-compat thin wrapper over `load_final_archive_entries` for callers that only need the
    bare fitness values (e.g. a quick concentration eyeball where tie-break order doesn't
    matter) -- order is NOT the rank order `simulate_configs` uses internally; callers that need
    correct rank-softmax probabilities must use `load_final_archive_entries` directly."""
    return np.array([e.fitness for e in load_final_archive_entries(db_path, run_id)], dtype=float)


def top_n_share(probs: np.ndarray, n: int) -> float:
    return float(np.sort(probs)[-n:].sum())


def gini(probs: np.ndarray) -> float:
    """Gini coefficient over the sampling-probability distribution -- 0 = uniform, ->1 =
    maximally concentrated on one cluster."""
    if len(probs) <= 1:
        return 0.0
    sorted_probs = np.sort(probs)
    n = len(sorted_probs)
    cumulative = np.cumsum(sorted_probs)
    return float((n + 1 - 2 * np.sum(cumulative) / cumulative[-1]) / n)


@dataclass
class ConfigConcentration:
    label: str
    config: SelectionConfig
    top1_share: float
    top2_share: float
    gini: float


def simulate_configs(
    entries: list[ArchiveFitnessEntry], configs: list[tuple[str, SelectionConfig]]
) -> list[ConfigConcentration]:
    """For each (label, SelectionConfig), rank `entries` by the canonical `(-fitness, signature)`
    tie-break (matching `Archive.sampleable()`) and compute `rank_softmax_probs` at that config's
    fixed `rank_softmax_temperature` -- calls the exact same `rank_softmax_probs` the live
    sampler uses (see test_selection_simulation.py's load-bearing check that both call sites
    share one implementation). No `generation` parameter: Phase 2.4 (B2) removed the anneal
    schedule, so there is nothing generation-dependent left to simulate.

    Returns [] for an empty archive (e.g. very early in a run, before any cluster is active) --
    there is nothing to simulate concentration over."""
    if not entries:
        return []
    ranked = sorted(entries, key=lambda e: (-e.fitness, e.signature))
    n = len(ranked)
    results = []
    for label, config in configs:
        probs = rank_softmax_probs(n, config.rank_softmax_temperature)
        results.append(
            ConfigConcentration(
                label=label,
                config=config,
                top1_share=top_n_share(probs, 1),
                top2_share=top_n_share(probs, min(2, n)),
                gini=gini(probs),
            )
        )
    return results


def format_report(results: list[ConfigConcentration]) -> str:
    lines = ["Archive parent-sampling concentration by SelectionConfig (directional, not a"]
    lines.append("bit-exact replay -- see selection_simulation.py's module docstring):")
    for r in results:
        lines.append(
            f"  {r.label}: T={r.config.rank_softmax_temperature}  "
            f"top1={r.top1_share:.1%}  top2={r.top2_share:.1%}  gini={r.gini:.3f}"
        )
    return "\n".join(lines)


# --- Phase 2.4 (B1): novelty-rule replay -------------------------------------------------------
#
# "does a 3-axis grid with realistic bin counts actually admit meaningfully more diversity than
# today's exact-match signature at population=3-4/generations=4 scale, or is the cell count too
# fine to ever get revisited (same sparsity problem, different coordinates)?" -- docs/phase2_plan.md
# B1's "Remaining open question", required to be checked via simulation before trusting the design
# (not just argued from first principles). The functions below replay a candidate sequence through
# a real (throwaway, on-disk-temp) `Archive` twice -- once under `novelty_mode="signature_exact"`,
# once under `"grid"` -- and report admitted-cluster counts, reusing `Archive.insert`'s real
# admission logic rather than a separately-maintained reimplementation (so this replay can never
# silently drift from what the live archive actually does).


@dataclass
class NoveltyCandidate:
    """One synthetic/historical candidate's admission-relevant fields -- everything
    `Archive.insert` needs to decide admission under either novelty rule. `source_len` matters
    only for `signature_exact` mode's "shorter source wins" representative tie-break."""

    signature: str
    fitness: float
    pauc: float
    recall_easy: float
    source_len: int = 100


@dataclass
class NoveltyReplayResult:
    novelty_mode: str
    total_candidates: int
    new_cluster_outcomes: int  # how many times admission produced a brand-new cell/cluster
    final_active_clusters: int  # surviving (non-evicted) active clusters at replay end


def _replay_one_mode(
    candidates: list[NoveltyCandidate], novelty_mode: str, base_config: SelectionConfig
) -> NoveltyReplayResult:
    config = base_config.model_copy(update={"novelty_mode": novelty_mode})
    with tempfile.TemporaryDirectory() as tmp_dir:
        store = EvolutionStore(Path(tmp_dir) / "novelty_sim.db")
        store.init_schema()
        try:
            # A dummy single-item universe: admission logic (signature equality / grid cell
            # membership) only ever compares against `self.entries`, never re-derives anything
            # from `universe` itself -- the universe is only load-bearing for `Archive.score()`,
            # which this replay deliberately bypasses (candidates arrive pre-scored, exactly as
            # a historical-archive replay's synthetic/recorded fitness values are).
            archive = Archive(store, "novelty-sim-scope", [("sim", 0, "weak")], config, run_seed=0)
            new_cluster_outcomes = 0
            for i, cand in enumerate(candidates):
                scored = ScoredRows(
                    q=config.q,
                    threshold=0.0,
                    fitness=cand.fitness,
                    recall_by_case={
                        "weak": {"n": 1, "recall": cand.fitness},
                        "moderate": {"n": 1, "recall": cand.fitness},
                        "easy": {"n": 1, "recall": cand.recall_easy},
                    },
                    signature=cand.signature,
                )
                outcome = archive.insert(
                    candidate_id=i,
                    scored=scored,
                    source_code="x" * cand.source_len,
                    hypothesis=None,
                    generation=1,
                    run_id="novelty-sim",
                    pauc=cand.pauc,
                )
                if outcome == "new_cluster":
                    new_cluster_outcomes += 1
            final_active = sum(1 for e in archive.entries if e.status == "active")
        finally:
            store.close()
    return NoveltyReplayResult(
        novelty_mode=novelty_mode,
        total_candidates=len(candidates),
        new_cluster_outcomes=new_cluster_outcomes,
        final_active_clusters=final_active,
    )


def simulate_novelty_admission(
    candidates: list[NoveltyCandidate], base_config: SelectionConfig | None = None
) -> list[NoveltyReplayResult]:
    """Replay `candidates` (in order) through a throwaway `Archive` under both novelty rules,
    reusing the real `Archive.insert` admission logic. Returns
    `[signature_exact_result, grid_result]`."""
    base = base_config or SelectionConfig()
    return [
        _replay_one_mode(candidates, "signature_exact", base),
        _replay_one_mode(candidates, "grid", base),
    ]


def synthetic_candidates(n: int, seed: int = 0, n_items: int = 24) -> list[NoveltyCandidate]:
    """Deterministic (seeded) synthetic candidate sequence for the B1 sparsity replay -- offline
    simulation tooling, not part of the live deterministic run path (see archive.py's module
    docstring for that stricter contract), so an explicitly-seeded `np.random.default_rng` is
    the right tool here, not `archive.py::_hash64`. Signatures are random `n_items`-bit vectors
    (hex-packed the same way `fitness.py::behavioral_signature` packs real ones), fitness/pauc/
    recall_easy are independent uniform draws -- a crude but adequate stand-in for "a run's worth
    of behaviorally varied candidates" absent a real historical archive fixture with pauc/
    recall_easy/signature all populated (the existing `pilot_archive_fitnesses.json` fixture only
    has bare fitness floats, not enough for a novelty-rule replay)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        bits = rng.integers(0, 2, size=n_items)
        packed = bytearray((n_items + 7) // 8)
        for j, bit in enumerate(bits):
            if bit:
                packed[j // 8] |= 1 << (7 - (j % 8))
        out.append(
            NoveltyCandidate(
                signature=packed.hex(),
                fitness=float(rng.uniform(0.1, 0.9)),
                pauc=float(rng.uniform(0.05, 0.95)),
                recall_easy=float(rng.uniform(0.1, 1.0)),
                source_len=int(rng.integers(50, 500)),
            )
        )
    return out

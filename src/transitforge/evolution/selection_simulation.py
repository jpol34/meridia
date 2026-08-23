from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from transitforge.evolution.archive import SelectionConfig, _softmax_probs

# Answers "is the current SelectionConfig too greedy?" cheaply, over historical fitness data
# already in the `archive` table -- no LLM calls, no sandbox execution, no live run. Grew out of
# a 2026-08-23 audit finding candidates 52+51 got 61% of parent_samples draws under the current
# config (temperature_initial=0.10, temperature_min=0.02, anneal_generations=12).
#
# LIMITATION (explicitly disclosed, not hidden): this replays over the archive's point-in-time/
# final fitness snapshot for a run, not the live-evolving state the real run's RNG actually
# sampled against generation-by-generation. It's a directional check on how concentrated softmax
# sampling WOULD be under an alternative config given the fitness spread that emerged, not a
# bit-exact replay of the real run's draws.


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def load_final_archive_fitnesses(db_path: Path, run_id: str) -> np.ndarray:
    """Fitness values of every non-evicted, non-reference archive entry (active + baseline) for
    a run -- i.e. the same pool `Archive.sampleable()` would draw from, at the final DB state."""
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT fitness FROM archive WHERE run_id = ? AND status IN ('active', 'baseline')",
            (run_id,),
        ).fetchall()
        return np.array([r["fitness"] for r in rows], dtype=float)
    finally:
        conn.close()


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
    fitnesses: np.ndarray, configs: list[tuple[str, SelectionConfig]], generation: int = 1
) -> list[ConfigConcentration]:
    """For each (label, SelectionConfig), compute the softmax(F/T) distribution at the given
    generation's annealed temperature over the SAME fitness values, and report concentration
    metrics -- calls the exact same `_softmax_probs` the live sampler uses (see
    test_evolution_archive.py's load-bearing check that both call sites share one
    implementation)."""
    results = []
    for label, config in configs:
        n = max(1, config.anneal_generations)
        frac = min(1.0, max(0, generation - 1) / n)
        temp = max(
            config.temperature_min,
            config.temperature_initial * (1.0 - frac) + config.temperature_min * frac,
        )
        probs = _softmax_probs(fitnesses, temp)
        results.append(
            ConfigConcentration(
                label=label,
                config=config,
                top1_share=top_n_share(probs, 1),
                top2_share=top_n_share(probs, min(2, len(probs))),
                gini=gini(probs),
            )
        )
    return results


def format_report(results: list[ConfigConcentration]) -> str:
    lines = ["Archive parent-sampling concentration by SelectionConfig (directional, not a"]
    lines.append("bit-exact replay -- see selection_simulation.py's module docstring):")
    for r in results:
        lines.append(
            f"  {r.label}: T_initial={r.config.temperature_initial} T_min={r.config.temperature_min} "
            f"anneal={r.config.anneal_generations}  "
            f"top1={r.top1_share:.1%}  top2={r.top2_share:.1%}  gini={r.gini:.3f}"
        )
    return "\n".join(lines)

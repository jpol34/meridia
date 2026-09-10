"""Turns a `Budgets` config plus a detected `CpuBudget` into the concrete pool widths an
`evolve` run uses.

Called EXACTLY ONCE per process, at the top of `loop.py::_run_evolution_locked`. There is no
mid-run resizing: a generation's promotion statistics are compared against the previous
generation's, and silently changing contention partway through a run would make those two
generations incomparable for reasons that appear nowhere in the DB.

The output is threaded through `_run_evolution_locked` as an explicit local rather than folded
back into `budgets` via `model_copy(update=...)`. That is not a style preference. Two call sites
-- `racing.py::resolve_near_tie` and `champion_reeval.py::reevaluate_champion` -- must keep
reading the RAW `budgets.max_concurrent_candidates`, and a mutated-config approach would reach
them invisibly. See loop.py's comments at those two sites for why.

Safety model, restated because it is the whole reason this module is careful:

* `baseline_workers`, `bootstrap_workers`, `max_concurrent_candidates` are output-invariant. They
  change wall clock and nothing else, so auto mode scales them freely.
* `max_concurrent_evaluations_per_candidate` is NOT output-invariant. More concurrent sandbox
  workers means more CPU contention, which inflates the `elapsed_seconds` measured INSIDE each
  worker, which pushes real evaluations across `funnel.yaml::per_star_timeout_seconds`'s flat
  20s, which records them as `crashed` -- and crashed rows feed recall_by_case -> F(q) -> pAUC ->
  the promotion bootstrap. So auto mode may only ever hold this knob level or lower it. Raising
  it requires a human editing `benchmark_validated_evals_per_candidate` after the RUN_MODE=
  benchmark sweep, and that value is a CEILING here, never a target.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from meridia.evolution.budgets import Budgets
from meridia.utils.cpu import CpuBudget

#: Operator escape hatch, checked before the config's own `mode`. This is what makes flipping a
#: Railway service to auto (and, more importantly, rolling that flip back) a variable change
#: rather than a redeploy. Only the exact strings "fixed" and "auto" count; anything else -- a
#: typo, an empty string -- falls through to the config, since a mistyped variable must not
#: silently pick a mode nobody asked for.
CPU_SCALING_ENV_VAR = "MERIDIA_CPU_SCALING"

_VALID_MODES = ("fixed", "auto")


@dataclass(frozen=True)
class ResolvedConcurrency:
    """The pool widths for this run. Every field is guaranteed `>= 1`, which is what keeps
    `ThreadPoolExecutor(max_workers=0)` (a hard ValueError) unreachable no matter how small or
    strange the detected CPU budget turns out to be."""

    baseline_workers: int
    max_concurrent_candidates: int
    max_concurrent_evaluations_per_candidate: int
    bootstrap_workers: int
    mode: str
    notes: tuple[str, ...]

    def describe(self) -> str:
        return (
            f"mode={self.mode} baseline_workers={self.baseline_workers} "
            f"candidates={self.max_concurrent_candidates} "
            f"evals_per_candidate={self.max_concurrent_evaluations_per_candidate} "
            f"bootstrap_workers={self.bootstrap_workers}"
        )


def _resolve_mode(budgets: Budgets) -> tuple[str, str]:
    """`(mode, source)` -- the env var wins over config when it names a valid mode."""
    raw = os.environ.get(CPU_SCALING_ENV_VAR)
    if raw in _VALID_MODES:
        return (raw, CPU_SCALING_ENV_VAR)
    if raw is not None:
        return (
            budgets.cpu_scaling.mode,
            f"config (ignored invalid {CPU_SCALING_ENV_VAR}={raw!r})",
        )
    return (budgets.cpu_scaling.mode, "config")


def _override_or(override: int | None, fallback: int) -> int:
    """An explicit `--workers` value if it is a real one; `fallback` otherwise.

    `0` is treated as unset rather than as a literal zero-worker request -- nobody means "run the
    baseline pass with no workers", and honoring it would build a 0-wide pool.
    """
    return override if (override is not None and override > 0) else fallback


def resolve_concurrency(
    budgets: Budgets,
    population: int,
    cpu: CpuBudget,
    baseline_workers_override: int | None = None,
) -> ResolvedConcurrency:
    """Derives this run's pool widths.

    Under `mode="fixed"` the config scalars are returned verbatim and `cpu` is never touched --
    not one attribute read. That is asserted by a test that passes an object which raises on
    attribute access, because "fixed mode is a behavior no-op" is the property that lets this
    whole change ship dark, and it is only worth as much as its proof.
    """
    mode, mode_source = _resolve_mode(budgets)
    notes: list[str] = [f"mode={mode} (from {mode_source})"]

    if mode != "auto":
        return ResolvedConcurrency(
            baseline_workers=_override_or(baseline_workers_override, os.cpu_count() or 4),
            max_concurrent_candidates=max(1, budgets.max_concurrent_candidates),
            max_concurrent_evaluations_per_candidate=max(
                1, budgets.max_concurrent_evaluations_per_candidate
            ),
            bootstrap_workers=max(1, budgets.max_concurrent_candidates),
            mode="fixed",
            notes=(),
        )

    cs = budgets.cpu_scaling
    budget = max(1, int((cpu.usable - cs.reserved_cpus) * cs.utilization))
    notes.append(
        f"cpu budget={budget} (usable={cpu.usable} source={cpu.source} "
        f"reserved={cs.reserved_cpus} utilization={cs.utilization})"
    )

    # The dangerous knob. `min` of three ceilings, so it can only ever come out at or below what
    # config already asked for -- auto mode is structurally incapable of raising it.
    configured_evals = max(1, budgets.max_concurrent_evaluations_per_candidate)
    validated_cap = cs.benchmark_validated_evals_per_candidate or configured_evals
    evals = max(1, min(configured_evals, validated_cap, budget))
    if evals != configured_evals:
        notes.append(f"evals_per_candidate lowered {configured_evals} -> {evals}")

    # Output-invariant, so this one is free to grow into whatever the CPU budget allows -- but
    # never past `population`, since a slot that does not exist cannot be filled.
    candidates = max(1, min(population, max(1, budgets.max_concurrent_candidates), budget // evals))

    if cs.max_total_workers is not None:
        # Shed candidate-level width FIRST: it is the output-invariant axis, so trimming it costs
        # only wall clock. Touching `evals` is the last resort and only once there is a single
        # candidate left to trim from.
        while candidates > 1 and candidates * evals > cs.max_total_workers:
            candidates -= 1
        if candidates * evals > cs.max_total_workers:
            evals = max(1, cs.max_total_workers // candidates)
        notes.append(
            f"max_total_workers={cs.max_total_workers} -> {candidates}x{evals}={candidates * evals}"
        )

    baseline_workers = _override_or(baseline_workers_override, max(1, budget))

    # Sized against `population`, deliberately NOT against `candidates`. The bootstrap executor
    # fans out over promotion CHALLENGERS -- every stage3-passing candidate of the generation --
    # which is bounded by `population`, not by how many candidates were evaluated concurrently.
    # Those two numbers have no causal relationship; coupling them would just be an arbitrary
    # constraint that happens to be smaller.
    bootstrap_workers = max(1, min(population, budget))

    return ResolvedConcurrency(
        baseline_workers=baseline_workers,
        max_concurrent_candidates=candidates,
        max_concurrent_evaluations_per_candidate=evals,
        bootstrap_workers=bootstrap_workers,
        mode="auto",
        notes=tuple(notes),
    )

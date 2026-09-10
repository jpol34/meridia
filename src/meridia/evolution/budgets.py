from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from meridia.evolution.store import EvolutionStore
from meridia.llm.provider import estimate_cost_usd

_CHARS_PER_TOKEN_ESTIMATE = 4  # conservative floor for English/Python text


class CpuScaling(BaseModel):
    """How (and whether) the concurrency dials below are re-derived from the container's ACTUAL
    CPU budget at startup -- see `evolution/concurrency.py::resolve_concurrency`, the only
    consumer.

    `mode="fixed"` (the default, and what all three shipped configs use today) means the dials are
    used verbatim: this block is inert and `utils/cpu.py` is never even consulted. `mode="auto"`
    re-derives them from `detect_cpu_budget()`.

    The asymmetry between the knobs matters and is deliberate. `max_concurrent_candidates` and the
    baseline/bootstrap pool widths are output-INVARIANT -- they change wall clock only -- so auto
    mode may raise them freely. `max_concurrent_evaluations_per_candidate` is NOT: raising it
    raises CPU contention, which inflates the in-worker `elapsed_seconds` that
    `configs/funnel.yaml::per_star_timeout_seconds` compares against a flat 20s, which turns real
    evaluations into `crashed` rows feeding recall -> F(q) -> pAUC -> the promotion bootstrap.
    Auto mode may therefore only ever LOWER that knob, and never past
    `benchmark_validated_evals_per_candidate` -- which is raised by a human editing config after
    the RUN_MODE=benchmark sweep described in `configs/budgets.railway.yaml`, never by detection.
    """

    mode: Literal["fixed", "auto"] = "fixed"
    # Cores held back from the derived budget for everything that is not a sandbox worker: the
    # orchestrator process itself, the `meridia serve` sidecar, and the state-snapshot loop.
    reserved_cpus: int = Field(default=2, ge=0)
    # Fraction of what remains after `reserved_cpus` to actually claim. 1.0 = claim it all.
    utilization: float = Field(default=1.0, gt=0.0, le=1.0)
    # Ceiling on `max_concurrent_evaluations_per_candidate` that a real in-container benchmark
    # sweep has shown does NOT raise the at-or-above-timeout evaluation count. None = trust the
    # configured value as its own ceiling. Auto mode never raises this on its own.
    benchmark_validated_evals_per_candidate: int | None = Field(default=None, ge=1)
    # Hard cap on `candidates * evals_per_candidate` -- the real OS-process ceiling, checked after
    # both are derived so a large CPU budget can't multiply out past what memory allows
    # (sandbox/pool.py's 512MB-per-worker default RSS).
    max_total_workers: int | None = Field(default=None, ge=1)


class Budgets(BaseModel):
    max_external_spend_usd: float = 25.0
    max_storage_gb: float = 10.0
    max_candidate_runtime_seconds: float = 300.0
    max_generation_runtime_minutes: float = 60.0
    # Phase 5.0 (docs/ROADMAP.md): dedicated overall wall-clock budget for
    # `evaluation/reliability_check.py::run_reliability_check`'s whole VALIDATION-split battery
    # pass (evolution/loop.py's end-of-run hook and `meridia reliability-check`'s manual CLI call
    # both use this). Previously this reused `max_generation_runtime_minutes * 60.0` -- an
    # unrelated per-generation dial that happened to share the same "budget in seconds" shape by
    # coincidence, not because the two costs are actually comparable (a reliability check runs
    # ONCE per campaign, a generation runs many times). PLACEHOLDER: 3600s (1 hour) is not derived
    # from any real measurement -- this check has never been run for real end-to-end. Retune from
    # the first live `meridia reliability-check` invocation's actual wall-clock time.
    reliability_check_max_seconds: float = 3600.0
    # Phase 5.5-B (docs/ROADMAP.md): per-PROMOTION-EVENT wall-clock cap for
    # `evaluation/promotion_gate.py::check_promotion_candidate`. Deliberately a SEPARATE, smaller
    # budget from `reliability_check_max_seconds` above rather than reused: this check runs on a
    # much smaller star sample (`promotion_reliability_gate_n_stars` below, not the full
    # VALIDATION split) and skips the BLS-baseline pass entirely (`include_baseline=False`),
    # neither of which apply to the end-of-run reliability check. PLACEHOLDER: not yet measured
    # against real MAST data for this exact code path (fewer stars, no baseline) -- retune from
    # the first live verification run's actual wall-clock time before flipping
    # `promotion_reliability_gate_enabled` true, same convention as `reliability_check_max_seconds`
    # itself.
    promotion_reliability_gate_max_seconds: float = 900.0
    # How many VALIDATION-split stars the pre-promotion gate samples (deterministically, seeded --
    # see `reliability_check.py::run_reliability_check`'s `max_stars` param), rather than the full
    # split `reliability_check_max_seconds` above scores. Smaller than `FunnelConfig.real_far_n_stars`'s
    # 20 DEV-split stars (5.5-F) would suggest is proportionate, because this check pays a real,
    # per-promotion wall-clock cost in the hot path of a live `evolve` run (not amortized per
    # candidate like real_far) -- 15 was chosen to match Phase 5.1's existing "open" real-planet
    # split size, a precedent for "small but real" in this same project, not derived from a
    # specific cost measurement. Retune alongside `promotion_reliability_gate_max_seconds` above
    # once a live run measures actual cost.
    promotion_reliability_gate_n_stars: int = 15
    max_llm_calls_per_generation: int = 10
    llm_max_output_tokens: int = 8000
    llm_max_repair_attempts: int = 2
    # `population` candidates within a generation run concurrently (see evolution/loop.py) --
    # bounded to leave headroom for the OS/MAST network calls rather than firing all of
    # `population` at once. Not tied to generations, which stay strictly sequential (each
    # depends on the previous generation's actual promotion decision).
    # `ge=1`: every construction site already wraps this in a defensive `max(1, ...)` before
    # handing it to a ThreadPoolExecutor/pool, but the model itself had no floor, so a `0` in YAML
    # was representable and silently meant "1" at some sites and would have crashed others.
    # Rejected at parse time instead, where the error names the actual mistake.
    max_concurrent_candidates: int = Field(default=4, ge=1)
    # Nothing stops the LLM from proposing a candidate whose source is identical (or
    # near-identical after whitespace normalization) to one already tried earlier in the run --
    # the recent-candidates prompt content only shows a handful of recent attempts, so a repeat
    # of anything older is invisible to the prompt. When True, a candidate whose normalized source exactly matches an
    # already-tried candidate's is skipped before the (expensive, minutes-long) funnel runs --
    # recorded as status "skipped_duplicate", still gets a candidate_id/lineage row, but never
    # scored. Deliberately exact-match only (not fuzzy/AST similarity) -- a looser similarity
    # threshold would need its own tuning and risks skipping genuinely different candidates that
    # happen to look similar, which is a worse failure mode than occasionally missing a
    # near-duplicate. Set to False to disable and let every proposal run, e.g. when explicitly
    # testing whether the LLM repeats itself.
    skip_duplicate_candidates: bool = True
    # Within one candidate's funnel run, star/case sandbox evaluations are fully independent (own
    # tempdir, own subprocess -- see sandbox/runner.py) but ran strictly sequentially until now.
    # This bounds how many run concurrently within a SINGLE candidate, one level below
    # `max_concurrent_candidates`. The real OS-process ceiling is the product of the two (default
    # 4 x 2 = 8, sized for the same 8-core dev machine `max_concurrent_candidates`'s own comment
    # targets) -- kept modest, not maxed to cpu_count(), since this is the riskiest of the
    # wall-clock-reduction dials (budget/crash-rate accounting gets coarser under concurrency, see
    # evolution/funnel.py's _run_stage docstring).
    max_concurrent_evaluations_per_candidate: int = Field(default=2, ge=1)  # ge=1: see above
    # How the three concurrency dials above are (or, by default, are not) re-derived from the
    # container's real CPU budget at startup. Ships `mode="fixed"` everywhere, i.e. inert.
    cpu_scaling: CpuScaling = CpuScaling()


def load_budgets(path: Path) -> Budgets:
    return Budgets.model_validate(yaml.safe_load(Path(path).read_text()))


@dataclass
class BudgetViolation:
    reason: str


class BudgetTracker:
    """Checked before every LLM call and after every generation. Uses a worst-case preflight
    bound for the LLM-call check (not just already-accumulated spend) -- since actual cost of a
    call isn't known until it completes, and nothing bounds response length otherwise, checking
    only past spend can't prevent the call itself from blowing the budget.

    Thread-safe: `population` candidates run concurrently within a generation (evolution/loop.py),
    so `check_before_llm_call` also reserves the worst-case cost/call-count under a lock -- without
    this, several concurrent candidates could all pass the same stale "not over budget yet" check
    before any of their cost was actually committed to the store, overshooting by up to
    `max_concurrent_candidates` calls' worth instead of one. The caller MUST call
    `release_reservation(...)` with the same `(model, prompt)` once the real LLM call completes
    and its cost is recorded via `store.insert_llm_call`, so the reservation doesn't double-count
    against the now-committed spend."""

    def __init__(
        self, budgets: Budgets, store: EvolutionStore, pricing: dict, run_id: str | None = None
    ) -> None:
        self.budgets = budgets
        self.store = store
        self.pricing = pricing
        self.run_id = run_id
        self._lock = threading.Lock()
        self._reserved_cost = 0.0
        self._reserved_calls_by_generation: dict[int, int] = {}

    def _worst_case_cost(self, model: str, prompt: str) -> float:
        worst_case_input_tokens = max(len(prompt) // _CHARS_PER_TOKEN_ESTIMATE, 1)
        return estimate_cost_usd(
            model, worst_case_input_tokens, self.budgets.llm_max_output_tokens, self.pricing
        )

    def check_before_llm_call(
        self, generation: int, model: str, prompt: str
    ) -> BudgetViolation | None:
        with self._lock:
            calls_so_far = self.store.total_llm_calls_this_generation(
                generation, self.run_id
            ) + self._reserved_calls_by_generation.get(generation, 0)
            if calls_so_far >= self.budgets.max_llm_calls_per_generation:
                return BudgetViolation(
                    f"max_llm_calls_per_generation ({self.budgets.max_llm_calls_per_generation}) "
                    f"reached for generation {generation} (including in-flight calls)"
                )

            worst_case_cost = self._worst_case_cost(model, prompt)
            already_committed = self.store.total_cost_usd(run_id=self.run_id) + self._reserved_cost
            if already_committed + worst_case_cost > self.budgets.max_external_spend_usd:
                return BudgetViolation(
                    f"worst-case cost of next call (${worst_case_cost:.4f}) would push committed+"
                    f"reserved spend (${already_committed:.4f}) past max_external_spend_usd "
                    f"(${self.budgets.max_external_spend_usd:.2f})"
                )

            self._reserved_cost += worst_case_cost
            self._reserved_calls_by_generation[generation] = (
                self._reserved_calls_by_generation.get(generation, 0) + 1
            )
            return None

    def release_reservation(self, generation: int, model: str, prompt: str) -> None:
        with self._lock:
            worst_case_cost = self._worst_case_cost(model, prompt)
            self._reserved_cost = max(0.0, self._reserved_cost - worst_case_cost)
            self._reserved_calls_by_generation[generation] = max(
                0, self._reserved_calls_by_generation.get(generation, 0) - 1
            )

    def check_after_generation(self, elapsed_minutes: float) -> BudgetViolation | None:
        if elapsed_minutes > self.budgets.max_generation_runtime_minutes:
            return BudgetViolation(
                f"generation took {elapsed_minutes:.1f} min, exceeding "
                f"max_generation_runtime_minutes ({self.budgets.max_generation_runtime_minutes})"
            )
        return None

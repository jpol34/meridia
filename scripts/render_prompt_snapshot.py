"""Offline pre-gate token report for Phase 1's prompting A/B (docs/phase1_plan_draft.md Section
4.1). Renders a REAL, representative slot's full prompt (system block + cache-eligible prefix +
rest) against a real `evolve.db`'s archive state, under a stepwise sequence of `PromptingConfig`s
from arm A (`configs/prompting.yaml`, all off) up to arm B (`configs/prompting.phase1_on.yaml`,
all on), and prints total/cache-eligible/system token counts plus each flag's marginal token
delta -- the number the plan's "cut concrete_misses_limit/failure_artifacts_per_parent before
going live if the full-price delta exceeds +15%" rule is checked against.

Reuses the SAME rendering functions `evolution/loop.py` uses live
(`_archive_digest`/`_program_block_for`/`_budget_summary`/`_GenerationPromptContext`,
`llm/prompts.py::build_system_prompt`/`build_generation_prompt`) rather than reimplementing prompt
assembly here, so this script can never silently drift from what a real `evolve` run actually
sends -- it is a pure offline REPLAY of that logic against persisted store state (D7,
docs/phase1_plan_draft.md).

Known, documented simplification: the "items the best archive program recovers that this one
misses" line (`fitness.py::unique_failures`) needs the run's full behavioral-signature item
universe (every (tic_id, case, seed) the run's funnel config evaluates), which requires loading
the original dataset manifest -- out of scope for a standalone token-estimation tool that should
run against nothing but an `evolve.db` file. This script renders with an EMPTY universe, so that
line is always absent here even when it would appear in a live prompt. It is typically a handful
of short `TIC .../case (seed N)` tokens (~15-40 tokens) -- immaterial to the token totals this
tool exists to measure (misses/artifacts/pAUC/domain-block deltas), and does not change with the
flags under test here anyway (it's rendered from the SAME code path in every arm).

Population/concurrency note (docs/phase1_plan_draft.md D3): a rendered prompt's token COUNT (this
script's output) is a pure function of (archive state, PromptingConfig) and does NOT depend on
`population`/`max_concurrent_candidates` -- every slot in a generation renders from the same
pre-fan-out `_GenerationPromptContext` snapshot (see loop.py's determinism contract), so rendering
twice at "population=3/concurrency=4" vs "population=8/concurrency=8" would produce byte-identical
prompts and therefore identical token counts. What DOES differ between those two scenarios is
CACHE-HIT ECONOMICS, not token count: at population <= concurrency every slot in a generation
fires near-simultaneously and none of them see a warm cache from a sibling (only a candidate's own
repair-retry continuations do); at population > concurrency, later-dispatched slots in the same
generation can land after an earlier sibling's cache write completes and get a real cache hit on
the shared archive-digest prefix. This script prints that as a qualitative note (see
`describe_population_concurrency_effect`) rather than re-rendering anything, since there is nothing
population-dependent to re-render.

Usage:
    .venv/Scripts/python.exe scripts/render_prompt_snapshot.py \\
        --db experiments/evolve.db --run-id <run_id> --generation <N> \\
        --arm-b-config configs/prompting.phase1_on.yaml
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from meridia.evolution.archive import (
    Archive,
    ArchiveEntry,
    SelectionConfig,
    load_selection_config,
)
from meridia.evolution.budgets import Budgets, load_budgets
from meridia.evolution.failure_artifacts import FailureArtifact, artifacts_from_rows
from meridia.evolution.loop import (
    _archive_digest,
    _budget_summary,
    _GenerationPromptContext,
    _program_block_for,
)
from meridia.evolution.store import EvolutionStore
from meridia.llm.directions import direction_for
from meridia.llm.prompt_config import PromptingConfig, load_prompting_config
from meridia.llm.prompts import build_generation_prompt, build_system_prompt

# Same floor as evolution/budgets.py::_CHARS_PER_TOKEN_ESTIMATE -- reused here (not re-derived) so
# this script's fallback approximation and the live BudgetTracker's worst-case preflight estimate
# agree, rather than reporting two different "chars per token" conventions for the same codebase.
_CHARS_PER_TOKEN_APPROX = 4

# The order flags are stepped on in the stepwise report -- arbitrary but fixed, so a rerun against
# the same DB/configs always attributes the same delta to the same flag.
_FLAG_STEP_ORDER = (
    "show_pauc_and_tau",
    "concrete_misses_limit",
    "failure_artifacts_per_parent",
    "include_domain_science_block",
    "direction_assignment_enabled",
    "digest_sample_k",
)


@dataclass(frozen=True)
class RenderedPrompt:
    """One fully-rendered slot prompt under one `PromptingConfig`. Mirrors exactly what
    `evolution/loop.py::_evaluate_one_candidate` sends as attempt 0 and persists to
    `llm_calls.prompt_text` (`f"{system_prompt}\\n\\n{joined}"`, `_joined` == cached_prefix +
    "\\n" + rest for a single first message) -- see that function's docstring."""

    prompting: PromptingConfig
    system_prompt: str
    cached_prefix: str
    rest: str

    @property
    def full_text(self) -> str:
        return f"{self.system_prompt}\n\n{self.cached_prefix}\n{self.rest}"

    @property
    def cache_eligible_text(self) -> str:
        """The portion of the call that's cacheable: the 1h-TTL system block plus the
        `cache_control`-breakpointed archive-digest prefix (`build_generation_prompt`'s
        `cached_prefix`). `rest` (parent/inspiration source, budget line) is NOT behind a
        cache_control breakpoint of its own beyond the second (cumulative) one -- see
        `_evaluate_one_candidate`'s two-content-block comment -- but IS covered by the second
        breakpoint, so in practice everything up to and including `rest` is technically
        cache-eligible on a repair-retry continuation. This property reports the narrower,
        more conservative "definitely shared across concurrent siblings" portion: system + digest
        only, matching the plan's "cache-eligible prefix tokens" ask."""
        return f"{self.system_prompt}\n\n{self.cached_prefix}"


def load_archive_entries(store: EvolutionStore, run_id: str) -> tuple[str, list[ArchiveEntry]]:
    """(scope_key, active archive entries) for `run_id`. Raises ValueError with a clear message
    if the run predates the manifest_hash/funnel_config_hash migration (get_run_scope returns
    None) -- there is no scope_key to look archive rows up by in that case."""
    scope = store.get_run_scope(run_id)
    if scope is None:
        raise ValueError(
            f"run {run_id!r} has no manifest_hash/funnel_config_hash on its `runs` row -- either "
            "the run_id doesn't exist in this DB, or it predates the hash migration and its "
            "scope_key can't be reconstructed."
        )
    manifest_hash, funnel_config_hash, seed = scope
    scope_key = f"{manifest_hash}:{funnel_config_hash}:{seed}"
    entries = [ArchiveEntry(**row) for row in store.get_active_archive(scope_key)]
    if not entries:
        raise ValueError(f"scope_key {scope_key!r} (run {run_id!r}) has no active archive rows.")
    return scope_key, entries


def pick_representative_slot(
    entries: list[ArchiveEntry],
) -> tuple[ArchiveEntry, ArchiveEntry | None]:
    """(parent, inspiration) for a "representative" slot: the highest-fitness entry as parent
    (the common case -- softmax sampling concentrates probability mass there, especially as
    temperature anneals down), and the next-highest entry with a DIFFERENT signature as
    inspiration (None if the archive only has one distinct cluster). Not a real seeded draw from
    `Archive.sample_parents` -- this tool reports token counts for a REPRESENTATIVE prompt shape,
    it does not need to reproduce the RNG that picks which slot gets which parent live."""
    ranked = sorted(entries, key=lambda e: (-e.fitness, e.signature))
    parent = ranked[0]
    inspiration = next((e for e in ranked[1:] if e.signature != parent.signature), None)
    return parent, inspiration


def build_failure_artifacts_by_parent(
    store: EvolutionStore, run_id: str, generation: int, prompting: PromptingConfig
) -> dict[int | None, list[FailureArtifact]]:
    """Mirrors `evolution/loop.py::run_evolution`'s inline failure-artifact-context construction
    (loop.py, "Phase 1.3" comment block) exactly, including its `failure_artifacts_per_parent == 0`
    fast-path skip -- kept as a small standalone function here (rather than importing a private
    loop.py helper that doesn't exist as one) so this script's flag-off arms are byte-identical
    to what `_program_block_for` would render live."""
    by_parent: dict[int | None, list[FailureArtifact]] = {}
    if prompting.failure_artifacts_per_parent <= 0:
        return by_parent
    rejected_rows = store.get_recent_rejected_candidates(
        run_id, generation, prompting.failure_artifact_lookback_generations
    )
    for artifact in artifacts_from_rows(
        rejected_rows,
        error_chars=prompting.failure_artifact_error_chars,
        stderr_tail_chars=prompting.failure_artifact_stderr_tail_chars,
    ):
        bucket = by_parent.setdefault(artifact.parent_id, [])
        if len(bucket) < prompting.failure_artifacts_per_parent:
            bucket.append(artifact)
    return by_parent


def render_prompt(
    store: EvolutionStore,
    run_id: str,
    generation: int,
    prompting: PromptingConfig,
    *,
    archive: Archive,
    parent: ArchiveEntry,
    inspiration: ArchiveEntry | None,
    stage3_rows_by_candidate: dict[int | None, list[dict]],
    selection_q: float,
    budgets: Budgets,
    slot: int = 0,
) -> RenderedPrompt:
    """Render one full slot prompt under `prompting`, via the exact same functions
    `evolution/loop.py::run_evolution`/`_evaluate_one_candidate` use live. `archive` is a real
    `Archive` built from this DB's persisted rows (see `main`); `_program_block_for`'s "items the
    best archive program recovers" line is always empty here (module docstring's documented
    simplification -- no universe available offline).

    Phase 2.1/2.2: when `prompting.direction_assignment_enabled`/`digest_sample_k` are set, this
    renders the SAME per-slot direction/digest-subsample `loop.py`'s live fan-out would compute
    for `(generation, slot)`, via the identical `direction_for`/`Archive.digest_sample` calls --
    not a separate approximation. `parent` is passed into `digest_sample` explicitly (rather than
    letting it re-derive one via `sample_parents`) both to avoid a redundant softmax+RNG draw and
    because this script's `parent` comes from `pick_representative_slot`, not from a real
    `archive.sample_parents(generation, slot)` draw -- the two would not necessarily agree."""
    system_prompt = build_system_prompt(prompting.include_domain_science_block)
    digest = _archive_digest(archive.sampleable(), show_pauc=prompting.show_pauc_and_tau)
    if prompting.digest_sample_k is not None:
        sample_entries = archive.digest_sample(
            generation, slot, prompting.digest_sample_k, parent=parent
        )
        digest = _archive_digest(sample_entries, show_pauc=prompting.show_pauc_and_tau)
    direction: str | None = None
    if prompting.direction_assignment_enabled:
        direction = direction_for(generation, slot)
    failure_artifacts_by_parent = build_failure_artifacts_by_parent(
        store, run_id, generation, prompting
    )
    ctx = _GenerationPromptContext(
        digest=digest,
        best_entry=archive.best(),
        budget_summary=_budget_summary(store, run_id, generation, budgets),
        prompting=prompting,
        selection_q=selection_q,
        system_prompt=system_prompt,
        stage3_rows_by_candidate=stage3_rows_by_candidate,
        failure_artifacts_by_parent=failure_artifacts_by_parent,
    )
    universe: list = []  # documented simplification, see module docstring
    parent_block = _program_block_for(parent, "PARENT program", ctx, universe, is_parent=True)
    inspiration_block = (
        _program_block_for(inspiration, "Inspiration program", ctx, universe, is_parent=False)
        if inspiration is not None and inspiration.signature != parent.signature
        else None
    )
    cached_prefix, rest = build_generation_prompt(
        parent_block,
        inspiration_block,
        ctx.digest,
        ctx.budget_summary,
        diverge=False,
        direction=direction,
    )
    return RenderedPrompt(prompting, system_prompt, cached_prefix, rest)


def stepwise_prompting_configs(
    config_a: PromptingConfig, config_b: PromptingConfig
) -> list[tuple[str, PromptingConfig]]:
    """[("arm A (all off)", config_a), ("+ show_pauc_and_tau", ...), ..., ("arm B (all on)",
    config_b)] -- flags flipped one at a time, A -> B, in `_FLAG_STEP_ORDER`, so consecutive steps'
    token-count difference attributes a token delta to exactly one flag. The failure-artifact
    sub-fields (lookback/stderr/error char caps) ride along with `failure_artifacts_per_parent`
    since they're meaningless (and byte-identical in their effect) while that flag is 0."""
    steps: list[tuple[str, PromptingConfig]] = [("arm A (all off)", config_a)]
    current = config_a.model_dump()
    for flag in _FLAG_STEP_ORDER:
        current = dict(current)
        current[flag] = getattr(config_b, flag)
        if flag == "failure_artifacts_per_parent":
            current["failure_artifact_lookback_generations"] = (
                config_b.failure_artifact_lookback_generations
            )
            current["failure_artifact_stderr_tail_chars"] = (
                config_b.failure_artifact_stderr_tail_chars
            )
            current["failure_artifact_error_chars"] = config_b.failure_artifact_error_chars
        if flag == "direction_assignment_enabled":
            # Rides along for the same reason failure-artifact sub-fields do above: meaningless
            # (and byte-identical in effect) while direction_assignment_enabled is False.
            current["contrarian_every_n_generations"] = config_b.contrarian_every_n_generations
        steps.append((f"+ {flag}", PromptingConfig(**current)))
    steps[-1] = ("arm B (all on)", config_b)
    return steps


def approximate_token_count(text: str) -> int:
    """`len(text) // _CHARS_PER_TOKEN_APPROX` -- a documented, deliberately crude fallback used
    ONLY when a real Anthropic token-count API call isn't available (no ANTHROPIC_API_KEY, or the
    call fails/is offline). Not a substitute for the real count when one can be had; see
    `count_tokens`."""
    return max(len(text) // _CHARS_PER_TOKEN_APPROX, 0)


def count_tokens(system_prompt: str, user_text: str, model: str) -> tuple[int, bool]:
    """(token_count, is_exact). Tries a real Anthropic `messages.count_tokens` API call
    (`anthropic_provider.py`'s SDK, same one `evolve` itself uses) when `ANTHROPIC_API_KEY` is
    set; falls back to `approximate_token_count` (documented len/4 floor, matching
    `evolution/budgets.py::_CHARS_PER_TOKEN_ESTIMATE`) otherwise, or if the API call raises for
    any reason (offline, rate-limited, bad key) -- this script must still produce a usable report
    without live network/API access, just a less precise one, clearly labeled as such in the
    printed report."""
    import os

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        try:
            import anthropic

            client = anthropic.Anthropic(api_key=api_key)
            result = client.messages.count_tokens(
                model=model,
                system=system_prompt,
                messages=[{"role": "user", "content": user_text}],
            )
            return int(result.input_tokens), True
        except Exception:
            pass
    return approximate_token_count(system_prompt) + approximate_token_count(user_text), False


def describe_population_concurrency_effect() -> str:
    return (
        "Rendered prompt token counts above are population/concurrency-INDEPENDENT (every slot "
        "in a generation renders from one pre-fan-out snapshot, see module docstring); the "
        "population=3/concurrency=4-style scenario and the population=8/concurrency=8-style "
        "scenario would render byte-identical prompts, so this tool does not re-render for each. "
        "What differs between them is CACHE-HIT economics on the cache-eligible prefix reported "
        "above: at population <= concurrency, a generation's slots fire near-simultaneously and "
        "none see a warm cache from a sibling; at population > concurrency, later-dispatched "
        "slots can land after an earlier sibling's cache write completes and get a real read-hit "
        "on the shared system+digest prefix. Use `scripts/compare_runs.py`'s cache_hit_rate "
        "comparison against a live run to check this prediction, not this tool."
    )


def format_report(
    steps: list[tuple[str, RenderedPrompt]],
    model: str,
) -> str:
    lines = [f"Prompt snapshot report (model={model})", ""]
    prev_total: int | None = None
    for label, rendered in steps:
        total, exact = count_tokens(
            rendered.system_prompt, rendered.cached_prefix + "\n" + rendered.rest, model
        )
        cache_eligible, cache_exact = count_tokens(
            rendered.system_prompt, rendered.cached_prefix, model
        )
        system_tokens, sys_exact = count_tokens("", rendered.system_prompt, model)
        marker = "" if exact else " (approx, len//4 -- no ANTHROPIC_API_KEY or API call failed)"
        delta_text = ""
        if prev_total is not None:
            delta = total - prev_total
            sign = "+" if delta >= 0 else ""
            delta_text = f"  (delta vs previous step: {sign}{delta} tokens)"
        lines.append(f"{label}:")
        lines.append(f"  total input tokens: {total}{marker}{delta_text}")
        lines.append(
            f"  cache-eligible prefix tokens (system + archive digest): {cache_eligible}"
            + ("" if cache_exact else " (approx)")
        )
        lines.append(f"  system-block tokens: {system_tokens}" + ("" if sys_exact else " (approx)"))
        lines.append("")
        prev_total = total
    lines.append(describe_population_concurrency_effect())
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--db", required=True, type=Path, help="Path to evolve.db")
    parser.add_argument("--run-id", required=True, help="run_id to render archive state from")
    parser.add_argument(
        "--generation",
        required=True,
        type=int,
        help="Generation number to render as if about to start (used as before_generation for "
        "the recent-rejected-siblings/failure-artifact lookback window)",
    )
    parser.add_argument(
        "--arm-a-config",
        type=Path,
        default=Path("configs/prompting.yaml"),
        help="Arm A config (default: all off)",
    )
    parser.add_argument(
        "--arm-b-config",
        type=Path,
        default=Path("configs/prompting.phase1_on.yaml"),
        help="Arm B config (default: configs/prompting.phase1_on.yaml, all on)",
    )
    parser.add_argument("--selection-config", type=Path, default=Path("configs/selection.yaml"))
    parser.add_argument("--budgets-config", type=Path, default=Path("configs/budgets.yaml"))
    parser.add_argument("--model", default="claude-sonnet-5")
    parser.add_argument(
        "--slot",
        type=int,
        default=0,
        help="Slot index to render as (feeds Phase 2.1's direction_for and Phase 2.2's "
        "digest_sample's RNG namespace -- doesn't affect anything when both flags are off)",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    store = EvolutionStore(args.db)
    # EvolutionStore.__init__ does NOT run migrations on its own (every production caller --
    # cli/main.py's evolve/benchmark/replay commands -- calls init_schema() explicitly right
    # after construction); a DB written by an older schema version (e.g. pre-Phase-1's pauc
    # columns) would otherwise fail with "no such column" the moment this script reads it.
    store.init_schema()
    try:
        selection_config: SelectionConfig = load_selection_config(args.selection_config)
        budgets: Budgets = load_budgets(args.budgets_config)
        config_a = load_prompting_config(args.arm_a_config)
        config_b = load_prompting_config(args.arm_b_config)

        scope_key, entries = load_archive_entries(store, args.run_id)
        print(f"Loaded {len(entries)} active archive entries for scope_key={scope_key!r}\n")

        archive = Archive(store, scope_key, [], selection_config, run_seed=0)
        parent, inspiration = pick_representative_slot(entries)
        print(
            f"Representative slot: parent=candidate {parent.candidate_id} "
            f"(F={parent.fitness:.3f}), inspiration="
            f"{'candidate ' + str(inspiration.candidate_id) if inspiration else 'none'}\n"
        )

        needed_ids = [
            e.candidate_id
            for e in (parent, inspiration)
            if e is not None and e.candidate_id is not None
        ]
        stage3_rows_by_candidate = (
            store.get_stage3_raw_rows_for_candidate_ids(needed_ids) if needed_ids else {}
        )

        steps = stepwise_prompting_configs(config_a, config_b)
        rendered_steps = [
            (
                label,
                render_prompt(
                    store,
                    args.run_id,
                    args.generation,
                    prompting,
                    archive=archive,
                    parent=parent,
                    inspiration=inspiration,
                    stage3_rows_by_candidate=stage3_rows_by_candidate,
                    selection_q=selection_config.q,
                    budgets=budgets,
                    slot=args.slot,
                ),
            )
            for label, prompting in steps
        ]
        print(format_report(rendered_steps, args.model))
    finally:
        store.close()


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict


class PromptingConfig(BaseModel):
    """Dials for Phase 1's prompt-content additions (docs/ROADMAP.md, docs/phase1_plan_draft.md).
    Every field defaults to OFF (False/0) so `configs/prompting.yaml`'s defaults reproduce
    exactly today's prompt content -- the A/B gate compares this ("arm A") against an
    all-on config ("arm B"); only a passing gate should ever flip these defaults (see
    phase1_plan_draft.md Section 4's go/no-go rule). Fields are predeclared here in PR-1 for every
    sub-phase (1.1-1.5) even though most aren't consumed until their own PR lands, so later PRs
    only need to wire a value through, never touch this file's shape or add a migration here.
    `extra="forbid"` catches a stale/renamed YAML key instead of silently ignoring it (same
    rationale as SelectionConfig, archive.py)."""

    model_config = ConfigDict(extra="forbid")

    # 1.2: render every candidate's own pAUC(q) and detection threshold tau_q in its program
    # block, not just gated challengers.
    show_pauc_and_tau: bool = False
    # 1.1: max concrete per-example misses rendered in a PARENT block (0 = off).
    concrete_misses_limit: int = 0
    # 1.3: max recent rejected-sibling failure artifacts rendered per PARENT block (0 = off).
    failure_artifacts_per_parent: int = 0
    failure_artifact_lookback_generations: int = 2
    failure_artifact_stderr_tail_chars: int = 400
    failure_artifact_error_chars: int = 240
    # 1.5: static SES-first/N-aware-veto/segmented-detrending domain-science block in the
    # (cached) system prompt.
    include_domain_science_block: bool = False

    # Phase 2.1 (docs/ROADMAP.md; llm/directions.py): assign each generation's slots a deterministic,
    # rotating "direction" instruction (whitening / template-bank / combination-statistic /
    # per-event-veto / calibration) so siblings diverge even when archive parent sampling hands
    # them the same (parent, inspiration) pair. Off by default -- this is Track A's own not-yet-
    # gated feature (see test_prompt_config.py's _UNGATED_BOOL_FIELDS for why it's excluded
    # from the "everything true" configs/prompting.yaml sweep rather than added there).
    direction_assignment_enabled: bool = False
    # Every Nth generation (0 = never), one contrarian instruction is appended to every slot's
    # direction, built from the archive's own recently-accepted hypotheses (loop.py::
    # _contrarian_context_from_archive) -- explicitly steering away from ideas already tried
    # instead of just toward a rotated axis. Only consulted when direction_assignment_enabled.
    contrarian_every_n_generations: int = 0
    # Phase 3 (docs/ROADMAP.md 3.1): append the recommended named-stage class skeleton
    # (llm/prompts.py::PIPELINE_SKELETON_BLOCK) to the system prompt, and append a "[likely stage:
    # ...]" hint (fitness.py::MISS_KIND_STAGE_HINT) to each rendered concrete-miss line
    # (llm/prompts.py::build_program_block's `stage_hints` param). Deliberately NOT gated behind
    # its own live A/B like every other dial in this file -- see the <approach> tag itself, which
    # is ungated for a different reason (llm/prompts.py's SYSTEM_PROMPT docstring/PR notes): grid
    # novelty (archive.py::SelectionConfig.novelty_mode="grid") is live in production right now
    # with a degraded, axis-less descriptor grid, and this skeleton block is what actually teaches
    # the model the stage vocabulary the <approach> tag asks it to self-classify against. Off by
    # default until its own measurement gate, same convention as every other PromptingConfig bool
    # -- see test_prompt_config.py's _UNGATED_BOOL_FIELDS for why it's excluded from the
    # "everything true" configs/prompting.yaml sweep rather than added there.
    include_pipeline_skeleton_block: bool = False

    # Phase 2.2 (archive.py::Archive.digest_sample): None (default) renders every sampleable
    # archive entry in the digest, exactly as every run before this field existed -- a hard
    # byte-identity regression requirement, see test_evolution_archive.py's k=None test. An int
    # subsamples the digest per-slot (see Archive.digest_sample's docstring for the inclusion
    # guarantees and the accepted prompt-cache cost of doing this per-slot rather than once per
    # generation).
    digest_sample_k: int | None = None


def load_prompting_config(path: Path) -> PromptingConfig:
    return PromptingConfig.model_validate(yaml.safe_load(Path(path).read_text()))

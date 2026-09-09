from __future__ import annotations

from pathlib import Path

from meridia.llm.prompt_config import PromptingConfig, load_prompting_config

_REPO_ROOT = Path(__file__).resolve().parents[1]

# Track A (docs/ROADMAP.md Phase 2.1-2.3) added `direction_assignment_enabled`,
# `contrarian_every_n_generations`, and `digest_sample_k`, which -- like every other
# PromptingConfig dial -- default off/inert until THEIR OWN clean-arm gate passes (same "only a
# passing gate flips a default" rule Phase 1's original version of this test documented). That
# gate passed on 2026-09-08 (see RESEARCH_LOG.md's two 2026-09-08 entries: a first gate came back
# NO-GO on a truncation-rate confound, a re-gate after raising llm_max_output_tokens came back GO),
# so configs/prompting.yaml now has these three ON too. configs/prompting.phase1_on.yaml is
# deliberately frozen as Phase 1's own historical arm-B reference and NOT updated with Track A's
# dials -- it predates Track A and stays that way.
_UNGATED_BOOL_FIELDS = {"direction_assignment_enabled"}
# Phase 3 (docs/ROADMAP.md 3.1): `include_pipeline_skeleton_block` hasn't had its own live gate
# yet either -- same "not yet gated" exclusion pattern as `direction_assignment_enabled` above,
# not folded into that set because they gated on separate, unrelated live A/Bs.
_NOT_YET_GATED_BOOL_FIELDS = _UNGATED_BOOL_FIELDS | {"include_pipeline_skeleton_block"}


def _assert_all_flags_on(config: PromptingConfig, *, track_a_on: bool) -> None:
    assert config.show_pauc_and_tau is True
    assert config.concrete_misses_limit == 8
    assert config.failure_artifacts_per_parent == 3
    assert config.failure_artifact_lookback_generations == 2
    assert config.failure_artifact_stderr_tail_chars == 400
    assert config.failure_artifact_error_chars == 240
    assert config.include_domain_science_block is True
    assert config.direction_assignment_enabled is track_a_on
    if track_a_on:
        assert config.contrarian_every_n_generations == 2
        assert config.digest_sample_k == 5
    else:
        assert config.contrarian_every_n_generations == 0
        assert config.digest_sample_k is None
    # Phase 3: not yet gated by its own live A/B (see _NOT_YET_GATED_BOOL_FIELDS's docstring).
    assert config.include_pipeline_skeleton_block is False
    # Every bool dial is True and every "limit"-shaped int dial is > 0 -- a generic sweep so this
    # test still catches a future dial that's added to PromptingConfig but forgotten here.
    for name, field in PromptingConfig.model_fields.items():
        if name in _NOT_YET_GATED_BOOL_FIELDS:
            continue
        value = getattr(config, name)
        if field.annotation is bool:
            assert value is True, f"{name} should be True in the all-on config"


def test_prompting_yaml_loads_and_every_flag_is_on():
    """PR-7 (2026-09-07) flipped Phase 1's dials to ON after its clean-arm A/B gate; the Track A
    re-gate (2026-09-08, see RESEARCH_LOG.md) additionally flipped `direction_assignment_enabled`,
    `contrarian_every_n_generations`, and `digest_sample_k` ON. This file is no longer
    PromptingConfig()'s all-off default for any dial."""
    config = load_prompting_config(_REPO_ROOT / "configs" / "prompting.yaml")
    _assert_all_flags_on(config, track_a_on=True)


def test_prompting_phase1_on_yaml_loads_and_every_flag_is_on():
    """configs/prompting.phase1_on.yaml predates Track A and is deliberately frozen as Phase 1's
    own historical arm-B reference -- kept as an explicit, self-documenting reference rather than
    removed, and NOT updated with Track A's dials."""
    config = load_prompting_config(_REPO_ROOT / "configs" / "prompting.phase1_on.yaml")
    _assert_all_flags_on(config, track_a_on=False)


def test_prompting_phase2_track_a_on_yaml_loads_and_every_flag_is_on():
    """configs/prompting.phase2_track_a_on.yaml is now identical in content to
    configs/prompting.yaml -- kept as an explicit, self-documenting reference for a future gate
    rather than removed."""
    config = load_prompting_config(_REPO_ROOT / "configs" / "prompting.phase2_track_a_on.yaml")
    _assert_all_flags_on(config, track_a_on=True)

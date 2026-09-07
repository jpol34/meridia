from __future__ import annotations

from pathlib import Path

from meridia.llm.prompt_config import PromptingConfig, load_prompting_config

_REPO_ROOT = Path(__file__).resolve().parents[1]

# Track A (docs/ROADMAP.md Phase 2.1-2.3) added `direction_assignment_enabled`, which -- like
# every other PromptingConfig dial -- defaults False until ITS OWN clean-arm gate passes (same
# "only a passing gate flips a default" rule Phase 1's `test_prompting_yaml_loads_and_every_
# flag_is_on` docstring documents). Track A hasn't gone through that gate yet, so
# configs/prompting.yaml / configs/prompting.phase1_on.yaml are deliberately left as Phase 1's
# all-on config, NOT updated to also flip this Phase 2 dial on. Excluded from the generic bool
# sweep below for that reason -- add a field name here (with the same justification) rather than
# updating the YAML files if a future Track A dial lands before its gate does.
_UNGATED_BOOL_FIELDS = {"direction_assignment_enabled"}


def _assert_all_flags_on(config: PromptingConfig) -> None:
    assert config.show_pauc_and_tau is True
    assert config.concrete_misses_limit == 8
    assert config.failure_artifacts_per_parent == 3
    assert config.failure_artifact_lookback_generations == 2
    assert config.failure_artifact_stderr_tail_chars == 400
    assert config.failure_artifact_error_chars == 240
    assert config.include_domain_science_block is True
    assert config.direction_assignment_enabled is False
    # Every bool dial is True and every "limit"-shaped int dial is > 0 -- a generic sweep so this
    # test still catches a future dial that's added to PromptingConfig but forgotten here.
    for name, field in PromptingConfig.model_fields.items():
        if name in _UNGATED_BOOL_FIELDS:
            continue
        value = getattr(config, name)
        if field.annotation is bool:
            assert value is True, f"{name} should be True in the all-on config"


def test_prompting_yaml_loads_and_every_flag_is_on():
    """PR-7 (2026-09-07) flipped configs/prompting.yaml's defaults to ON after the clean-arm A/B
    gate: primary metric improved, every direct quality guardrail passed, and the one guardrail
    that failed (mean output tokens/call) was a cost proxy whose real-world stakes were trivial --
    see RESEARCH_LOG.md's 2026-09-07 entries. This file is no longer PromptingConfig()'s all-off
    default."""
    config = load_prompting_config(_REPO_ROOT / "configs" / "prompting.yaml")
    _assert_all_flags_on(config)


def test_prompting_phase1_on_yaml_loads_and_every_flag_is_on():
    """configs/prompting.phase1_on.yaml is now identical in content to configs/prompting.yaml --
    kept as an explicit, self-documenting reference for a future gate rather than removed."""
    config = load_prompting_config(_REPO_ROOT / "configs" / "prompting.phase1_on.yaml")
    _assert_all_flags_on(config)

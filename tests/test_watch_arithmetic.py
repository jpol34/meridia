from __future__ import annotations

from transitforge.cli.watch import expected_stage_evaluations
from transitforge.evolution.funnel import FunnelConfig


def test_stage1_uses_min_of_configured_and_available_dev_stars():
    config = FunnelConfig(stage1_n_dev_stars=3)
    # 3 pre-stage3 cases (skip_control_before_stage3 default True) x min(3, 2) dev stars.
    assert (
        expected_stage_evaluations(config, n_dev_stars=2, n_validation_stars=10, stage="stage1")
        == 6
    )
    assert (
        expected_stage_evaluations(config, n_dev_stars=10, n_validation_stars=10, stage="stage1")
        == 9
    )


def test_stage2_uses_all_dev_stars():
    config = FunnelConfig()
    assert (
        expected_stage_evaluations(config, n_dev_stars=20, n_validation_stars=10, stage="stage2")
        == 60
    )


def test_stage2_includes_control_when_not_skipped():
    config = FunnelConfig(skip_control_before_stage3=False)
    assert (
        expected_stage_evaluations(config, n_dev_stars=20, n_validation_stars=10, stage="stage2")
        == 80
    )


def test_stage3_default_seed_counts():
    config = FunnelConfig(stage3_injection_seeds=2, stage3_control_seeds=8)
    # 10 stars x (3 injected cases x 2 seeds + 8 control seeds) = 10 x 14 = 140
    assert (
        expected_stage_evaluations(config, n_dev_stars=20, n_validation_stars=10, stage="stage3")
        == 140
    )


def test_stage3_clamps_zero_seed_counts_to_one():
    config = FunnelConfig(stage3_injection_seeds=0, stage3_control_seeds=0)
    # max(1, 0) == 1 for both, matching run_funnel's own clamping.
    assert expected_stage_evaluations(
        config, n_dev_stars=20, n_validation_stars=5, stage="stage3"
    ) == 5 * (3 + 1)


def test_unrecognized_stage_returns_none():
    config = FunnelConfig()
    assert (
        expected_stage_evaluations(config, n_dev_stars=1, n_validation_stars=1, stage="stage0")
        is None
    )

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import pytest

from meridia.cli.watch import (
    _anomalous_null_status_count,
    _candidates_dispatched_this_generation,
    _live_truncation_rate,
    _near_budget_slot_warnings,
    _promotion_attempts_this_generation,
    _totals_unresolved_reason,
    expected_stage_evaluations,
)
from meridia.evolution.funnel import FunnelConfig
from meridia.evolution.store import EvolutionStore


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


def test_totals_unresolved_reason_names_missing_manifest(tmp_path):
    funnel_config_path = tmp_path / "funnel.yaml"
    funnel_config_path.write_text("stage1_n_dev_stars: 3\n")
    reason = _totals_unresolved_reason("watchtest", tmp_path, funnel_config_path)
    assert "dataset manifest" in reason
    assert "--funnel-config" not in reason


def test_totals_unresolved_reason_names_missing_funnel_config(tmp_path):
    manifest_path = tmp_path / "datasets" / "watchtest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text("{}")
    reason = _totals_unresolved_reason("watchtest", tmp_path, tmp_path / "nonexistent_funnel.yaml")
    assert "--funnel-config" in reason
    assert "dataset manifest" not in reason


def test_totals_unresolved_reason_names_both_missing(tmp_path):
    reason = _totals_unresolved_reason("watchtest", tmp_path, tmp_path / "nonexistent_funnel.yaml")
    assert "dataset manifest" in reason
    assert "--funnel-config" in reason


def test_stage2_includes_control_when_not_skipped():
    config = FunnelConfig(skip_control_before_stage3=False)
    assert (
        expected_stage_evaluations(config, n_dev_stars=20, n_validation_stars=10, stage="stage2")
        == 80
    )


def test_stage3_default_seed_counts():
    config = FunnelConfig(stage3_injection_seeds=2, stage3_control_seeds=8)
    # Recall pass: 10 validation stars x (3 injected cases x 2 seeds + 8 control seeds) = 140.
    # Phase 5.5-F real_far pass: min(real_far_n_stars=20, n_dev_stars=20) DEV stars x 2
    # realizations = 40. It runs over the DEV split, so it CANNOT be folded into the
    # validation-star term above. Total 180.
    assert (
        expected_stage_evaluations(config, n_dev_stars=20, n_validation_stars=10, stage="stage3")
        == 140 + 40
    )


def test_stage3_real_far_term_is_clamped_to_the_dev_split_size():
    """`funnel.real_far_stars` returns EVERY dev star when k exceeds the split, so the progress
    denominator must clamp the same way -- otherwise a dataset with fewer than k dev stars leaves
    the bar permanently short of 100%."""
    config = FunnelConfig(stage3_injection_seeds=2, stage3_control_seeds=8, real_far_n_stars=20)
    # Only 3 dev stars available -> 3 x 2 = 6 real_far evaluations, not 20 x 2 = 40.
    assert (
        expected_stage_evaluations(config, n_dev_stars=3, n_validation_stars=10, stage="stage3")
        == 140 + 6
    )


def test_stage3_real_far_disabled_restores_the_pre_5_5_f_total():
    config = FunnelConfig(stage3_injection_seeds=2, stage3_control_seeds=8, real_far_enabled=False)
    assert (
        expected_stage_evaluations(config, n_dev_stars=20, n_validation_stars=10, stage="stage3")
        == 140
    )


def test_stage3_clamps_zero_seed_counts_to_one():
    config = FunnelConfig(stage3_injection_seeds=0, stage3_control_seeds=0)
    # max(1, 0) == 1 for both, matching run_funnel's own clamping. Plus the real_far pass's
    # min(20, 20) x 2 = 40, which has no seed dial of its own to clamp.
    assert (
        expected_stage_evaluations(config, n_dev_stars=20, n_validation_stars=5, stage="stage3")
        == 5 * (3 + 1) + 40
    )


def test_unrecognized_stage_returns_none():
    config = FunnelConfig()
    assert (
        expected_stage_evaluations(config, n_dev_stars=1, n_validation_stars=1, stage="stage0")
        is None
    )


@pytest.fixture
def seeded_watch_db(tmp_path):
    """PR7's scenario: 2 candidates (one anomalous-NULL row, one legitimate control row), 3
    promotion_attempts in gen 2, 5 candidates in gen 2, llm_calls with a known truncated
    fraction, one in-flight candidate at 90% of a 100s budget."""
    db_path = tmp_path / "evolve.db"
    store = EvolutionStore(db_path)
    store.init_schema()
    store.insert_run("run1", "2026-01-01T00:00:00", 3, 5, "claude-sonnet-5", "smoke", 42)

    store.insert_evaluation_event(
        "run1", 2, 5, "TIC1", "weak", 0, "stage3", None, 0.4, 1.0, injected_rp_rs=0.05
    )
    store.insert_evaluation_event(
        "run1", 2, 5, "TIC2", "control", 1, "stage3", None, 0.1, 1.0, injected_rp_rs=None
    )

    for i in range(5):
        store.insert_candidate(2, None, f"hyp-{i}", f"code-{i}", "pending", run_id="run1")

    for i in range(3):
        store.insert_promotion_attempt(
            "run1", 2, 10 + i, None, 0.5, 0.4, 0.1, 0.0179, True, False, 0.3, 5, False
        )

    store.insert_llm_call(None, 2, "claude-sonnet-5", 100, 8000, 0.05, "run1")
    store.insert_llm_call(None, 2, "claude-sonnet-5", 100, 50, 0.01, "run1")

    store.close()
    return db_path


def test_anomalous_null_status_count_excludes_control_rows(seeded_watch_db):
    assert _anomalous_null_status_count(seeded_watch_db, "run1") == 1


def test_candidates_dispatched_this_generation(seeded_watch_db):
    assert _candidates_dispatched_this_generation(seeded_watch_db, "run1", 2) == 5
    assert _candidates_dispatched_this_generation(seeded_watch_db, "run1", 3) == 0
    assert _candidates_dispatched_this_generation(seeded_watch_db, "run1", None) == 0


def test_promotion_attempts_this_generation():
    promo_df = pd.DataFrame({"generation": [1, 2, 2, 2, 3]})
    assert _promotion_attempts_this_generation(promo_df, 2) == 3
    assert _promotion_attempts_this_generation(promo_df, 5) == 0
    assert _promotion_attempts_this_generation(promo_df, None) == 0
    assert _promotion_attempts_this_generation(pd.DataFrame(), 2) == 0


def test_live_truncation_rate(seeded_watch_db):
    assert _live_truncation_rate(seeded_watch_db, "run1", 8000) == pytest.approx(0.5)


def test_near_budget_slot_warnings_fires_past_threshold():
    now = datetime.now()
    candidate_created_at = {
        1: now - timedelta(seconds=90),  # 90% of a 100s budget -- past the 80% default threshold
        2: now - timedelta(seconds=10),  # 10% -- not close
    }
    warnings = _near_budget_slot_warnings(candidate_created_at, max_candidate_runtime_seconds=100)
    assert len(warnings) == 1
    assert "candidate 1" in warnings[0]


def test_near_budget_slot_warnings_disabled_without_budget():
    now = datetime.now()
    warnings = _near_budget_slot_warnings(
        {1: now - timedelta(seconds=999)}, max_candidate_runtime_seconds=None
    )
    assert warnings == []

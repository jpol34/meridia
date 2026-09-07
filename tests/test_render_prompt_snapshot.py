from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import render_prompt_snapshot as rps  # noqa: E402

from meridia.evolution.archive import Archive, SelectionConfig  # noqa: E402
from meridia.evolution.budgets import Budgets  # noqa: E402
from meridia.evolution.store import EvolutionStore  # noqa: E402
from meridia.llm.prompt_config import PromptingConfig  # noqa: E402

SCOPE_KEY = "mh:fh:1"


@pytest.fixture
def store(tmp_path):
    s = EvolutionStore(tmp_path / "evolve.db")
    s.init_schema()
    yield s
    s.close()


def _seed_minimal_run(store):
    """One run, one baseline archive entry, one real (higher-fitness) candidate archive entry
    with real stage3 rows -- enough for render_prompt_snapshot to pick a representative slot and
    render a full prompt end-to-end."""
    store.insert_run(
        "run1",
        "2026-01-01T00:00:00",
        1,
        3,
        "claude-sonnet-5",
        "smoke",
        1,
        manifest_hash="mh",
        funnel_config_hash="fh",
    )
    store.insert_archive_entry(
        SCOPE_KEY,
        "00",
        None,
        0.30,
        0.10,
        10.0,
        0.4,
        0.5,
        0,
        "baseline",
        0,
        "run1",
        pauc=0.30,
    )

    stage3_rows = [
        {
            "tic_id": "TIC1",
            "case": "weak",
            "seed": 0,
            "injected_rp_rs": 0.02,
            "true_period_days": 5.0,
            "recovered_period_days": 5.0,
            "status": "exact",
            "top_score": 15.0,
        },
        {
            "tic_id": "TIC2",
            "case": "control",
            "seed": 1,
            "injected_rp_rs": None,
            "true_period_days": None,
            "recovered_period_days": None,
            "status": None,
            "top_score": 5.0,
        },
    ]
    candidate_id = store.insert_candidate(
        1, None, "Use a matched filter", "DETECTOR = None", "pending", run_id="run1"
    )
    store.insert_metrics(
        candidate_id, "stage3", {"weak": {"recall": 1.0}}, 1.0, 1.0, 2, stage3_raw_rows=stage3_rows
    )
    store.update_stage3_fitness(candidate_id, 0.60, 0.10, 12.0, "ff", pauc=0.45)
    store.update_candidate_status(candidate_id, "stage3")
    store.insert_archive_entry(
        SCOPE_KEY,
        "ff",
        candidate_id,
        0.60,
        0.10,
        12.0,
        0.6,
        0.7,
        len("DETECTOR = None"),
        "active",
        1,
        "run1",
        pauc=0.45,
    )
    return candidate_id


def test_load_archive_entries_and_pick_representative_slot(store):
    _seed_minimal_run(store)
    scope_key, entries = rps.load_archive_entries(store, "run1")
    assert scope_key == SCOPE_KEY
    assert len(entries) == 2

    parent, inspiration = rps.pick_representative_slot(entries)
    assert parent.signature == "ff"  # higher fitness (0.60 > 0.30)
    assert inspiration is not None
    assert inspiration.signature == "00"


def test_load_archive_entries_raises_for_unknown_run(store):
    with pytest.raises(ValueError, match="no manifest_hash"):
        rps.load_archive_entries(store, "no-such-run")


def test_render_prompt_arm_a_omits_flagged_sections_arm_b_includes_them(store):
    candidate_id = _seed_minimal_run(store)
    scope_key, entries = rps.load_archive_entries(store, "run1")
    archive = Archive(store, scope_key, [], SelectionConfig(), run_seed=0)
    parent, inspiration = rps.pick_representative_slot(entries)
    assert parent.candidate_id == candidate_id

    stage3_rows_by_candidate = store.get_stage3_raw_rows_for_candidate_ids([candidate_id])
    budgets = Budgets()

    rendered_a = rps.render_prompt(
        store,
        "run1",
        2,
        PromptingConfig(),  # all off
        archive=archive,
        parent=parent,
        inspiration=inspiration,
        stage3_rows_by_candidate=stage3_rows_by_candidate,
        selection_q=0.10,
        budgets=budgets,
    )
    rendered_b = rps.render_prompt(
        store,
        "run1",
        2,
        PromptingConfig(
            show_pauc_and_tau=True,
            concrete_misses_limit=8,
            include_domain_science_block=True,
        ),
        archive=archive,
        parent=parent,
        inspiration=inspiration,
        stage3_rows_by_candidate=stage3_rows_by_candidate,
        selection_q=0.10,
        budgets=budgets,
    )

    assert "pAUC(q=" not in rendered_a.full_text
    assert "pAUC(q=" in rendered_b.full_text
    assert "Domain notes on TESS" not in rendered_a.system_prompt
    assert "Domain notes on TESS" in rendered_b.system_prompt
    assert len(rendered_b.full_text) > len(rendered_a.full_text)


def test_stepwise_prompting_configs_starts_at_a_ends_at_b():
    config_a = PromptingConfig()
    config_b = PromptingConfig(
        show_pauc_and_tau=True,
        concrete_misses_limit=8,
        failure_artifacts_per_parent=3,
        include_domain_science_block=True,
    )
    steps = rps.stepwise_prompting_configs(config_a, config_b)
    assert steps[0][1] == config_a
    assert steps[-1][1] == config_b
    assert len(steps) == len(rps._FLAG_STEP_ORDER) + 1


def test_approximate_token_count_is_len_over_4():
    assert rps.approximate_token_count("abcd" * 10) == 10


def test_count_tokens_falls_back_to_approximation_without_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    total, is_exact = rps.count_tokens("system text", "user text", "claude-sonnet-5")
    assert is_exact is False
    assert total == rps.approximate_token_count("system text") + rps.approximate_token_count(
        "user text"
    )


def test_full_report_runs_end_to_end_against_constructed_db(store, tmp_path, capsys):
    """End-to-end: exercise render_prompt_snapshot.main()'s core path (minus argparse) against a
    real constructed DB, mirroring what the CLI does."""
    _seed_minimal_run(store)
    scope_key, entries = rps.load_archive_entries(store, "run1")
    archive = Archive(store, scope_key, [], SelectionConfig(), run_seed=0)
    parent, inspiration = rps.pick_representative_slot(entries)
    needed_ids = [e.candidate_id for e in (parent, inspiration) if e and e.candidate_id]
    stage3_rows_by_candidate = store.get_stage3_raw_rows_for_candidate_ids(needed_ids)

    config_a = PromptingConfig()
    config_b = PromptingConfig(
        show_pauc_and_tau=True, concrete_misses_limit=8, include_domain_science_block=True
    )
    steps = rps.stepwise_prompting_configs(config_a, config_b)
    rendered_steps = [
        (
            label,
            rps.render_prompt(
                store,
                "run1",
                2,
                prompting,
                archive=archive,
                parent=parent,
                inspiration=inspiration,
                stage3_rows_by_candidate=stage3_rows_by_candidate,
                selection_q=0.10,
                budgets=Budgets(),
            ),
        )
        for label, prompting in steps
    ]
    report = rps.format_report(rendered_steps, "claude-sonnet-5")
    assert "arm A (all off)" in report
    assert "arm B (all on)" in report
    assert "total input tokens" in report

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import compare_runs as cr  # noqa: E402

from meridia.evolution.store import EvolutionStore  # noqa: E402

PRICING = {"claude-sonnet-5": {"input_usd_per_1k": 0.003, "output_usd_per_1k": 0.015}}


@pytest.fixture
def store(tmp_path):
    s = EvolutionStore(tmp_path / "evolve.db")
    s.init_schema()
    yield s
    s.close()


@pytest.fixture
def db_path(store, tmp_path):
    return tmp_path / "evolve.db"


def _seed_run(store, run_id, *, pauc_values, output_tokens, cache_read_frac=0.5):
    """A tiny synthetic run: one llm_call per pauc value (so call count and candidate count line
    up simply), each producing one stage3-passing candidate at that pauc."""
    store.insert_run(run_id, "2026-01-01T00:00:00", 1, len(pauc_values), "claude-sonnet-5", "s", 1)
    for i, pauc in enumerate(pauc_values):
        store.insert_llm_call(
            None,
            1,
            "claude-sonnet-5",
            1000,
            output_tokens,
            0.5,  # deliberately-wrong estimated_cost_usd, must not be read for the cost guardrail
            run_id,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=int(1000 * cache_read_frac),
        )
        candidate_id = store.insert_candidate(1, None, "idea", f"x = {i}", "pending", run_id=run_id)
        store.insert_metrics(candidate_id, "stage3", {"weak": {"recall": 0.5}}, 0.5, 1.0, 5)
        store.update_stage3_fitness(candidate_id, 0.5, 0.10, 12.0, f"sig-{run_id}-{i}", pauc=pauc)
        store.update_candidate_status(candidate_id, "stage3")


def test_compute_run_metrics_against_synthetic_run(store, db_path):
    _seed_run(store, "run1", pauc_values=[0.2, 0.3, 0.4], output_tokens=200, cache_read_frac=0.0)
    metrics = cr.compute_run_metrics(db_path, "run1", PRICING, llm_max_output_tokens=8000)
    assert metrics.median_pauc_stage3_passing == pytest.approx(0.3)
    assert metrics.mean_output_tokens_per_call == pytest.approx(200.0)
    assert metrics.distinct_signatures_admitted == 3
    assert metrics.mean_input_cost_per_call == pytest.approx(0.003)  # 1000 tok * 0.003/1k
    assert metrics.cache_hit_rate == pytest.approx(0.0)


def test_guardrails_all_pass_clean_case(store, db_path, tmp_path):
    db_a = tmp_path / "a.db"
    db_b = tmp_path / "b.db"
    store_a = EvolutionStore(db_a)
    store_a.init_schema()
    _seed_run(store_a, "runA", pauc_values=[0.2, 0.3], output_tokens=200)
    store_a.close()

    store_b = EvolutionStore(db_b)
    store_b.init_schema()
    # Same cost/output/cache profile, slightly HIGHER pauc -- a clean pass, not a regression.
    _seed_run(store_b, "runB", pauc_values=[0.25, 0.35], output_tokens=200)
    store_b.close()

    metrics_a = cr.compute_run_metrics(db_a, "runA", PRICING, llm_max_output_tokens=8000)
    metrics_b = cr.compute_run_metrics(db_b, "runB", PRICING, llm_max_output_tokens=8000)

    guardrails = cr.evaluate_guardrails(metrics_a, metrics_b)
    assert all(g.passed for g in guardrails), guardrails

    verdict = cr.overall_verdict(guardrails, metrics_a, metrics_b)
    assert verdict.go is True


def test_guardrail_flags_worse_output_tokens_per_call(store, db_path, tmp_path):
    db_a = tmp_path / "a.db"
    db_b = tmp_path / "b.db"
    store_a = EvolutionStore(db_a)
    store_a.init_schema()
    _seed_run(store_a, "runA", pauc_values=[0.2, 0.3], output_tokens=200)
    store_a.close()

    store_b = EvolutionStore(db_b)
    store_b.init_schema()
    # Deliberately worse: output tokens/call roughly doubled.
    _seed_run(store_b, "runB", pauc_values=[0.25, 0.35], output_tokens=500)
    store_b.close()

    metrics_a = cr.compute_run_metrics(db_a, "runA", PRICING, llm_max_output_tokens=8000)
    metrics_b = cr.compute_run_metrics(db_b, "runB", PRICING, llm_max_output_tokens=8000)

    guardrails = cr.evaluate_guardrails(metrics_a, metrics_b)
    failed = [g for g in guardrails if not g.passed]
    assert len(failed) == 1
    assert "output tokens/call" in failed[0].name

    verdict = cr.overall_verdict(guardrails, metrics_a, metrics_b)
    assert verdict.go is False
    assert "guardrail breach" in verdict.reason


def test_overall_verdict_no_go_on_primary_metric_regression():
    a = cr.RunMetrics(
        run_id="a",
        mean_input_cost_per_call=0.01,
        mean_output_tokens_per_call=200,
        truncation_rate=0.0,
        cache_hit_rate=0.5,
        parse_failure_rate=0.0,
        stage0_rejection_rate=0.0,
        median_pauc_stage3_passing=0.4,
        mean_pauc_stage3_passing=0.4,
        distinct_signatures_admitted=3,
        stage3_reach_rate=0.5,
    )
    b = cr.RunMetrics(
        run_id="b",
        mean_input_cost_per_call=0.01,
        mean_output_tokens_per_call=200,
        truncation_rate=0.0,
        cache_hit_rate=0.5,
        parse_failure_rate=0.0,
        stage0_rejection_rate=0.0,
        median_pauc_stage3_passing=0.3,  # regressed vs A's 0.4
        mean_pauc_stage3_passing=0.3,
        distinct_signatures_admitted=3,
        stage3_reach_rate=0.5,
    )
    guardrails = cr.evaluate_guardrails(a, b)
    assert all(g.passed for g in guardrails)  # no guardrail breach
    verdict = cr.overall_verdict(guardrails, a, b)
    assert verdict.go is False
    assert "regressed" in verdict.reason


def test_format_report_includes_verdict_line(store, db_path):
    _seed_run(store, "run1", pauc_values=[0.2], output_tokens=200)
    metrics = cr.compute_run_metrics(db_path, "run1", PRICING, llm_max_output_tokens=8000)
    guardrails = cr.evaluate_guardrails(metrics, metrics)
    verdict = cr.overall_verdict(guardrails, metrics, metrics)
    report = cr.format_report(metrics, metrics, guardrails, verdict)
    assert "VERDICT:" in report
    assert "Guardrails:" in report

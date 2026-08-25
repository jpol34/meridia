"""Tests for evolution/pilot_criteria.py -- the automated pass/fail check for docs/ROADMAP.md
item 1's preregistered pilot success criteria."""

from __future__ import annotations

import pytest

from meridia.evolution.pilot_criteria import (
    MIN_ACTIVE_CLUSTERS_BEYOND_BASELINE,
    build_pilot_criteria_report,
)
from meridia.evolution.store import EvolutionStore


@pytest.fixture
def store(tmp_path):
    s = EvolutionStore(tmp_path / "evolve.db")
    s.init_schema()
    yield s
    s.close()


@pytest.fixture
def db_path(store, tmp_path):
    return tmp_path / "evolve.db"


def _seed_baseline(store, run_id, fitness=0.199):
    store.insert_archive_entry(
        "mh1:fh1:42", "sig-baseline", None, fitness, 0.10, 0.5, 0.4, 0.3, 0, "baseline", 0, run_id
    )


def _seed_active_cluster(store, run_id, signature, fitness, generation=1):
    store.insert_archive_entry(
        "mh1:fh1:42",
        signature,
        generation,
        fitness,
        0.10,
        0.5,
        0.4,
        0.3,
        200,
        "active",
        generation,
        run_id,
    )


def _seed_cost(store, run_id, cost_usd):
    store.insert_run(
        run_id,
        "2026-08-23T00:00:00",
        8,
        4,
        "claude-sonnet-5",
        "smoke",
        42,
        manifest_hash="mh1",
        funnel_config_hash="fh1",
    )
    store.insert_llm_call(None, 1, "claude-sonnet-5", 1000, 500, cost_usd, run_id)


def test_all_criteria_pass(store, db_path):
    run_id = "run1"
    _seed_cost(store, run_id, 10.0)
    _seed_baseline(store, run_id, fitness=0.199)
    for i in range(MIN_ACTIVE_CLUSTERS_BEYOND_BASELINE):
        _seed_active_cluster(store, run_id, f"sig-{i}", fitness=0.199 + 0.01 * (i + 1))

    report = build_pilot_criteria_report(db_path, run_id, max_external_spend_usd=25.0)

    assert report.clusters_pass
    assert report.n_active_clusters == MIN_ACTIVE_CLUSTERS_BEYOND_BASELINE
    assert report.fitness_pass
    assert report.best_active_fitness == pytest.approx(0.199 + 0.03)
    assert report.determinism_pass
    assert report.cost_pass
    assert report.overall_pass


def test_too_few_clusters_fails_overall(store, db_path):
    run_id = "run1"
    _seed_cost(store, run_id, 10.0)
    _seed_baseline(store, run_id, fitness=0.199)
    _seed_active_cluster(store, run_id, "sig-0", fitness=0.25)
    _seed_active_cluster(store, run_id, "sig-1", fitness=0.24)

    report = build_pilot_criteria_report(db_path, run_id, max_external_spend_usd=25.0)

    assert report.n_active_clusters == 2
    assert not report.clusters_pass
    assert report.fitness_pass  # still true independently
    assert not report.overall_pass


def test_no_active_fitness_beats_baseline_fails(store, db_path):
    run_id = "run1"
    _seed_cost(store, run_id, 10.0)
    _seed_baseline(store, run_id, fitness=0.30)
    for i in range(MIN_ACTIVE_CLUSTERS_BEYOND_BASELINE):
        _seed_active_cluster(store, run_id, f"sig-{i}", fitness=0.10 + 0.01 * i)

    report = build_pilot_criteria_report(db_path, run_id, max_external_spend_usd=25.0)

    assert report.clusters_pass
    assert not report.fitness_pass
    assert not report.overall_pass


def test_missing_baseline_fails_with_note(store, db_path):
    run_id = "run1"
    _seed_cost(store, run_id, 10.0)
    for i in range(MIN_ACTIVE_CLUSTERS_BEYOND_BASELINE):
        _seed_active_cluster(store, run_id, f"sig-{i}", fitness=0.5)

    report = build_pilot_criteria_report(db_path, run_id, max_external_spend_usd=25.0)

    assert report.baseline_fitness is None
    assert not report.fitness_pass
    assert not report.overall_pass
    assert any("baseline" in n for n in report.notes)


def test_cost_over_budget_fails(store, db_path):
    run_id = "run1"
    _seed_cost(store, run_id, 30.0)
    _seed_baseline(store, run_id, fitness=0.199)
    for i in range(MIN_ACTIVE_CLUSTERS_BEYOND_BASELINE):
        _seed_active_cluster(store, run_id, f"sig-{i}", fitness=0.199 + 0.01 * (i + 1))

    report = build_pilot_criteria_report(db_path, run_id, max_external_spend_usd=25.0)

    assert report.total_cost_usd == pytest.approx(30.0)
    assert not report.cost_pass
    assert not report.overall_pass


def test_baseline_and_earlier_run_clusters_found_via_shared_scope_not_run_id(store, db_path):
    """Regression test: seed_baseline inserts the baseline once per scope under a synthetic
    run_id ('reference-benchmark' in production), and a resumed run's active clusters keep
    whichever run_id first inserted them -- never the later run_id that actually resampled them.
    The report must resolve archive membership via the run's scope_key, not by matching run_id
    directly against archive rows, or it silently sees an empty archive for every resumed run."""
    run_id = "run-resumed"
    _seed_cost(store, run_id, 10.0)
    # Baseline inserted under a different, synthetic run_id -- same scope.
    _seed_baseline(store, "reference-benchmark", fitness=0.199)
    # Active clusters inserted under an EARLIER run_id that first created them -- same scope.
    for i in range(MIN_ACTIVE_CLUSTERS_BEYOND_BASELINE):
        _seed_active_cluster(store, "earlier-run", f"sig-{i}", fitness=0.199 + 0.01 * (i + 1))

    report = build_pilot_criteria_report(db_path, run_id, max_external_spend_usd=25.0)

    assert report.baseline_fitness == pytest.approx(0.199)
    assert report.clusters_pass
    assert report.fitness_pass
    assert report.overall_pass


def test_no_scope_for_run_fails_with_note(store, db_path):
    """A run with no manifest_hash/funnel_config_hash recorded (e.g. a legacy row) can't be
    scoped to an archive at all -- must fail closed with a clear note, not silently pass."""
    store.insert_run("run-legacy", "2026-08-23T00:00:00", 8, 4, "claude-sonnet-5", "smoke", 42)
    store.insert_llm_call(None, 1, "claude-sonnet-5", 1000, 500, 1.0, "run-legacy")

    report = build_pilot_criteria_report(db_path, "run-legacy", max_external_spend_usd=25.0)

    assert not report.overall_pass
    assert any("scope" in n for n in report.notes)


def test_evicted_archive_entries_excluded(store, db_path):
    run_id = "run1"
    _seed_cost(store, run_id, 10.0)
    _seed_baseline(store, run_id, fitness=0.199)
    for i in range(MIN_ACTIVE_CLUSTERS_BEYOND_BASELINE):
        archive_id = store.insert_archive_entry(
            "mh1:fh1:42", f"sig-{i}", i + 1, 0.5, 0.10, 0.5, 0.4, 0.3, 200, "active", 1, run_id
        )
        if i == 0:
            store.evict_archive_entry(archive_id)

    report = build_pilot_criteria_report(db_path, run_id, max_external_spend_usd=25.0)

    # One of the three seeded clusters was evicted -- only 2 remain, below the threshold.
    assert report.n_active_clusters == MIN_ACTIVE_CLUSTERS_BEYOND_BASELINE - 1


def test_scope_key_isolated_by_seed(store, db_path):
    """Two runs sharing a manifest/funnel_config but differing only in seed must resolve to
    disjoint archive scopes -- their behavioral-signature universes are computed over different
    (tic_id, seed, case) items (funnel.py's stage3 injection seeds derive from the ambient seed),
    so pooling them would compare incomparable universes."""
    store.insert_run(
        "run-seed-1",
        "2026-08-23T00:00:00",
        8,
        4,
        "claude-sonnet-5",
        "smoke",
        1,
        manifest_hash="mh1",
        funnel_config_hash="fh1",
    )
    store.insert_run(
        "run-seed-2",
        "2026-08-23T00:00:00",
        8,
        4,
        "claude-sonnet-5",
        "smoke",
        2,
        manifest_hash="mh1",
        funnel_config_hash="fh1",
    )
    store.insert_archive_entry(
        "mh1:fh1:1",
        "sig-baseline-1",
        None,
        0.199,
        0.10,
        0.5,
        0.4,
        0.3,
        0,
        "baseline",
        0,
        "run-seed-1",
    )
    for i in range(MIN_ACTIVE_CLUSTERS_BEYOND_BASELINE):
        store.insert_archive_entry(
            "mh1:fh1:1",
            f"sig1-{i}",
            i + 1,
            0.5,
            0.10,
            0.5,
            0.4,
            0.3,
            200,
            "active",
            1,
            "run-seed-1",
        )
    store.insert_llm_call(None, 1, "claude-sonnet-5", 1000, 500, 1.0, "run-seed-2")

    report = build_pilot_criteria_report(db_path, "run-seed-2", max_external_spend_usd=25.0)

    # run-seed-2's own scope ("mh1:fh1:2") has no archive rows at all -- seed 1's clusters must
    # not leak in.
    assert report.n_active_clusters == 0
    assert report.baseline_fitness is None
    assert not report.clusters_pass

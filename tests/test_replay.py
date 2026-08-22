"""Tests for evolution/replay.py -- counterfactual re-scoring of stored history under F(q)."""

from __future__ import annotations

import dataclasses

import pytest

from transitforge.evolution.replay import format_report, replay_history
from transitforge.evolution.store import EvolutionStore


def _control_row(tic_id, seed, score):
    return {"tic_id": tic_id, "seed": seed, "case": "control", "status": None, "top_score": score}


def _injected_row(tic_id, seed, case, status, score):
    return {"tic_id": tic_id, "seed": seed, "case": case, "status": status, "top_score": score}


def _row_set(
    recovered_weak_stars: set[str], signal_score: float, control_score: float
) -> list[dict]:
    """4 stars x 1 seed x (weak, moderate, control); moderate always recovered."""
    rows = []
    for tic_id in ("T1", "T2", "T3", "T4"):
        status = "exact" if tic_id in recovered_weak_stars else "not_recovered"
        rows.append(_injected_row(tic_id, 42, "weak", status, signal_score))
        rows.append(_injected_row(tic_id, 42, "moderate", "exact", signal_score))
        rows.append(_control_row(tic_id, 42, control_score))
    return rows


@pytest.fixture()
def populated_store(tmp_path):
    store = EvolutionStore(tmp_path / "evolve.db")
    store.init_schema()

    run_id = "run-a"
    store.insert_run(
        run_id,
        "2026-08-22T00:00:00",
        2,
        2,
        "test-model",
        "smoke",
        42,
        manifest_hash="mh1",
        funnel_config_hash="fh1",
    )

    # Baseline: recovers weak on T1 only.
    store.insert_baseline_cache(
        "mh1:42:fh1",
        "mh1",
        42,
        "fh1",
        0.5,
        0.5,
        _row_set({"T1"}, signal_score=50.0, control_score=5.0),
    )

    # Candidate 1: behaviorally identical to baseline (same thresholded outcomes), longer source.
    c1 = store.insert_candidate(1, None, "same as baseline", "x" * 500, "stage3", run_id=run_id)
    store.insert_metrics(
        c1,
        "stage3",
        None,
        0.5,
        10.0,
        12,
        stage3_raw_rows=_row_set({"T1"}, signal_score=80.0, control_score=8.0),
    )

    # Candidate 2: the "candidate 9" analogue -- different behavioral trade (recovers T2+T3 weak).
    c2 = store.insert_candidate(1, None, "weak-regime trade", "y" * 300, "stage3", run_id=run_id)
    store.insert_metrics(
        c2,
        "stage3",
        None,
        0.5,
        10.0,
        12,
        stage3_raw_rows=_row_set({"T2", "T3"}, signal_score=60.0, control_score=6.0),
    )

    # Candidate 3: shorter source, same behavior as candidate 1/baseline -> becomes representative.
    c3 = store.insert_candidate(2, None, "shorter rewrite", "z" * 100, "stage3", run_id=run_id)
    store.insert_metrics(
        c3,
        "stage3",
        None,
        0.5,
        10.0,
        12,
        stage3_raw_rows=_row_set({"T1"}, signal_score=70.0, control_score=7.0),
    )

    yield store, c1, c2, c3
    store.close()


def test_distinct_behavior_lands_in_distinct_cluster(populated_store):
    store, c1, c2, c3 = populated_store
    reports = replay_history(store, q=0.25)
    assert len(reports) == 1
    report = reports[0]
    assert report.scope_key == "mh1:fh1"

    clusters_by_members = {frozenset(c.member_candidate_ids) for c in report.clusters}
    # Baseline + c1 + c3 share one behavior; c2's weak-regime trade is its own cluster.
    assert frozenset({None, c1, c3}) in clusters_by_members
    assert frozenset({c2}) in clusters_by_members
    assert len(report.clusters) == 2


def test_representative_is_shortest_source(populated_store):
    store, c1, c2, c3 = populated_store
    report = replay_history(store, q=0.25)[0]
    shared = next(c for c in report.clusters if c2 not in c.member_candidate_ids)
    assert (
        shared.representative.candidate_id == c3
    )  # 100 chars beats 500 and the source-less baseline


def test_replay_is_deterministic(populated_store):
    store, *_ = populated_store
    first = replay_history(store, q=0.25)
    second = replay_history(store, q=0.25)
    assert [dataclasses.asdict(r) for r in first] == [dataclasses.asdict(r) for r in second]
    assert format_report(first, 0.25) == format_report(second, 0.25)


def test_legacy_rows_scope_separately(tmp_path):
    """A run predating the hash migrations (NULL hashes) must never share a signature universe
    with hash-identified scopes."""
    store = EvolutionStore(tmp_path / "evolve.db")
    store.init_schema()

    store.insert_run("legacy-run", "2026-08-21T00:00:00", 1, 1, "m", "smoke", 42)  # no hashes
    c_legacy = store.insert_candidate(1, None, "legacy", "code", "stage3", run_id="legacy-run")
    store.insert_metrics(
        c_legacy, "stage3", None, 0.5, 1.0, 3, stage3_raw_rows=_row_set({"T1"}, 50.0, 5.0)
    )

    store.insert_run(
        "new-run",
        "2026-08-22T00:00:00",
        1,
        1,
        "m",
        "smoke",
        42,
        manifest_hash="mh1",
        funnel_config_hash="fh1",
    )
    c_new = store.insert_candidate(1, None, "new", "code2", "stage3", run_id="new-run")
    store.insert_metrics(
        c_new, "stage3", None, 0.5, 1.0, 3, stage3_raw_rows=_row_set({"T1"}, 50.0, 5.0)
    )

    reports = replay_history(store, q=0.25)
    store.close()
    assert sorted(r.scope_key for r in reports) == ["legacy", "mh1:fh1"]


def test_empty_db_formats_cleanly(tmp_path):
    store = EvolutionStore(tmp_path / "evolve.db")
    store.init_schema()
    reports = replay_history(store)
    store.close()
    assert reports == []
    assert "No stage3 candidates" in format_report(reports, 0.10)

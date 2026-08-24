from __future__ import annotations

import pytest

from transitforge.evolution.store import EvolutionStore
from transitforge.serve import queries


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "evolve.db"
    store = EvolutionStore(path)
    store.init_schema()
    store.insert_run("run1", "2026-08-23T00:00:00", 5, 4, "claude-sonnet-5", "smoke", 0)

    pending_id = store.insert_candidate(1, None, "hyp1", "code1", "pending", run_id="run1")
    store.insert_evaluation_event(
        "run1",
        1,
        pending_id,
        "TIC1",
        "easy",
        0,
        "stage1",
        "exact",
        1.0,
        0.5,
        injected_rp_rs=0.02,
        true_period_days=3.5,
        recovered_period_days=3.5,
        inclination_deg=87.3,
        a_rs=12.1,
        duration_days=0.09,
    )

    passed_id = store.insert_candidate(1, None, "hyp2", "code2", "pending", run_id="run1")
    store.update_candidate_status(passed_id, "stage3")

    store.insert_generation("run1", 1, passed_id, 0.5, 0.1, True, 2, None)
    store.close()
    return path


def test_list_runs_returns_inserted_run(db_path):
    runs = queries.list_runs(db_path)
    assert len(runs) == 1
    assert runs[0]["run_id"] == "run1"


def test_get_snapshot_unknown_run_returns_none(db_path):
    assert queries.get_snapshot(db_path, "nope") is None


def test_get_snapshot_reflects_effective_state(db_path):
    snap = queries.get_snapshot(db_path, "run1")
    assert snap["run"]["run_id"] == "run1"
    states = {c["id"]: c["state"] for c in snap["candidates"]}
    ids = sorted(states)
    # First candidate has evaluation activity while still 'pending' -> synthesized 'evaluating'.
    assert states[ids[0]] == "evaluating"
    # Second candidate's status was updated to a terminal stage -> 'passed'.
    assert states[ids[1]] == "passed"
    assert snap["last_state_event_id"] > 0
    assert snap["last_evaluation_event_id"] > 0
    assert len(snap["generations"]) == 1


def test_get_new_state_events_scoped_by_after_id(db_path):
    all_events = queries.get_new_state_events(db_path, "run1", after_id=0)
    assert len(all_events) >= 2  # at least 2 candidate inserts + 1 status update + 1 generation
    none_after = queries.get_new_state_events(db_path, "run1", after_id=all_events[-1]["id"])
    assert none_after == []


def test_get_new_evaluation_events_scoped_by_after_id(db_path):
    events = queries.get_new_evaluation_events(db_path, "run1", after_id=0)
    assert len(events) == 1
    assert events[0]["stage"] == "stage1"


def test_get_new_evaluation_events_includes_orbital_fields(db_path):
    events = queries.get_new_evaluation_events(db_path, "run1", after_id=0)
    assert events[0]["generation"] == 1
    assert events[0]["injected_rp_rs"] == pytest.approx(0.02)
    assert events[0]["true_period_days"] == pytest.approx(3.5)
    assert events[0]["inclination_deg"] == pytest.approx(87.3)
    assert events[0]["a_rs"] == pytest.approx(12.1)
    assert events[0]["duration_days"] == pytest.approx(0.09)


def test_get_evaluation_events_for_candidate_includes_orbital_fields(db_path):
    events = queries.get_new_evaluation_events(db_path, "run1", after_id=0)
    candidate_id = events[0]["candidate_id"]
    rows = queries.get_evaluation_events_for_candidate(db_path, candidate_id)
    assert len(rows) == 1
    assert rows[0]["inclination_deg"] == pytest.approx(87.3)
    assert rows[0]["a_rs"] == pytest.approx(12.1)
    assert rows[0]["duration_days"] == pytest.approx(0.09)

from __future__ import annotations

import threading

import pytest

from transitforge.evolution.store import EvolutionStore


@pytest.fixture
def store(tmp_path):
    s = EvolutionStore(tmp_path / "evolve.db")
    s.init_schema()
    yield s
    s.close()


def test_insert_and_read_candidate(store):
    candidate_id = store.insert_candidate(1, None, "my hypothesis", "print('hi')", "pending")
    assert candidate_id > 0

    store.update_candidate_status(candidate_id, "passed")
    recent = store.get_recent_candidates(5)
    assert len(recent) == 1
    assert recent[0]["id"] == candidate_id
    assert recent[0]["status"] == "passed"
    assert recent[0]["hypothesis"] == "my hypothesis"


def test_insert_metrics_and_recent_candidates_include_latest_stage(store):
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending")
    store.insert_metrics(candidate_id, "stage2", {"case": "weak"}, 0.4, 12.0, 9)
    store.insert_metrics(candidate_id, "stage3", {"case": "weak"}, 0.5, 8.0, 8)

    recent = store.get_recent_candidates(5)
    assert recent[0]["last_stage"] == "stage3"
    assert recent[0]["last_recall_score"] == pytest.approx(0.5)


def test_llm_call_cost_aggregation(store):
    store.insert_llm_call(None, 1, "fake-model", 100, 50, 0.01)
    store.insert_llm_call(None, 1, "fake-model", 100, 50, 0.02)
    store.insert_llm_call(None, 2, "fake-model", 100, 50, 0.03)

    assert store.total_cost_usd() == pytest.approx(0.06)
    assert store.total_llm_calls_this_generation(1) == 2
    assert store.total_llm_calls_this_generation(2) == 1
    assert store.total_llm_calls() == 3


def test_parent_id_lineage_round_trips(store):
    parent_id = store.insert_candidate(1, None, "gen1", "code1", "champion")
    child_id = store.insert_candidate(2, parent_id, "gen2", "code2", "pending")
    recent = store.get_recent_candidates(5)
    child_row = next(r for r in recent if r["id"] == child_id)
    assert child_row["generation"] == 2


def test_concurrent_writes_from_multiple_threads_are_not_lost(store):
    """Regression/design test for `evolve`'s within-generation concurrency: sqlite3 connections
    are not safe for concurrent use across threads without explicit synchronization.
    EvolutionStore is opened with check_same_thread=False and wraps every method in an internal
    lock -- confirm N threads each inserting a candidate + a metrics row + an llm_call all land
    correctly, with no lost writes, corruption, or cross-thread exceptions."""
    n_threads = 16
    errors = []
    candidate_ids = []
    ids_lock = threading.Lock()

    def _worker(i):
        try:
            cid = store.insert_candidate(1, None, f"hyp-{i}", f"code-{i}", "pending")
            store.insert_metrics(cid, "stage2", {"case": "weak"}, 0.5, 1.0, 1)
            store.insert_llm_call(cid, 1, "fake-model", 10, 10, 0.01)
            with ids_lock:
                candidate_ids.append(cid)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert len(candidate_ids) == n_threads
    assert len(set(candidate_ids)) == n_threads  # every candidate got a distinct id, none lost
    assert store.total_llm_calls_this_generation(1) == n_threads
    recent = store.get_recent_candidates(n_threads)
    assert len(recent) == n_threads
    assert all(r["last_stage"] == "stage2" for r in recent)

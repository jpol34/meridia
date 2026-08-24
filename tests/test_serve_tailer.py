from __future__ import annotations

import pytest

from transitforge.evolution.store import EvolutionStore
from transitforge.serve.tailer import Tailer


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "evolve.db"
    store = EvolutionStore(path)
    store.init_schema()
    store.insert_run("run1", "2026-08-23T00:00:00", 5, 4, "claude-sonnet-5", "smoke", 0)
    store.close()
    return path


def test_poll_once_empty_db_returns_no_messages(db_path):
    tailer = Tailer(db_path, "run1")
    messages, after_state_id, after_eval_id = tailer.poll_once(0, 0)
    assert messages == []
    assert after_state_id == 0
    assert after_eval_id == 0


def test_poll_once_picks_up_candidate_insert(db_path):
    store = EvolutionStore(db_path)
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending", run_id="run1")
    store.close()

    tailer = Tailer(db_path, "run1")
    messages, after_state_id, after_eval_id = tailer.poll_once(0, 0)
    assert len(messages) == 1
    assert messages[0]["type"] == "candidate_state"
    assert messages[0]["candidate_id"] == candidate_id
    assert messages[0]["to_state"] == "pending"
    assert after_state_id == messages[0]["id"]
    assert after_eval_id == 0


def test_poll_once_synthesizes_evaluating_once_per_candidate(db_path):
    store = EvolutionStore(db_path)
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending", run_id="run1")
    store.insert_evaluation_event(
        "run1", 1, candidate_id, "TIC1", "easy", 0, "stage1", "exact", 1.0, 0.5
    )
    store.close()

    tailer = Tailer(db_path, "run1")
    messages, after_state_id, after_eval_id = tailer.poll_once(0, 0)
    synthesized = [
        m for m in messages if m.get("type") == "candidate_state" and m.get("synthesized")
    ]
    assert len(synthesized) == 1
    assert synthesized[0]["to_state"] == "evaluating"

    # A second poll tick with no new rows should not re-synthesize.
    messages2, _, _ = tailer.poll_once(after_state_id, after_eval_id)
    assert messages2 == []

    # A new evaluation event for the SAME candidate should not synthesize again.
    store = EvolutionStore(db_path)
    store.insert_evaluation_event(
        "run1", 1, candidate_id, "TIC2", "easy", 0, "stage1", "exact", 1.0, 0.5
    )
    store.close()
    messages3, _, _ = tailer.poll_once(after_state_id, after_eval_id)
    synthesized3 = [m for m in messages3 if m.get("type") == "candidate_state"]
    assert synthesized3 == []
    eval_batches = [m for m in messages3 if m["type"] == "evaluation_events"]
    assert len(eval_batches) == 1
    assert len(eval_batches[0]["events"]) == 1


def test_poll_once_terminal_transition_is_not_synthesized(db_path):
    store = EvolutionStore(db_path)
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending", run_id="run1")
    store.update_candidate_status(candidate_id, "stage3")
    store.close()

    tailer = Tailer(db_path, "run1")
    messages, _, _ = tailer.poll_once(0, 0)
    real_transitions = [m for m in messages if m["type"] == "candidate_state"]
    assert len(real_transitions) == 2
    assert not any(m.get("synthesized") for m in real_transitions)
    assert real_transitions[-1]["to_state"] == "passed"

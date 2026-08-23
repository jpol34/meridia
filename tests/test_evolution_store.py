from __future__ import annotations

import json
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


def test_insert_metrics_stage3_raw_rows_round_trip(store):
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending")
    stage3_raw_rows = [{"tic_id": "v0", "seed": 1, "case": "control", "top_score": None}]
    store.insert_metrics(
        candidate_id, "stage3", {"case": "weak"}, 0.5, 8.0, 8, stage3_raw_rows=stage3_raw_rows
    )

    row = store._conn.execute(
        "SELECT stage3_raw_rows FROM candidate_metrics WHERE candidate_id = ?", (candidate_id,)
    ).fetchone()
    assert json.loads(row["stage3_raw_rows"]) == stage3_raw_rows


def test_insert_metrics_stage3_raw_rows_defaults_to_null(store):
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending")
    store.insert_metrics(candidate_id, "stage2", {"case": "weak"}, 0.4, 12.0, 9)

    row = store._conn.execute(
        "SELECT stage3_raw_rows FROM candidate_metrics WHERE candidate_id = ?", (candidate_id,)
    ).fetchone()
    assert row["stage3_raw_rows"] is None


def test_insert_metrics_stdout_stderr_round_trip(store):
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending")
    store.insert_metrics(
        candidate_id,
        "stage1",
        None,
        None,
        1.0,
        3,
        error="boom",
        stdout="captured stdout",
        stderr="captured stderr",
    )

    row = store._conn.execute(
        "SELECT stdout, stderr FROM candidate_metrics WHERE candidate_id = ?", (candidate_id,)
    ).fetchone()
    assert row["stdout"] == "captured stdout"
    assert row["stderr"] == "captured stderr"


def test_insert_metrics_stdout_stderr_default_to_null(store):
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending")
    store.insert_metrics(candidate_id, "stage2", {"case": "weak"}, 0.4, 12.0, 9)

    row = store._conn.execute(
        "SELECT stdout, stderr FROM candidate_metrics WHERE candidate_id = ?", (candidate_id,)
    ).fetchone()
    assert row["stdout"] is None
    assert row["stderr"] is None


def test_insert_evaluation_event_round_trip(store):
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending")
    store.insert_evaluation_event(
        "run-1", 1, candidate_id, "tic1", "weak", 42, "stage3", "exact", 0.9, 1.5
    )

    row = store._conn.execute(
        "SELECT * FROM evaluation_events WHERE candidate_id = ?", (candidate_id,)
    ).fetchone()
    assert row["run_id"] == "run-1"
    assert row["generation"] == 1
    assert row["tic_id"] == "tic1"
    assert row["case_label"] == "weak"
    assert row["seed"] == 42
    assert row["stage"] == "stage3"
    assert row["status"] == "exact"
    assert row["score"] == pytest.approx(0.9)
    assert row["elapsed_seconds"] == pytest.approx(1.5)


def test_insert_evaluation_event_concurrent_writes_are_not_lost(store):
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending")
    n_threads = 16
    errors = []

    def _worker(i):
        try:
            store.insert_evaluation_event(
                "run-1", 1, candidate_id, f"tic{i}", "weak", i, "stage3", "exact", 0.9, 1.0
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    count = store._conn.execute(
        "SELECT COUNT(*) AS n FROM evaluation_events WHERE candidate_id = ?", (candidate_id,)
    ).fetchone()
    assert count["n"] == n_threads


def test_prune_evaluation_events_none_is_a_noop(store):
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending")
    store.insert_evaluation_event(
        "run-1", 1, candidate_id, "tic1", "weak", 1, "stage3", "exact", 0.9, 1.0
    )

    store.prune_evaluation_events(None)

    count = store._conn.execute("SELECT COUNT(*) AS n FROM evaluation_events").fetchone()
    assert count["n"] == 1


def test_prune_evaluation_events_with_n_raises_not_implemented(store):
    with pytest.raises(NotImplementedError):
        store.prune_evaluation_events(3)


def test_insert_and_finish_run_round_trip(store):
    store.insert_run("run1", "2026-01-01T00:00:00", 3, 3, "claude-sonnet-5", "smoke", 42)
    row = store._conn.execute("SELECT * FROM runs WHERE run_id = ?", ("run1",)).fetchone()
    assert row["generations_requested"] == 3
    assert row["population"] == 3
    assert row["model"] == "claude-sonnet-5"
    assert row["dataset_name"] == "smoke"
    assert row["seed"] == 42
    assert row["finished_at"] is None

    store.finish_run("run1", "2026-01-01T01:00:00", 3, 4.51, 38, "generations_exhausted", 0.55)
    row = store._conn.execute("SELECT * FROM runs WHERE run_id = ?", ("run1",)).fetchone()
    assert row["finished_at"] == "2026-01-01T01:00:00"
    assert row["generations_run"] == 3
    assert row["total_cost_usd"] == pytest.approx(4.51)
    assert row["total_llm_calls"] == 38
    assert row["stop_reason"] == "generations_exhausted"
    assert row["final_champion_recall_score"] == pytest.approx(0.55)


def test_insert_run_provider_round_trips_through_get_run_config(store):
    store.insert_run("run1", "2026-01-01T00:00:00", 3, 3, "gpt-5.2", "smoke", 42, provider="openai")
    assert store.get_run_config("run1") == (3, "gpt-5.2", "openai")


def test_get_run_config_returns_none_provider_for_legacy_row_without_it(store):
    # Omitting `provider` entirely mirrors a pre-existing DB row from before this column existed.
    store.insert_run("run1", "2026-01-01T00:00:00", 3, 3, "claude-sonnet-5", "smoke", 42)
    assert store.get_run_config("run1") == (3, "claude-sonnet-5", None)


def test_insert_generation_round_trip_with_and_without_raw_rows(store):
    store.insert_run("run1", "2026-01-01T00:00:00", 2, 3, "claude-sonnet-5", "smoke", 42)
    store.insert_generation("run1", 0, None, 0.5, 0.1, False, 0, [{"tic_id": "v0"}])
    store.insert_generation("run1", 1, 7, 0.5, 0.1, False, 3, None)  # no promotion -> no raw rows

    rows = store._conn.execute(
        "SELECT generation, champion_fpr, promoted, champion_raw_rows FROM generations WHERE run_id = ? ORDER BY generation",
        ("run1",),
    ).fetchall()
    assert rows[0]["generation"] == 0
    assert rows[0]["champion_fpr"] == pytest.approx(0.1)
    assert rows[0]["promoted"] == 0
    assert json.loads(rows[0]["champion_raw_rows"]) == [{"tic_id": "v0"}]
    assert rows[1]["champion_raw_rows"] is None


def test_insert_and_get_cached_baseline_round_trips(store):
    val_rows = [{"tic_id": "v0", "seed": 1, "case": "weak", "status": "not_recovered"}]
    store.insert_baseline_cache("key1", "manifest-hash-a", 42, "funnel-hash-a", 0.4, 0.5, val_rows)

    cached = store.get_cached_baseline("key1")
    assert cached is not None
    assert cached["dev_score"] == pytest.approx(0.4)
    assert cached["val_score"] == pytest.approx(0.5)
    assert cached["val_raw_rows"] == val_rows


def test_get_cached_baseline_miss_returns_none(store):
    assert store.get_cached_baseline("nonexistent-key") is None


def test_insert_baseline_cache_ignores_duplicate_key(store):
    store.insert_baseline_cache(
        "key1", "manifest-hash-a", 42, "funnel-hash-a", 0.4, 0.5, [{"a": 1}]
    )
    # Second insert under the same key must be silently ignored, not raise or overwrite.
    store.insert_baseline_cache(
        "key1", "manifest-hash-a", 42, "funnel-hash-a", 0.9, 0.9, [{"a": 2}]
    )

    cached = store.get_cached_baseline("key1")
    assert cached["dev_score"] == pytest.approx(0.4)  # first write wins
    assert cached["val_raw_rows"] == [{"a": 1}]


def test_get_resumable_champion_returns_none_when_never_promoted(store):
    store.insert_run(
        "run1",
        "2026-01-01T00:00:00",
        1,
        1,
        "fake-model",
        "smoke",
        42,
        "manifest-hash-a",
        "funnel-hash-a",
    )
    store.insert_generation(
        "run1",
        0,
        None,
        0.5,
        0.1,
        False,
        0,
        [{"tic_id": "v0"}],
        champion_dev_score=0.3,
    )

    assert store.get_resumable_champion("manifest-hash-a", 42, "funnel-hash-a") is None


def test_get_resumable_champion_returns_latest_promoted_candidate(store):
    store.insert_run(
        "run1",
        "2026-01-01T00:00:00",
        2,
        1,
        "fake-model",
        "smoke",
        42,
        "manifest-hash-a",
        "funnel-hash-a",
    )
    candidate_a = store.insert_candidate(1, None, "hyp-a", "code-a", "stage3")

    # gen0: baseline. gen1: candidate A promoted, raw rows written. gen2: still champion A, but
    # this generation's row has NO raw_rows/dev_score (not promoted this generation) -- resume
    # must forward-fill from gen1's row, not read gen2's NULLs.
    store.insert_generation(
        "run1", 0, None, 0.5, 0.1, False, 0, [{"tic_id": "v0", "gen": 0}], champion_dev_score=0.3
    )
    store.insert_generation(
        "run1",
        1,
        candidate_a,
        0.6,
        0.05,
        True,
        1,
        [{"tic_id": "v0", "gen": 1}],
        champion_dev_score=0.4,
    )
    store.insert_generation("run1", 2, candidate_a, 0.6, 0.05, False, 1, None)

    resumed = store.get_resumable_champion("manifest-hash-a", 42, "funnel-hash-a")
    assert resumed is not None
    assert resumed["candidate_id"] == candidate_a
    assert resumed["source_code"] == "code-a"
    assert resumed["recall_score"] == pytest.approx(0.6)
    assert resumed["dev_score"] == pytest.approx(0.4)
    assert resumed["val_raw_rows"] == [{"tic_id": "v0", "gen": 1}]


def test_get_resumable_champion_scoped_by_manifest_hash(store):
    store.insert_run(
        "run1",
        "2026-01-01T00:00:00",
        1,
        1,
        "fake-model",
        "smoke",
        42,
        "manifest-hash-a",
        "funnel-hash-a",
    )
    candidate_a = store.insert_candidate(1, None, "hyp-a", "code-a", "stage3")
    store.insert_generation("run1", 0, None, 0.5, 0.1, False, 0, None, champion_dev_score=0.3)
    store.insert_generation(
        "run1", 1, candidate_a, 0.6, 0.05, True, 1, [{"tic_id": "v0"}], champion_dev_score=0.4
    )

    # Same seed/funnel_config_hash, DIFFERENT manifest_hash -- must not see run1's champion.
    assert store.get_resumable_champion("manifest-hash-b", 42, "funnel-hash-a") is None
    assert store.get_resumable_champion("manifest-hash-a", 42, "funnel-hash-a") is not None


def test_get_resumable_champion_scoped_by_seed(store):
    store.insert_run(
        "run1",
        "2026-01-01T00:00:00",
        1,
        1,
        "fake-model",
        "smoke",
        42,
        "manifest-hash-a",
        "funnel-hash-a",
    )
    candidate_a = store.insert_candidate(1, None, "hyp-a", "code-a", "stage3")
    store.insert_generation("run1", 0, None, 0.5, 0.1, False, 0, None, champion_dev_score=0.3)
    store.insert_generation(
        "run1", 1, candidate_a, 0.6, 0.05, True, 1, [{"tic_id": "v0"}], champion_dev_score=0.4
    )

    assert store.get_resumable_champion("manifest-hash-a", 43, "funnel-hash-a") is None
    assert store.get_resumable_champion("manifest-hash-a", 42, "funnel-hash-a") is not None


def test_get_resumable_champion_scoped_by_funnel_config_hash(store):
    store.insert_run(
        "run1",
        "2026-01-01T00:00:00",
        1,
        1,
        "fake-model",
        "smoke",
        42,
        "manifest-hash-a",
        "funnel-hash-a",
    )
    candidate_a = store.insert_candidate(1, None, "hyp-a", "code-a", "stage3")
    store.insert_generation("run1", 0, None, 0.5, 0.1, False, 0, None, champion_dev_score=0.3)
    store.insert_generation(
        "run1", 1, candidate_a, 0.6, 0.05, True, 1, [{"tic_id": "v0"}], champion_dev_score=0.4
    )

    assert store.get_resumable_champion("manifest-hash-a", 42, "funnel-hash-b") is None
    assert store.get_resumable_champion("manifest-hash-a", 42, "funnel-hash-a") is not None


def test_insert_promotion_attempt_round_trip_including_near_miss(store):
    store.insert_run("run1", "2026-01-01T00:00:00", 2, 3, "claude-sonnet-5", "smoke", 42)
    # near-miss: margin not even met
    store.insert_promotion_attempt(
        "run1", 1, 5, None, 0.45, 0.5, -0.05, 0.0179, False, None, None, None, False
    )
    # margin met but not significant
    store.insert_promotion_attempt(
        "run1", 2, 8, None, 0.55, 0.5, 0.05, 0.0179, True, False, 0.4, 2, False
    )
    # promoted
    store.insert_promotion_attempt(
        "run1", 3, 12, 8, 0.6, 0.5, 0.1, 0.0179, True, True, 0.01, 10, True
    )

    rows = store._conn.execute(
        "SELECT generation, margin_met, significant, promoted FROM promotion_attempts WHERE run_id = ? ORDER BY generation",
        ("run1",),
    ).fetchall()
    assert rows[0]["margin_met"] == 0
    assert rows[0]["significant"] is None
    assert rows[0]["promoted"] == 0
    assert rows[1]["margin_met"] == 1
    assert rows[1]["significant"] == 0
    assert rows[1]["promoted"] == 0
    assert rows[2]["margin_met"] == 1
    assert rows[2]["significant"] == 1
    assert rows[2]["promoted"] == 1


def test_insert_promotion_attempt_persists_fpr_regression_fields(store):
    store.insert_run("run1", "2026-01-01T00:00:00", 1, 3, "claude-sonnet-5", "smoke", 42)
    # A regression: candidate fpr (0.9) exceeds champion fpr (0.7) + tolerance (0.0).
    store.insert_promotion_attempt(
        "run1",
        1,
        5,
        None,
        0.6,
        0.5,
        0.1,
        0.0179,
        True,
        True,
        0.01,
        10,
        True,
        fpr=0.9,
        champion_fpr_before=0.7,
        fpr_regression_flagged=True,
    )
    # Neither fpr computable (e.g. no control rows / no recovery floor) -- must not raise, and
    # the flag must come back None (not falsely 0/not-flagged), distinguishing "skipped" from
    # "evaluated and passed".
    store.insert_promotion_attempt(
        "run1",
        1,
        6,
        None,
        0.6,
        0.5,
        0.1,
        0.0179,
        True,
        True,
        0.01,
        10,
        False,
        fpr=None,
        champion_fpr_before=None,
        fpr_regression_flagged=False,
    )

    rows = store._conn.execute(
        "SELECT candidate_id, fpr, champion_fpr_before, fpr_regression_flagged "
        "FROM promotion_attempts WHERE run_id = ? ORDER BY candidate_id",
        ("run1",),
    ).fetchall()
    assert rows[0]["fpr"] == pytest.approx(0.9)
    assert rows[0]["champion_fpr_before"] == pytest.approx(0.7)
    assert rows[0]["fpr_regression_flagged"] == 1
    assert rows[1]["fpr"] is None
    assert rows[1]["champion_fpr_before"] is None
    assert rows[1]["fpr_regression_flagged"] == 0


def test_insert_run_persists_selection_config_hash(store):
    store.insert_run(
        "run1",
        "2026-01-01T00:00:00",
        1,
        3,
        "claude-sonnet-5",
        "smoke",
        42,
        selection_config_hash="selhash-a",
    )
    row = store._conn.execute(
        "SELECT selection_config_hash FROM runs WHERE run_id = ?", ("run1",)
    ).fetchone()
    assert row["selection_config_hash"] == "selhash-a"

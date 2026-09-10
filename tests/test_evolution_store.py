from __future__ import annotations

import json
import threading

import pytest

from meridia.evolution.store import (
    EvolutionStore,
    resolve_champion_candidate_id_readonly,
    resolve_verified_champion,
)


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


def test_update_stage3_fitness_persists_pauc(store):
    """Phase 1.2 (docs/phase1_plan_draft.md section 1.2): `update_stage3_fitness`'s new `pauc`
    param writes `candidate_metrics.pauc` -- the column that makes 'median pauc over
    stage3-passing candidates' (the Phase 1 primary metric) a one-line SQL query."""
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending")
    store.insert_metrics(candidate_id, "stage3", {"case": "weak"}, 0.5, 8.0, 8)

    store.update_stage3_fitness(candidate_id, 0.6, 0.10, 12.3, "sig-a", pauc=0.42)

    row = store._conn.execute(
        "SELECT fitness, fitness_q, fitness_threshold, signature, pauc FROM candidate_metrics "
        "WHERE candidate_id = ? AND stage = 'stage3'",
        (candidate_id,),
    ).fetchone()
    assert row["fitness"] == pytest.approx(0.6)
    assert row["signature"] == "sig-a"
    assert row["pauc"] == pytest.approx(0.42)


def test_update_stage3_fitness_without_pauc_leaves_column_untouched(store):
    """Omitting `pauc` (the default) must not clobber a previously-written value -- a caller
    that computed pauc once and later calls update_stage3_fitness again for an unrelated field
    should not silently null it out."""
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending")
    store.insert_metrics(candidate_id, "stage3", {"case": "weak"}, 0.5, 8.0, 8)

    store.update_stage3_fitness(candidate_id, 0.6, 0.10, 12.3, "sig-a", pauc=0.42)
    store.update_stage3_fitness(candidate_id, 0.65, 0.10, 12.5, "sig-b")

    row = store._conn.execute(
        "SELECT fitness, signature, pauc FROM candidate_metrics "
        "WHERE candidate_id = ? AND stage = 'stage3'",
        (candidate_id,),
    ).fetchone()
    assert row["fitness"] == pytest.approx(0.65)
    assert row["signature"] == "sig-b"
    assert row["pauc"] == pytest.approx(0.42)


def test_llm_call_cost_aggregation(store):
    store.insert_llm_call(None, 1, "fake-model", 100, 50, 0.01)
    store.insert_llm_call(None, 1, "fake-model", 100, 50, 0.02)
    store.insert_llm_call(None, 2, "fake-model", 100, 50, 0.03)

    assert store.total_cost_usd() == pytest.approx(0.06)
    assert store.total_llm_calls_this_generation(1) == 2
    assert store.total_llm_calls_this_generation(2) == 1
    assert store.total_llm_calls() == 3


def test_llm_call_totals_scoped_by_run_id(store):
    """A resumed run gets a new run_id per invocation while the DB itself is shared/persistent
    across all of them -- an unscoped total silently aggregates every past run/resume, not just
    the one being summarized. Guards against regressing to that DB-wide aggregation bug."""
    store.insert_llm_call(None, 1, "fake-model", 100, 50, 0.01, "run-a")
    store.insert_llm_call(None, 1, "fake-model", 100, 50, 0.02, "run-a")
    store.insert_llm_call(None, 1, "fake-model", 100, 50, 0.05, "run-b")

    assert store.total_cost_usd(run_id="run-a") == pytest.approx(0.03)
    assert store.total_llm_calls(run_id="run-a") == 2
    assert store.total_cost_usd(run_id="run-b") == pytest.approx(0.05)
    assert store.total_llm_calls(run_id="run-b") == 1
    assert store.total_cost_usd() == pytest.approx(0.08)
    assert store.total_llm_calls() == 3


def test_llm_call_cache_token_fields_round_trip(store):
    store.insert_llm_call(
        None,
        1,
        "fake-model",
        100,
        50,
        0.01,
        "run-a",
        cache_creation_input_tokens=200,
        cache_read_input_tokens=1800,
    )
    store.insert_llm_call(None, 1, "fake-model", 100, 50, 0.01, "run-a")

    rows = store._conn.execute(
        "SELECT cache_creation_input_tokens, cache_read_input_tokens FROM llm_calls ORDER BY id"
    ).fetchall()
    assert rows[0]["cache_creation_input_tokens"] == 200
    assert rows[0]["cache_read_input_tokens"] == 1800
    assert rows[1]["cache_creation_input_tokens"] is None
    assert rows[1]["cache_read_input_tokens"] is None


def test_llm_call_duration_seconds_round_trips(store):
    """`duration_seconds` is wall clock around the provider call, which loop.py has always measured
    for its log line but never persisted -- so the only record of how long LLM calls take lived in
    deploy logs that scroll away. Purely additive instrumentation (nothing in the evolution loop
    reads it), but it is the prerequisite for ever retuning anthropic_provider.py's derived timeout
    and max_retries from measured data instead of from a scaling argument. Optional and trailing,
    so every pre-existing call site keeps working and simply records NULL."""
    store.insert_llm_call(None, 1, "fake-model", 100, 50, 0.01, "run-a", duration_seconds=42.5)
    store.insert_llm_call(None, 1, "fake-model", 100, 50, 0.01, "run-a")

    rows = store._conn.execute("SELECT duration_seconds FROM llm_calls ORDER BY id").fetchall()
    assert rows[0]["duration_seconds"] == pytest.approx(42.5)
    assert rows[1]["duration_seconds"] is None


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


def test_insert_candidate_approach_axis_round_trip(store):
    """Phase 3.1 (docs/ROADMAP.md): candidates.approach_axis persists the candidate's own
    <approach> self-declaration, read back by archive.py::Archive._approach_axis via
    get_active_archive's LEFT JOIN."""
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending", approach_axis="search")

    row = store._conn.execute(
        "SELECT approach_axis FROM candidates WHERE id = ?", (candidate_id,)
    ).fetchone()
    assert row["approach_axis"] == "search"


def test_insert_candidate_approach_axis_defaults_to_null(store):
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending")

    row = store._conn.execute(
        "SELECT approach_axis FROM candidates WHERE id = ?", (candidate_id,)
    ).fetchone()
    assert row["approach_axis"] is None


def test_insert_metrics_property_violations_round_trip(store):
    """Phase 3.2: candidate_metrics.property_violations is a JSON list of PropertyCheckKind
    strings for a stage1 rejection distinct from a bare crash."""
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending")
    store.insert_metrics(
        candidate_id,
        "stage1",
        {},
        None,
        1.0,
        3,
        error="property check failed: constant_score (...)",
        property_violations=["constant_score"],
    )

    row = store._conn.execute(
        "SELECT property_violations FROM candidate_metrics WHERE candidate_id = ?",
        (candidate_id,),
    ).fetchone()
    assert json.loads(row["property_violations"]) == ["constant_score"]


def test_insert_metrics_property_violations_default_to_null(store):
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending")
    store.insert_metrics(candidate_id, "stage2", {"case": "weak"}, 0.4, 12.0, 9)

    row = store._conn.execute(
        "SELECT property_violations FROM candidate_metrics WHERE candidate_id = ?",
        (candidate_id,),
    ).fetchone()
    assert row["property_violations"] is None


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


def test_insert_evaluation_event_round_trips_orbital_fields(store):
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending")
    store.insert_evaluation_event(
        "run-1",
        1,
        candidate_id,
        "tic1",
        "weak",
        42,
        "stage3",
        "exact",
        0.9,
        1.5,
        inclination_deg=87.3,
        a_rs=12.1,
        duration_days=0.09,
    )

    row = store._conn.execute(
        "SELECT * FROM evaluation_events WHERE candidate_id = ?", (candidate_id,)
    ).fetchone()
    assert row["inclination_deg"] == pytest.approx(87.3)
    assert row["a_rs"] == pytest.approx(12.1)
    assert row["duration_days"] == pytest.approx(0.09)


def test_insert_evaluation_event_orbital_fields_default_to_none(store):
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending")
    store.insert_evaluation_event(
        "run-1", 1, candidate_id, "tic1", "control", 7, "stage3", None, None, 1.0
    )

    row = store._conn.execute(
        "SELECT * FROM evaluation_events WHERE candidate_id = ?", (candidate_id,)
    ).fetchone()
    assert row["inclination_deg"] is None
    assert row["a_rs"] is None
    assert row["duration_days"] is None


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


def test_insert_generation_round_trip_with_and_without_raw_rows(store):
    store.insert_run("run1", "2026-01-01T00:00:00", 2, 3, "claude-sonnet-5", "smoke", 42)
    store.insert_generation("run1", 0, None, 0.5, 0.1, False, 0, [{"tic_id": "v0"}])
    store.insert_generation("run1", 1, 7, 0.5, 0.1, False, 3, None)  # no promotion -> no raw rows

    rows = store._conn.execute(
        "SELECT generation, champion_pauc, promoted, champion_raw_rows FROM generations WHERE run_id = ? ORDER BY generation",
        ("run1",),
    ).fetchall()
    assert rows[0]["generation"] == 0
    assert rows[0]["champion_pauc"] == pytest.approx(0.1)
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


def _insert_tls_correlation_check(store, **overrides):
    kwargs = dict(
        run_id="run1",
        scope_key="scope-a",
        generation=None,
        n_items=8,
        n_items_weak=2,
        n_items_moderate=2,
        n_items_easy=2,
        spearman_rho=0.5,
        spearman_pvalue=0.1,
        kendall_tau=0.4,
        kendall_pvalue=0.2,
        weak_case_spearman_rho=0.6,
        recovery_concordance=0.75,
        bls_reference_cache_key="bls-key-1",
        tls_reference_cache_key="tls-key-1",
    )
    kwargs.update(overrides)
    return store.insert_tls_correlation_check(**kwargs)


def test_insert_and_get_latest_tls_correlation_check_round_trips(store):
    check_id = _insert_tls_correlation_check(store)
    assert check_id > 0

    latest = store.get_latest_tls_correlation_check("scope-a")
    assert latest is not None
    assert latest["run_id"] == "run1"
    assert latest["scope_key"] == "scope-a"
    assert latest["generation"] is None
    assert latest["n_items"] == 8
    assert latest["n_items_weak"] == 2
    assert latest["n_items_moderate"] == 2
    assert latest["n_items_easy"] == 2
    assert latest["spearman_rho"] == pytest.approx(0.5)
    assert latest["spearman_pvalue"] == pytest.approx(0.1)
    assert latest["kendall_tau"] == pytest.approx(0.4)
    assert latest["kendall_pvalue"] == pytest.approx(0.2)
    assert latest["weak_case_spearman_rho"] == pytest.approx(0.6)
    assert latest["recovery_concordance"] == pytest.approx(0.75)
    assert latest["bls_reference_cache_key"] == "bls-key-1"
    assert latest["tls_reference_cache_key"] == "tls-key-1"
    assert latest["created_at"]


def test_get_latest_tls_correlation_check_miss_returns_none(store):
    assert store.get_latest_tls_correlation_check("nonexistent-scope") is None


def test_get_latest_tls_correlation_check_returns_most_recent_row(store):
    _insert_tls_correlation_check(store, kendall_tau=0.1)
    _insert_tls_correlation_check(store, kendall_tau=0.9)

    latest = store.get_latest_tls_correlation_check("scope-a")
    assert latest["kendall_tau"] == pytest.approx(0.9)


def test_get_tls_correlation_history_no_dedup_guard_returns_all_rows_newest_first(store):
    """No dedup guard, deliberately (same reasoning as insert_reliability_check): every call is a
    fresh, independent row, and history is read back newest-first."""
    _insert_tls_correlation_check(store, kendall_tau=0.1)
    _insert_tls_correlation_check(store, kendall_tau=0.2)
    _insert_tls_correlation_check(store, kendall_tau=0.3)

    history = store.get_tls_correlation_history("scope-a")
    assert [row["kendall_tau"] for row in history] == pytest.approx([0.3, 0.2, 0.1])


def test_get_tls_correlation_history_empty_for_unknown_scope(store):
    assert store.get_tls_correlation_history("nonexistent-scope") == []


def test_tls_correlation_check_scoped_by_scope_key(store):
    """A row inserted under one scope_key must not leak into another scope's latest/history
    reads -- same isolation `reliability_checks`/`baseline_cache` rely on."""
    _insert_tls_correlation_check(store, scope_key="scope-a", kendall_tau=0.1)
    _insert_tls_correlation_check(store, scope_key="scope-b", kendall_tau=0.9)

    assert store.get_latest_tls_correlation_check("scope-a")["kendall_tau"] == pytest.approx(0.1)
    assert store.get_latest_tls_correlation_check("scope-b")["kendall_tau"] == pytest.approx(0.9)
    assert len(store.get_tls_correlation_history("scope-a")) == 1


def _insert_quality_gap_check(store, **overrides):
    kwargs = dict(
        tic_id="123456",
        resolved_sector=7,
        seed=42,
        case_label="weak",
        bitmask=65535,
        n_cadences_total=1000,
        n_cadences_excluded=25,
        n_gap_intervals=2,
        total_gap_days=0.5,
        n_transits_observed=2,
        n_transits_overlapping_gap=1,
        fraction_transits_affected=0.5,
        overlap_threshold_transit_durations=2.0,
        rp_rs=0.025,
        duration_days=0.06,
        preprocessing_version="1.0.0",
        cache_dir="/tmp/cache",
        local_path="/tmp/cache/mastDownload/foo.fits",
    )
    kwargs.update(overrides)
    return store.insert_quality_gap_check(**kwargs)


def test_insert_and_get_latest_quality_gap_check_round_trips(store):
    check_id = _insert_quality_gap_check(store)
    assert check_id > 0

    latest = store.get_latest_quality_gap_check("123456", 7, 42, "weak")
    assert latest is not None
    assert latest["tic_id"] == "123456"
    assert latest["resolved_sector"] == 7
    assert latest["seed"] == 42
    assert latest["case_label"] == "weak"
    assert latest["bitmask"] == 65535
    assert latest["n_cadences_total"] == 1000
    assert latest["n_cadences_excluded"] == 25
    assert latest["n_gap_intervals"] == 2
    assert latest["total_gap_days"] == pytest.approx(0.5)
    assert latest["n_transits_observed"] == 2
    assert latest["n_transits_overlapping_gap"] == 1
    assert latest["fraction_transits_affected"] == pytest.approx(0.5)
    assert latest["overlap_threshold_transit_durations"] == pytest.approx(2.0)
    assert latest["rp_rs"] == pytest.approx(0.025)
    assert latest["duration_days"] == pytest.approx(0.06)
    assert latest["preprocessing_version"] == "1.0.0"
    assert latest["cache_dir"] == "/tmp/cache"
    assert latest["local_path"] == "/tmp/cache/mastDownload/foo.fits"
    assert latest["created_at"]


def test_get_latest_quality_gap_check_miss_returns_none(store):
    assert store.get_latest_quality_gap_check("999999", 1, 42, "weak") is None


def test_get_latest_quality_gap_check_null_seed_and_case_label_key_is_distinct(store):
    """A row with seed=None, case_label=None (the gap-interval-only row) must be keyed
    separately from a row with those set -- SQLite's `IS ?` (not `= ?`) comparison is what makes
    this work correctly for NULL."""
    gap_only_id = _insert_quality_gap_check(store, seed=None, case_label=None)
    injected_id = _insert_quality_gap_check(store, seed=42, case_label="weak")
    assert gap_only_id != injected_id

    gap_only = store.get_latest_quality_gap_check("123456", 7, None, None)
    assert gap_only is not None
    assert gap_only["id"] == gap_only_id

    injected = store.get_latest_quality_gap_check("123456", 7, 42, "weak")
    assert injected is not None
    assert injected["id"] == injected_id


def test_get_latest_quality_gap_check_returns_most_recent_row(store):
    _insert_quality_gap_check(store, fraction_transits_affected=0.1)
    _insert_quality_gap_check(store, fraction_transits_affected=0.9)

    latest = store.get_latest_quality_gap_check("123456", 7, 42, "weak")
    assert latest["fraction_transits_affected"] == pytest.approx(0.9)


def test_iter_quality_gap_checks_no_dedup_guard_returns_all_rows_newest_first(store):
    """No dedup guard, deliberately (same reasoning as insert_tls_correlation_check): every call
    is a fresh, independent row, and history is read back newest-first."""
    _insert_quality_gap_check(store, fraction_transits_affected=0.1)
    _insert_quality_gap_check(store, fraction_transits_affected=0.2)
    _insert_quality_gap_check(store, fraction_transits_affected=0.3)

    history = store.iter_quality_gap_checks()
    assert [row["fraction_transits_affected"] for row in history] == pytest.approx([0.3, 0.2, 0.1])


def test_iter_quality_gap_checks_filters_by_seed(store):
    _insert_quality_gap_check(store, seed=42, fraction_transits_affected=0.1)
    _insert_quality_gap_check(store, seed=7, fraction_transits_affected=0.9)

    seed42_only = store.iter_quality_gap_checks(seed=42)
    assert len(seed42_only) == 1
    assert seed42_only[0]["fraction_transits_affected"] == pytest.approx(0.1)

    all_rows = store.iter_quality_gap_checks()
    assert len(all_rows) == 2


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


# --------------------------------------------------------------------- Phase 5.5-A3: a
# promotion-gate-REJECTED candidate must never resolve as "the champion" (reproduces the
# candidate_id=245 incident, docs/ROADMAP.md Phase 5.5: a rejected promotion_attempts row
# (promoted=0, fpr_regression_flagged=1) was still treated as "the champion" everywhere real-data
# validation resolved it via Archive.best() -- fitness-argmax over the archive, which ignores
# promotion_attempts entirely).


def test_rejected_candidate_with_highest_archive_fitness_is_not_the_resumable_champion(store):
    """The archive row (status='active', high fitness) is exactly what `Archive.best()` would
    return as "the champion" -- the bug this phase fixes. `get_resumable_champion` must ignore
    it entirely: no `generations` row ever recorded this candidate as champion (because it was
    never promoted), which is the actual promotion-gate-verified signal."""
    store.insert_run(
        "run1",
        "2026-01-01T00:00:00",
        1,
        1,
        "fake-model",
        "smoke",
        42,
        "manifest-hash-245",
        "funnel-hash-245",
    )
    rejected_candidate = store.insert_candidate(1, None, "hyp-rejected", "code-rejected", "stage3")
    # High-fitness archive entry -- Archive.best() (plain fitness-argmax) would return this.
    store.insert_archive_entry(
        "manifest-hash-245:funnel-hash-245:42",
        "sig-rejected",
        rejected_candidate,
        0.99,  # highest fitness in the archive
        0.1,
        0.9,
        0.8,
        None,
        100,
        "active",
        1,
        "run1",
    )
    # The promotion gate rejected it -- exactly candidate 245's real shape.
    store.insert_promotion_attempt(
        "run1",
        1,
        rejected_candidate,
        None,
        0.99,
        0.5,
        0.49,
        0.05,
        True,
        True,
        0.01,
        50,
        promoted=False,
        pauc_regression_flagged=True,
    )
    # Because it was rejected, `run_evolution`'s promotion block never reassigns
    # champion_candidate_id -- gen 0/1's `generations` rows both keep it at None (still baseline).
    store.insert_generation("run1", 0, None, 0.5, 0.1, False, 0, None, champion_dev_score=0.3)
    store.insert_generation("run1", 1, None, 0.5, 0.1, False, 1, None, champion_dev_score=0.3)

    assert store.get_resumable_champion("manifest-hash-245", 42, "funnel-hash-245") is None

    champion = resolve_verified_champion(store, "manifest-hash-245:funnel-hash-245:42", seed=42)
    assert champion.is_baseline is True
    assert champion.candidate_id is None
    assert champion.candidate_id != rejected_candidate

    assert (
        resolve_champion_candidate_id_readonly(
            store._conn, "manifest-hash-245", 42, "funnel-hash-245"
        )
        is None
    )


def test_archive_scope_key_seed_migration_backfills_and_evicts(tmp_path):
    """Legacy archive rows built under the pre-fix `manifest_hash:funnel_config_hash` scope_key
    format must be backfilled to `manifest_hash:funnel_config_hash:seed` when the seed is
    resolvable via the row's own run_id -> runs.seed join, and evicted (not backfilled) when it
    isn't -- EXCEPT baseline/reference rows, which must be left completely untouched rather than
    evicted (archive.py's own invariant: the baseline cluster must never be evicted). Also checks
    the migration is idempotent -- a second init_schema() call is a no-op."""
    import sqlite3

    from meridia.evolution.store import _MIGRATIONS, _SCHEMA

    db_path = tmp_path / "evolve.db"
    seed_store = EvolutionStore(db_path)
    # Build the raw schema plus the plain column-adding migrations (needed for runs.manifest_hash/
    # funnel_config_hash below) WITHOUT running init_schema()'s GUARDED migrations, so the
    # idx_archive_scope_key completion marker doesn't exist yet when we seed pre-migration rows.
    seed_store._conn.executescript(_SCHEMA)
    for migration in _MIGRATIONS:
        try:
            seed_store._conn.execute(migration)
        except sqlite3.OperationalError:
            pass

    seed_store.insert_run(
        "run1",
        "2026-01-01T00:00:00",
        1,
        1,
        "fake-model",
        "smoke",
        7,
        "manifest-hash-a",
        "funnel-hash-a",
    )
    now = "2026-01-01T00:00:00"
    seed_store._conn.execute(
        "INSERT INTO archive (scope_key, cluster_signature, candidate_id, fitness, q, "
        "source_len, status, run_id, created_at) VALUES "
        "('manifest-hash-a:funnel-hash-a', 'sig-resolvable', 1, 0.5, 0.1, 100, 'active', "
        "'run1', ?)",
        (now,),
    )
    seed_store._conn.execute(
        "INSERT INTO archive (scope_key, cluster_signature, candidate_id, fitness, q, "
        "source_len, status, run_id, created_at) VALUES "
        "('manifest-hash-a:funnel-hash-a', 'sig-unresolvable-active', 2, 0.5, 0.1, 100, "
        "'active', 'reference-benchmark', ?)",
        (now,),
    )
    seed_store._conn.execute(
        "INSERT INTO archive (scope_key, cluster_signature, candidate_id, fitness, q, "
        "source_len, status, run_id, created_at) VALUES "
        "('manifest-hash-a:funnel-hash-a', 'sig-baseline', NULL, 0.3, 0.1, 0, "
        "'baseline', 'reference-benchmark', ?)",
        (now,),
    )
    seed_store._conn.commit()

    seed_store.init_schema()  # first real call -- triggers the guarded backfill/eviction migration

    def _rows():
        return {
            row["cluster_signature"]: dict(row)
            for row in seed_store._conn.execute(
                "SELECT scope_key, cluster_signature, status, evicted_at FROM archive"
            ).fetchall()
        }

    rows = _rows()
    assert rows["sig-resolvable"]["scope_key"] == "manifest-hash-a:funnel-hash-a:7"
    assert rows["sig-resolvable"]["status"] == "active"
    assert rows["sig-resolvable"]["evicted_at"] is None

    assert rows["sig-unresolvable-active"]["scope_key"] == "manifest-hash-a:funnel-hash-a"
    assert rows["sig-unresolvable-active"]["status"] == "evicted"
    assert rows["sig-unresolvable-active"]["evicted_at"] is not None

    assert rows["sig-baseline"]["scope_key"] == "manifest-hash-a:funnel-hash-a"
    assert rows["sig-baseline"]["status"] == "baseline"
    assert rows["sig-baseline"]["evicted_at"] is None

    seed_store.init_schema()  # idempotency: second call must be a no-op
    assert _rows() == rows

    seed_store.close()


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
        "SELECT generation, margin_met, significant, promoted, n_discordant FROM promotion_attempts WHERE run_id = ? ORDER BY generation",
        ("run1",),
    ).fetchall()
    assert rows[0]["margin_met"] == 0
    assert rows[0]["significant"] is None
    assert rows[0]["promoted"] == 0
    assert rows[0]["n_discordant"] is None
    assert rows[1]["margin_met"] == 1
    assert rows[1]["significant"] == 0
    assert rows[1]["promoted"] == 0
    assert rows[1]["n_discordant"] == 2
    assert rows[2]["margin_met"] == 1
    assert rows[2]["significant"] == 1
    assert rows[2]["promoted"] == 1
    assert rows[2]["n_discordant"] == 10


def test_insert_promotion_attempt_persists_pauc_regression_fields(store):
    store.insert_run("run1", "2026-01-01T00:00:00", 1, 3, "claude-sonnet-5", "smoke", 42)
    # A regression: candidate pauc (0.6) falls below champion pauc (0.7) - tolerance (0.0).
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
        pauc=0.6,
        champion_pauc_before=0.7,
        pauc_regression_flagged=True,
    )
    # Neither pauc computable (e.g. no control rows or no injected rows) -- must not raise, and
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
        pauc=None,
        champion_pauc_before=None,
        pauc_regression_flagged=False,
    )

    rows = store._conn.execute(
        "SELECT candidate_id, pauc, champion_pauc_before, pauc_regression_flagged "
        "FROM promotion_attempts WHERE run_id = ? ORDER BY candidate_id",
        ("run1",),
    ).fetchall()
    assert rows[0]["pauc"] == pytest.approx(0.6)
    assert rows[0]["champion_pauc_before"] == pytest.approx(0.7)
    assert rows[0]["pauc_regression_flagged"] == 1
    assert rows[1]["pauc"] is None
    assert rows[1]["champion_pauc_before"] is None
    assert rows[1]["pauc_regression_flagged"] == 0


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


def test_insert_run_persists_property_check_config_hash(store):
    """Phase 3.2: runs.property_check_config_hash, alongside prompting_config_hash -- lets
    --resume detect a property-check config change mid-run. NULL is "unknown, allow"."""
    store.insert_run(
        "run1",
        "2026-01-01T00:00:00",
        1,
        3,
        "claude-sonnet-5",
        "smoke",
        42,
        property_check_config_hash="prophash-a",
    )
    row = store._conn.execute(
        "SELECT property_check_config_hash FROM runs WHERE run_id = ?", ("run1",)
    ).fetchone()
    assert row["property_check_config_hash"] == "prophash-a"


# --- Per-evaluation idempotent resume -----------------------------------------------------


def test_get_completed_evaluation_rows_returns_recorded_keys_regardless_of_status(store):
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending")
    store.insert_evaluation_event(
        "run1",
        1,
        candidate_id,
        "tic-crashed",
        "weak",
        42,
        "stage2",
        "crashed",
        None,
        1.0,
        injected_rp_rs=0.02,
        true_period_days=2.7,
    )
    store.insert_evaluation_event(
        "run1",
        1,
        candidate_id,
        "tic-recovered",
        "weak",
        42,
        "stage2",
        "exact",
        0.9,
        1.0,
        injected_rp_rs=0.02,
        true_period_days=3.5,
        recovered_period_days=3.5,
    )
    store.insert_evaluation_event(
        "run1",
        1,
        candidate_id,
        "tic-miss",
        "weak",
        42,
        "stage2",
        "not_recovered",
        None,
        1.0,
        injected_rp_rs=0.02,
        true_period_days=4.1,
    )

    rows = store.get_completed_evaluation_rows(candidate_id, "stage2")
    assert set(rows.keys()) == {
        ("tic-crashed", "weak", 42),
        ("tic-recovered", "weak", 42),
        ("tic-miss", "weak", 42),
    }
    assert rows[("tic-recovered", "weak", 42)]["true_period_days"] == pytest.approx(3.5)


def test_get_completed_evaluation_rows_scoped_by_candidate_and_stage(store):
    c1 = store.insert_candidate(1, None, "hyp1", "code1", "pending")
    c2 = store.insert_candidate(1, None, "hyp2", "code2", "pending")
    kw = dict(injected_rp_rs=0.02, true_period_days=3.5, recovered_period_days=3.5)
    store.insert_evaluation_event(
        "run1", 1, c1, "tic1", "weak", 42, "stage1", "exact", 0.9, 1.0, **kw
    )
    store.insert_evaluation_event(
        "run1", 1, c1, "tic1", "weak", 42, "stage2", "exact", 0.9, 1.0, **kw
    )
    store.insert_evaluation_event(
        "run1", 1, c2, "tic1", "weak", 42, "stage1", "exact", 0.9, 1.0, **kw
    )

    assert len(store.get_completed_evaluation_rows(c1, "stage1")) == 1
    assert len(store.get_completed_evaluation_rows(c1, "stage2")) == 1
    assert len(store.get_completed_evaluation_rows(c2, "stage1")) == 1
    assert len(store.get_completed_evaluation_rows(c2, "stage2")) == 0


def test_get_completed_evaluation_rows_excludes_injected_case_with_null_true_period(store):
    """A pre-migration (or un-backfilled) row for an injected case has no true_period_days --
    treating it as resumable would misclassify a genuinely-recovered case as a control row
    downstream, so it must be excluded (falls back to a live re-run for just that item)."""
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending")
    store.insert_evaluation_event(
        "run1", 1, candidate_id, "tic1", "weak", 42, "stage2", "exact", 0.9, 1.0
    )  # true_period_days left NULL, case_label != 'control'
    store.insert_evaluation_event(
        "run1", 1, candidate_id, "tic1", "control", 42, "stage2", None, None, 1.0
    )  # control rows are always resumable regardless of true_period_days

    rows = store.get_completed_evaluation_rows(candidate_id, "stage2")
    assert set(rows.keys()) == {("tic1", "control", 42)}


def test_insert_evaluation_event_is_idempotent_on_exact_duplicate_key(store):
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending")
    kw = dict(injected_rp_rs=0.02, true_period_days=3.5)
    store.insert_evaluation_event(
        "run1",
        1,
        candidate_id,
        "tic1",
        "weak",
        42,
        "stage2",
        "exact",
        0.9,
        1.0,
        recovered_period_days=3.5,
        **kw,
    )
    store.insert_evaluation_event(
        "run1", 1, candidate_id, "tic1", "weak", 42, "stage2", "crashed", None, 5.0, **kw
    )

    rows = store.get_completed_evaluation_rows(candidate_id, "stage2")
    assert len(rows) == 1
    assert rows[("tic1", "weak", 42)]["status"] == "exact"  # first insert wins, second is ignored


def test_get_orphaned_pending_candidates_returns_all_pending_ordered_by_id(store):
    c1 = store.insert_candidate(3, None, "hyp1", "code1", "pending", run_id="run1")
    c2 = store.insert_candidate(3, None, "hyp2", "code2", "passed_stage3", run_id="run1")
    c3 = store.insert_candidate(3, None, "hyp3", "code3", "pending", run_id="run1")
    store.insert_candidate(3, None, "hyp4", "code4", "pending", run_id="run2")  # different run
    store.insert_candidate(4, None, "hyp5", "code5", "pending", run_id="run1")  # different gen

    orphans = store.get_orphaned_pending_candidates("run1", 3)
    assert [o["id"] for o in orphans] == [c1, c3]
    assert c2 not in [o["id"] for o in orphans]


def test_get_terminal_candidate_count_for_generation_excludes_pending(store):
    store.insert_candidate(3, None, "hyp1", "code1", "pending", run_id="run1")
    store.insert_candidate(3, None, "hyp2", "code2", "rejected_at_stage2", run_id="run1")
    store.insert_candidate(3, None, "hyp3", "code3", "llm_invalid_output", run_id="run1")

    assert store.get_terminal_candidate_count_for_generation("run1", 3) == 2


def test_get_next_available_slot_follows_max_recorded_slot(store):
    assert store.get_next_available_slot("run1", 3) == 0

    store.insert_parent_sample("run1", 3, 0, None, None, 0.5, "key0")
    store.insert_parent_sample("run1", 3, 1, None, None, 0.5, "key1")
    assert store.get_next_available_slot("run1", 3) == 2

    # A later, distinct generation/run is unaffected.
    assert store.get_next_available_slot("run1", 4) == 0
    assert store.get_next_available_slot("run2", 3) == 0


def test_insert_parent_sample_persists_direction_and_digest_sample_ids(store):
    """Phase 2.1/2.2 migration round-trip (docs/ROADMAP.md Track A): `direction` (plain text) and
    `digest_sample_ids` (JSON-encoded, may include `null` entries for the baseline) are new,
    optional `parent_samples` columns -- verify both the "supplied" and "omitted" (back-compat)
    shapes round-trip via a FRESH read of the DB row, not just via the in-process call succeeding
    silently."""
    store.insert_parent_sample(
        "run1",
        3,
        0,
        7,
        9,
        0.5,
        "key0",
        direction="AXIS: whitening -- focus on noise normalization.",
        digest_sample_ids=[7, 9, None],
    )
    store.insert_parent_sample("run1", 3, 1, None, None, 0.5, "key1")  # back-compat: both omitted

    rows = store._conn.execute(
        "SELECT slot, direction, digest_sample_ids FROM parent_samples "
        "WHERE run_id = 'run1' AND generation = 3 ORDER BY slot"
    ).fetchall()
    assert rows[0]["direction"] == "AXIS: whitening -- focus on noise normalization."
    assert json.loads(rows[0]["digest_sample_ids"]) == [7, 9, None]
    assert rows[1]["direction"] is None
    assert rows[1]["digest_sample_ids"] is None


def test_get_recent_rejected_candidates_scopes_by_run_id_and_generation_window(store):
    c_in_window = store.insert_candidate(
        3, None, "hyp", "code", "rejected_at_stage1", run_id="run1"
    )
    store.insert_metrics(c_in_window, "stage1", None, None, 1.0, 0, error="sandbox timed out")
    # Different run -- must not appear.
    other_run = store.insert_candidate(3, None, "hyp", "code", "rejected_at_stage1", run_id="run2")
    store.insert_metrics(other_run, "stage1", None, None, 1.0, 0, error="sandbox timed out")
    # Too old -- generation 1 is outside a lookback=2 window ending before generation 4.
    too_old = store.insert_candidate(1, None, "hyp", "code", "rejected_at_stage1", run_id="run1")
    store.insert_metrics(too_old, "stage1", None, None, 1.0, 0, error="sandbox timed out")
    # This generation itself -- not yet decided, must not appear for a caller at generation 4.
    current_gen = store.insert_candidate(
        4, None, "hyp", "code", "rejected_at_stage1", run_id="run1"
    )
    store.insert_metrics(current_gen, "stage1", None, None, 1.0, 0, error="sandbox timed out")

    rows = store.get_recent_rejected_candidates("run1", before_generation=4, lookback_generations=2)
    assert [r["id"] for r in rows] == [c_in_window]


def test_get_recent_rejected_candidates_excludes_non_rejected_statuses(store):
    rejected = store.insert_candidate(2, None, "hyp", "code", "rejected_at_stage2", run_id="run1")
    store.insert_metrics(rejected, "stage2", None, 0.1, 1.0, 0, error=None)
    store.insert_candidate(2, None, "hyp", "code", "pending", run_id="run1")
    store.insert_candidate(2, None, "hyp", "code", "stage3", run_id="run1")
    store.insert_candidate(2, None, "hyp", "code", "llm_invalid_output", run_id="run1")
    store.insert_candidate(2, None, "hyp", "code", "skipped_duplicate", run_id="run1")

    rows = store.get_recent_rejected_candidates("run1", before_generation=3, lookback_generations=2)
    assert [r["id"] for r in rows] == [rejected]


def test_get_recent_rejected_candidates_picks_terminal_metrics_row(store):
    """A candidate that reached stage1 then was rejected at stage2 has TWO candidate_metrics
    rows (one per stage it passed through) -- only the terminal (highest id, stage2) row's error
    is the real rejection reason."""
    candidate_id = store.insert_candidate(
        2, None, "hyp", "code", "rejected_at_stage2", run_id="run1"
    )
    store.insert_metrics(candidate_id, "stage1", {"case": "weak"}, 0.9, 1.0, 4, error=None)
    store.insert_metrics(candidate_id, "stage2", None, None, 1.0, 0, error="crashed: boom")

    rows = store.get_recent_rejected_candidates("run1", before_generation=3, lookback_generations=2)
    assert len(rows) == 1
    assert rows[0]["stage"] == "stage2"
    assert rows[0]["error"] == "crashed: boom"


def test_get_recent_rejected_candidates_includes_baseline_children(store):
    """`parent_id IS NULL` (a baseline-parented candidate) must be retrievable, not silently
    dropped by the query."""
    candidate_id = store.insert_candidate(
        2, None, "hyp", "code", "rejected_at_stage0", run_id="run1"
    )
    store.insert_metrics(candidate_id, "stage0", None, None, 0.0, 0, error="bad import")

    rows = store.get_recent_rejected_candidates("run1", before_generation=3, lookback_generations=2)
    assert len(rows) == 1
    assert rows[0]["parent_id"] is None


def test_store_open_checkpoints_and_truncates_a_pre_existing_wal(tmp_path):
    """Simulates the only way `evolve` is ever actually stopped today (a hard kill --
    Stop-Process -Force / TerminateProcess -- which gives zero chance for any in-process cleanup
    to run, so WAL mode never gets to checkpoint on exit): open a store, commit a write, and
    deliberately never close it. A fresh EvolutionStore opened against the SAME db_path
    afterward must reconcile that leftover WAL on open -- every restart converges to a clean
    state regardless of how the previous instance died, instead of compounding whatever it left
    behind (a stalled evolve run was traced to exactly this: a bloated, never-checkpointed WAL
    across several ungraceful kills)."""
    db_path = tmp_path / "evolve.db"

    first = EvolutionStore(db_path)
    first.init_schema()
    first.insert_candidate(1, None, "hyp", "code", "pending")
    # Deliberately no first.close() -- simulates the hard-kill scenario. Commit still writes the
    # transaction into the WAL file itself; only checkpointing (merging WAL -> main db file) is
    # skipped, exactly what a hard kill skips.
    wal_path = db_path.with_suffix(".db-wal")
    assert wal_path.exists() and wal_path.stat().st_size > 0, (
        "test setup: WAL should be non-empty before the fix's checkpoint-on-open runs"
    )

    second = EvolutionStore(db_path)
    try:
        assert wal_path.stat().st_size == 0, "checkpoint-on-open should truncate the leftover WAL"
        # Checkpointing must MERGE the prior instance's committed data, never discard it.
        recent = second.get_recent_candidates(5)
        assert len(recent) == 1
        assert recent[0]["hypothesis"] == "hyp"
    finally:
        second.close()
        first._conn.close()  # avoid leaking a real OS file handle past this test


def test_store_open_sets_a_busy_timeout(tmp_path):
    """A WAL-mode writer never blocks a reader or vice versa, but two writers (e.g. this
    checkpoint-on-open racing another connection mid-write) can transiently contend -- confirm
    busy_timeout is set so that surfaces as a bounded retry, not an immediate "database is
    locked" failure."""
    store = EvolutionStore(tmp_path / "evolve.db")
    try:
        (timeout_ms,) = store._conn.execute("PRAGMA busy_timeout").fetchone()
        assert timeout_ms > 0
    finally:
        store.close()


def test_insert_evaluation_event_checkpoints_periodically(tmp_path):
    """The startup TRUNCATE checkpoint (see test above) only ever runs once, at open -- it does
    nothing for a long-lived `evolve` process's own WAL, which otherwise grows unboundedly for the
    life of the run. `insert_evaluation_event` is this store's highest-frequency write, so it
    triggers a TRUNCATE checkpoint every `_CHECKPOINT_EVERY_N_WRITES` calls, keeping the WAL file
    itself small instead of letting it grow for hours unchecked."""
    db_path = tmp_path / "evolve.db"
    store = EvolutionStore(db_path)
    try:
        store.init_schema()
        store.insert_candidate(1, None, "hyp", "code", "pending")
        n = store._CHECKPOINT_EVERY_N_WRITES
        for i in range(n - 1):
            store.insert_evaluation_event(
                "run1", 1, 1, "TIC1", "weak", i, "stage3", "exact", 1.0, 0.5
            )
        wal_path = db_path.with_suffix(".db-wal")
        size_before_trigger = wal_path.stat().st_size
        assert size_before_trigger > 0, "writes should have landed in the WAL before the trigger"

        # The N-th write should trigger the checkpoint and shrink the WAL back down.
        store.insert_evaluation_event(
            "run1", 1, 1, "TIC1", "weak", n - 1, "stage3", "exact", 1.0, 0.5
        )
        assert store._writes_since_checkpoint == 0
        assert wal_path.stat().st_size < size_before_trigger

        # Every committed row survived the checkpoint.
        (count,) = store._conn.execute("SELECT COUNT(*) FROM evaluation_events").fetchone()
        assert count == n
    finally:
        store.close()


def test_insert_evaluation_event_recovers_from_a_wedged_connection(tmp_path):
    """Live investigation (2026-08-23, part 3): a run stalled minutes after restart with sandbox
    subprocesses spawning/completing continuously but zero new evaluation_events rows landing,
    while a brand-new connection to the exact same db file wrote and committed in 6ms -- proving
    the live process's OWN long-lived connection was wedged, not the file. Simulates that: swap in
    a stand-in connection whose `execute` blocks forever (never raises, never returns -- the same
    shape as a genuine native I/O hang) and confirm insert_evaluation_event doesn't hang with it --
    it times out, replaces the connection, and the write succeeds against the fresh one."""

    class _WedgedConnection:
        def execute(self, *args, **kwargs):
            threading.Event().wait()  # blocks forever, like a genuinely stuck native call

    db_path = tmp_path / "evolve.db"
    store = EvolutionStore(db_path)
    try:
        store.init_schema()
        store.insert_candidate(1, None, "hyp", "code", "pending")
        real_conn = store._conn
        store._conn = _WedgedConnection()
        store._WRITE_TIMEOUT_SECONDS = 0.2  # keep the test fast

        store.insert_evaluation_event("run1", 1, 1, "TIC1", "weak", 0, "stage3", "exact", 1.0, 0.5)

        assert store._conn is not real_conn, "the wedged connection should have been replaced"
        (count,) = store._conn.execute("SELECT COUNT(*) FROM evaluation_events").fetchone()
        assert count == 1, "the write should have landed against the fresh connection"
    finally:
        store.close()


# --- Phase 1.1: get_stage3_raw_rows_for_candidate_ids --------------------------------------------


def _insert_stage3_candidate(store: EvolutionStore, rows: list[dict]) -> int:
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending")
    store.insert_metrics(
        candidate_id, "stage3", {"case": "weak"}, 0.5, 8.0, 8, stage3_raw_rows=rows
    )
    return candidate_id


def test_get_stage3_raw_rows_for_candidate_ids_scopes_to_requested_ids(store):
    rows_a = [{"tic_id": "T1", "seed": 1, "case": "weak", "status": "exact", "top_score": 9.0}]
    rows_b = [{"tic_id": "T2", "seed": 2, "case": "weak", "status": "exact", "top_score": 8.0}]
    cid_a = _insert_stage3_candidate(store, rows_a)
    cid_b = _insert_stage3_candidate(store, rows_b)
    cid_c = _insert_stage3_candidate(store, [{"tic_id": "T3", "seed": 3, "case": "weak"}])

    result = store.get_stage3_raw_rows_for_candidate_ids([cid_a, cid_b])
    assert set(result.keys()) == {cid_a, cid_b}
    assert result[cid_a] == rows_a
    assert result[cid_b] == rows_b
    assert cid_c not in result


def test_get_stage3_raw_rows_for_candidate_ids_missing_ids_absent_not_errored(store):
    cid = _insert_stage3_candidate(store, [{"tic_id": "T1", "seed": 1, "case": "weak"}])
    result = store.get_stage3_raw_rows_for_candidate_ids([cid, 999999])
    assert cid in result
    assert 999999 not in result


def test_get_stage3_raw_rows_for_candidate_ids_empty_input_returns_empty_dict(store):
    assert store.get_stage3_raw_rows_for_candidate_ids([]) == {}


def test_get_stage3_raw_rows_for_candidate_ids_excludes_null_stage3_raw_rows(store):
    candidate_id = store.insert_candidate(1, None, "hyp", "code", "pending")
    # No stage3_raw_rows given -> NULL column.
    store.insert_metrics(candidate_id, "stage3", {"case": "weak"}, 0.5, 8.0, 8)
    result = store.get_stage3_raw_rows_for_candidate_ids([candidate_id])
    assert candidate_id not in result


def test_get_stage3_raw_rows_for_candidate_ids_chunks_over_500(store):
    """A request for >500 candidate ids must be chunked into multiple IN queries (SQLite's
    default bound-parameter ceiling) and still return every match."""
    ids = []
    for _ in range(520):
        ids.append(_insert_stage3_candidate(store, [{"tic_id": "T", "seed": 1, "case": "weak"}]))

    result = store.get_stage3_raw_rows_for_candidate_ids(ids)
    assert len(result) == 520
    assert all(cid in result for cid in ids)

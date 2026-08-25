from __future__ import annotations

import pytest

from transitforge.evolution.run_health import (
    CACHE_FLAG_MIN_CALLS,
    CACHE_HIT_RATE_FLAG,
    DUPLICATE_EVAL_EVENTS_FLAG,
    TOP2_PARENT_SHARE_FLAG,
    TRUNCATION_RATE_FLAG,
    build_run_health_report,
    count_anomalous_null_status,
    count_duplicate_evaluation_events,
    most_recent_run_id,
)
from transitforge.evolution.store import EvolutionStore


@pytest.fixture
def store(tmp_path):
    s = EvolutionStore(tmp_path / "evolve.db")
    s.init_schema()
    yield s
    s.close()


@pytest.fixture
def db_path(store, tmp_path):
    return tmp_path / "evolve.db"


def test_counts_only_injected_unclassified_rows_not_legitimate_controls(store):
    # Legitimate control row: no injection, status left NULL by design (funnel.py::_emit_event),
    # score/elapsed_seconds still populated.
    store.insert_evaluation_event(
        "run1", 1, 5, "TIC1", "control", 0, "stage3", None, 0.1, 1.0, injected_rp_rs=None
    )
    # Genuinely anomalous row: an injected case that never got classified.
    store.insert_evaluation_event(
        "run1", 1, 5, "TIC2", "weak", 1, "stage3", None, 0.4, 1.0, injected_rp_rs=0.05
    )
    # A normal classified injected row -- should never be counted either way.
    store.insert_evaluation_event(
        "run1", 1, 5, "TIC3", "weak", 2, "stage3", "exact", 0.9, 1.0, injected_rp_rs=0.05
    )

    assert count_anomalous_null_status(store._conn, "run1") == 1
    assert count_anomalous_null_status(store._conn, "run1", generation=1) == 1
    assert count_anomalous_null_status(store._conn, "run1", generation=2) == 0
    assert count_anomalous_null_status(store._conn, "other-run") == 0


def test_no_duplicate_evaluation_events_by_construction(store):
    """The (candidate_id, stage, tic_id, case_label, seed) unique index makes a genuine duplicate
    impossible under normal insert_evaluation_event usage -- this should always read 0."""
    store.insert_evaluation_event("run1", 1, 5, "TIC1", "weak", 0, "stage3", "exact", 0.5, 1.0)
    store.insert_evaluation_event("run1", 1, 5, "TIC1", "weak", 0, "stage3", "exact", 0.5, 1.0)
    assert count_duplicate_evaluation_events(store._conn, "run1") == 0


def test_duplicate_evaluation_events_query_logic():
    """Isolates the counting SQL from the schema-level unique constraint (which would otherwise
    make a genuine duplicate impossible to construct) by inserting directly into a bare table."""
    import sqlite3

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE evaluation_events (run_id TEXT, candidate_id INT, stage TEXT, "
        "tic_id TEXT, case_label TEXT, seed INT)"
    )
    rows = [
        ("run1", 5, "stage3", "TIC1", "weak", 0),
        ("run1", 5, "stage3", "TIC1", "weak", 0),  # duplicate of the row above
        ("run1", 5, "stage3", "TIC2", "weak", 0),
    ]
    conn.executemany("INSERT INTO evaluation_events VALUES (?, ?, ?, ?, ?, ?)", rows)
    assert count_duplicate_evaluation_events(conn, "run1") == 1


def test_build_run_health_report_flags_and_reuses_pr1_pr2_pr3(store, db_path):
    store.insert_run("run1", "2026-01-01T00:00:00", 3, 3, "claude-sonnet-5", "smoke", 42)

    # LLM calls: one truncated (output_tokens hits the cap), one not, plus cache-token usage.
    store.insert_llm_call(
        None,
        1,
        "claude-sonnet-5",
        100,
        8000,
        0.05,
        "run1",
        cache_creation_input_tokens=0,
        cache_read_input_tokens=900,
    )
    store.insert_llm_call(
        None,
        1,
        "claude-sonnet-5",
        100,
        50,
        0.01,
        "run1",
        cache_creation_input_tokens=0,
        cache_read_input_tokens=100,
    )

    # Parent sampling skewed toward candidates 1 and 2 (top-2) over 3.
    for _ in range(4):
        store.insert_parent_sample("run1", 1, 0, 1, None, 0.1, "k")
    for _ in range(4):
        store.insert_parent_sample("run1", 1, 1, 2, None, 0.1, "k")
    for _ in range(2):
        store.insert_parent_sample("run1", 1, 2, 3, None, 0.1, "k")

    # A genuinely-anomalous NULL-status row and one legitimate control row.
    store.insert_evaluation_event(
        "run1", 1, 5, "TIC1", "weak", 0, "stage3", None, 0.4, 2.0, injected_rp_rs=0.05
    )
    store.insert_evaluation_event(
        "run1", 1, 5, "TIC2", "control", 1, "stage3", None, 0.1, 3.0, injected_rp_rs=None
    )

    store.insert_promotion_attempt(
        "run1", 1, 5, None, 0.6, 0.5, 0.1, 0.0179, True, True, 0.01, 10, True
    )

    report = build_run_health_report(
        db_path, "run1", llm_max_output_tokens=8000, max_external_spend_usd=0.06
    )

    assert report.total_cost_usd == pytest.approx(0.06)
    assert report.total_llm_calls == 2
    assert report.truncation_rate == pytest.approx(0.5)  # 1 of 2 calls hit the cap
    assert report.cache_hit_rate is not None and report.cache_hit_rate > 0
    assert report.anomalous_null_status_count == 1  # PR3's helper, reused
    assert report.duplicate_evaluation_events == 0
    assert report.top2_parent_share == pytest.approx(0.8)  # (4+4)/10
    assert len(report.promotion_attempts) == 1
    assert report.promotion_attempts[0]["n_discordant"] == 10  # PR2's field, reused
    assert report.runtime_percentiles  # non-empty, computed from elapsed_seconds

    # All three thresholds trip at these seeded values.
    assert report.truncation_rate > TRUNCATION_RATE_FLAG
    assert report.top2_parent_share > TOP2_PARENT_SHARE_FLAG
    assert report.duplicate_evaluation_events == DUPLICATE_EVAL_EVENTS_FLAG
    assert any("truncation_rate" in f for f in report.flags)
    assert any("top2_parent_share" in f for f in report.flags)
    # Budget proximity: $0.06 of $0.06 max = 100% -- must warn.
    assert report.budget_proximity_warnings


def test_cache_flag_fires_when_hit_rate_near_zero_across_enough_calls(store, db_path):
    store.insert_run("run1", "2026-01-01T00:00:00", 3, 3, "claude-sonnet-5", "smoke", 42)
    for _ in range(CACHE_FLAG_MIN_CALLS):
        store.insert_llm_call(
            None,
            1,
            "claude-sonnet-5",
            1000,
            50,
            0.01,
            "run1",
            cache_creation_input_tokens=100,
            cache_read_input_tokens=0,
        )

    report = build_run_health_report(db_path, "run1", llm_max_output_tokens=8000)

    assert report.cache_hit_rate == pytest.approx(0.0)
    assert report.cache_hit_rate < CACHE_HIT_RATE_FLAG
    assert any("cache_hit_rate" in f for f in report.flags)


def test_cache_flag_does_not_fire_below_min_call_threshold(store, db_path):
    store.insert_run("run1", "2026-01-01T00:00:00", 3, 3, "claude-sonnet-5", "smoke", 42)
    for _ in range(CACHE_FLAG_MIN_CALLS - 1):
        store.insert_llm_call(
            None,
            1,
            "claude-sonnet-5",
            1000,
            50,
            0.01,
            "run1",
            cache_creation_input_tokens=100,
            cache_read_input_tokens=0,
        )

    report = build_run_health_report(db_path, "run1", llm_max_output_tokens=8000)

    assert report.cache_hit_rate == pytest.approx(0.0)
    assert not any("cache_hit_rate" in f for f in report.flags)


def test_cache_flag_does_not_fire_when_cache_columns_are_null(store, db_path):
    store.insert_run("run1", "2026-01-01T00:00:00", 3, 3, "claude-sonnet-5", "smoke", 42)
    for _ in range(CACHE_FLAG_MIN_CALLS):
        store.insert_llm_call(None, 1, "claude-sonnet-5", 1000, 50, 0.01, "run1")

    report = build_run_health_report(db_path, "run1", llm_max_output_tokens=8000)

    assert report.cache_hit_rate is None
    assert not any("cache_hit_rate" in f for f in report.flags)


def test_most_recent_run_id_picks_latest_started(store, db_path):
    store.insert_run("run1", "2026-01-01T00:00:00", 1, 1, "claude-sonnet-5", "smoke", 1)
    store.insert_run("run2", "2026-01-02T00:00:00", 1, 1, "claude-sonnet-5", "smoke", 1)
    assert most_recent_run_id(db_path) == "run2"

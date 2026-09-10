from __future__ import annotations

import pytest

from meridia.evolution.run_health import (
    CACHE_FLAG_MIN_CALLS,
    CACHE_HIT_RATE_FLAG,
    DUPLICATE_EVAL_EVENTS_FLAG,
    TLS_CORRELATION_LOW_FLAG,
    TOP2_PARENT_SHARE_FLAG,
    TRUNCATION_RATE_FLAG,
    build_run_health_report,
    count_anomalous_null_status,
    count_duplicate_evaluation_events,
    distinct_signatures_admitted,
    format_report,
    intra_generation_signature_distinctness,
    intra_generation_source_distinctness,
    mean_input_cost_per_call,
    mean_output_tokens_per_call,
    mean_pauc_stage3_passing,
    median_pauc_stage3_passing,
    most_recent_run_id,
    parse_failure_rate,
    stage0_rejection_rate,
    stage3_reach_rate,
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


def test_champion_reeval_clean_gap_surfaced_not_flagged_when_nonnegative(store, db_path):
    """A successful reeval that still matches the archive's current representative surfaces a
    plain informational gap line -- not a warning flag, since the gap here is non-negative
    (no optimizer's-curse evidence)."""
    store.insert_run(
        "run1",
        "2026-01-01T00:00:00",
        1,
        1,
        "claude-sonnet-5",
        "smoke",
        42,
        manifest_hash="mh",
        funnel_config_hash="fh",
    )
    archive_id = store.insert_archive_entry(
        "mh:fh:42", "sig-champ", 5, 0.60, 0.1, None, None, None, 100, "active", 1, "run1"
    )
    store.update_archive_reeval(archive_id, reeval_fitness=0.61, reeval_candidate_id=5)
    # Phase 5.5-A3: champion resolution is now promotion-gate-verified (get_resumable_champion),
    # not Archive.best()'s fitness-argmax -- a `generations` row recording candidate 5 as the
    # actual promoted champion is required for it to resolve here.
    store.insert_generation("run1", 1, 5, 0.60, 0.60, True, 1, None)

    report = build_run_health_report(db_path, "run1", llm_max_output_tokens=8000)
    assert report.champion_reeval.state == "ok"
    assert report.champion_reeval.gap == pytest.approx(0.01)
    assert not any("REEVAL" in f for f in report.flags)
    assert "Champion reeval gap: +0.0100" in format_report(report)


def test_champion_reeval_negative_gap_flagged(store, db_path):
    store.insert_run(
        "run1",
        "2026-01-01T00:00:00",
        1,
        1,
        "claude-sonnet-5",
        "smoke",
        42,
        manifest_hash="mh",
        funnel_config_hash="fh",
    )
    archive_id = store.insert_archive_entry(
        "mh:fh:42", "sig-champ", 5, 0.60, 0.1, None, None, None, 100, "active", 1, "run1"
    )
    store.update_archive_reeval(archive_id, reeval_fitness=0.40, reeval_candidate_id=5)
    store.insert_generation("run1", 1, 5, 0.60, 0.60, True, 1, None)

    report = build_run_health_report(db_path, "run1", llm_max_output_tokens=8000)
    assert report.champion_reeval.state == "ok"
    assert report.champion_reeval.gap == pytest.approx(-0.20)
    assert any("REEVAL GAP" in f for f in report.flags)
    assert "REEVAL GAP" in format_report(report)


def test_tls_correlation_never_run_is_informational_not_flagged(store, db_path):
    """No tls_correlation_checks row has ever been inserted for this scope: the report must show
    an explicit 'never run' informational line, distinct from both a flag and silence -- same
    treatment champion_reeval's never_attempted state gets."""
    store.insert_run(
        "run1",
        "2026-01-01T00:00:00",
        1,
        1,
        "claude-sonnet-5",
        "smoke",
        42,
        manifest_hash="mh",
        funnel_config_hash="fh",
    )

    report = build_run_health_report(db_path, "run1", llm_max_output_tokens=8000)
    assert report.tls_correlation_checked is False
    assert report.tls_correlation_kendall_tau is None
    assert not any("TLS CORRELATION" in f for f in report.flags)
    assert "TLS correlation check: never run" in format_report(report)


def test_tls_correlation_low_tau_flags_and_renders_numeric_line(store, db_path):
    """A seeded low Kendall's tau below TLS_CORRELATION_LOW_FLAG must trip a flag AND the numeric
    tau/rho/n_items must still render in format_report's plain informational line -- the flag is a
    review tripwire, not a replacement for showing the actual number."""
    store.insert_run(
        "run1",
        "2026-01-01T00:00:00",
        1,
        1,
        "claude-sonnet-5",
        "smoke",
        42,
        manifest_hash="mh",
        funnel_config_hash="fh",
    )
    low_tau = TLS_CORRELATION_LOW_FLAG - 0.1
    store.insert_tls_correlation_check(
        None,
        "mh:fh:42",
        None,
        8,
        2,
        2,
        2,
        0.25,
        0.5,
        low_tau,
        0.5,
        0.2,
        0.6,
        "bls-key",
        "tls-key",
    )

    report = build_run_health_report(db_path, "run1", llm_max_output_tokens=8000)
    assert report.tls_correlation_checked is True
    assert report.tls_correlation_kendall_tau == pytest.approx(low_tau)
    assert any("TLS CORRELATION LOW" in f for f in report.flags)
    rendered = format_report(report)
    assert f"Kendall's tau={low_tau:.4f}" in rendered
    assert "n_items=8" in rendered


def test_tls_correlation_healthy_tau_not_flagged(store, db_path):
    store.insert_run(
        "run1",
        "2026-01-01T00:00:00",
        1,
        1,
        "claude-sonnet-5",
        "smoke",
        42,
        manifest_hash="mh",
        funnel_config_hash="fh",
    )
    healthy_tau = TLS_CORRELATION_LOW_FLAG + 0.3
    store.insert_tls_correlation_check(
        None,
        "mh:fh:42",
        None,
        8,
        2,
        2,
        2,
        0.8,
        0.01,
        healthy_tau,
        0.01,
        0.7,
        0.9,
        "bls-key",
        "tls-key",
    )

    report = build_run_health_report(db_path, "run1", llm_max_output_tokens=8000)
    assert report.tls_correlation_checked is True
    assert not any("TLS CORRELATION LOW" in f for f in report.flags)


def test_champion_reeval_stale_after_representative_swap_flagged(store, db_path):
    """novelty_mode=grid: update_archive_representative can swap in a NEW representative
    candidate (overwriting fitness/candidate_id) without clearing the OLD representative's
    reeval_* columns -- analyze-run must report 'stale', not a bogus cross-candidate gap."""
    store.insert_run(
        "run1",
        "2026-01-01T00:00:00",
        1,
        1,
        "claude-sonnet-5",
        "smoke",
        42,
        manifest_hash="mh",
        funnel_config_hash="fh",
    )
    archive_id = store.insert_archive_entry(
        "mh:fh:42", "sig-champ", 5, 0.60, 0.1, None, None, None, 100, "active", 1, "run1"
    )
    store.update_archive_reeval(archive_id, reeval_fitness=0.55, reeval_candidate_id=5)
    # Grid-mode representative swap: a new (higher-fitness) candidate becomes the representative.
    store.update_archive_representative(archive_id, candidate_id=9, source_len=50, fitness=0.71)
    # The promotion-gate-verified champion is now candidate 9 (the swapped-in representative) --
    # its `generations` row is what champion resolution follows, per Phase 5.5-A3.
    store.insert_generation("run1", 1, 9, 0.71, 0.71, True, 1, None)

    report = build_run_health_report(db_path, "run1", llm_max_output_tokens=8000)
    assert report.champion_reeval.state == "stale"
    assert report.champion_reeval.gap is None
    assert any("REEVAL STALE" in f for f in report.flags)
    assert "STALE" in format_report(report)


def test_champion_reeval_persisted_failure_flagged(store, db_path):
    store.insert_run(
        "run1",
        "2026-01-01T00:00:00",
        1,
        1,
        "claude-sonnet-5",
        "smoke",
        42,
        manifest_hash="mh",
        funnel_config_hash="fh",
    )
    archive_id = store.insert_archive_entry(
        "mh:fh:42", "sig-champ", 5, 0.60, 0.1, None, None, None, 100, "active", 1, "run1"
    )
    store.update_archive_reeval_status(archive_id, "error")
    store.insert_generation("run1", 1, 5, 0.60, 0.60, True, 1, None)

    report = build_run_health_report(db_path, "run1", llm_max_output_tokens=8000)
    assert report.champion_reeval.state == "failed"
    assert report.champion_reeval.detail == "error"
    assert any("REEVAL FAILED" in f for f in report.flags)
    assert "REEVAL FAILED" in format_report(report)


def test_champion_reeval_rejected_high_fitness_candidate_is_not_champion(store, db_path):
    """Phase 5.5-A3 (docs/ROADMAP.md): a candidate whose promotion attempt was explicitly
    REJECTED but still has the highest archive fitness (exactly what `archive.py::Archive.best()`
    would return as "the champion") must not be what `analyze-run`'s champion-reeval status is
    computed against -- it has no reeval at all, so this must report 'never_attempted', not
    surface the rejected candidate's (nonexistent) reeval state as if it were the champion's."""
    store.insert_run(
        "run1",
        "2026-01-01T00:00:00",
        1,
        1,
        "claude-sonnet-5",
        "smoke",
        42,
        manifest_hash="mh",
        funnel_config_hash="fh",
    )
    rejected_id = store.insert_candidate(1, None, "hyp", "code", "stage3")
    store.insert_archive_entry(
        "mh:fh:42",
        "sig-rejected",
        rejected_id,
        0.99,
        0.1,
        0.9,
        None,
        None,
        100,
        "active",
        1,
        "run1",
    )
    store.insert_promotion_attempt(
        "run1",
        1,
        rejected_id,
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
    # Rejected -> never became champion, so no `generations` row ever points at it.
    store.insert_generation("run1", 0, None, 0.5, 0.1, False, 0, None)
    store.insert_generation("run1", 1, None, 0.5, 0.1, False, 1, None)
    # A reeval was in fact recorded against the REJECTED candidate's archive row -- if champion
    # resolution wrongly fell back to Archive.best(), this would surface as a bogus "ok" gap.
    archive_id = store.get_active_archive("mh:fh:42")[0]["archive_id"]
    store.update_archive_reeval(archive_id, reeval_fitness=0.98, reeval_candidate_id=rejected_id)

    report = build_run_health_report(db_path, "run1", llm_max_output_tokens=8000)
    assert report.champion_reeval.state == "never_attempted"
    assert not any("REEVAL" in f for f in report.flags)


def test_champion_reeval_never_attempted_not_flagged(store, db_path):
    store.insert_run(
        "run1",
        "2026-01-01T00:00:00",
        1,
        1,
        "claude-sonnet-5",
        "smoke",
        42,
        manifest_hash="mh",
        funnel_config_hash="fh",
    )
    store.insert_archive_entry(
        "mh:fh:42", "sig-champ", 5, 0.60, 0.1, None, None, None, 100, "active", 1, "run1"
    )

    report = build_run_health_report(db_path, "run1", llm_max_output_tokens=8000)
    assert report.champion_reeval.state == "never_attempted"
    assert not any("REEVAL" in f for f in report.flags)
    assert "never attempted" in format_report(report)


def test_promotion_gate_failure_flagged(store, db_path):
    """Phase 5.5-B: a genuine, real-data-backed gate veto (gate_ran=1, gate_passed=0) must be
    visible in analyze-run's flags without a manual DB query."""
    store.insert_run("run1", "2026-01-01T00:00:00", 1, 1, "claude-sonnet-5", "smoke", 42)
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
        False,
        gate_ran=True,
        gate_passed=False,
        gate_inverted_far=0.9,
        gate_inverted_scrambled_far=0.9,
        gate_wall_clock_seconds=12.3,
    )

    report = build_run_health_report(db_path, "run1", llm_max_output_tokens=8000)
    assert any("PROMOTION GATE FAILED" in f for f in report.flags)
    assert not any("inconclusive" in f for f in report.flags)


def test_promotion_gate_inconclusive_flagged_separately_from_failure(store, db_path):
    """An infra/inconclusive gate result (gate_ran=0) is a lower-severity, distinct flag from a
    genuine veto -- must not be reported as (or alongside) a "PROMOTION GATE FAILED" line."""
    store.insert_run("run1", "2026-01-01T00:00:00", 1, 1, "claude-sonnet-5", "smoke", 42)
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
        gate_ran=False,
        gate_infra_error="MAST unreachable",
        gate_wall_clock_seconds=0.5,
    )

    report = build_run_health_report(db_path, "run1", llm_max_output_tokens=8000)
    assert any("inconclusive" in f for f in report.flags)
    assert not any("PROMOTION GATE FAILED" in f for f in report.flags)


def test_promotion_gate_columns_absent_not_flagged(store, db_path):
    """A promotion_attempts row from before Phase 5.5-B (all six gate_* columns NULL) must not be
    mistaken for either an inconclusive or a failed gate result."""
    store.insert_run("run1", "2026-01-01T00:00:00", 1, 1, "claude-sonnet-5", "smoke", 42)
    store.insert_promotion_attempt(
        "run1", 1, 5, None, 0.6, 0.5, 0.1, 0.0179, True, True, 0.01, 10, True
    )

    report = build_run_health_report(db_path, "run1", llm_max_output_tokens=8000)
    assert not any("PROMOTION GATE" in f or "inconclusive" in f for f in report.flags)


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


# --- Phase 1 measurement-tooling additions (PR-6) -----------------------------------------------


def _make_stage3_passing_candidate(store, run_id, generation, pauc, signature, source="x = 1"):
    candidate_id = store.insert_candidate(
        generation, None, "idea", source, "pending", run_id=run_id
    )
    store.insert_metrics(candidate_id, "stage3", {"weak": {"recall": 0.5}}, 0.5, 1.0, 10)
    store.update_stage3_fitness(candidate_id, 0.5, 0.10, 12.0, signature, pauc=pauc)
    store.update_candidate_status(candidate_id, "stage3")
    return candidate_id


def test_median_and_mean_pauc_stage3_passing(store, db_path):
    store.insert_run("run1", "2026-01-01T00:00:00", 1, 3, "claude-sonnet-5", "smoke", 1)
    _make_stage3_passing_candidate(store, "run1", 1, 0.10, "sig-a")
    _make_stage3_passing_candidate(store, "run1", 1, 0.20, "sig-b")
    _make_stage3_passing_candidate(store, "run1", 1, 0.30, "sig-c")
    # Rejected candidate should not count -- lower pauc than any passing one.
    rejected_id = store.insert_candidate(1, None, "idea", "x = 1", "pending", run_id="run1")
    store.insert_metrics(rejected_id, "stage3", None, None, 1.0, 5, "crash rate exceeded")
    store.update_stage3_fitness(rejected_id, 0.1, 0.10, 12.0, "sig-rejected", pauc=0.01)
    store.update_candidate_status(rejected_id, "rejected_at_stage3")

    conn = store._conn
    assert median_pauc_stage3_passing(conn, "run1") == pytest.approx(0.20)
    assert mean_pauc_stage3_passing(conn, "run1") == pytest.approx(0.20)
    assert distinct_signatures_admitted(conn, "run1") == 3
    assert median_pauc_stage3_passing(conn, "no-such-run") is None


def test_stage3_reach_rate(store, db_path):
    store.insert_run("run1", "2026-01-01T00:00:00", 1, 3, "claude-sonnet-5", "smoke", 1)
    _make_stage3_passing_candidate(store, "run1", 1, 0.2, "sig-a")
    store.insert_candidate(1, None, "idea", "x = 1", "rejected_at_stage2", run_id="run1")
    store.insert_candidate(1, None, None, None, "llm_invalid_output", run_id="run1")  # no source

    conn = store._conn
    # 1 stage3-passing out of 2 candidates WITH source (the llm_invalid_output one is excluded).
    assert stage3_reach_rate(conn, "run1") == pytest.approx(0.5)
    assert stage3_reach_rate(conn, "no-such-run") is None


def test_mean_output_tokens_per_call(store, db_path):
    store.insert_run("run1", "2026-01-01T00:00:00", 1, 3, "claude-sonnet-5", "smoke", 1)
    store.insert_llm_call(None, 1, "claude-sonnet-5", 100, 200, 0.01, "run1")
    store.insert_llm_call(None, 1, "claude-sonnet-5", 100, 400, 0.01, "run1")
    conn = store._conn
    assert mean_output_tokens_per_call(conn, "run1") == pytest.approx(300.0)
    assert mean_output_tokens_per_call(conn, "no-such-run") is None


def test_mean_input_cost_per_call(store, db_path):
    store.insert_run("run1", "2026-01-01T00:00:00", 1, 3, "claude-sonnet-5", "smoke", 1)
    store.insert_llm_call(
        None,
        1,
        "claude-sonnet-5",
        1000,
        200,
        999.0,  # deliberately wrong estimated_cost_usd -- must not be read directly
        "run1",
        cache_creation_input_tokens=0,
        cache_read_input_tokens=0,
    )
    pricing = {"claude-sonnet-5": {"input_usd_per_1k": 0.003, "output_usd_per_1k": 0.015}}
    conn = store._conn
    cost = mean_input_cost_per_call(conn, "run1", pricing)
    assert cost == pytest.approx(0.003)  # 1000 input tokens * 0.003/1k, output excluded
    assert mean_input_cost_per_call(conn, "no-such-run", pricing) is None


def test_parse_failure_and_stage0_rejection_rate(store, db_path):
    store.insert_run("run1", "2026-01-01T00:00:00", 1, 3, "claude-sonnet-5", "smoke", 1)
    store.insert_candidate(1, None, None, None, "llm_invalid_output", run_id="run1")
    store.insert_candidate(1, None, "idea", "x = 1", "rejected_at_stage0", run_id="run1")
    store.insert_candidate(1, None, "idea", "x = 1", "stage3", run_id="run1")
    store.insert_candidate(1, None, "idea", "x = 1", "stage3", run_id="run1")
    conn = store._conn
    assert parse_failure_rate(conn, "run1") == pytest.approx(0.25)
    assert stage0_rejection_rate(conn, "run1") == pytest.approx(0.25)
    assert parse_failure_rate(conn, "no-such-run") is None
    assert stage0_rejection_rate(conn, "no-such-run") is None


# --- Track A (docs/ROADMAP.md Phase 2.1-2.3, A6): intra-generation distinctness metrics ---------


def test_intra_generation_source_distinctness_averages_per_generation_ratios(store, db_path):
    store.insert_run("run1", "2026-01-01T00:00:00", 2, 3, "claude-sonnet-5", "smoke", 1)
    # Generation 1: 3 candidates, 2 distinct sources -> ratio 2/3.
    store.insert_candidate(1, None, "idea", "code_a", "stage3", run_id="run1")
    store.insert_candidate(1, None, "idea", "code_b", "stage3", run_id="run1")
    store.insert_candidate(1, None, "idea", "code_a", "stage3", run_id="run1")  # duplicate
    # Generation 2: 2 candidates, both distinct -> ratio 2/2 = 1.0.
    store.insert_candidate(2, None, "idea", "code_c", "stage3", run_id="run1")
    store.insert_candidate(2, None, "idea", "code_d", "stage3", run_id="run1")
    # A candidate with no source at all (llm_invalid_output) must be excluded, not counted as
    # "distinct" or dilute either generation's ratio.
    store.insert_candidate(2, None, None, None, "llm_invalid_output", run_id="run1")

    conn = store._conn
    result = intra_generation_source_distinctness(conn, "run1")
    assert result == pytest.approx(((2 / 3) + (2 / 2)) / 2)
    assert intra_generation_source_distinctness(conn, "no-such-run") is None


def test_intra_generation_source_distinctness_normalizes_whitespace_like_hash_source(
    store, db_path
):
    """`evolution/loop.py::_hash_source` strips the whole module before hashing -- leading/
    trailing-whitespace-only differences must not count as "distinct" here either, matching that
    dedup notion (see the function's own docstring)."""
    store.insert_run("run1", "2026-01-01T00:00:00", 1, 2, "claude-sonnet-5", "smoke", 1)
    store.insert_candidate(1, None, "idea", "code_x", "stage3", run_id="run1")
    store.insert_candidate(1, None, "idea", "  code_x  \n", "stage3", run_id="run1")

    conn = store._conn
    assert intra_generation_source_distinctness(conn, "run1") == pytest.approx(0.5)  # 1/2 distinct


def test_intra_generation_signature_distinctness_restricted_to_stage3_scored(store, db_path):
    store.insert_run("run1", "2026-01-01T00:00:00", 1, 3, "claude-sonnet-5", "smoke", 1)
    _make_stage3_passing_candidate(store, "run1", 1, 0.1, "sig-a", source="a")
    _make_stage3_passing_candidate(store, "run1", 1, 0.2, "sig-a", source="b")  # same signature
    _make_stage3_passing_candidate(store, "run1", 1, 0.3, "sig-b", source="c")
    # Never reached stage3 -- no signature at all, must be excluded.
    store.insert_candidate(1, None, "idea", "d", "rejected_at_stage2", run_id="run1")

    conn = store._conn
    # 3 stage3-scored candidates, 2 distinct signatures -> 2/3.
    assert intra_generation_signature_distinctness(conn, "run1") == pytest.approx(2 / 3)
    assert intra_generation_signature_distinctness(conn, "no-such-run") is None


def test_signature_distinctness_never_exceeds_source_distinctness_for_same_population(
    store, db_path
):
    """Deterministic evaluation means identical source always yields identical signature, so
    signature-distinctness (a coarser equivalence) can never exceed source-distinctness for the
    same set of candidates -- see both functions' docstrings."""
    store.insert_run("run1", "2026-01-01T00:00:00", 1, 3, "claude-sonnet-5", "smoke", 1)
    # Two DIFFERENT sources that happen to share one behavioral signature.
    _make_stage3_passing_candidate(store, "run1", 1, 0.1, "sig-shared", source="a")
    _make_stage3_passing_candidate(store, "run1", 1, 0.2, "sig-shared", source="b")
    _make_stage3_passing_candidate(store, "run1", 1, 0.3, "sig-other", source="c")

    conn = store._conn
    source_score = intra_generation_source_distinctness(conn, "run1")
    signature_score = intra_generation_signature_distinctness(conn, "run1")
    assert source_score == pytest.approx(1.0)  # all 3 sources distinct
    assert signature_score == pytest.approx(2 / 3)  # only 2 distinct signatures
    assert signature_score <= source_score


# --- _quality_gap_summary: /code-review medium finding #5 on PR #110 ----------------------------


def test_quality_gap_summary_filters_by_default_overlap_threshold_and_seed(store):
    """[Finding 5, MEDIUM] Regression: the aggregate over-threshold count used to be a bare
    DB-wide COUNT, mixing rows from any `--overlap-threshold`/`--seed` sweep indistinguishably. An
    exploratory sweep run with a wider overlap threshold (or a different injection seed) must NOT
    be counted toward `n_stars_over_threshold` -- only rows matching the default threshold AND the
    default seed should."""
    from meridia.data.quality_gaps import (
        DEFAULT_OVERLAP_THRESHOLD_TRANSIT_DURATIONS,
        DEFAULT_SWEEP_SEED,
    )
    from meridia.evolution.run_health import _quality_gap_summary

    common = dict(
        bitmask=65535,
        n_cadences_total=100,
        n_cadences_excluded=10,
        n_gap_intervals=1,
        total_gap_days=1.0,
        preprocessing_version="1.0.0",
        cache_dir="c",
        local_path="p",
        n_transits_observed=2,
        n_transits_overlapping_gap=2,
        fraction_transits_affected=1.0,
        rp_rs=0.025,
        duration_days=0.1,
    )
    # Default threshold, default seed, over the aggregate cutoff -- must count.
    store.insert_quality_gap_check(
        tic_id="TIC1",
        resolved_sector=1,
        seed=DEFAULT_SWEEP_SEED,
        case_label="weak",
        overlap_threshold_transit_durations=DEFAULT_OVERLAP_THRESHOLD_TRANSIT_DURATIONS,
        **common,
    )
    # Exploratory sweep: non-default overlap threshold, also over the cutoff -- must NOT count.
    store.insert_quality_gap_check(
        tic_id="TIC2",
        resolved_sector=1,
        seed=DEFAULT_SWEEP_SEED,
        case_label="weak",
        overlap_threshold_transit_durations=10.0,
        **common,
    )
    # Different seed, also over the cutoff -- must NOT count either.
    store.insert_quality_gap_check(
        tic_id="TIC3",
        resolved_sector=1,
        seed=999,
        case_label="weak",
        overlap_threshold_transit_durations=DEFAULT_OVERLAP_THRESHOLD_TRANSIT_DURATIONS,
        **common,
    )

    summary = _quality_gap_summary(store._conn)
    assert summary is not None
    assert summary["n_stars"] == 3  # unfiltered "has this diagnostic ever run" count
    # FIXED: only TIC1 (default threshold + default seed) counts. The OLD unfiltered query would
    # have returned 3 here, mixing in the exploratory-threshold and different-seed rows.
    assert summary["n_stars_over_threshold"] == 1
    assert (
        summary["over_threshold_overlap_threshold"] == DEFAULT_OVERLAP_THRESHOLD_TRANSIT_DURATIONS
    )
    assert summary["over_threshold_seed"] == DEFAULT_SWEEP_SEED

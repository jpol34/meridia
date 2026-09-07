from __future__ import annotations

import pytest

from meridia.dashboard import queries
from meridia.evolution.store import EvolutionStore


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "evolve.db"
    store = EvolutionStore(path)
    store.init_schema()

    store.insert_run("run1", "2026-01-01T00:00:00", 2, 2, "claude-sonnet-5", "smoke", 42)

    # Generation 0: baseline champion, with raw rows for CI/pAUC computation.
    baseline_rows = [
        {
            "tic_id": f"v{i}",
            "seed": 1,
            "case": "weak",
            "true_period_days": 3.0,
            "status": "not_recovered",
            "top_score": None,
        }
        for i in range(4)
    ] + [
        {
            "tic_id": f"v{i}",
            "seed": 1,
            "case": "control",
            "true_period_days": None,
            "top_score": 1.0 if i < 2 else None,
        }
        for i in range(4)
    ]
    store.insert_generation("run1", 0, None, 0.0, 0.5, False, 0, baseline_rows)

    # Candidate 1: promoted champion of generation 1, with a better score and better pAUC.
    candidate_id = store.insert_candidate(
        1, None, "try a different window", "print('hi')", "stage3", run_id="run1"
    )
    store.insert_metrics(
        candidate_id,
        "stage2",
        {"case": "weak"},
        0.6,
        12.0,
        9,
    )
    stage3_raw_rows = [
        {
            "tic_id": "v0",
            "seed": 1,
            "case": "weak",
            "true_period_days": 3.0,
            "status": "exact",
            "top_score": 5.0,
        },
        {"tic_id": "v1", "seed": 1, "case": "control", "true_period_days": None, "top_score": None},
        {"tic_id": "v2", "seed": 1, "case": "control", "true_period_days": None, "top_score": 6.0},
    ]
    store.insert_metrics(
        candidate_id,
        "stage3",
        {"case": "weak"},
        0.75,
        8.0,
        8,
        stage3_raw_rows=stage3_raw_rows,
    )
    store.insert_llm_call(candidate_id, 1, "claude-sonnet-5", 1000, 2000, 0.12, "run1")

    gen1_rows = [
        {
            "tic_id": f"v{i}",
            "seed": 1,
            "case": "weak",
            "true_period_days": 3.0,
            "status": "exact",
            "top_score": 5.0,
        }
        for i in range(4)
    ] + [
        {
            "tic_id": f"v{i}",
            "seed": 1,
            "case": "control",
            "true_period_days": None,
            "top_score": None,
        }
        for i in range(4)
    ]
    store.insert_generation("run1", 1, candidate_id, 0.75, 0.0, True, 1, gen1_rows)
    store.insert_promotion_attempt(
        "run1", 1, candidate_id, None, 0.75, 0.0, 0.75, 0.0179, True, True, 0.01, 8, True
    )

    # Candidate 2: a second candidate that was rejected, child of candidate 1.
    rejected_id = store.insert_candidate(
        2, candidate_id, "another idea", "print('bye')", "rejected_at_stage2", run_id="run1"
    )
    store.insert_metrics(rejected_id, "stage2", {"case": "weak"}, 0.3, 5.0, 9, error="too slow")

    store.finish_run("run1", "2026-01-01T01:00:00", 1, 0.12, 1, "generations_exhausted", 0.75)
    store.close()
    return path


def test_load_run_summary(db_path):
    summary = queries.load_run_summary(db_path)
    assert summary["run_id"] == "run1"
    assert summary["total_cost_usd"] == pytest.approx(0.12)
    assert summary["stop_reason"] == "generations_exhausted"


def test_load_run_summary_none_when_no_runs(tmp_path):
    empty_db = tmp_path / "empty.db"
    store = EvolutionStore(empty_db)
    store.init_schema()
    store.close()
    assert queries.load_run_summary(empty_db) is None


def test_load_generation_history_forward_fills_champion_raw_rows_and_computes_ci(db_path):
    df = queries.load_generation_history(db_path)
    assert list(df["generation"]) == [0, 1]

    gen0 = df[df["generation"] == 0].iloc[0]
    assert gen0["champion_pauc"] == pytest.approx(0.5)
    assert bool(gen0["promoted"]) is False
    # Baseline champion_candidate_id is None -- fully determined recall (all not_recovered) -> CI collapses to a point.
    assert gen0["ci_lower"] == pytest.approx(0.0)
    assert gen0["ci_upper"] == pytest.approx(0.0)

    gen1 = df[df["generation"] == 1].iloc[0]
    assert bool(gen1["promoted"]) is True
    assert gen1["champion_pauc"] == pytest.approx(0.0)
    assert gen1["ci_lower"] == pytest.approx(1.0)
    assert gen1["ci_upper"] == pytest.approx(1.0)


def test_load_candidates_includes_latest_stage_and_runtime(db_path):
    df = queries.load_candidates(db_path)
    assert len(df) == 2
    row = df[df["id"] == 1].iloc[0]
    assert row["last_stage"] == "stage3"
    assert row["last_recall_score"] == pytest.approx(0.75)
    assert row["total_runtime_seconds"] == pytest.approx(20.0)  # 12.0 (stage2) + 8.0 (stage3)


def test_load_candidate_detail_includes_pauc_from_stage3_raw_rows(db_path):
    detail = queries.load_candidate_detail(db_path, 1)
    assert detail["hypothesis"] == "try a different window"
    assert detail["status"] == "stage3"
    assert detail["total_cost_usd"] == pytest.approx(0.12)
    stage3_metric = next(m for m in detail["metrics"] if m["stage"] == "stage3")
    # fitness_q is unset on this fixture's insert_metrics call, so the default q=0.10 applies.
    # negatives=[-inf, 6.0], positives=[5.0] (the one recovered weak row) -- with only 2 controls,
    # the achievable FPR grid is {0, 0.5, 1.0}, coarser than q=0.10, so the interpolated TPR at
    # FPR=0.10 is 0 and pAUC(0.10) = 0.0 (see test_fitness.py for partial_auc's own unit tests).
    assert stage3_metric["pauc"] == pytest.approx(0.0)


def test_load_candidate_detail_none_for_unknown_id(db_path):
    assert queries.load_candidate_detail(db_path, 999) is None


def test_load_lineage_edges_carries_parent_relationship(db_path):
    df = queries.load_lineage_edges(db_path)
    assert len(df) == 2
    child = df[df["id"] == 2].iloc[0]
    assert child["parent_id"] == 1
    assert child["status"] == "rejected_at_stage2"


def test_load_promotion_attempts(db_path):
    df = queries.load_promotion_attempts(db_path)
    assert len(df) == 1
    assert bool(df.iloc[0]["promoted"]) is True
    assert bool(df.iloc[0]["significant"]) is True


def test_load_running_generation_best_includes_score_rejected_candidate(db_path):
    """Regression: `db_path`'s fixture candidate 2 is `rejected_at_stage2` with a real
    recall_score of 0.3 (score-rejected, never reached a promotion attempt) -- a status filter
    that only matched a full stage3 pass used to silently exclude it. See
    load_running_generation_best's docstring for the full explanation."""
    result = queries.load_running_generation_best(db_path, "run1", 2)
    assert result is not None
    candidate_id, recall = result
    assert recall == pytest.approx(0.3)


def test_load_running_generation_best_none_for_generation_with_no_metrics(db_path):
    assert queries.load_running_generation_best(db_path, "run1", 99) is None


def test_load_running_generation_best_ignores_none_score_terminal_marker_row(tmp_path):
    """A candidate that scores normally at stage2 then crashes at stage3 gets a second, None-score
    "terminal marker" candidate_metrics row inserted after its real one (evolution/loop.py's
    per-candidate finalization). MAX() must still surface the real stage2 score, not the later
    None -- a naive "latest row by id" read would have picked up the marker instead."""
    db_path = tmp_path / "evolve.db"
    store = EvolutionStore(db_path)
    store.init_schema()
    store.insert_run("run1", "2026-01-01T00:00:00", 1, 1, "claude-sonnet-5", "smoke", 42)
    candidate_id = store.insert_candidate(
        1, None, "idea", "code", "rejected_at_stage3", run_id="run1"
    )
    store.insert_metrics(candidate_id, "stage2", {"case": "weak"}, 0.55, 5.0, 9)
    store.insert_metrics(candidate_id, "stage3", None, None, 1.0, 0, error="crashed")
    store.close()

    result = queries.load_running_generation_best(db_path, "run1", 1)
    assert result is not None
    assert result[0] == candidate_id
    assert result[1] == pytest.approx(0.55)


def test_load_best_finished_candidate_by_generation(db_path):
    best = queries.load_best_finished_candidate_by_generation(db_path, "run1")
    # Generation 1's candidate has both a stage2 (0.6) and stage3 (0.75) score -- MAX picks 0.75.
    assert best[1][1] == pytest.approx(0.75)
    # Generation 2's candidate was score-rejected at stage2 (0.3) with no promotion attempt.
    assert best[2][1] == pytest.approx(0.3)


def test_load_candidates_scoped_to_latest_run_not_mixed_with_earlier_runs(db_path):
    store = EvolutionStore(db_path)
    store.insert_run("run2", "2026-01-02T00:00:00", 1, 1, "claude-sonnet-5", "smoke", 43)
    store.insert_candidate(0, None, "run2 hypothesis", "print('run2')", "pending", run_id="run2")
    store.close()

    latest = queries.load_candidates(db_path)
    assert len(latest) == 1
    assert latest.iloc[0]["hypothesis"] == "run2 hypothesis"

    run1_only = queries.load_candidates(db_path, run_id="run1")
    assert len(run1_only) == 2


def test_load_lineage_edges_scoped_to_latest_run_not_mixed_with_earlier_runs(db_path):
    store = EvolutionStore(db_path)
    store.insert_run("run2", "2026-01-02T00:00:00", 1, 1, "claude-sonnet-5", "smoke", 43)
    store.insert_candidate(0, None, "run2 hypothesis", "print('run2')", "pending", run_id="run2")
    store.close()

    latest = queries.load_lineage_edges(db_path)
    assert len(latest) == 1

    run1_only = queries.load_lineage_edges(db_path, run_id="run1")
    assert len(run1_only) == 2


def test_load_candidates_empty_run_keeps_expected_columns(tmp_path):
    empty_db = tmp_path / "empty_run.db"
    store = EvolutionStore(empty_db)
    store.init_schema()
    store.insert_run("run2", "2026-01-02T00:00:00", 3, 3, "claude-sonnet-5", "smoke", 42)
    store.close()

    df = queries.load_candidates(empty_db)
    assert list(df.columns) == [
        "id",
        "generation",
        "parent_id",
        "hypothesis",
        "status",
        "created_at",
        "last_stage",
        "last_recall_score",
        "total_runtime_seconds",
    ]
    assert df.empty
    # The bug this guards against: filtering an empty DataFrame missing this column crashes
    # with a KeyError, exactly what 7_Light_Curve_Inspector.py does at page-load time.
    assert df[df["last_stage"].notna()].empty


def test_load_lineage_edges_empty_run_keeps_expected_columns(tmp_path):
    empty_db = tmp_path / "empty_run.db"
    store = EvolutionStore(empty_db)
    store.init_schema()
    store.insert_run("run2", "2026-01-02T00:00:00", 3, 3, "claude-sonnet-5", "smoke", 42)
    store.close()

    df = queries.load_lineage_edges(empty_db)
    assert list(df.columns) == ["id", "parent_id", "generation", "status"]
    assert df.empty


def test_load_promotion_attempts_empty_run_keeps_expected_columns(tmp_path):
    empty_db = tmp_path / "empty_run.db"
    store = EvolutionStore(empty_db)
    store.init_schema()
    store.insert_run("run2", "2026-01-02T00:00:00", 3, 3, "claude-sonnet-5", "smoke", 42)
    store.close()

    df = queries.load_promotion_attempts(empty_db)
    assert "promoted" in df.columns
    assert df.empty


def test_load_overview_metrics_computes_relative_improvement_and_pauc_comparison(db_path, tmp_path):
    metrics = queries.load_overview_metrics(db_path, tmp_path)
    assert metrics["baseline_score"] == pytest.approx(0.0)
    assert metrics["champion_score"] == pytest.approx(0.75)
    assert metrics["baseline_pauc"] == pytest.approx(0.5)
    assert metrics["champion_pauc"] == pytest.approx(0.0)
    assert metrics["experiment_count"] == 2
    assert metrics["cumulative_llm_spend_usd"] == pytest.approx(0.12)
    assert metrics["cumulative_detector_runtime_seconds"] == pytest.approx(25.0)  # 20.0 + 5.0


def test_load_archive_and_members(tmp_path):
    db = tmp_path / "archive.db"
    store = EvolutionStore(db)
    store.init_schema()
    store.insert_run("run3", "2026-08-22T00:00:00", 1, 1, "m", "smoke", 42)
    cid = store.insert_candidate(1, None, "an idea", "code", "stage3", run_id="run3")
    store.insert_metrics(cid, "stage3", None, 0.5, 1.0, 8, stage3_raw_rows=[])
    store.update_stage3_fitness(cid, 0.4, 0.1, 3.0, "ab" * 8)
    store.insert_archive_entry(
        "scope-x", "ab" * 8, cid, 0.4, 0.1, 3.0, 0.3, 0.5, 4, "active", 1, "run3"
    )
    store.insert_archive_entry(
        "scope-x", "cd" * 8, None, 0.1, 0.1, 2.0, 0.0, 0.2, 0, "baseline", 0, "run3"
    )
    store.close()

    archive = queries.load_archive(db)
    assert len(archive) == 2
    assert set(archive["status"]) == {"active", "baseline"}
    # Sorted best-first within scope.
    assert archive.iloc[0]["fitness"] == pytest.approx(0.4)
    assert archive.iloc[0]["hypothesis"] == "an idea"

    members = queries.load_archive_members(db, "ab" * 8)
    assert list(members["id"]) == [cid]


def test_load_archive_on_legacy_db_without_table(tmp_path):
    import sqlite3 as _sqlite3

    legacy = tmp_path / "legacy.db"
    conn = _sqlite3.connect(legacy)
    conn.execute("CREATE TABLE candidates (id INTEGER PRIMARY KEY)")
    conn.commit()
    conn.close()

    assert queries.load_archive(legacy).empty
    assert queries.load_archive_members(legacy, "ff").empty


def test_load_recent_evaluation_events_since_id_and_run_id_filtering(tmp_path):
    db = tmp_path / "events.db"
    store = EvolutionStore(db)
    store.init_schema()
    store.insert_run("run-a", "2026-08-22T00:00:00", 1, 1, "m", "smoke", 1)
    store.insert_run("run-b", "2026-08-22T01:00:00", 1, 1, "m", "smoke", 2)
    cid = store.insert_candidate(1, None, "idea", "code", "stage3", run_id="run-a")
    # A distinct candidate_id for run-b -- a real candidate always belongs to exactly one run
    # (candidates.run_id), and evaluation_events' (candidate_id, stage, tic_id, case_label, seed)
    # dedup key (see store.py) is only unique WITHIN one candidate, so reusing `cid` across two
    # "runs" here would collide on an identical (tic_id, case, seed) key and silently drop the
    # second insert.
    cid_b = store.insert_candidate(1, None, "idea", "code", "stage3", run_id="run-b")

    store.insert_evaluation_event("run-a", 1, cid, "v0", "weak", 1, "stage3", "exact", 0.9, 1.0)
    store.insert_evaluation_event(
        "run-a", 1, cid, "v1", "weak", 1, "stage3", "not_recovered", 0.1, 1.0
    )
    store.insert_evaluation_event("run-b", 1, cid_b, "v0", "weak", 1, "stage3", "exact", 0.9, 1.0)
    store.close()

    # Defaults to the most recently STARTED run -- run-b started later.
    df_default = queries.load_recent_evaluation_events(db)
    assert list(df_default["run_id"].unique()) == ["run-b"]

    df_run_a = queries.load_recent_evaluation_events(db, run_id="run-a")
    assert len(df_run_a) == 2
    first_id = int(df_run_a.iloc[0]["id"])

    df_since = queries.load_recent_evaluation_events(db, run_id="run-a", since_id=first_id)
    assert len(df_since) == 1
    assert df_since.iloc[0]["tic_id"] == "v1"


def test_load_recent_evaluation_events_empty_when_no_runs(tmp_path):
    empty_db = tmp_path / "empty.db"
    store = EvolutionStore(empty_db)
    store.init_schema()
    store.close()
    assert queries.load_recent_evaluation_events(empty_db).empty


def test_load_in_flight_candidates_returns_only_pending(db_path):
    store = EvolutionStore(db_path)
    pending_id = store.insert_candidate(
        2, 1, "a candidate mid-funnel", "print('running')", "pending", run_id="run1"
    )
    store.close()

    df = queries.load_in_flight_candidates(db_path)
    assert list(df["id"]) == [pending_id]
    assert list(df.columns) == ["id", "generation", "parent_id", "hypothesis", "created_at"]


def test_load_in_flight_candidates_empty_when_none_pending(db_path):
    df = queries.load_in_flight_candidates(db_path)
    assert df.empty
    assert list(df.columns) == ["id", "generation", "parent_id", "hypothesis", "created_at"]


def test_load_in_flight_candidates_empty_when_no_runs(tmp_path):
    empty_db = tmp_path / "empty.db"
    store = EvolutionStore(empty_db)
    store.init_schema()
    store.close()
    assert queries.load_in_flight_candidates(empty_db).empty

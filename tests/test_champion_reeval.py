"""Tests for evolution/champion_reeval.py (Phase 2.4 / B4b: optimizer's-curse re-evaluation)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

import meridia.evolution.champion_reeval as champion_reeval_module
from meridia.data.dataset_manifest import DatasetManifest, DatasetStarEntry
from meridia.data.splits import SplitName, SplitRatios
from meridia.evolution.champion_reeval import reevaluate_champion
from meridia.evolution.funnel import CandidateFunnelResult, FunnelConfig
from meridia.evolution.statistics import paired_bootstrap_delta
from meridia.evolution.store import EvolutionStore


def _manifest() -> DatasetManifest:
    entries = [
        DatasetStarEntry(
            tic_id="v0", sector=1, resolved_sector=1, split=SplitName.VALIDATION, status="ok"
        ),
        DatasetStarEntry(
            tic_id="v1", sector=1, resolved_sector=1, split=SplitName.VALIDATION, status="ok"
        ),
    ]
    return DatasetManifest(
        dataset_name="test",
        config_path="c.yaml",
        seed=1,
        split_ratios=SplitRatios(),
        created_at=datetime.now(UTC),
        entries=entries,
    )


def _rows_for_seed(score: float, seed: int) -> list[dict]:
    """Deterministic stage3-shaped rows for a given ambient `seed`, mirroring
    tests/test_evolution_loop.py::_passing_funnel_result_for_seed's convention (injection
    realizations `seed`/`seed+1000`, control realizations `seed + 500_000*i`) so two calls with
    DIFFERENT seeds land on genuinely disjoint (tic_id, seed, case) universes, exactly the
    scenario B4b's item-universe mismatch concerns."""
    n_rec = round(score * 8)
    items = [
        (tic, sd, case)
        for sd in (seed, seed + 1000)
        for case in ("weak", "moderate")
        for tic in ("v0", "v1")
    ]
    rows = [
        {
            "tic_id": tic,
            "seed": sd,
            "case": case,
            "status": "exact" if i < n_rec else "not_recovered",
            "true_period_days": 3.5,
            "top_score": 50.0 if i < n_rec else 3.0,
        }
        for i, (tic, sd, case) in enumerate(items)
    ] + [
        {
            "tic_id": tic,
            "seed": seed + 500_000 * i,
            "case": "control",
            "status": None,
            "top_score": 1.0 + 0.1 * i,
        }
        for tic in ("v0", "v1")
        for i in range(8)
    ]
    return rows


def _fake_funnel_result(score: float, seed: int) -> CandidateFunnelResult:
    rows = _rows_for_seed(score, seed)
    return CandidateFunnelResult(
        stage_reached="stage3",
        passed=True,
        recall_by_case={
            "stage3": [{"case": "weak", "n": 2, "recall": score, "exact_recall": score}]
        },
        recall_score=score,
        error=None,
        runtime_exceeded=False,
        static_violations=[],
        stage3_raw_rows=rows,
    )


@pytest.fixture
def store(tmp_path):
    s = EvolutionStore(tmp_path / "evolve.db")
    s.init_schema()
    yield s
    s.close()


def test_reevaluate_champion_persists_debiased_score_on_archive_row(store, tmp_path, monkeypatch):
    archive_id = store.insert_archive_entry(
        "mh:fh:1", "sig-champ", 1, 0.8, 0.1, None, None, None, 100, "active", 1, "run-1"
    )

    def _fake_run_funnel(*args, **kwargs):
        # signature: (candidate_source, manifest, cache_dir, seed, funnel_config, ...)
        seed = args[3]
        return _fake_funnel_result(0.5, seed)

    monkeypatch.setattr(champion_reeval_module, "run_funnel", _fake_run_funnel)

    result = reevaluate_champion(
        store,
        archive_id,
        "def detect(): pass",
        _manifest(),
        tmp_path / "cache",
        fresh_seed=99,
        funnel_config=FunnelConfig(),
        q=0.1,
        run_id="run-1",
        generation=3,
        star_cache=None,
        max_candidate_runtime_seconds=60.0,
        max_concurrent_evaluations=1,
    )

    assert result.outcome == "reevaluated"
    assert result.fitness is not None
    assert result.candidate_id is not None

    fresh = store.get_active_archive("mh:fh:1")[0]
    assert fresh["reeval_fitness"] == pytest.approx(result.fitness)
    assert fresh["reeval_candidate_id"] == result.candidate_id
    # The de-biased re-eval must NEVER silently override the promotion-time `fitness` field --
    # only the dedicated reeval_* columns change.
    assert fresh["fitness"] == pytest.approx(0.8)


def test_reevaluate_champion_gate_rejected_outcome(store, tmp_path, monkeypatch):
    archive_id = store.insert_archive_entry(
        "mh:fh:1", "sig-champ", 1, 0.8, 0.1, None, None, None, 100, "active", 1, "run-1"
    )

    def _fake_run_funnel(*args, **kwargs):
        return CandidateFunnelResult(
            stage_reached="stage2",
            passed=False,
            recall_by_case={},
            recall_score=None,
            error=None,
            runtime_exceeded=False,
            static_violations=[],
            stage3_raw_rows=None,
        )

    monkeypatch.setattr(champion_reeval_module, "run_funnel", _fake_run_funnel)

    result = reevaluate_champion(
        store,
        archive_id,
        "def detect(): pass",
        _manifest(),
        tmp_path / "cache",
        fresh_seed=99,
        funnel_config=FunnelConfig(),
        q=0.1,
        run_id="run-1",
        generation=3,
        star_cache=None,
        max_candidate_runtime_seconds=60.0,
        max_concurrent_evaluations=1,
    )
    assert result.outcome == "gate_rejected"
    fresh = store.get_active_archive("mh:fh:1")[0]
    assert fresh["reeval_fitness"] is None


def test_reevaluate_champion_crash_reports_error_not_gate_rejected(store, tmp_path, monkeypatch):
    """funnel.py's stage1/stage2 crash and runtime-exceeded early-exit paths set `error` while
    ALSO leaving `stage3_raw_rows=None` (same shape as a benign gate-rejection) -- `error` must be
    checked first so a genuine sandbox crash/timeout on the fresh re-eval seed is reported as
    "error", not silently mislabeled as the benign "gate_rejected" outcome."""
    archive_id = store.insert_archive_entry(
        "mh:fh:1", "sig-champ", 1, 0.8, 0.1, None, None, None, 100, "active", 1, "run-1"
    )

    def _fake_run_funnel(*args, **kwargs):
        return CandidateFunnelResult(
            stage_reached="stage1",
            passed=False,
            recall_by_case={},
            recall_score=None,
            error="crashed on stage1: RuntimeError('boom')",
            runtime_exceeded=False,
            static_violations=[],
            stage3_raw_rows=None,
        )

    monkeypatch.setattr(champion_reeval_module, "run_funnel", _fake_run_funnel)

    result = reevaluate_champion(
        store,
        archive_id,
        "def detect(): pass",
        _manifest(),
        tmp_path / "cache",
        fresh_seed=99,
        funnel_config=FunnelConfig(),
        q=0.1,
        run_id="run-1",
        generation=3,
        star_cache=None,
        max_candidate_runtime_seconds=60.0,
        max_concurrent_evaluations=1,
    )
    assert result.outcome == "error"


def test_reeval_and_challenger_from_disjoint_seeds_pair_by_tic_id_with_no_spurious_delta(
    store, tmp_path, monkeypatch
):
    """The plan's required B4b test (sharpened, second review pass): score two BEHAVIORALLY
    IDENTICAL candidates -- same detection quality, same score -- under DISJOINT seed sets (the
    champion's fresh re-eval seed vs. a challenger's original promotion seed), and assert the
    resulting paired bootstrap CI covers 0. This must hold even though the two row sets share NO
    (tic_id, seed) pair in common -- pairing is by tic_id alone, and a systematic seed-driven
    difficulty confound would show up here as a CI that excludes 0 despite identical underlying
    detection quality."""
    archive_id = store.insert_archive_entry(
        "mh:fh:1", "sig-champ", 1, 0.6, 0.1, None, None, None, 100, "active", 1, "run-1"
    )

    def _fake_run_funnel(*args, **kwargs):
        seed = args[3]
        return _fake_funnel_result(0.6, seed)

    monkeypatch.setattr(champion_reeval_module, "run_funnel", _fake_run_funnel)

    reeval_result = reevaluate_champion(
        store,
        archive_id,
        "def detect(): pass",
        _manifest(),
        tmp_path / "cache",
        fresh_seed=7001,  # disjoint from the challenger's seed below
        funnel_config=FunnelConfig(),
        q=0.1,
        run_id="run-1",
        generation=3,
        star_cache=None,
        max_candidate_runtime_seconds=60.0,
        max_concurrent_evaluations=1,
    )
    assert reeval_result.outcome == "reevaluated"

    # A behaviorally identical "challenger" scored under a completely different seed set.
    challenger_rows = _rows_for_seed(0.6, seed=1)
    assert {r["seed"] for r in reeval_result.stage3_raw_rows} != {
        r["seed"] for r in challenger_rows
    }
    assert {(r["tic_id"], r["seed"]) for r in reeval_result.stage3_raw_rows}.isdisjoint(
        {(r["tic_id"], r["seed"]) for r in challenger_rows}
    )

    bootstrap = paired_bootstrap_delta(
        reeval_result.stage3_raw_rows, challenger_rows, q=0.1, seed=0, n_resamples=2000
    )
    assert bootstrap is not None
    # Pairing is by tic_id only -- both row sets share tic_ids v0/v1, so pairing succeeds despite
    # the disjoint seeds.
    assert bootstrap.n_stars == 2
    assert bootstrap.delta_observed == pytest.approx(0.0)
    assert bootstrap.ci_lower <= 0.0 <= bootstrap.ci_upper

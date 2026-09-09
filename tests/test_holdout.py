"""Tests for evaluation/holdout.py -- the docs/ENDPOINT.md preregistered confirmatory analysis.
Primary comparator is real TLS as of the 2026-09-09 amendment; BLS is secondary, disclosed
context.

Scope: the deterministic orchestration/decision logic (entrant selection, primary decision rule,
battery-size override, no-archive-side-effects, secondary labeling, item-parity guard).
`evaluate_entrant_on_holdout`/`evaluate_reference_tls_on_holdout`/`evaluate_bls_on_holdout`
themselves delegate to already-covered primitives (_run_stage: tests/test_funnel.py;
stage3_rows_for_trusted_detector: exercised in production via run_reference_benchmark) -- the
orchestration tests below monkeypatch those three functions directly rather than re-faking the
whole sandbox/download stack, so they isolate exactly the logic this module owns."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from meridia.data.dataset_manifest import DatasetManifest, DatasetStarEntry
from meridia.data.splits import SplitName, SplitRatios
from meridia.evaluation import holdout as holdout_module
from meridia.evaluation.holdout import (
    HOLDOUT_CONTROL_REALIZATIONS,
    HOLDOUT_INJECTION_SEEDS,
    holdout_funnel_config,
    primary_decision,
    run_holdout_evaluation,
    select_entrant,
)
from meridia.evolution.archive import SelectionConfig
from meridia.evolution.funnel import FunnelConfig
from meridia.evolution.statistics import PairedBootstrapResult
from meridia.evolution.store import EvolutionStore


def _bootstrap(ci_lower: float, ci_upper: float) -> PairedBootstrapResult:
    return PairedBootstrapResult(
        delta_observed=(ci_lower + ci_upper) / 2,
        p_value=0.5,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        n_stars=31,
        n_resamples=4000,
        n_discordant=100,
    )


# --------------------------------------------------------------------- primary_decision


def test_primary_decision_beats_when_ci_entirely_above_zero():
    assert primary_decision(_bootstrap(0.01, 0.20)) == "beats TLS"


def test_primary_decision_rivals_when_ci_straddles_zero():
    assert primary_decision(_bootstrap(-0.05, 0.10)) == "rivals TLS"


def test_primary_decision_rivals_when_ci_touches_zero_from_above():
    assert primary_decision(_bootstrap(0.0, 0.10)) == "rivals TLS"


def test_primary_decision_did_not_rival_when_ci_entirely_below_zero():
    assert primary_decision(_bootstrap(-0.20, -0.01)) == "did not rival TLS"


def test_primary_decision_none_bootstrap_is_did_not_rival():
    assert primary_decision(None) == "did not rival TLS"


# --------------------------------------------------------------------- holdout_funnel_config


def test_holdout_funnel_config_overrides_seeds_and_controls_regardless_of_base():
    base = FunnelConfig(stage3_injection_seeds=2, stage3_control_seeds=8)
    overridden = holdout_funnel_config(base)
    assert overridden.stage3_injection_seeds == HOLDOUT_INJECTION_SEEDS == 8
    assert overridden.stage3_control_seeds == HOLDOUT_CONTROL_REALIZATIONS == 16


def test_holdout_funnel_config_preserves_other_dials():
    base = FunnelConfig(stage1_n_dev_stars=7, max_crash_fraction=0.25)
    overridden = holdout_funnel_config(base)
    assert overridden.stage1_n_dev_stars == 7
    assert overridden.max_crash_fraction == 0.25


# --------------------------------------------------------------------- select_entrant


@pytest.fixture
def store(tmp_path):
    s = EvolutionStore(tmp_path / "evolve.db")
    s.init_schema()
    yield s
    s.close()


def _insert_candidate(store, source_code="DETECTOR = None", hypothesis="h"):
    return store.insert_candidate(
        generation=1, parent_id=None, hypothesis=hypothesis, source_code=source_code, status="ok"
    )


def test_select_entrant_returns_none_for_empty_scope(store):
    assert select_entrant(store, "mh1:fh1", SelectionConfig(), seed=42) is None


def test_select_entrant_is_baseline_when_best_cluster_is_baseline(store):
    store.insert_archive_entry(
        "mh1:fh1", "sig-baseline", None, 0.199, 0.10, 0.5, 0.4, 0.3, 0, "baseline", 0, "run1"
    )
    entrant = select_entrant(store, "mh1:fh1", SelectionConfig(), seed=42)
    assert entrant is not None
    assert entrant.is_baseline is True
    assert entrant.candidate_id is None


def test_select_entrant_excludes_reference_and_picks_highest_fitness(store):
    """Structurally unaffected by the BLS/TLS primary swap -- excludes by archive `status`, not
    by detector name (archive.py's sampleable()/best() filter on ACTIVE_STATUS/BASELINE_STATUS
    only). The 'reference' row here stands in for either tls_like or tls_reference."""
    store.insert_archive_entry(
        "mh1:fh1", "sig-baseline", None, 0.199, 0.10, 0.5, 0.4, 0.3, 0, "baseline", 0, "run1"
    )
    low_id = _insert_candidate(store, source_code="DETECTOR = 'low'")
    store.insert_archive_entry(
        "mh1:fh1", "sig-low", low_id, 0.30, 0.10, 0.5, 0.4, 0.3, 50, "active", 1, "run1"
    )
    high_id = _insert_candidate(store, source_code="DETECTOR = 'high'")
    store.insert_archive_entry(
        "mh1:fh1", "sig-high", high_id, 0.60, 0.10, 0.5, 0.4, 0.3, 60, "active", 1, "run1"
    )
    ref_id = _insert_candidate(store, source_code="DETECTOR = 'ref'")
    store.insert_archive_entry(
        "mh1:fh1", "sig-ref", ref_id, 0.99, 0.10, 0.5, 0.4, 0.3, 70, "reference", 0, "run1"
    )

    entrant = select_entrant(store, "mh1:fh1", SelectionConfig(), seed=42)

    assert entrant is not None
    assert entrant.is_baseline is False
    assert entrant.candidate_id == high_id
    assert entrant.source_code == "DETECTOR = 'high'"


def test_select_entrant_is_scoped_to_manifest_funnel_config_not_run_id(store):
    """Same scoping contract the rest of the archive uses -- an entry from a different scope_key
    must never leak in, regardless of run_id."""
    store.insert_archive_entry(
        "mh1:fh1", "sig-baseline", None, 0.199, 0.10, 0.5, 0.4, 0.3, 0, "baseline", 0, "run1"
    )
    other_id = _insert_candidate(store, source_code="DETECTOR = 'other-scope'")
    store.insert_archive_entry(
        "mh2:fh2", "sig-other", other_id, 0.90, 0.10, 0.5, 0.4, 0.3, 40, "active", 1, "run1"
    )

    entrant = select_entrant(store, "mh1:fh1", SelectionConfig(), seed=42)

    assert entrant is not None
    assert entrant.is_baseline is True  # only the baseline is visible in this scope


# --------------------------------------------------------------------- run_holdout_evaluation


def _manifest_with_holdout(n_holdout: int) -> DatasetManifest:
    entries = [
        DatasetStarEntry(
            tic_id=f"h{i}", sector=1, resolved_sector=1, split=SplitName.HOLDOUT, status="ok"
        )
        for i in range(n_holdout)
    ]
    return DatasetManifest(
        dataset_name="test",
        config_path="configs/test.yaml",
        seed=1,
        split_ratios=SplitRatios(),
        created_at=datetime.now(UTC),
        entries=entries,
    )


def test_run_holdout_evaluation_no_candidate_when_best_is_baseline(store, tmp_path):
    store.insert_archive_entry(
        "mh1:fh1", "sig-baseline", None, 0.199, 0.10, 0.5, 0.4, 0.3, 0, "baseline", 0, "run1"
    )
    manifest = _manifest_with_holdout(3)

    report = run_holdout_evaluation(
        store,
        "mh1:fh1",
        SelectionConfig(),
        manifest,
        tmp_path,
        seed=42,
        funnel_config=holdout_funnel_config(FunnelConfig()),
        max_candidate_runtime_seconds=300.0,
    )

    assert report.no_candidate is True
    assert report.decision == "no candidate to evaluate"
    assert report.bootstrap is None


def test_run_holdout_evaluation_primary_and_secondary_with_no_archive_side_effects(
    store, tmp_path, monkeypatch
):
    candidate_id = _insert_candidate(store, source_code="DETECTOR = 'entrant'")
    store.insert_archive_entry(
        "mh1:fh1", "sig-baseline", None, 0.199, 0.10, 0.5, 0.4, 0.3, 0, "baseline", 0, "run1"
    )
    store.insert_archive_entry(
        "mh1:fh1", "sig-entrant", candidate_id, 0.50, 0.10, 0.5, 0.4, 0.3, 40, "active", 1, "run1"
    )

    entrant_rows = [
        {"tic_id": "h0", "seed": 42, "case": "weak", "top_score": 5.0, "status": "recovered"},
        {"tic_id": "h0", "seed": 500042, "case": "control", "top_score": 1.0, "status": None},
    ]
    tls_rows = [
        {"tic_id": "h0", "seed": 42, "case": "weak", "top_score": 4.0, "status": "recovered"},
        {"tic_id": "h0", "seed": 500042, "case": "control", "top_score": 1.2, "status": None},
    ]
    bls_rows = [
        {"tic_id": "h0", "seed": 42, "case": "weak", "top_score": 3.0, "status": "not_recovered"},
        {"tic_id": "h0", "seed": 500042, "case": "control", "top_score": 1.5, "status": None},
    ]

    monkeypatch.setattr(holdout_module, "evaluate_entrant_on_holdout", lambda *a, **k: entrant_rows)
    monkeypatch.setattr(
        holdout_module, "evaluate_reference_tls_on_holdout", lambda *a, **k: tls_rows
    )
    monkeypatch.setattr(holdout_module, "evaluate_bls_on_holdout", lambda *a, **k: bls_rows)

    manifest = _manifest_with_holdout(1)
    archive_rows_before = store.get_active_archive("mh1:fh1")

    report = run_holdout_evaluation(
        store,
        "mh1:fh1",
        SelectionConfig(),
        manifest,
        tmp_path,
        seed=42,
        funnel_config=holdout_funnel_config(FunnelConfig()),
        max_candidate_runtime_seconds=300.0,
        include_secondary_bls=True,
    )

    assert report.no_candidate is False
    assert report.entrant.candidate_id == candidate_id
    assert report.q == 0.05
    assert report.decision in {"beats TLS", "rivals TLS", "did not rival TLS"}
    assert report.fitness_reference_tls is not None
    assert report.secondary is not None
    assert report.secondary.fitness_bls is not None

    # No archive mutation: this endpoint is read-only against the store.
    archive_rows_after = store.get_active_archive("mh1:fh1")
    assert archive_rows_after == archive_rows_before


def test_run_holdout_evaluation_secondary_included_by_default(store, tmp_path, monkeypatch):
    candidate_id = _insert_candidate(store, source_code="DETECTOR = 'entrant'")
    store.insert_archive_entry(
        "mh1:fh1", "sig-baseline", None, 0.199, 0.10, 0.5, 0.4, 0.3, 0, "baseline", 0, "run1"
    )
    store.insert_archive_entry(
        "mh1:fh1", "sig-entrant", candidate_id, 0.50, 0.10, 0.5, 0.4, 0.3, 40, "active", 1, "run1"
    )
    rows = [
        {"tic_id": "h0", "seed": 42, "case": "weak", "top_score": 5.0, "status": "recovered"},
        {"tic_id": "h0", "seed": 500042, "case": "control", "top_score": 1.0, "status": None},
    ]
    bls_rows = [
        {"tic_id": "h0", "seed": 42, "case": "weak", "top_score": 4.0, "status": "recovered"},
        {"tic_id": "h0", "seed": 500042, "case": "control", "top_score": 1.2, "status": None},
    ]

    monkeypatch.setattr(holdout_module, "evaluate_entrant_on_holdout", lambda *a, **k: rows)
    monkeypatch.setattr(holdout_module, "evaluate_reference_tls_on_holdout", lambda *a, **k: rows)
    monkeypatch.setattr(holdout_module, "evaluate_bls_on_holdout", lambda *a, **k: bls_rows)

    report = run_holdout_evaluation(
        store,
        "mh1:fh1",
        SelectionConfig(),
        _manifest_with_holdout(1),
        tmp_path,
        seed=42,
        funnel_config=holdout_funnel_config(FunnelConfig()),
        max_candidate_runtime_seconds=300.0,
    )

    assert report.secondary is not None
    assert report.secondary.fitness_bls is not None


def test_run_holdout_evaluation_secondary_omitted_when_excluded(store, tmp_path, monkeypatch):
    candidate_id = _insert_candidate(store, source_code="DETECTOR = 'entrant'")
    store.insert_archive_entry(
        "mh1:fh1", "sig-baseline", None, 0.199, 0.10, 0.5, 0.4, 0.3, 0, "baseline", 0, "run1"
    )
    store.insert_archive_entry(
        "mh1:fh1", "sig-entrant", candidate_id, 0.50, 0.10, 0.5, 0.4, 0.3, 40, "active", 1, "run1"
    )
    rows = [{"tic_id": "h0", "seed": 42, "case": "weak", "top_score": 5.0, "status": "recovered"}]

    monkeypatch.setattr(holdout_module, "evaluate_entrant_on_holdout", lambda *a, **k: rows)
    monkeypatch.setattr(holdout_module, "evaluate_reference_tls_on_holdout", lambda *a, **k: rows)

    def _fail_if_called(*a, **k):
        raise AssertionError("BLS secondary path must not run when include_secondary_bls=False")

    monkeypatch.setattr(holdout_module, "evaluate_bls_on_holdout", _fail_if_called)

    report = run_holdout_evaluation(
        store,
        "mh1:fh1",
        SelectionConfig(),
        _manifest_with_holdout(1),
        tmp_path,
        seed=42,
        funnel_config=holdout_funnel_config(FunnelConfig()),
        max_candidate_runtime_seconds=300.0,
        include_secondary_bls=False,
    )

    assert report.secondary is None


def test_run_holdout_evaluation_primary_pass_runs_even_when_secondary_excluded(
    store, tmp_path, monkeypatch
):
    """Guards against the two arms (primary=TLS, secondary=BLS) ever being silently transposed
    again: with the secondary excluded, the PRIMARY (TLS) evaluation must still have run and
    produced a real decision -- if someone accidentally wired BLS into the primary slot and TLS
    into the secondary slot, this test fails because report.decision would be undefined."""
    candidate_id = _insert_candidate(store, source_code="DETECTOR = 'entrant'")
    store.insert_archive_entry(
        "mh1:fh1", "sig-baseline", None, 0.199, 0.10, 0.5, 0.4, 0.3, 0, "baseline", 0, "run1"
    )
    store.insert_archive_entry(
        "mh1:fh1", "sig-entrant", candidate_id, 0.50, 0.10, 0.5, 0.4, 0.3, 40, "active", 1, "run1"
    )
    entrant_rows = [
        {"tic_id": "h0", "seed": 42, "case": "weak", "top_score": 5.0, "status": "recovered"},
        {"tic_id": "h0", "seed": 500042, "case": "control", "top_score": 1.0, "status": None},
    ]
    tls_rows = [
        {"tic_id": "h0", "seed": 42, "case": "weak", "top_score": 2.0, "status": "not_recovered"},
        {"tic_id": "h0", "seed": 500042, "case": "control", "top_score": 1.8, "status": None},
    ]

    monkeypatch.setattr(holdout_module, "evaluate_entrant_on_holdout", lambda *a, **k: entrant_rows)
    monkeypatch.setattr(
        holdout_module, "evaluate_reference_tls_on_holdout", lambda *a, **k: tls_rows
    )

    def _fail_if_called(*a, **k):
        raise AssertionError("secondary must not run when include_secondary_bls=False")

    monkeypatch.setattr(holdout_module, "evaluate_bls_on_holdout", _fail_if_called)

    report = run_holdout_evaluation(
        store,
        "mh1:fh1",
        SelectionConfig(),
        _manifest_with_holdout(1),
        tmp_path,
        seed=42,
        funnel_config=holdout_funnel_config(FunnelConfig()),
        max_candidate_runtime_seconds=300.0,
        include_secondary_bls=False,
    )

    assert report.no_candidate is False
    assert report.fitness_reference_tls is not None
    assert report.decision in {"beats TLS", "rivals TLS", "did not rival TLS"}
    assert report.secondary is None


# --------------------------------------------------------------------- item-parity guard


def test_run_holdout_evaluation_raises_on_primary_item_mismatch(store, tmp_path, monkeypatch):
    """Adversarial-review finding: the injected/per-seed evaluation path silently drops a star
    that raises/no-fits rather than failing the whole pass, so TLS and the entrant could
    otherwise get scored over two different item sets with nobody noticing. This must raise
    loudly instead."""
    candidate_id = _insert_candidate(store, source_code="DETECTOR = 'entrant'")
    store.insert_archive_entry(
        "mh1:fh1", "sig-baseline", None, 0.199, 0.10, 0.5, 0.4, 0.3, 0, "baseline", 0, "run1"
    )
    store.insert_archive_entry(
        "mh1:fh1", "sig-entrant", candidate_id, 0.50, 0.10, 0.5, 0.4, 0.3, 40, "active", 1, "run1"
    )
    entrant_rows = [
        {"tic_id": "h0", "seed": 42, "case": "weak", "top_score": 5.0, "status": "recovered"},
        {"tic_id": "h1", "seed": 42, "case": "weak", "top_score": 5.0, "status": "recovered"},
    ]
    # TLS silently missing h1's row -- e.g. a no-fit/exception the injected-path guard dropped.
    tls_rows_missing_star = [
        {"tic_id": "h0", "seed": 42, "case": "weak", "top_score": 4.0, "status": "recovered"},
    ]

    monkeypatch.setattr(holdout_module, "evaluate_entrant_on_holdout", lambda *a, **k: entrant_rows)
    monkeypatch.setattr(
        holdout_module, "evaluate_reference_tls_on_holdout", lambda *a, **k: tls_rows_missing_star
    )

    with pytest.raises(RuntimeError, match="item-set mismatch"):
        run_holdout_evaluation(
            store,
            "mh1:fh1",
            SelectionConfig(),
            _manifest_with_holdout(2),
            tmp_path,
            seed=42,
            funnel_config=holdout_funnel_config(FunnelConfig()),
            max_candidate_runtime_seconds=300.0,
            include_secondary_bls=False,
        )


def test_run_holdout_evaluation_raises_on_secondary_item_mismatch(store, tmp_path, monkeypatch):
    candidate_id = _insert_candidate(store, source_code="DETECTOR = 'entrant'")
    store.insert_archive_entry(
        "mh1:fh1", "sig-baseline", None, 0.199, 0.10, 0.5, 0.4, 0.3, 0, "baseline", 0, "run1"
    )
    store.insert_archive_entry(
        "mh1:fh1", "sig-entrant", candidate_id, 0.50, 0.10, 0.5, 0.4, 0.3, 40, "active", 1, "run1"
    )
    entrant_rows = [
        {"tic_id": "h0", "seed": 42, "case": "weak", "top_score": 5.0, "status": "recovered"},
        {"tic_id": "h1", "seed": 42, "case": "weak", "top_score": 5.0, "status": "recovered"},
    ]
    bls_rows_missing_star = [
        {"tic_id": "h0", "seed": 42, "case": "weak", "top_score": 3.0, "status": "not_recovered"},
    ]

    monkeypatch.setattr(holdout_module, "evaluate_entrant_on_holdout", lambda *a, **k: entrant_rows)
    monkeypatch.setattr(
        holdout_module, "evaluate_reference_tls_on_holdout", lambda *a, **k: entrant_rows
    )
    monkeypatch.setattr(
        holdout_module, "evaluate_bls_on_holdout", lambda *a, **k: bls_rows_missing_star
    )

    with pytest.raises(RuntimeError, match="item-set mismatch"):
        run_holdout_evaluation(
            store,
            "mh1:fh1",
            SelectionConfig(),
            _manifest_with_holdout(2),
            tmp_path,
            seed=42,
            funnel_config=holdout_funnel_config(FunnelConfig()),
            max_candidate_runtime_seconds=300.0,
            include_secondary_bls=True,
        )

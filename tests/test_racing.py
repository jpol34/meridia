"""Tests for evolution/racing.py (Phase 2.4 / B4c: racing/Hoeffding near-tie extra-seed spend)."""

from __future__ import annotations

from datetime import UTC, datetime

import meridia.evolution.racing as racing_module
from meridia.data.dataset_manifest import DatasetManifest, DatasetStarEntry
from meridia.data.splits import SplitName, SplitRatios
from meridia.evolution.funnel import CandidateFunnelResult, FunnelConfig
from meridia.evolution.racing import is_near_tie, resolve_near_tie
from meridia.evolution.statistics import paired_bootstrap_delta


def _manifest() -> DatasetManifest:
    entries = [
        DatasetStarEntry(
            tic_id="v0", sector=1, resolved_sector=1, split=SplitName.VALIDATION, status="ok"
        ),
        DatasetStarEntry(
            tic_id="v1", sector=1, resolved_sector=1, split=SplitName.VALIDATION, status="ok"
        ),
        DatasetStarEntry(
            tic_id="v2", sector=1, resolved_sector=1, split=SplitName.VALIDATION, status="ok"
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


def _rows(stars: tuple[str, ...], seed: int, n_recovered_of: dict[str, int]) -> list[dict]:
    """One row per (star, case in weak/moderate, seed/seed+1000) plus controls; `n_recovered_of`
    gives, per star, how many of its 2 injected rows are recovered."""
    rows = []
    for tic in stars:
        n_rec = n_recovered_of.get(tic, 0)
        items = [(sd, case) for sd in (seed, seed + 1000) for case in ("weak", "moderate")]
        for i, (sd, case) in enumerate(items):
            rows.append(
                {
                    "tic_id": tic,
                    "seed": sd,
                    "case": case,
                    "status": "exact" if i < n_rec else "not_recovered",
                    "true_period_days": 3.5,
                    "top_score": 50.0 if i < n_rec else 3.0,
                }
            )
        for i in range(4):
            rows.append(
                {
                    "tic_id": tic,
                    "seed": seed + 500_000 * i,
                    "case": "control",
                    "status": None,
                    "top_score": 1.0 + 0.1 * i,
                }
            )
    return rows


def test_is_near_tie_true_for_zero_delta():
    bootstrap = paired_bootstrap_delta(
        _rows(("v0", "v1", "v2"), 1, {"v0": 2, "v1": 2, "v2": 2}),
        _rows(("v0", "v1", "v2"), 1, {"v0": 2, "v1": 2, "v2": 2}),
        q=0.1,
        seed=0,
        n_resamples=500,
    )
    assert bootstrap is not None
    assert is_near_tie(bootstrap, se_multiple=2.0)


def test_is_near_tie_false_for_clear_win():
    bootstrap = paired_bootstrap_delta(
        _rows(("v0", "v1", "v2"), 1, {"v0": 4, "v1": 4, "v2": 4}),
        _rows(("v0", "v1", "v2"), 1, {"v0": 0, "v1": 0, "v2": 0}),
        q=0.1,
        seed=0,
        n_resamples=2000,
    )
    assert bootstrap is not None
    assert not is_near_tie(bootstrap, se_multiple=2.0)


def test_resolve_near_tie_clear_win_pair_must_not_trigger_extra_spend(monkeypatch):
    """Regression test (required by the plan): a clear-win pair must NOT trigger extra spend --
    `run_funnel` must never even be called."""

    def _explode(*args, **kwargs):
        raise AssertionError("run_funnel must not be called for a clear (non-near-tie) win")

    monkeypatch.setattr(racing_module, "run_funnel", _explode)

    champion_rows = _rows(("v0", "v1", "v2"), 1, {"v0": 0, "v1": 0, "v2": 0})
    challenger_rows = _rows(("v0", "v1", "v2"), 1, {"v0": 4, "v1": 4, "v2": 4})

    result = resolve_near_tie(
        "champ src",
        "chall src",
        champion_rows,
        challenger_rows,
        _manifest(),
        None,
        base_seed=1,
        funnel_config=FunnelConfig(),
        q=0.1,
        star_cache=None,
        max_candidate_runtime_seconds=60.0,
        max_concurrent_evaluations=1,
        baseline_dev_score=None,
        standard_eval_seed_count=2,
        max_extra_seed_fraction=0.5,
        se_multiple=2.0,
        bootstrap_seed=0,
        n_resamples=2000,
    )
    assert result.outcome == "not_near_tie"
    assert result.extra_rounds_spent == 0


def test_resolve_near_tie_spends_bounded_extra_seeds_and_stops_when_resolved(monkeypatch):
    """A near-tie pair triggers extra rounds, each contributing fresh rows -- and stops as soon
    as the augmented delta clears the near-tie band, never exceeding the hard cap."""
    champion_rows = _rows(("v0", "v1", "v2"), 1, {"v0": 2, "v1": 2, "v2": 2})
    challenger_rows = _rows(("v0", "v1", "v2"), 1, {"v0": 2, "v1": 2, "v2": 3})

    call_count = {"n": 0}

    def _fake_run_funnel(source, manifest, cache_dir, seed, funnel_config, *a, **kw):
        call_count["n"] += 1
        # champion source is always weak; challenger source always strong on fresh rounds too --
        # each round should widen the observed gap and eventually clear the near-tie band.
        recovered = (
            {"v0": 0, "v1": 0, "v2": 0} if source == "champ src" else {"v0": 4, "v1": 4, "v2": 4}
        )
        rows = _rows(("v0", "v1", "v2"), seed, recovered)
        return CandidateFunnelResult(
            stage_reached="stage3",
            passed=True,
            recall_by_case={},
            recall_score=None,
            error=None,
            runtime_exceeded=False,
            static_violations=[],
            stage3_raw_rows=rows,
        )

    monkeypatch.setattr(racing_module, "run_funnel", _fake_run_funnel)

    result = resolve_near_tie(
        "champ src",
        "chall src",
        champion_rows,
        challenger_rows,
        _manifest(),
        None,
        base_seed=1,
        funnel_config=FunnelConfig(),
        q=0.1,
        star_cache=None,
        max_candidate_runtime_seconds=60.0,
        max_concurrent_evaluations=1,
        baseline_dev_score=None,
        standard_eval_seed_count=2,
        max_extra_seed_fraction=0.5,  # cap = ceil(2*0.5) = 1 round
        se_multiple=2.0,
        bootstrap_seed=0,
        n_resamples=2000,
    )
    assert result.outcome in ("resolved", "cap_exhausted_still_tied")
    assert result.extra_rounds_spent >= 1
    assert result.extra_rounds_spent <= 1  # hard cap enforced
    assert call_count["n"] == 2 * result.extra_rounds_spent  # champion + challenger per round
    if result.outcome == "cap_exhausted_still_tied":
        assert result.must_reject_conservatively


def test_resolve_near_tie_cap_exhausted_still_tied_forces_conservative_reject(monkeypatch):
    """When extra spend never clears the near-tie band, the cap must be respected and the
    fallback contract (`must_reject_conservatively`) must fire -- never silently promote on an
    unresolved close call."""
    champion_rows = _rows(("v0", "v1", "v2"), 1, {"v0": 2, "v1": 2, "v2": 2})
    challenger_rows = _rows(("v0", "v1", "v2"), 1, {"v0": 2, "v1": 2, "v2": 2})

    def _fake_run_funnel(source, manifest, cache_dir, seed, funnel_config, *a, **kw):
        # Every extra round produces IDENTICAL rows for both candidates -- the tie never resolves.
        rows = _rows(("v0", "v1", "v2"), seed, {"v0": 2, "v1": 2, "v2": 2})
        return CandidateFunnelResult(
            stage_reached="stage3",
            passed=True,
            recall_by_case={},
            recall_score=None,
            error=None,
            runtime_exceeded=False,
            static_violations=[],
            stage3_raw_rows=rows,
        )

    monkeypatch.setattr(racing_module, "run_funnel", _fake_run_funnel)

    result = resolve_near_tie(
        "champ src",
        "chall src",
        champion_rows,
        challenger_rows,
        _manifest(),
        None,
        base_seed=1,
        funnel_config=FunnelConfig(),
        q=0.1,
        star_cache=None,
        max_candidate_runtime_seconds=60.0,
        max_concurrent_evaluations=1,
        baseline_dev_score=None,
        standard_eval_seed_count=4,
        max_extra_seed_fraction=0.5,  # cap = ceil(4*0.5) = 2 rounds
        se_multiple=2.0,
        bootstrap_seed=0,
        n_resamples=2000,
    )
    assert result.outcome == "cap_exhausted_still_tied"
    assert result.extra_rounds_spent == 2
    assert result.must_reject_conservatively

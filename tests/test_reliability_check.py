"""Tests for Phase 4.3 (docs/ROADMAP.md): the held-out DR25-style reliability check --
evaluation/reliability_transforms.py (pure flux transforms) and
evaluation/reliability_check.py (orchestration/store round-trip/isolation)."""

from __future__ import annotations

import inspect
import warnings
from datetime import UTC, datetime

import numpy as np
import pytest

import meridia.evaluation.reliability_check as reliability_check_module
from meridia.data.dataset_manifest import DatasetManifest, DatasetStarEntry
from meridia.data.splits import SplitName, SplitRatios
from meridia.detectors.base import Candidate, DetectionResult
from meridia.evaluation.reliability_check import (
    ReliabilityCheckReport,
    persist_reliability_check,
    run_reliability_check,
)
from meridia.evaluation.reliability_transforms import (
    BATTERY_LABELS,
    dr25_style_realizations,
    invert_flux,
    real_far_realizations,
)
from meridia.evolution import loop as loop_module
from meridia.evolution.archive import SelectionConfig
from meridia.evolution.funnel import FunnelConfig
from meridia.evolution.store import EvolutionStore

# ---------------------------------------------------------------------------- reliability_transforms


def test_invert_flux_reflects_about_unit_median_and_preserves_shape():
    flux = np.array([1.0, 0.99, 1.01, 0.98, 1.02])
    inverted = invert_flux(flux)
    assert inverted.shape == flux.shape
    np.testing.assert_allclose(inverted, np.array([1.0, 1.01, 0.99, 1.02, 0.98]))
    # A round-trip inversion returns the original exactly (2.0 - (2.0 - x) == x).
    np.testing.assert_allclose(invert_flux(inverted), flux)


def _synthetic_light_curve(n=3000, span_days=30.0, seed=0):
    rng = np.random.default_rng(seed)
    time = np.linspace(0.0, span_days, n)
    flux = 1.0 + 0.001 * rng.standard_normal(n) + 0.0005 * np.sin(time * 3.7 + 1.0)
    return time, flux


def test_dr25_style_realizations_has_every_battery_label_and_is_deterministic():
    time, flux = _synthetic_light_curve()
    r1 = dr25_style_realizations(time, flux, tic_id="TIC1", seed=42)
    r2 = dr25_style_realizations(time, flux, tic_id="TIC1", seed=42)

    assert set(r1.keys()) == set(BATTERY_LABELS)
    for label in BATTERY_LABELS:
        np.testing.assert_array_equal(r1[label], r2[label])
        assert len(r1[label]) == len(flux)

    # identity really is the untouched input; inverted really is invert_flux(flux).
    np.testing.assert_array_equal(r1["identity"], flux)
    np.testing.assert_allclose(r1["inverted"], invert_flux(flux))

    # A different seed must move the scrambled/inverted_scrambled realizations (real permutation,
    # not an accidental identity).
    r3 = dr25_style_realizations(time, flux, tic_id="TIC1", seed=43)
    assert not np.array_equal(r1["scrambled_scr1"], r3["scrambled_scr1"])


def test_real_far_realizations_are_bitwise_identical_to_the_dr25_battery():
    """Phase 5.5-F. `real_far_realizations` is a hand-narrowed reimplementation of two of the six
    DR25 battery variants -- it exists purely to skip the four it doesn't need (and the
    per-call identity warning) in the per-candidate hot loop. That optimization is only safe
    while the two implementations agree EXACTLY, so this asserts bitwise equality rather than
    approximate equality: if anyone retunes scr1's block_days, the `* 4` scramble-seed index, or
    `invert_flux`, one of these two call sites would otherwise drift silently and the search-time
    real-noise FAR would stop measuring the same thing the milestone reliability check does."""
    time, flux = _synthetic_light_curve()
    for seed in (42, 43, 900_042, 1_800_042):
        full = dr25_style_realizations(time, flux, tic_id="TIC1", seed=seed)
        narrow = real_far_realizations(time, flux, tic_id="TIC1", seed=seed)

        assert set(narrow.keys()) == {"inverted", "inverted_scrambled"}
        for label in ("inverted", "inverted_scrambled"):
            np.testing.assert_array_equal(narrow[label], full[label])


def test_real_far_realizations_can_suppress_the_identity_warning():
    """The warning is caller-gated so the funnel can memoize it once per star instead of
    re-emitting it for every candidate of every generation -- but it must still be available
    (and on by default), or the silent-identity hazard goes unguarded."""
    # A single-block curve: scramble_control_flux returns its input unchanged.
    time = np.linspace(0.0, 0.5, 50)
    flux = 1.0 + 0.001 * np.random.default_rng(0).standard_normal(50)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        real_far_realizations(time, flux, tic_id="TIC1", seed=42)
    assert any("bitwise identical" in str(w.message) for w in caught)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        real_far_realizations(time, flux, tic_id="TIC1", seed=42, warn_identity=False)
    assert not caught


def test_dr25_style_realizations_scr_variants_are_real_permutations_not_identity():
    """Guards the silent-identity hazard the design calls out: scramble_control_flux returns the
    input unchanged when there are fewer than 2 blocks for a given block_days -- for a realistic
    ~30-day baseline at 1/2/3-day block sizes this must actually produce a distinct permutation,
    not silently collapse to the un-scrambled curve."""
    time, flux = _synthetic_light_curve()
    realizations = dr25_style_realizations(time, flux, tic_id="TIC1", seed=42)
    for label in ("scrambled_scr1", "scrambled_scr2", "scrambled_scr3", "inverted_scrambled"):
        assert not np.array_equal(realizations[label], flux)
        # Same set of values, just reordered -- a permutation, not a different transform.
        source = flux if label != "inverted_scrambled" else invert_flux(flux)
        np.testing.assert_allclose(np.sort(realizations[label]), np.sort(source))


def test_dr25_style_realizations_warns_on_silent_identity_scramble():
    """Degenerate short light curve (single point) -> scramble_control_flux can't produce >= 2
    blocks -> every 'scrambled' realization is silently identity -- this must warn, not pass
    silently."""
    time = np.array([0.0])
    flux = np.array([1.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dr25_style_realizations(time, flux, tic_id="TIC1", seed=42)
    assert any("bitwise identical" in str(w.message) for w in caught)


def test_far_uses_strict_comparison_not_inclusive():
    """Phase 5.5-A2 follow-up (2026-09-09): `matched_fpr_threshold` (fitness.py) now derives tau
    as the smallest OBSERVED control score satisfying the FAR<=q bound -- a guarantee that only
    holds under strict `>`. `_far` must compare strictly too, or a real-noise realization whose
    scores are all tied at the candidate's own control score (the exact failure mode that produced
    candidate 245's 100% real-data false-alarm rate) would report FAR=1.0 here while `fitness()`
    correctly reports 0.0 for the identical distribution -- the two halves of this project's
    real-vs-synthetic degeneracy check would then disagree by construction."""
    all_scores_tied_at_threshold = [0.01, 0.01, 0.01, 0.01, 0.01]
    far = reliability_check_module._far(all_scores_tied_at_threshold, threshold=0.01)
    assert far == 0.0, "a score exactly AT the threshold must not count as a false alarm"

    threshold, fars = reliability_check_module._threshold_and_fars(
        {
            "scrambled_scr1": [0.01] * 10,
            "scrambled_scr2": [0.01] * 10,
            "scrambled_scr3": [0.01] * 10,
            "identity": [0.01] * 10,
        },
        q=0.10,
    )
    assert threshold == 0.01
    assert fars["scr_variant_far"] == 0.0, (
        "a fully-tied real-noise score distribution must report FAR=0.0, matching what "
        "fitness.py::fitness() now reports for the same distribution post-5.5-A2 -- not 1.0, "
        "which is what the pre-fix `>=` comparison would have reported here."
    )


# ---------------------------------------------------------------------------- orchestration


def _manifest(n_validation=2) -> DatasetManifest:
    entries = [
        DatasetStarEntry(
            tic_id=f"v{i}", sector=1, resolved_sector=1, split=SplitName.VALIDATION, status="ok"
        )
        for i in range(n_validation)
    ]
    return DatasetManifest(
        dataset_name="test",
        config_path="c.yaml",
        seed=1,
        split_ratios=SplitRatios(),
        created_at=datetime.now(UTC),
        entries=entries,
    )


class _StubStarCache:
    """Fake `_PreparedStarCache` -- bypasses MAST/disk entirely; `run_reliability_check` only
    ever calls `.get_or_prepare(entry, cache_dir, seed)` on it."""

    def get_or_prepare(self, entry, cache_dir, seed):
        time, flux = _synthetic_light_curve(seed=hash(entry.tic_id) % 1000)
        flux_err = np.full_like(flux, 0.001)
        return time, flux, flux_err, None, 100.0


def _detection_result(score: float | None) -> DetectionResult:
    candidates = (
        []
        if score is None
        else [Candidate(period_days=3.5, epoch_btjd=1.0, duration_days=0.1, score=score, rank=1)]
    )
    return DetectionResult(
        detector_name="stub", detector_version="0.0", candidates=candidates, runtime_seconds=0.01
    )


@pytest.fixture
def store(tmp_path):
    s = EvolutionStore(tmp_path / "evolve.db")
    s.init_schema()
    yield s
    s.close()


def _seed_promoted_champion(store, scope_key, candidate_id, seed=42):
    """Phase 5.5-A3 (docs/ROADMAP.md): champion resolution now goes through the promotion-gate-
    verified `get_resumable_champion` (via `resolve_verified_champion`), not
    `Archive(...).best()` -- an archive row alone (however high its fitness) is no longer enough
    to make a candidate resolve as "the champion". This seeds the matching `runs`/`generations`
    rows so `candidate_id` actually resolves, mirroring how a real promotion persists that state
    (`evolution/loop.py`'s promotion block -> `store.insert_generation`). `manifest_hash`/
    `funnel_config_hash` are `scope_key`'s own leading two segments (see
    `resolve_verified_champion`'s docstring for why `seed` is taken separately rather than from
    `scope_key`'s own trailing segment, which some fixtures below use as a free-form tag)."""
    manifest_hash, funnel_config_hash, _ = scope_key.split(":", 2)
    run_id = f"promo-run-{scope_key}"
    store.insert_run(
        run_id,
        "2026-01-01T00:00:00",
        1,
        1,
        "claude-sonnet-5",
        "test",
        seed,
        manifest_hash=manifest_hash,
        funnel_config_hash=funnel_config_hash,
    )
    store.insert_generation(run_id, 1, candidate_id, None, None, True, 1, None)


def _seed_archive_entry(store, scope_key, candidate_id, source_code, hypothesis="h"):
    cid = store.insert_candidate(
        generation=1,
        parent_id=None,
        hypothesis=hypothesis,
        source_code=source_code,
        status="stage3",
        run_id="run-1",
    )
    store.insert_archive_entry(
        scope_key,
        "sig-1",
        cid,
        0.5,
        0.1,
        0.5,
        None,
        None,
        len(source_code),
        "active",
        1,
        "run-1",
    )
    _seed_promoted_champion(store, scope_key, cid)
    return cid


def _run_with_stub_score(monkeypatch, store, scope_key, score_fn, n_validation=2):
    """score_fn(variant_flux) -> float | None, used for BOTH the sandboxed champion and the
    trusted BLS baseline stub, so 'always fires'/'never fires' behave identically on both sides
    (the report's paired comparison is exactly the point)."""

    def _fake_sandbox(source, time, flux, flux_err, timeout_seconds, tmp_dir_root=None):
        from meridia.sandbox.runner import SandboxResult

        return SandboxResult(
            detection_result=_detection_result(score_fn(flux)),
            error=None,
            timed_out=False,
            memory_killed=False,
            elapsed_seconds=0.01,
        )

    class _FakeBLS:
        def detect(self, time, flux, flux_err=None):
            return _detection_result(score_fn(flux))

    monkeypatch.setattr(reliability_check_module, "run_candidate_in_sandbox", _fake_sandbox)
    monkeypatch.setattr(reliability_check_module, "BLSDetector", _FakeBLS)
    monkeypatch.setattr(reliability_check_module, "validate_candidate_source", lambda src: [])

    return run_reliability_check(
        store,
        scope_key,
        SelectionConfig(q=0.1),
        _manifest(n_validation),
        cache_dir="unused",
        seed=42,
        q=0.1,
        per_star_timeout_seconds=5.0,
        max_wall_clock_seconds=60.0,
        star_cache=_StubStarCache(),
    )


def test_run_reliability_check_none_when_archive_empty(store):
    report = run_reliability_check(
        store,
        "no-such-scope",
        SelectionConfig(),
        _manifest(),
        "unused",
        42,
        0.1,
        5.0,
        60.0,
        star_cache=_StubStarCache(),
    )
    assert report is None


def test_run_reliability_check_constant_score_source_reports_zero_far_not_spurious_one(
    store, monkeypatch
):
    """Phase 5.5-A2 follow-up (2026-09-09): this test used to assert that a detector scoring every
    realization at an identical constant (100.0) reports FAR=1.0 ("every realization scores exactly
    at the threshold -> every FAR is 1.0"). That was the exact tautology behind candidate 245's
    100% real-data false-alarm rate: a detector with zero actual discriminating power (constant
    output) produced its own threshold from that same constant, and `>=` then trivially counted
    the whole tied mass as a detection. Post-fix, `_far`'s strict `>` means a source with truly zero
    discriminating power must report FAR=0.0, matching `fitness()`'s corrected behavior for an
    identical score distribution -- this is the corrected, intended behavior, not a loosening of the
    check."""
    scope_key = "mh:fh:1"
    _seed_archive_entry(store, scope_key, 1, "def detect(): pass")

    report = _run_with_stub_score(monkeypatch, store, scope_key, score_fn=lambda flux: 100.0)

    assert isinstance(report, ReliabilityCheckReport)
    assert report.champion is not None and report.bls_baseline is not None
    for result in (report.champion, report.bls_baseline):
        assert result.threshold == pytest.approx(100.0)
        # Every realization scores exactly at the threshold, and the threshold is itself derived
        # from that same constant -> nothing strictly clears it -> every FAR is 0.0.
        assert result.scr_variant_far == pytest.approx(0.0)
        assert result.inverted_far == pytest.approx(0.0)
        assert result.inverted_scrambled_far == pytest.approx(0.0)


def test_run_reliability_check_never_fires_source_has_zero_false_alarm_rate(store, monkeypatch):
    scope_key = "mh:fh:2"
    _seed_archive_entry(store, scope_key, 1, "def detect(): pass")

    report = _run_with_stub_score(monkeypatch, store, scope_key, score_fn=lambda flux: None)

    for result in (report.champion, report.bls_baseline):
        # Every control row's top_score is None -> fitness.py::control_scores maps each to -inf
        # (a correct non-detection is an arbitrarily low score, not a missing one) -> the
        # matched-FPR threshold is defined but -inf: nothing can ever clear it.
        assert result.threshold == -np.inf
        assert result.scr_variant_far == pytest.approx(0.0)
        assert result.inverted_far == pytest.approx(0.0)


def test_run_reliability_check_champion_sandbox_crash_is_non_fatal(store, monkeypatch):
    """A sandbox crash on one item must be recorded as a None score (and an error message), not
    raise/abort the whole check -- crash-tolerance mirrors funnel.py's stage2/3 philosophy."""
    scope_key = "mh:fh:3"
    _seed_archive_entry(store, scope_key, 1, "def detect(): pass")

    def _crashing_sandbox(source, time, flux, flux_err, timeout_seconds, tmp_dir_root=None):
        from meridia.sandbox.runner import SandboxResult

        return SandboxResult(
            detection_result=None,
            error="boom",
            timed_out=False,
            memory_killed=False,
            elapsed_seconds=0.01,
        )

    class _FakeBLS:
        def detect(self, time, flux, flux_err=None):
            return _detection_result(1.0)

    monkeypatch.setattr(reliability_check_module, "run_candidate_in_sandbox", _crashing_sandbox)
    monkeypatch.setattr(reliability_check_module, "BLSDetector", _FakeBLS)
    monkeypatch.setattr(reliability_check_module, "validate_candidate_source", lambda src: [])

    report = run_reliability_check(
        store,
        scope_key,
        SelectionConfig(q=0.1),
        _manifest(),
        "unused",
        42,
        0.1,
        5.0,
        60.0,
        star_cache=_StubStarCache(),
    )
    assert report is not None
    # Every champion score is None (crashed) -> control_scores maps each to -inf.
    assert report.champion.threshold == -np.inf
    assert len(report.errors) > 0
    assert report.bls_baseline.threshold == pytest.approx(1.0)  # BLS side is unaffected


def test_run_reliability_check_baseline_champion_mirrors_bls(store, monkeypatch):
    """When the best archive cluster is still the BLS baseline itself (candidate_id=None), the
    champion battery must not be sandboxed at all -- it mirrors the BLS numbers exactly."""
    scope_key = "mh:fh:4"
    store.insert_archive_entry(
        scope_key,
        "sig-baseline",
        None,
        0.4,
        0.1,
        0.4,
        None,
        None,
        0,
        "baseline",
        0,
        "run-1",
    )

    def _unexpected_sandbox(*args, **kwargs):
        raise AssertionError("baseline champion must never be sandboxed")

    monkeypatch.setattr(reliability_check_module, "run_candidate_in_sandbox", _unexpected_sandbox)

    class _FakeBLS:
        def detect(self, time, flux, flux_err=None):
            return _detection_result(5.0)

    monkeypatch.setattr(reliability_check_module, "BLSDetector", _FakeBLS)

    report = run_reliability_check(
        store,
        scope_key,
        SelectionConfig(q=0.1),
        _manifest(),
        "unused",
        42,
        0.1,
        5.0,
        60.0,
        star_cache=_StubStarCache(),
    )
    assert report is not None
    assert report.champion_is_baseline is True
    assert report.champion.threshold == pytest.approx(report.bls_baseline.threshold)
    assert report.champion.inverted_far == pytest.approx(report.bls_baseline.inverted_far)


def _seed_archive_entry_with_source_len(store, scope_key, source_code, source_len, hypothesis="h"):
    """Like `_seed_archive_entry`, but lets a test pass `source_code=None` (and an explicit
    `source_len`, since `len(None)` would blow up) -- reproduces the "stale/orphaned candidate_id"
    shape `get_active_archive`'s LEFT JOIN can actually produce: a real, non-null candidate_id
    whose joined `source_code` is NULL."""
    cid = store.insert_candidate(
        generation=1,
        parent_id=None,
        hypothesis=hypothesis,
        source_code=source_code,
        status="stage0_rejected" if source_code is None else "stage3",
        run_id="run-1",
    )
    store.insert_archive_entry(
        scope_key,
        "sig-1",
        cid,
        0.5,
        0.1,
        0.5,
        None,
        None,
        source_len,
        "active",
        1,
        "run-1",
    )
    _seed_promoted_champion(store, scope_key, cid)
    return cid


def test_run_reliability_check_nulls_champion_candidate_id_when_source_code_missing(
    store, monkeypatch
):
    """Bug fix (adversarial code review): `archive.best()` can return a non-null candidate_id
    whose joined source_code is NULL (a stale/orphaned candidate_id -- get_active_archive's LEFT
    JOIN). The degrade-to-baseline-only-reporting path must null out `champion_candidate_id` too,
    not just flip `champion_is_baseline` -- otherwise the persisted/printed report attributes the
    BLS baseline's numbers to a specific (wrong) candidate id, contradicting store.py's documented
    'NULL champion_candidate_id means still the baseline' invariant."""
    scope_key = "mh:fh:nullsrc"
    _seed_archive_entry_with_source_len(store, scope_key, None, 0)

    def _unexpected_sandbox(*args, **kwargs):
        raise AssertionError("a champion with no source_code must never be sandboxed")

    monkeypatch.setattr(reliability_check_module, "run_candidate_in_sandbox", _unexpected_sandbox)

    class _FakeBLS:
        def detect(self, time, flux, flux_err=None):
            return _detection_result(1.0)

    monkeypatch.setattr(reliability_check_module, "BLSDetector", _FakeBLS)

    report = run_reliability_check(
        store,
        scope_key,
        SelectionConfig(q=0.1),
        _manifest(),
        "unused",
        42,
        0.1,
        5.0,
        60.0,
        star_cache=_StubStarCache(),
    )
    assert report is not None
    assert report.champion_is_baseline is True
    assert report.champion is not None
    assert report.champion.candidate_id is None
    assert any("no source_code" in e for e in report.errors)

    report_id = persist_reliability_check(store, "run-1", report)
    rows = store.get_reliability_checks(scope_key)
    row = next(r for r in rows if r["id"] == report_id)
    assert row["champion_candidate_id"] is None
    assert row["champion_is_baseline"] is True


def test_run_reliability_check_nulls_champion_candidate_id_when_source_fails_validation(
    store, monkeypatch
):
    """Same fix, other degrade branch: `validate_candidate_source` returning violations must also
    null `champion_candidate_id`, not just `champion_is_baseline`."""
    scope_key = "mh:fh:badvalidate"
    _seed_archive_entry_with_source_len(store, scope_key, "def detect(): pass", 19)

    def _unexpected_sandbox(*args, **kwargs):
        raise AssertionError("a champion that fails static validation must never be sandboxed")

    monkeypatch.setattr(reliability_check_module, "run_candidate_in_sandbox", _unexpected_sandbox)
    monkeypatch.setattr(
        reliability_check_module, "validate_candidate_source", lambda src: ["uses eval()"]
    )

    class _FakeBLS:
        def detect(self, time, flux, flux_err=None):
            return _detection_result(1.0)

    monkeypatch.setattr(reliability_check_module, "BLSDetector", _FakeBLS)

    report = run_reliability_check(
        store,
        scope_key,
        SelectionConfig(q=0.1),
        _manifest(),
        "unused",
        42,
        0.1,
        5.0,
        60.0,
        star_cache=_StubStarCache(),
    )
    assert report is not None
    assert report.champion_is_baseline is True
    assert report.champion is not None
    assert report.champion.candidate_id is None
    assert any("failed static validation" in e for e in report.errors)

    report_id = persist_reliability_check(store, "run-1", report)
    row = next(r for r in store.get_reliability_checks(scope_key) if r["id"] == report_id)
    assert row["champion_candidate_id"] is None
    assert row["champion_is_baseline"] is True


def test_run_reliability_check_runs_concurrently_with_workers_greater_than_one(store, monkeypatch):
    """Bug fix (adversarial code review): per-(star, variant) sandbox/BLS evaluation must fan out
    across `workers` threads instead of one subprocess spawn at a time -- this doesn't measure
    wall-clock speedup (too flaky), but it does confirm `workers > 1` produces byte-identical
    results to the sequential `workers=1` path (same stars scored, same scores), i.e. the
    concurrent dispatch path is correct, not just present."""
    scope_key = "mh:fh:concurrent"
    _seed_archive_entry(store, scope_key, 1, "def detect(): pass")

    report_sequential = _run_with_stub_score(
        monkeypatch, store, scope_key, score_fn=lambda flux: float(np.sum(flux) % 7), n_validation=6
    )

    scope_key_2 = "mh:fh:concurrent2"
    _seed_archive_entry(store, scope_key_2, 1, "def detect(): pass")
    report_concurrent = run_reliability_check(
        store,
        scope_key_2,
        SelectionConfig(q=0.1),
        _manifest(6),
        cache_dir="unused",
        seed=42,
        q=0.1,
        per_star_timeout_seconds=5.0,
        max_wall_clock_seconds=60.0,
        star_cache=_StubStarCache(),
        workers=4,
    )

    assert report_concurrent is not None
    assert report_concurrent.n_stars_evaluated == report_sequential.n_stars_evaluated == 6
    assert report_concurrent.champion.threshold == pytest.approx(
        report_sequential.champion.threshold
    )
    assert report_concurrent.champion.inverted_far == pytest.approx(
        report_sequential.champion.inverted_far
    )
    assert report_concurrent.bls_baseline.inverted_far == pytest.approx(
        report_sequential.bls_baseline.inverted_far
    )
    assert sorted(report_concurrent.champion.variant_scores["identity"]) == sorted(
        report_sequential.champion.variant_scores["identity"]
    )


def test_run_reliability_check_workers_still_respects_wall_clock_budget(store, monkeypatch):
    """The concurrency change must not weaken the overall wall-clock cap: with an
    already-exhausted budget, no star should be evaluated regardless of `workers`."""
    scope_key = "mh:fh:concurrent-budget"
    _seed_archive_entry(store, scope_key, 1, "def detect(): pass")

    def _fake_sandbox(source, time, flux, flux_err, timeout_seconds, tmp_dir_root=None):
        from meridia.sandbox.runner import SandboxResult

        return SandboxResult(
            detection_result=_detection_result(1.0),
            error=None,
            timed_out=False,
            memory_killed=False,
            elapsed_seconds=0.01,
        )

    class _FakeBLS:
        def detect(self, time, flux, flux_err=None):
            return _detection_result(1.0)

    monkeypatch.setattr(reliability_check_module, "run_candidate_in_sandbox", _fake_sandbox)
    monkeypatch.setattr(reliability_check_module, "BLSDetector", _FakeBLS)
    monkeypatch.setattr(reliability_check_module, "validate_candidate_source", lambda src: [])

    report = run_reliability_check(
        store,
        scope_key,
        SelectionConfig(q=0.1),
        _manifest(6),
        cache_dir="unused",
        seed=42,
        q=0.1,
        per_star_timeout_seconds=5.0,
        max_wall_clock_seconds=0.0,  # already exhausted before the first star
        star_cache=_StubStarCache(),
        workers=4,
    )
    assert report is not None
    assert report.budget_exhausted is True
    assert report.n_stars_evaluated == 0


def test_run_reliability_check_rejected_high_fitness_candidate_is_not_champion(store, monkeypatch):
    """Phase 5.5-A3 (docs/ROADMAP.md): reproduces the candidate_id=245 incident -- a candidate
    whose promotion attempt was explicitly REJECTED (`promotion_attempts.promoted=0`,
    `pauc_regression_flagged=1`) but still has the highest fitness in the archive (exactly what
    `Archive.best()` would have returned as "the champion"). `run_reliability_check` must resolve
    the champion as still the BLS baseline, never sandbox the rejected candidate's source."""
    scope_key = "mh:fh:rejected245"
    manifest_hash, funnel_config_hash, _ = scope_key.split(":", 2)
    rejected_source = "def detect(): return 0.01  # degenerate fallback"
    rejected_id = store.insert_candidate(
        generation=1,
        parent_id=None,
        hypothesis="h",
        source_code=rejected_source,
        status="stage3",
        run_id="run-245",
    )
    store.insert_archive_entry(
        scope_key,
        "sig-rejected",
        rejected_id,
        0.99,
        0.1,
        0.9,
        None,
        None,
        len(rejected_source),
        "active",
        1,
        "run-245",
    )
    store.insert_promotion_attempt(
        "run-245",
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
    store.insert_run(
        "run-245",
        "2026-01-01T00:00:00",
        1,
        1,
        "claude-sonnet-5",
        "test",
        42,
        manifest_hash=manifest_hash,
        funnel_config_hash=funnel_config_hash,
    )
    # No promotion -> `generations.champion_candidate_id` stays None both generations.
    store.insert_generation("run-245", 0, None, 0.5, 0.1, False, 0, None)
    store.insert_generation("run-245", 1, None, 0.5, 0.1, False, 1, None)

    def _unexpected_sandbox(*args, **kwargs):
        raise AssertionError("the promotion-gate-rejected candidate must never be sandboxed")

    monkeypatch.setattr(reliability_check_module, "run_candidate_in_sandbox", _unexpected_sandbox)

    class _FakeBLS:
        def detect(self, time, flux, flux_err=None):
            return _detection_result(1.0)

    monkeypatch.setattr(reliability_check_module, "BLSDetector", _FakeBLS)

    report = run_reliability_check(
        store,
        scope_key,
        SelectionConfig(q=0.1),
        _manifest(),
        "unused",
        42,
        0.1,
        5.0,
        60.0,
        star_cache=_StubStarCache(),
    )
    assert report is not None
    assert report.champion_is_baseline is True
    assert report.champion.candidate_id is None
    assert report.champion.candidate_id != rejected_id


# ---------------------------------------------------------------------------- store round trip


def test_reliability_check_store_round_trip(store):
    report_id = store.insert_reliability_check(
        run_id="run-1",
        scope_key="mh:fh:1",
        q=0.1,
        champion_candidate_id=7,
        champion_is_baseline=False,
        n_stars_total=10,
        n_stars_evaluated=10,
        budget_exhausted=False,
        champion_threshold=2.5,
        champion_scr_variant_far=0.09,
        champion_identity_far=0.05,
        champion_inverted_far=0.15,
        champion_inverted_scrambled_far=0.2,
        bls_threshold=2.1,
        bls_scr_variant_far=0.11,
        bls_identity_far=0.04,
        bls_inverted_far=0.06,
        bls_inverted_scrambled_far=0.07,
        errors=["one non-fatal issue"],
    )
    assert report_id > 0

    rows = store.get_reliability_checks("mh:fh:1")
    assert len(rows) == 1
    row = rows[0]
    assert row["champion_candidate_id"] == 7
    assert row["champion_is_baseline"] is False
    assert row["budget_exhausted"] is False
    assert row["champion_threshold"] == pytest.approx(2.5)
    assert row["bls_inverted_scrambled_far"] == pytest.approx(0.07)
    assert row["errors"] == ["one non-fatal issue"]


def test_persist_reliability_check_uses_report_fields(store):
    report = ReliabilityCheckReport(
        scope_key="mh:fh:1",
        q=0.1,
        champion_is_baseline=False,
        n_stars_total=5,
        n_stars_evaluated=5,
        budget_exhausted=False,
        champion=None,
        bls_baseline=None,
        errors=[],
    )
    report_id = persist_reliability_check(store, "run-1", report)
    rows = store.get_reliability_checks("mh:fh:1")
    assert rows[0]["id"] == report_id
    assert rows[0]["champion_threshold"] is None


def test_reliability_check_freely_re_runnable_no_dedup(store):
    """REQUIRED FIX 4: no dedup guard -- calling insert twice for the same scope/run just
    produces two rows."""
    for _ in range(2):
        store.insert_reliability_check(
            run_id="run-1",
            scope_key="mh:fh:1",
            q=0.1,
            champion_candidate_id=None,
            champion_is_baseline=True,
            n_stars_total=1,
            n_stars_evaluated=1,
            budget_exhausted=False,
            champion_threshold=None,
            champion_scr_variant_far=None,
            champion_identity_far=None,
            champion_inverted_far=None,
            champion_inverted_scrambled_far=None,
            bls_threshold=None,
            bls_scr_variant_far=None,
            bls_identity_far=None,
            bls_inverted_far=None,
            bls_inverted_scrambled_far=None,
        )
    assert len(store.get_reliability_checks("mh:fh:1")) == 2


# ---------------------------------------------------------------------------- leak-proofing


def test_get_active_archive_byte_identical_with_or_without_reliability_checks_rows(store):
    """Isolation regression test: `reliability_checks` rows must never change what
    `get_active_archive` (and therefore archive.py's prompt-facing digest) returns."""
    scope_key = "mh:fh:leak"
    cid = _seed_archive_entry(store, scope_key, 1, "def detect(): pass")

    before = store.get_active_archive(scope_key)

    store.insert_reliability_check(
        run_id="run-1",
        scope_key=scope_key,
        q=0.1,
        champion_candidate_id=cid,
        champion_is_baseline=False,
        n_stars_total=3,
        n_stars_evaluated=3,
        budget_exhausted=False,
        champion_threshold=1.5,
        champion_scr_variant_far=0.1,
        champion_identity_far=0.05,
        champion_inverted_far=0.4,
        champion_inverted_scrambled_far=0.5,
        bls_threshold=1.2,
        bls_scr_variant_far=0.1,
        bls_identity_far=0.05,
        bls_inverted_far=0.1,
        bls_inverted_scrambled_far=0.1,
    )

    after = store.get_active_archive(scope_key)
    assert before == after


# ---------------------------------------------------------------------------- scope_key isolation


def test_reliability_check_enabled_not_in_scope_key_for_signature():
    """Mirrors test_prompting_config_does_not_affect_scope_key: scope_key_for's signature doesn't
    accept a SelectionConfig at all, so `reliability_check_enabled` can never enter the archive
    scope by construction."""
    params = inspect.signature(loop_module.scope_key_for).parameters
    assert "selection_config" not in params
    assert "selection" not in params

    manifest = _manifest()
    funnel_config = FunnelConfig()
    key_a = loop_module.scope_key_for(manifest, funnel_config, seed=1)
    key_b = loop_module.scope_key_for(manifest, funnel_config, seed=1)
    assert key_a == key_b


def test_reliability_check_enabled_does_change_selection_config_hash():
    """The flip side: `reliability_check_enabled` IS covered by `_hash_selection_config`'s
    whole-model-dump hash (used for the --resume mismatch guard), same as every other
    SelectionConfig field -- verify it's not accidentally excluded."""
    off = loop_module._hash_selection_config(SelectionConfig(reliability_check_enabled=False))
    on = loop_module._hash_selection_config(SelectionConfig(reliability_check_enabled=True))
    assert off != on

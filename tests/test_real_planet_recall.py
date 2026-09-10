"""Tests for Phase 5.2 (docs/ROADMAP.md): the event-count-aware real-planet-recall milestone
report (evaluation/real_planet_recall.py). Report-formatting/stratification/banding tests use a
synthetic archive/store fixture, same style as tests/test_run_health.py's `analyze-run` tests."""

from __future__ import annotations

import math

import numpy as np
import pytest

from meridia.data.real_planet_set import Cadence, RealPlanetSet, RealPlanetStar
from meridia.evaluation.completeness_regimes import (
    BENCHMARK_REGIME_CAVEAT,
    BENCHMARK_REGIME_CAVEAT_SHORT,
)

# Deliberately still imported from `real_planet_recall` (not from `completeness_regimes`) even
# though 6.0.4 moved their definitions: this import list IS the back-compat check that the
# re-export keeps every pre-6.0.4 import site working verbatim.
from meridia.evaluation.real_planet_recall import (
    FEW_EVENT_CEILING_HIGH,
    FEW_EVENT_CEILING_LOW,
    FEW_EVENT_LABEL,
    FEW_EVENT_MAX_N,
    MANY_EVENT_LABEL,
    MANY_EVENT_REFERENCE_COMPLETENESS,
    StarRecallRow,
    StratumBandStatus,
    build_real_planet_recall_report,
    format_real_planet_recall_report,
    regime_caveat_text,
    run_real_planet_recall,
    stratum_label_for,
    wilson_interval,
)
from meridia.evaluation.recovery import RealRecoveryStatus
from meridia.evolution.archive import SelectionConfig
from meridia.evolution.store import EvolutionStore

# ---------------------------------------------------------------------------- wilson_interval


def test_wilson_interval_matches_known_closed_form_case():
    # Known closed-form case: n=100, successes=50 (phat=0.5), z=1.96.
    # Wilson center = (phat + z^2/2n) / (1 + z^2/n); half-width from the standard formula.
    n, successes, z = 100, 50, 1.96
    lower, upper = wilson_interval(successes, n, z=z)

    phat = 0.5
    denom = 1 + z**2 / n
    expected_center = (phat + z**2 / (2 * n)) / denom
    expected_margin = (z / denom) * math.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2))
    expected_lower = expected_center - expected_margin
    expected_upper = expected_center + expected_margin

    assert lower == pytest.approx(expected_lower, abs=1e-9)
    assert upper == pytest.approx(expected_upper, abs=1e-9)
    # Sanity: symmetric successes/n=0.5 case should itself be centered near 0.5.
    assert lower < 0.5 < upper


def test_wilson_interval_none_for_zero_stars():
    assert wilson_interval(0, 0) is None


def test_wilson_interval_bounded_in_unit_interval_at_extremes():
    lower, upper = wilson_interval(0, 5)
    assert 0.0 <= lower <= upper <= 1.0
    lower, upper = wilson_interval(5, 5)
    assert 0.0 <= lower <= upper <= 1.0


# ---------------------------------------------------------------------------- stratum_label_for


def test_stratum_label_for_boundary():
    assert stratum_label_for(1) == FEW_EVENT_LABEL
    assert stratum_label_for(2) == FEW_EVENT_LABEL
    assert stratum_label_for(3) == MANY_EVENT_LABEL
    assert stratum_label_for(40) == MANY_EVENT_LABEL


# ---------------------------------------------------------------------------- build_real_planet_recall_report


def _row(tic_id: str, stratum_label: str, recovered: bool) -> StarRecallRow:
    status = RealRecoveryStatus.EXACT if recovered else RealRecoveryStatus.NOT_RECOVERED
    return StarRecallRow(
        tic_id=tic_id,
        n_observed_events=2 if stratum_label == FEW_EVENT_LABEL else 10,
        stratum_label=stratum_label,
        real_status=status.value,
        synthetic_status=RealRecoveryStatus.NOT_RECOVERED.value,
        diverges=False,
    )


def test_few_event_stratum_within_band_passes():
    # 55% recall, squarely inside the 50-60% band.
    rows = [_row(f"t{i}", FEW_EVENT_LABEL, recovered=(i < 11)) for i in range(20)]  # 11/20 = 0.55
    report = build_real_planet_recall_report("scope-1", 1, False, len(rows), rows)
    assert report.few_event_stratum.recall == pytest.approx(0.55)
    assert report.few_event_stratum.band_status == StratumBandStatus.PASS


def test_few_event_stratum_below_band_flags_real_gap():
    rows = [_row(f"t{i}", FEW_EVENT_LABEL, recovered=(i < 4)) for i in range(20)]  # 4/20 = 0.20
    report = build_real_planet_recall_report("scope-2", 1, False, len(rows), rows)
    assert report.few_event_stratum.recall == pytest.approx(0.20)
    assert report.few_event_stratum.band_status == StratumBandStatus.BELOW_BAND


def test_few_event_stratum_above_band_flags_check_for_overfitting_not_a_pure_win():
    rows = [_row(f"t{i}", FEW_EVENT_LABEL, recovered=(i < 18)) for i in range(20)]  # 18/20 = 0.90
    report = build_real_planet_recall_report("scope-3", 1, False, len(rows), rows)
    assert report.few_event_stratum.recall == pytest.approx(0.90)
    assert report.few_event_stratum.band_status == StratumBandStatus.ABOVE_BAND
    assert report.few_event_stratum.band_status != StratumBandStatus.PASS


def test_many_event_stratum_never_banded_regardless_of_recall():
    rows = [_row(f"t{i}", MANY_EVENT_LABEL, recovered=(i < 19)) for i in range(20)]  # 0.95 recall
    report = build_real_planet_recall_report("scope-4", 1, False, len(rows), rows)
    assert report.many_event_stratum.recall == pytest.approx(0.95)
    assert report.many_event_stratum.band_status == StratumBandStatus.NOT_BANDED


def test_stratum_undefined_when_empty():
    report = build_real_planet_recall_report("scope-5", 1, False, 0, [])
    assert report.few_event_stratum.recall is None
    assert report.few_event_stratum.band_status == StratumBandStatus.UNDEFINED
    assert report.many_event_stratum.band_status == StratumBandStatus.UNDEFINED


def test_ceiling_band_constants_match_roadmap_phase_1_5():
    assert FEW_EVENT_CEILING_LOW == pytest.approx(0.50)
    assert FEW_EVENT_CEILING_HIGH == pytest.approx(0.60)


# ---------------------------------------------------------------------------- 6.0.4 regime caveat


def test_regime_caveat_text_few_transit_names_the_50_60_ceiling_not_kepler_parity():
    text = regime_caveat_text(1)
    assert "FEW-TRANSIT" in text
    assert "50%-60%" in text
    # The many-transit reference appears only as the thing this regime is explicitly NOT.
    assert "NOT" in text
    assert ">85%" in text
    # No accidental inflation: the few-transit ceiling must never be stated as the >85% figure.
    assert "~85%" not in text


def test_regime_caveat_text_boundary_matches_few_event_max_n():
    assert "FEW-TRANSIT" in regime_caveat_text(FEW_EVENT_MAX_N)
    assert "MANY-TRANSIT" in regime_caveat_text(FEW_EVENT_MAX_N + 1)


def test_regime_caveat_text_many_transit_disclaims_the_few_transit_ceiling():
    text = regime_caveat_text(12)
    assert "MANY-TRANSIT" in text
    assert "N=12" in text
    assert "does not apply" in text


def test_regime_caveat_text_unknown_n_claims_neither_regime():
    text = regime_caveat_text(None)
    assert "UNKNOWN" in text
    assert "uncalibrated" in text
    assert "FEW-TRANSIT regime" not in text
    assert "MANY-TRANSIT regime" not in text


def test_regime_caveat_percentages_are_derived_from_the_constants_not_retyped():
    text = regime_caveat_text(1)
    assert f"{FEW_EVENT_CEILING_LOW:.0%}" in text
    assert f"{FEW_EVENT_CEILING_HIGH:.0%}" in text
    assert f"{MANY_EVENT_REFERENCE_COMPLETENESS:.0%}" in text


def test_benchmark_regime_caveat_surfaces_the_undefined_finding_honestly():
    """6.0.4's central finding must be stated, not softened: the real-planet set's OPEN stars have
    no N<=2 entries, so the band reports UNDEFINED rather than PASS."""
    assert "UNDEFINED" in BENCHMARK_REGIME_CAVEAT
    assert "ZERO" in BENCHMARK_REGIME_CAVEAT
    assert "not PASS" in BENCHMARK_REGIME_CAVEAT
    assert "no measured few-transit completeness number" in BENCHMARK_REGIME_CAVEAT
    assert "N<=2" in BENCHMARK_REGIME_CAVEAT_SHORT


def test_empty_few_event_stratum_is_formatted_as_undefined_not_as_a_pass():
    report = build_real_planet_recall_report(
        "scope-6", 1, False, 3, [_row("t0", MANY_EVENT_LABEL, recovered=True)]
    )
    text = format_real_planet_recall_report(report)
    assert "NO STARS SCORED" in text
    assert "UNDEFINED, NOT a pass" in text
    assert "PASS --" not in text


def test_real_planet_dataset_currently_has_no_open_few_event_stars():
    """The finding itself, asserted against the real shipped dataset rather than only described in
    prose. If someone later adds a genuine N<=2 open star this test fails LOUDLY -- at which point
    the README/ROADMAP text saying the band is UNDEFINED must be updated too, which is exactly the
    coupling we want."""
    import json
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    data = json.loads((root / "datasets" / "real_planets.json").read_text(encoding="utf-8"))
    open_few = [s for s in data["open"] if s["n_observed_events"] <= FEW_EVENT_MAX_N]
    assert open_few == [], f"open few-event stars now exist ({open_few}); update the 6.0.4 docs"
    sealed_few = [s["tic_id"] for s in data["sealed"] if s["n_observed_events"] <= FEW_EVENT_MAX_N]
    assert sorted(sealed_few) == ["320411045", "332558858"]
    all_stars = data["open"] + data["sealed"]
    assert [s["tic_id"] for s in all_stars if s["n_observed_events"] <= 1] == []


def test_completeness_regimes_module_is_import_light():
    """The whole reason `completeness_regimes.py` exists apart from `real_planet_recall.py`: a
    Streamlit caption must not drag in Archive/EvolutionStore/sandbox/batman. Enforced
    structurally, the same AST style tests/test_llm_prompts.py uses for its quarantine check."""
    import ast
    import pathlib

    import meridia.evaluation.completeness_regimes as cr

    tree = ast.parse(pathlib.Path(cr.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= {"__future__", "enum"}, f"unexpected imports: {sorted(imported)}"


# ---------------------------------------------------------------------------- run_real_planet_recall
# (full orchestration against a real EvolutionStore/Archive fixture, no MAST/network access --
# light_curve_provider is a synthetic in-memory fixture.)


@pytest.fixture
def store(tmp_path):
    s = EvolutionStore(tmp_path / "evolve.db")
    s.init_schema()
    yield s
    s.close()


def _seed_archive_entry(store, scope_key, candidate_id, source_code):
    cid = store.insert_candidate(
        generation=1,
        parent_id=None,
        hypothesis="h",
        source_code=source_code,
        status="stage3",
        run_id="run-1",
    )
    store.insert_archive_entry(
        scope_key, "sig-1", cid, 0.5, 0.1, 0.5, None, None, len(source_code), "active", 1, "run-1"
    )
    return cid


def _real_planet_star(tic_id: str, n_events: int) -> RealPlanetStar:
    return RealPlanetStar(
        tic_id=tic_id,
        toi_id=f"TOI-{tic_id}",
        period_days=3.0,
        epoch_btjd=100.0,
        duration_hours=2.0,
        depth_ppm=3000.0,
        n_observed_events=n_events,
        cadence=Cadence.TWO_MINUTE,
    )


def _light_curve_for(star: RealPlanetStar):
    """A minimal fixture light curve with the star's real transit actually injected -- no MAST."""
    from meridia.evaluation.real_planet_divergence import solve_geometry_for_duration
    from meridia.injection.inject import InjectionParams, inject_transit

    rng = np.random.default_rng(hash(star.tic_id) % (2**31))
    time = np.linspace(0.0, 27.0, 4000)
    flux = 1.0 + 0.0002 * rng.standard_normal(len(time))
    flux_err = np.full(len(time), 0.0002)
    rp_rs = float(np.sqrt(star.depth_ppm / 1.0e6))
    geometry = solve_geometry_for_duration(star.period_days, star.duration_hours, rp_rs)
    params = InjectionParams(
        period_days=star.period_days,
        rp_rs=rp_rs,
        t0_btjd=star.epoch_btjd,
        inclination_deg=geometry.inclination_deg,
        a_rs=geometry.a_rs,
    )
    flux = inject_transit(time, flux, params)
    return time, flux, flux_err


def test_run_real_planet_recall_none_when_archive_empty(store):
    real_planet_set = RealPlanetSet(name="test-set", open=[_real_planet_star("1", 2)], sealed=[])
    report = run_real_planet_recall(
        store, "no-such-scope", SelectionConfig(), 42, real_planet_set, _light_curve_for, 5.0
    )
    assert report is None


def test_run_real_planet_recall_baseline_champion_scores_open_stars_and_surfaces_divergence(store):
    scope_key = "mh:fh:1"
    store.insert_archive_entry(
        scope_key, "sig-baseline", None, 0.4, 0.1, 0.4, None, None, 0, "baseline", 0, "run-1"
    )
    stars = [_real_planet_star("100", 2), _real_planet_star("200", 8)]
    real_planet_set = RealPlanetSet(name="test-set", open=stars, sealed=[])

    report = run_real_planet_recall(
        store, scope_key, SelectionConfig(), 42, real_planet_set, _light_curve_for, 5.0
    )

    assert report is not None
    assert report.champion_is_baseline is True
    assert report.n_stars_total == 2
    assert report.n_stars_scored == 2
    # Every star is scored and has both a real-arm status and a synthetic-twin divergence flag.
    tic_ids = {row.tic_id for row in report.stars}
    assert tic_ids == {"100", "200"}
    for row in report.stars:
        assert row.real_status in {s.value for s in RealRecoveryStatus}
        assert row.synthetic_status in {s.value for s in RealRecoveryStatus}
        assert isinstance(row.diverges, bool)
    # Stratification by observed-event-count landed the two stars in different strata.
    assert report.few_event_stratum.n_stars == 1
    assert report.many_event_stratum.n_stars == 1


def test_run_real_planet_recall_sealed_stars_excluded_without_allow_sealed(store):
    scope_key = "mh:fh:2"
    store.insert_archive_entry(
        scope_key, "sig-baseline", None, 0.4, 0.1, 0.4, None, None, 0, "baseline", 0, "run-1"
    )
    real_planet_set = RealPlanetSet(
        name="test-set", open=[_real_planet_star("100", 2)], sealed=[_real_planet_star("200", 8)]
    )

    report = run_real_planet_recall(
        store, scope_key, SelectionConfig(), 42, real_planet_set, _light_curve_for, 5.0
    )
    assert report.n_stars_total == 1
    assert {row.tic_id for row in report.stars} == {"100"}

    report_sealed = run_real_planet_recall(
        store,
        scope_key,
        SelectionConfig(),
        42,
        real_planet_set,
        _light_curve_for,
        5.0,
        allow_sealed=True,
    )
    assert report_sealed.n_stars_total == 2
    assert {row.tic_id for row in report_sealed.stars} == {"100", "200"}


def test_run_real_planet_recall_rejected_high_fitness_candidate_is_not_champion(store):
    """Phase 5.5-A3 (docs/ROADMAP.md): reproduces the candidate_id=245 incident -- a candidate
    whose promotion attempt was explicitly REJECTED but still has the highest archive fitness
    (exactly what `Archive.best()` would have returned). `run_real_planet_recall` must treat the
    champion as still the baseline, never score the rejected candidate's source against the real-
    planet set."""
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
    store.insert_generation("run-245", 0, None, 0.5, 0.1, False, 0, None)
    store.insert_generation("run-245", 1, None, 0.5, 0.1, False, 1, None)

    real_planet_set = RealPlanetSet(name="test-set", open=[_real_planet_star("100", 2)], sealed=[])

    report = run_real_planet_recall(
        store, scope_key, SelectionConfig(), 42, real_planet_set, _light_curve_for, 5.0
    )

    assert report is not None
    assert report.champion_is_baseline is True
    assert report.champion_candidate_id is None
    assert report.champion_candidate_id != rejected_id


def test_run_real_planet_recall_per_star_failure_is_non_fatal(store):
    scope_key = "mh:fh:3"
    store.insert_archive_entry(
        scope_key, "sig-baseline", None, 0.4, 0.1, 0.4, None, None, 0, "baseline", 0, "run-1"
    )
    stars = [_real_planet_star("100", 2), _real_planet_star("bad", 3)]
    real_planet_set = RealPlanetSet(name="test-set", open=stars, sealed=[])

    def _flaky_provider(star):
        if star.tic_id == "bad":
            raise RuntimeError("simulated light-curve prep failure")
        return _light_curve_for(star)

    report = run_real_planet_recall(
        store, scope_key, SelectionConfig(), 42, real_planet_set, _flaky_provider, 5.0
    )
    assert report is not None
    assert report.n_stars_scored == 2
    assert len(report.errors) == 1
    bad_row = next(r for r in report.stars if r.tic_id == "bad")
    assert bad_row.error is not None
    assert bad_row.real_status == RealRecoveryStatus.NOT_RECOVERED.value

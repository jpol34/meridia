"""Tests for the real Transit Least Squares reference detector
(detectors/reference/tls_reference.py) -- docs/ENDPOINT.md's PRIMARY confirmatory comparator as
of the 2026-09-09 amendment.

Fast tests here use a deliberately SHORT synthetic curve (~10 days, 30-min cadence, ~480 points),
not the full-size ~27-day 2-minute-cadence `synthetic_light_curve` fixture `test_tls_like.py`
uses -- the real package costs ~20s/call on a full sector (measured live, see
`tls_reference.py`'s module docstring), versus the hand-rolled approximation's ~0.7s/call, so
reusing the full-size fixture here would make every "fast" test here several seconds each. Only
the @pytest.mark.slow tests use the full-size fixture, matching real usage."""

from __future__ import annotations

import math

import numpy as np
import pytest

from meridia.detectors.baseline.bls import BLSDetector
from meridia.detectors.reference.tls_reference import TLSReferenceDetector, _depth_ppm
from meridia.evaluation.recovery import RecoveryStatus, classify_recovery
from meridia.evolution.fitness import fitness
from meridia.injection.inject import InjectionParams, inject_transit


def _short_light_curve(noise_seed: int = 5, days: float = 10.0, cadence_minutes: float = 30.0):
    rng = np.random.default_rng(noise_seed)
    time = np.arange(0.0, days, cadence_minutes / 60.0 / 24.0)
    flux = np.ones_like(time) + rng.normal(0.0, 0.0008, size=time.size)
    flux_err = np.full_like(time, 0.0008)
    return time, flux, flux_err


def test_tls_reference_recovers_obvious_signal():
    time, flux, flux_err = _short_light_curve()
    true_period = 2.2
    params = InjectionParams(
        period_days=true_period, rp_rs=0.08, t0_btjd=0.3, inclination_deg=89.0, a_rs=9.0
    )
    injected = inject_transit(time, flux, params)

    result = TLSReferenceDetector().detect(time, injected, flux_err)

    assert len(result.candidates) == 1
    top = result.candidates[0]
    assert abs(top.period_days - true_period) / true_period < 0.01
    assert math.isfinite(top.score)
    assert result.metadata.get("error") is None


def test_tls_reference_depth_ppm_matches_injected_depth():
    """Pins the live-verified `_depth_ppm` convention: TLS's raw `depth` is a flux LEVEL near
    1.0, not the depth fraction, and the mapped `depth_ppm` should land in the right ballpark of
    the injected rp_rs**2 depth (loose tolerance -- this is a convention check, not a precision
    photometry check)."""
    time, flux, flux_err = _short_light_curve(noise_seed=9)
    rp_rs = 0.09
    expected_depth_ppm = (rp_rs**2) * 1e6
    params = InjectionParams(
        period_days=3.1, rp_rs=rp_rs, t0_btjd=0.5, inclination_deg=89.5, a_rs=10.0
    )
    injected = inject_transit(time, flux, params)

    result = TLSReferenceDetector().detect(time, injected, flux_err)

    assert result.candidates
    depth_ppm = result.candidates[0].depth_ppm
    assert depth_ppm is not None
    # Loose factor-of-3 band: real recovered depth is noisy at this cadence/baseline and this
    # test exists to pin the CONVENTION (are we reading the right field/orientation), not to
    # assert precision photometry.
    assert expected_depth_ppm / 3.0 < depth_ppm < expected_depth_ppm * 3.0


def test_depth_ppm_helper_handles_both_conventions_and_edge_cases():
    """Direct unit test of the conversion helper, independent of a live TLS call."""
    assert _depth_ppm(0.9944) == pytest.approx((1.0 - 0.9944) * 1e6)  # flux-level convention
    assert _depth_ppm(0.0056) == pytest.approx(0.0056 * 1e6)  # depth-fraction convention
    assert _depth_ppm(float("nan")) is None
    assert _depth_ppm(-0.1) is None


def test_tls_reference_is_deterministic():
    """Two detect() calls on identical input must produce bit-identical period/T0/score --
    single-threaded TLS uses no RNG, verified live (see module docstring)."""
    time, flux, flux_err = _short_light_curve(noise_seed=3)
    params = InjectionParams(
        period_days=2.7, rp_rs=0.07, t0_btjd=0.4, inclination_deg=89.0, a_rs=9.5
    )
    injected = inject_transit(time, flux, params)

    detector = TLSReferenceDetector()
    r1 = detector.detect(time, injected, flux_err)
    r2 = detector.detect(time, injected, flux_err)

    assert r1.candidates[0].period_days == r2.candidates[0].period_days
    assert r1.candidates[0].epoch_btjd == r2.candidates[0].epoch_btjd
    assert r1.candidates[0].score == r2.candidates[0].score


def test_tls_reference_returns_empty_candidates_on_degenerate_input():
    """A too-short array must resolve to a clean empty-candidates result (a real non-detection),
    never an exception escaping the sandbox-free trusted path and never a fabricated
    zero-score/NaN-period candidate."""
    time, flux, flux_err = _short_light_curve()
    result = TLSReferenceDetector().detect(time[:30], flux[:30], flux_err[:30])

    assert result.candidates == []
    assert result.metadata.get("error") is not None
    assert math.isfinite(result.runtime_seconds)


def test_tls_reference_package_version_is_a_plain_repr_stable_attribute():
    """Adversarial-review finding: run_reference_benchmark's row-cache key is
    repr(sorted(vars(detector).items())), so package_version must be a plain instance attribute
    (not e.g. a lazily-resolved property or a config object) -- confirms it round-trips through
    vars() as an ordinary string."""
    detector = TLSReferenceDetector()
    assert "package_version" in vars(detector)
    assert isinstance(detector.package_version, str)
    assert detector.package_version  # non-empty
    # repr(sorted(vars(...).items())) must not raise and must be a plain string.
    assert isinstance(repr(sorted(vars(detector).items())), str)


@pytest.mark.slow
def test_tls_reference_runtime_on_full_sector(synthetic_light_curve):
    """Cost-regression tripwire, not a contract -- the reference path has no per-star budget
    (stage3_rows_for_trusted_detector runs trusted and in-process, unlike the sandboxed funnel's
    20s cap). Bound set from the live 2026-09-09 measurement (~20s/call at this module's chosen
    defaults) with generous headroom."""
    time, flux, flux_err = synthetic_light_curve
    result = TLSReferenceDetector().detect(time, flux, flux_err)
    assert result.runtime_seconds < 90.0


@pytest.mark.slow
def test_tls_reference_fitness_not_below_bls_on_synthetic_set():
    """F(q=0.1) for the real-TLS reference must be >= BLS's on a pinned synthetic multi-star set
    (weak + moderate injections, per-star controls) -- mirrors test_tls_like.py's equivalent
    test. Smaller star count than that test (3 vs 5) given the real package's much higher
    per-call cost."""
    q = 0.1
    detectors = {"tls": TLSReferenceDetector(), "bls": BLSDetector()}
    rows: dict[str, list[dict]] = {"tls": [], "bls": []}

    for star_idx in range(3):
        rng = np.random.default_rng(8000 + star_idx)
        time = np.arange(0.0, 27.0, 2.0 / 60.0 / 24.0)
        flux = np.ones_like(time) + rng.normal(0.0, 0.0005, size=time.size)
        flux_err = np.full_like(time, 0.0005)
        period = float(rng.uniform(2.5, 8.5))
        t0 = float(rng.uniform(0.5, 2.0))

        for name, det in detectors.items():
            for case, rp_rs in (("weak", 0.025), ("moderate", 0.06)):
                params = InjectionParams(
                    period_days=period, rp_rs=rp_rs, t0_btjd=t0, inclination_deg=89.5, a_rs=12.0
                )
                detected = det.detect(time, inject_transit(time, flux, params), flux_err)
                if not detected.candidates:
                    rows[name].append(
                        {
                            "tic_id": f"star{star_idx}",
                            "seed": 1,
                            "case": case,
                            "status": "not_recovered",
                            "top_score": None,
                        }
                    )
                    continue
                top = detected.candidates[0]
                status = classify_recovery(period, top.period_days)
                rows[name].append(
                    {
                        "tic_id": f"star{star_idx}",
                        "seed": 1,
                        "case": case,
                        "status": status.value
                        if status != RecoveryStatus.NOT_RECOVERED
                        else "not_recovered",
                        "top_score": top.score,
                    }
                )
            control = det.detect(time, flux, flux_err)
            control_score = control.candidates[0].score if control.candidates else None
            rows[name].append(
                {
                    "tic_id": f"star{star_idx}",
                    "seed": 1,
                    "case": "control",
                    "status": None,
                    "top_score": control_score,
                }
            )

    f_tls = fitness(rows["tls"], q)
    f_bls = fitness(rows["bls"], q)
    assert f_tls is not None and f_bls is not None
    assert f_tls >= f_bls

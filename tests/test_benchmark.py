from __future__ import annotations

import numpy as np
import pytest

from transitforge.detectors.baseline.bls import BLSDetector
from transitforge.evaluation.benchmark import BenchmarkCase, run_benchmark
from transitforge.injection.inject import InjectionParams
from transitforge.injection.sampling import GRAZING_RP_RS, sample_grazing_impact_param


def _light_curve():
    rng = np.random.default_rng(1234)
    time = np.arange(0.0, 27.0, 2.0 / 60.0 / 24.0)
    flux = np.ones_like(time) + rng.normal(0.0, 0.0005, size=time.size)
    flux_err = np.full_like(time, 0.0005)
    return time, flux, flux_err


def _base_params(time):
    return InjectionParams(
        period_days=3.5,
        rp_rs=0.1,
        t0_btjd=float(time[0]) + 0.5,
        inclination_deg=89.0,
        a_rs=9.7,
        seed=42,
    )


def test_run_benchmark_impact_param_override_changes_inclination_not_period():
    time, flux, flux_err = _light_curve()
    base_params = _base_params(time)
    grazing_b = sample_grazing_impact_param(
        "12345", seed=42, period_days=base_params.period_days, a_rs=base_params.a_rs
    )
    assert grazing_b is not None

    cases = (BenchmarkCase("grazing", rp_rs=GRAZING_RP_RS, impact_param=grazing_b),)
    df = run_benchmark(time, flux, flux_err, base_params, BLSDetector(), cases=cases)

    row = df.iloc[0]
    assert row["case"] == "grazing"
    assert row["injected_rp_rs"] == GRAZING_RP_RS
    # true_period_days is unaffected by the impact-parameter override -- only inclination changes.
    assert row["true_period_days"] == pytest.approx(base_params.period_days)


def test_run_benchmark_impact_param_none_preserves_existing_behavior():
    time, flux, flux_err = _light_curve()
    base_params = _base_params(time)
    cases = (BenchmarkCase("easy", rp_rs=0.12),)

    df = run_benchmark(time, flux, flux_err, base_params, BLSDetector(), cases=cases)
    assert df.iloc[0]["case"] == "easy"


def test_run_benchmark_rejects_impact_param_at_or_above_a_rs():
    time, flux, flux_err = _light_curve()
    base_params = _base_params(time)
    cases = (BenchmarkCase("invalid", rp_rs=0.12, impact_param=base_params.a_rs),)

    with pytest.raises(ValueError, match="impact_param"):
        run_benchmark(time, flux, flux_err, base_params, BLSDetector(), cases=cases)

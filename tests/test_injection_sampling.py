from __future__ import annotations

import numpy as np

from transitforge.injection.sampling import (
    _DURATION_CHECK_RP_RS,
    _DURATION_MAX_DAYS,
    _DURATION_MIN_DAYS,
    _GRAZING_IMPACT_PARAM_MAX,
    _GRAZING_IMPACT_PARAM_MIN,
    _IMPACT_PARAM_MAX,
    _PERIOD_MAX_DAYS,
    _PERIOD_MIN_DAYS,
    GRAZING_RP_RS,
    _a_rs_from_period,
    _transit_duration_days,
    sample_base_params,
    sample_grazing_impact_param,
)


def _time_array():
    return np.arange(0.0, 27.0, 2.0 / 60.0 / 24.0)


def test_sample_base_params_is_deterministic():
    time = _time_array()
    a = sample_base_params("12345", time, seed=42)
    b = sample_base_params("12345", time, seed=42)
    assert a == b


def test_sample_base_params_differs_by_tic_id_and_seed():
    time = _time_array()
    a = sample_base_params("111", time, seed=42)
    b = sample_base_params("222", time, seed=42)
    c = sample_base_params("111", time, seed=43)
    assert a != b
    assert a != c


def test_sample_base_params_geometry_within_bounds_across_many_stars():
    time = _time_array()
    for i in range(50):
        params = sample_base_params(str(i), time, seed=7)

        assert _PERIOD_MIN_DAYS <= params.period_days <= _PERIOD_MAX_DAYS
        assert params.t0_btjd >= time[0]
        assert params.t0_btjd <= time[0] + params.period_days

        b = params.a_rs * np.cos(np.radians(params.inclination_deg))
        assert 0.0 <= b <= _IMPACT_PARAM_MAX + 1e-9

        duration = _transit_duration_days(params.period_days, params.a_rs, b, _DURATION_CHECK_RP_RS)
        assert _DURATION_MIN_DAYS <= duration <= _DURATION_MAX_DAYS


def test_sample_grazing_impact_param_is_deterministic():
    a = sample_grazing_impact_param("12345", seed=42, period_days=3.5, a_rs=9.7)
    b = sample_grazing_impact_param("12345", seed=42, period_days=3.5, a_rs=9.7)
    assert a == b
    assert a is not None


def test_sample_grazing_impact_param_differs_by_tic_id_and_seed():
    a = sample_grazing_impact_param("111", seed=42, period_days=3.5, a_rs=9.7)
    b = sample_grazing_impact_param("222", seed=42, period_days=3.5, a_rs=9.7)
    c = sample_grazing_impact_param("111", seed=43, period_days=3.5, a_rs=9.7)
    assert a != b
    assert a != c


def test_sample_grazing_impact_param_independent_of_non_grazing_draw():
    # Salted differently from _stable_seed's plain (tic_id, seed) draw -- shouldn't collide with
    # the non-grazing b sampled by sample_base_params for the same star/seed.
    time = np.arange(0.0, 27.0, 2.0 / 60.0 / 24.0)
    base = sample_base_params("12345", time, seed=42)
    base_b = base.a_rs * np.cos(np.radians(base.inclination_deg))
    grazing_b = sample_grazing_impact_param(
        "12345", seed=42, period_days=base.period_days, a_rs=base.a_rs
    )
    assert grazing_b is not None
    assert grazing_b != base_b


def test_sample_grazing_impact_param_within_bounds_across_many_stars_and_periods():
    for i in range(50):
        for period_days in (_PERIOD_MIN_DAYS, 5.0, _PERIOD_MAX_DAYS):
            a_rs = _a_rs_from_period(period_days)
            b = sample_grazing_impact_param(str(i), seed=7, period_days=period_days, a_rs=a_rs)
            assert b is not None
            assert _GRAZING_IMPACT_PARAM_MIN <= b <= _GRAZING_IMPACT_PARAM_MAX
            assert b < a_rs

            duration = _transit_duration_days(period_days, a_rs, b, GRAZING_RP_RS)
            assert _DURATION_MIN_DAYS <= duration <= _DURATION_MAX_DAYS


def test_sample_grazing_impact_param_none_when_a_rs_too_small():
    # a_rs below _GRAZING_IMPACT_PARAM_MIN can never admit a valid b < a_rs.
    assert sample_grazing_impact_param("12345", seed=42, period_days=2.0, a_rs=0.5) is None

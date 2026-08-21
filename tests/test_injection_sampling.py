from __future__ import annotations

import numpy as np

from transitforge.injection.sampling import (
    _DURATION_CHECK_RP_RS,
    _DURATION_MAX_DAYS,
    _DURATION_MIN_DAYS,
    _IMPACT_PARAM_MAX,
    _PERIOD_MAX_DAYS,
    _PERIOD_MIN_DAYS,
    _transit_duration_days,
    sample_base_params,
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

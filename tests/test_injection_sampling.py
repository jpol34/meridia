from __future__ import annotations

import numpy as np

from meridia.injection.sampling import (
    _DURATION_CHECK_RP_RS_MAX,
    _DURATION_CHECK_RP_RS_MIN,
    _DURATION_MAX_DAYS,
    _DURATION_MIN_DAYS,
    _IMPACT_PARAM_MAX,
    _PERIOD_MAX_DAYS,
    _PERIOD_MIN_DAYS,
    _transit_duration_days,
    impact_parameter_from_inclination,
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

        b = impact_parameter_from_inclination(
            params.a_rs, params.inclination_deg, params.ecc, params.w_deg
        )
        assert 0.0 <= b <= _IMPACT_PARAM_MAX + 1e-9

        # Both extreme benchmark rp_rs cases must clear the duration grid -- not just the
        # largest, which only guards the upper bound (the smallest can fall below the minimum
        # once b is allowed to approach 1, since duration shrinks with both smaller rp_rs and
        # larger b).
        duration_lo = _transit_duration_days(
            params.period_days, params.a_rs, b, _DURATION_CHECK_RP_RS_MIN, params.ecc, params.w_deg
        )
        duration_hi = _transit_duration_days(
            params.period_days, params.a_rs, b, _DURATION_CHECK_RP_RS_MAX, params.ecc, params.w_deg
        )
        # duration_lo clamps to 0.0 (via _transit_duration_days's max(..., 0.0) guard) for a
        # geometrically grazing-to-nonexistent transit (b beyond 1+rp_rs), so this bound also
        # rules out a phantom (zero-depth) accepted sample for the smallest benchmark case.
        assert _DURATION_MIN_DAYS <= duration_lo
        assert duration_hi <= _DURATION_MAX_DAYS

        u1, u2 = params.limb_dark_coeffs
        assert u1 > 0.0
        assert u1 + u2 < 1.0
        assert u1 + 2.0 * u2 > 0.0

        assert 0.0 <= params.ecc <= 0.4
        assert 0.0 <= params.w_deg <= 360.0


def test_sample_base_params_varies_ecc_limb_dark_and_impact_parameter_across_seeds():
    time = _time_array()
    eccs, w_degs, u1s, u2s, bs = [], [], [], [], []
    for seed in range(200):
        params = sample_base_params("TIC1", time, seed=seed)
        eccs.append(params.ecc)
        w_degs.append(params.w_deg)
        u1, u2 = params.limb_dark_coeffs
        u1s.append(u1)
        u2s.append(u2)
        bs.append(
            impact_parameter_from_inclination(
                params.a_rs, params.inclination_deg, params.ecc, params.w_deg
            )
        )

    # Real variation, not a constant carried over from the old fixed (0.3, 0.2)/0.0 defaults.
    assert len(set(eccs)) > 100
    assert len(set(w_degs)) > 100
    assert len(set(u1s)) > 100
    assert len(set(u2s)) > 100
    assert len(set(round(b, 6) for b in bs)) > 100

    # Grazing transits (b close to 1) must actually be reachable across a realistic seed range,
    # not just theoretically allowed by the sampling bound.
    assert max(bs) > 0.9
    # Some real eccentricity must show up too (not every draw landing near 0).
    assert max(eccs) > 0.1


def test_transit_duration_days_eccentric_factor_reduces_to_circular_at_zero_eccentricity():
    period_days, a_rs, b, rp_rs = 5.0, 12.0, 0.3, 0.06
    circular = _transit_duration_days(period_days, a_rs, b, rp_rs)
    explicit_zero_ecc = _transit_duration_days(period_days, a_rs, b, rp_rs, ecc=0.0, w_deg=123.0)
    assert circular == explicit_zero_ecc


def test_impact_parameter_from_inclination_round_trips_through_sampling():
    """The eccentric b<->inclination relation used both by sample_base_params (b -> inclination)
    and funnel.py (inclination -> b, when recomputing for an overridden rp_rs) must agree with
    itself: solving for inclination given a b, then solving for b given that inclination, must
    recover the original b."""
    from meridia.injection.sampling import _inclination_from_impact_parameter

    a_rs, ecc, w_deg = 10.0, 0.25, 210.0
    for b in (0.0, 0.2, 0.5, 0.8, 0.95):
        inclination_deg = _inclination_from_impact_parameter(b, a_rs, ecc, w_deg)
        assert inclination_deg is not None
        recovered_b = impact_parameter_from_inclination(a_rs, inclination_deg, ecc, w_deg)
        assert abs(recovered_b - b) < 1e-9

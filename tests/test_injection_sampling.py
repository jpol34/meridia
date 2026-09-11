from __future__ import annotations

import numpy as np

from meridia.injection.sampling import (
    _DURATION_CHECK_RP_RS_MAX,
    _DURATION_CHECK_RP_RS_MIN,
    _DURATION_MAX_DAYS,
    _DURATION_MIN_DAYS,
    _IMPACT_PARAM_MAX,
    _PERIOD_BIN_EDGES,
    _PERIOD_MAX_DAYS,
    _PERIOD_MIN_DAYS,
    _PERIOD_STRATA,
    _period_bin_bounds,
    _transit_duration_days,
    impact_parameter_from_inclination,
    sample_base_params,
)


def _time_array():
    return np.arange(0.0, 27.0, 2.0 / 60.0 / 24.0)


def test_period_bounds_match_documented_intended_range():
    """Regression pin: these constants were hardcoded to a wrong [2,10] range since the
    project's first commit, contradicting this module's own docstring/comments and
    BLSDetector's actual [0.5,15] day search grid. Guard against silently reintroducing that
    bug."""
    assert _PERIOD_MIN_DAYS == 0.5
    assert _PERIOD_MAX_DAYS == 15.0


def test_period_bin_edges_span_full_range_log_spaced():
    assert len(_PERIOD_BIN_EDGES) == _PERIOD_STRATA + 1
    assert _PERIOD_BIN_EDGES[0] == _PERIOD_MIN_DAYS
    assert _PERIOD_BIN_EDGES[-1] == _PERIOD_MAX_DAYS
    assert all(a < b for a, b in zip(_PERIOD_BIN_EDGES, _PERIOD_BIN_EDGES[1:], strict=False))


def test_period_bin_assignment_is_deterministic_and_covers_all_bins():
    tic_ids = [str(i) for i in range(500)]
    bins_seen = set()
    for tic_id in tic_ids:
        lo, hi = _period_bin_bounds(tic_id, seed=7)
        again_lo, again_hi = _period_bin_bounds(tic_id, seed=7)
        assert (lo, hi) == (again_lo, again_hi)
        bins_seen.add((lo, hi))

    # With 500 stars across 8 bins, every bin should get proportional (not zero) representation --
    # a plain uniform draw over the full range could, by chance, leave a bin empty at small
    # manifest sizes, which is exactly the gap stratification exists to close.
    assert len(bins_seen) == _PERIOD_STRATA


def test_stratified_period_sampling_gives_each_bin_proportional_representation():
    time = _time_array()
    bin_counts = {i: 0 for i in range(_PERIOD_STRATA)}
    n_stars = 800
    for i in range(n_stars):
        tic_id = f"TIC{i}"
        params = sample_base_params(tic_id, time, seed=99)
        lo, hi = _period_bin_bounds(tic_id, seed=99)
        assert lo <= params.period_days <= hi
        bin_index = list(_PERIOD_BIN_EDGES).index(lo)
        bin_counts[bin_index] += 1

    expected_per_bin = n_stars / _PERIOD_STRATA
    for count in bin_counts.values():
        assert count > 0
        # Loose tolerance -- this is a proportional-representation smoke check (each bin gets a
        # real, non-trivial share), not a precise uniformity test on the hash distribution.
        assert abs(count - expected_per_bin) < 0.5 * expected_per_bin


def test_worst_bin_raw_acceptance_rate_matches_simulated_figure():
    """Direct assertion on the RAW (single-draw, no retry) acceptance fraction for the shortest-
    period bin (P in [0.5, ~0.76)), the worst case since short periods give the smallest a_rs and
    thus the tightest duration-bound margin. Asserting only 'sample_base_params still succeeds
    within _MAX_SAMPLE_ATTEMPTS' is a worthless regression guard at 84% raw acceptance vs. 200
    retries (a real regression could nearly halve the raw rate and the retry loop would still
    always eventually succeed, masking the regression). This bypasses the retry loop and measures
    the underlying per-draw accept/reject rate directly against the adversarially-reviewed
    200k-draw simulation figure (84.0%)."""
    from meridia.injection.sampling import (
        _a_rs_from_period,
        _inclination_from_impact_parameter,
        _sample_eccentricity,
        _sample_limb_dark_coeffs,
    )

    worst_bin_lo, worst_bin_hi = float(_PERIOD_BIN_EDGES[0]), float(_PERIOD_BIN_EDGES[1])
    rng = np.random.default_rng(12345)

    n_draws = 20000
    accepted = 0
    for _ in range(n_draws):
        period_days = float(rng.uniform(worst_bin_lo, worst_bin_hi))
        a_rs = _a_rs_from_period(period_days)
        b = float(rng.uniform(0.0, _IMPACT_PARAM_MAX))
        ecc, w_deg = _sample_eccentricity(rng)
        _sample_limb_dark_coeffs(rng)

        inclination_deg = _inclination_from_impact_parameter(b, a_rs, ecc, w_deg)
        if inclination_deg is None:
            continue

        duration_lo = _transit_duration_days(
            period_days, a_rs, b, _DURATION_CHECK_RP_RS_MIN, ecc, w_deg
        )
        duration_hi = _transit_duration_days(
            period_days, a_rs, b, _DURATION_CHECK_RP_RS_MAX, ecc, w_deg
        )
        if _DURATION_MIN_DAYS <= duration_lo and duration_hi <= _DURATION_MAX_DAYS:
            accepted += 1

    acceptance_rate = accepted / n_draws
    assert abs(acceptance_rate - 0.84) < 0.05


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

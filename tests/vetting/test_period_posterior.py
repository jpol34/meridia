"""Tests for `meridia.vetting.period_posterior` (roadmap item 6.0.2).

Physics constants are re-derived independently inside the tests (from `astropy.constants`,
not from the module's own module-level constants) wherever a test claims to cross-check the
module's arithmetic, so a change to the module's constants cannot silently move both sides.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from astropy import constants as const

from meridia.data.quality_gaps import QualityGapIntervals
from meridia.vetting.period_posterior import (
    DEFAULT_DENSITY_PRIOR_SOLAR_RANGE,
    circular_period_days,
    eccentricity_bias_factor_range,
    period_posterior_from_shape,
)

_SECONDS_PER_DAY = 86400.0


def _independent_period_days(
    b: float, rp_rs: float, duration_days: float, rho_solar: float
) -> float:
    """Hand-rolled P_circ, deriving G and RHO_SUN from astropy directly (not via the module)."""
    g_si = const.G.value
    rho_sun = const.M_sun.value / ((4.0 / 3.0) * math.pi * const.R_sun.value**3)
    t14_seconds = duration_days * _SECONDS_PER_DAY
    v_prime = 2.0 * math.sqrt((1.0 + rp_rs) ** 2 - b**2) / t14_seconds
    return (8.0 * math.pi**2 * g_si / 3.0) * (rho_solar * rho_sun) / v_prime**3 / _SECONDS_PER_DAY


# --- 1. Hand-computable analytic case -------------------------------------------------------


def test_solar_density_zero_impact_tiny_planet_gives_366_to_368_days():
    """T14 = 13 hr, rp_rs -> 0, b = 0, rho = 1 solar. The precise Wang et al. formula lands at
    ~367.2 days -- NOT exactly 365.25 -- because RHO_SUN is the mean solar density using the
    nominal solar radius. Cross-checked two independent ways."""
    duration_days = 13.0 / 24.0
    depth_ppm = 1e-6  # rp_rs = 1e-6, effectively zero but never literally zero

    rp_rs = math.sqrt(depth_ppm / 1e6)
    module_period = circular_period_days(
        b=0.0, rp_rs=rp_rs, duration_days=duration_days, stellar_density_solar=1.0
    )
    hand_period = _independent_period_days(0.0, rp_rs, duration_days, 1.0)

    assert module_period == pytest.approx(hand_period, rel=1e-12)
    # Third, fully-closed-form cross-check: for rp_rs = b = 0, v' = 2/T14 so v'^3 = 8/T14^3 and
    # P = (8 pi^2 G / 3) * rho * T14^3 / 8 = (pi^2 G / 3) * rho * T14^3.
    closed_form = (
        math.pi**2
        / 3.0
        * const.G.value
        * (const.M_sun.value / ((4.0 / 3.0) * math.pi * const.R_sun.value**3))
        * (duration_days * _SECONDS_PER_DAY) ** 3
        / _SECONDS_PER_DAY
    )
    # rel=1e-5 rather than machine precision: the closed form drops the (1 + rp_rs)**3 chord
    # term, which at rp_rs = 1e-6 differs by ~3e-6 in relative terms.
    assert module_period == pytest.approx(closed_form, rel=1e-5)
    assert module_period == pytest.approx(366.8, rel=0.01)


# --- 2. Second hand-computed point -----------------------------------------------------------


def test_nonzero_impact_parameter_and_radius_ratio_matches_hand_calculation():
    duration_days = 0.25
    rp_rs = 0.1
    b = 0.5
    rho_solar = 3.0

    expected = _independent_period_days(b, rp_rs, duration_days, rho_solar)
    got = circular_period_days(b, rp_rs, duration_days, rho_solar)

    assert got == pytest.approx(expected, rel=1e-12)
    # Sanity on the chord term: b=0.5 shortens the chord vs b=0, so the period must be longer.
    assert got > circular_period_days(0.0, rp_rs, duration_days, rho_solar)


# --- 3. Minimum-period bound direction (the sign-error guard) --------------------------------


@pytest.mark.parametrize("lower_bound_solar", [0.02, 0.1, 0.5, 2.0])
def test_period_min_tracks_density_prior_lower_bound_direction(lower_bound_solar):
    """P_circ is DIRECTLY proportional to rho at fixed v', so period_min (which comes from
    b=0 combined with the prior's LOWER density bound) must DECREASE as that lower bound
    decreases. This is the test that would catch an inverted-proportionality sign error."""
    duration_days = 0.4
    depth_ppm = 5000.0

    # Narrow Gaussians centred just above the intended lower bound; the effective grid lower
    # bound is mean - 5*std, so scaling the mean scales the lower bound proportionally.
    results = {}
    for scale in (lower_bound_solar, lower_bound_solar * 4.0):
        res = period_posterior_from_shape(
            duration_days=duration_days,
            depth_ppm=depth_ppm,
            stellar_density_solar=(scale, scale * 0.05),
        )
        results[scale] = res.period_min_days

    lower, higher = sorted(results)
    assert results[lower] < results[higher]
    # Direct proportionality: a 4x denser star gives a ~4x longer minimum period.
    assert results[higher] / results[lower] == pytest.approx(4.0, rel=0.05)


# --- 4. Ordering sanity ----------------------------------------------------------------------


def test_quantile_ordering_and_no_absurdly_short_minimum_under_broad_default_prior():
    res = period_posterior_from_shape(duration_days=0.4, depth_ppm=5000.0)

    assert res.period_min_days > 0
    assert res.period_min_days <= res.period_p16_days
    assert res.period_p16_days <= res.period_median_days
    assert res.period_median_days <= res.period_p84_days

    # The broad default prior's lower density bound is 0.05 solar; even there, a 0.4-day
    # transit implies a period of many days, not the sub-0.5-day absurdity a narrow
    # solar-centred prior produced in review.
    assert res.period_min_days > 0.5
    expected_min = _independent_period_days(
        0.0, math.sqrt(5000.0 / 1e6), 0.4, DEFAULT_DENSITY_PRIOR_SOLAR_RANGE[0]
    )
    assert res.period_min_days == pytest.approx(expected_min, rel=0.05)


# --- 5. Monotonicity in duration -------------------------------------------------------------


def test_shorter_duration_gives_shorter_median_period():
    medians = [
        period_posterior_from_shape(
            duration_days=d, depth_ppm=5000.0, stellar_density_solar=(1.0, 0.1)
        ).period_median_days
        for d in (0.10, 0.15, 0.20, 0.30, 0.40)
    ]
    assert medians == sorted(medians)
    assert medians[0] < medians[-1]


# --- 6. No-second-transit exclusion (REQUIRED FIX 3) -----------------------------------------


def test_second_transit_exclusion_zeroes_short_period_mass():
    """Shape-implied fastest period is ~1.6 d here; a 27-day baseline would have shown many
    further transits, so all of that short-period support must be removed."""
    duration_days = 0.1
    depth_ppm = 5000.0
    baseline = 27.0

    unconstrained = period_posterior_from_shape(
        duration_days=duration_days,
        depth_ppm=depth_ppm,
        stellar_density_solar=(1.0, 0.1),
    )
    assert unconstrained.second_transit_excluded_short_periods is False
    assert unconstrained.period_min_days < baseline / 2.0

    constrained = period_posterior_from_shape(
        duration_days=duration_days,
        depth_ppm=depth_ppm,
        stellar_density_solar=(1.0, 0.1),
        observation_baseline_days=baseline,
        epoch_btjd=1500.0,
    )
    assert constrained.second_transit_excluded_short_periods is True
    assert constrained.period_min_days > baseline / 2.0
    assert constrained.period_median_days > unconstrained.period_median_days

    # The exclusion is reflected in the returned grid, not just in a flag: every bin at or
    # below the half-baseline bound carries zero density.
    short = constrained.period_days_grid <= baseline / 2.0
    assert short.sum() > 10, "excluded region must be present-and-zeroed, not merely off-grid"
    assert constrained.period_days_grid.min() < constrained.period_min_days
    assert np.all(np.isneginf(constrained.log_prob_density[short]))
    assert np.isfinite(constrained.log_prob_density[~short]).any()


def test_second_transit_exclusion_is_gap_aware_when_gaps_supplied():
    """With an explicit window, an epoch landing inside a real quality gap does NOT count as a
    missed detection, so a period the naive bound would exclude can survive."""
    duration_days = 0.1
    epoch = 1500.0
    start = 1495.0
    baseline = 20.0
    # One transit at epoch + 6 d = 1506.0; blanket the whole rest of the window in gaps so only
    # that first repeat could ever have been seen -- then gap it too.
    gaps = QualityGapIntervals(
        bitmask=65535,
        n_cadences_total=0,
        n_cadences_excluded=0,
        gap_start_times=np.array([1500.5]),
        gap_end_times=np.array([1515.0]),
        total_gap_days=14.5,
    )
    with_gaps = period_posterior_from_shape(
        duration_days=duration_days,
        depth_ppm=5000.0,
        stellar_density_solar=(1.0, 0.1),
        observation_baseline_days=baseline,
        observation_start_btjd=start,
        epoch_btjd=epoch,
        quality_gaps=gaps,
    )
    without_gaps = period_posterior_from_shape(
        duration_days=duration_days,
        depth_ppm=5000.0,
        stellar_density_solar=(1.0, 0.1),
        observation_baseline_days=baseline,
        observation_start_btjd=start,
        epoch_btjd=epoch,
    )
    # Gap awareness can only ever RESTORE support, never remove it.
    assert with_gaps.period_min_days <= without_gaps.period_min_days


# --- 7. Period cap truncation (REQUIRED FIX 4) -----------------------------------------------


def test_truncated_mass_fraction_is_reported_when_cap_bites():
    kwargs = dict(duration_days=0.4, depth_ppm=5000.0, stellar_density_solar=(20.0, 4.0))

    generous = period_posterior_from_shape(period_cap_days=100000.0, **kwargs)
    tight = period_posterior_from_shape(period_cap_days=100.0, **kwargs)

    assert tight.truncated_mass_fraction > 0.05
    assert generous.truncated_mass_fraction < tight.truncated_mass_fraction
    assert 0.0 <= generous.truncated_mass_fraction <= 1.0
    # The old 100-day default really does truncate real mass for a plausible M-dwarf host.
    assert tight.period_days_grid.max() <= 100.0


def test_default_cap_is_generous_enough_for_real_monotransit_periods():
    """Real TESS monotransits run to 100-1000+ days (TOI-4465b ~102 d), so the default cap must
    not sit at 100."""
    res = period_posterior_from_shape(duration_days=0.4, depth_ppm=5000.0)
    assert res.period_days_grid.max() > 1000.0


# --- 8. Eccentricity bias factor (REQUIRED FIX 5) --------------------------------------------


@pytest.mark.parametrize("e_max", [0.0, 0.2, 0.4, 0.7])
def test_eccentricity_bias_factor_range_matches_independent_derivation(e_max):
    """g(e, omega) = (1 + e sin omega)/sqrt(1-e^2); P_true = P_inferred * g**3. Derive the
    omega-extremes numerically rather than reusing the module's closed form."""
    omegas = np.linspace(0.0, 2.0 * math.pi, 200001)
    g = (1.0 + e_max * np.sin(omegas)) / math.sqrt(1.0 - e_max**2)
    expected = (float((g**3).min()), float((g**3).max()))

    got = eccentricity_bias_factor_range(e_max)
    assert got[0] == pytest.approx(expected[0], rel=1e-6)
    assert got[1] == pytest.approx(expected[1], rel=1e-6)
    # Reciprocal-symmetric about 1, so it is equally the range of g**-3.
    assert got[0] * got[1] == pytest.approx(1.0, rel=1e-12)


def test_eccentricity_bias_is_reported_numerically_on_the_result():
    res = period_posterior_from_shape(duration_days=0.4, depth_ppm=5000.0, eccentricity_e_max=0.4)
    assert res.eccentricity_bias_factor_range[0] == pytest.approx(0.2805658, rel=1e-5)
    assert res.eccentricity_bias_factor_range[1] == pytest.approx(3.5642255, rel=1e-5)
    assert "0.4" in res.eccentricity_bias_note
    assert "T14" in res.eccentricity_bias_note


# --- 9. N=2 alias behaviour ------------------------------------------------------------------


def test_duotransit_alias_comb_and_weighting():
    duration_days = 0.4
    depth_ppm = 5000.0
    density = (1.0, 0.1)

    continuous = period_posterior_from_shape(
        duration_days=duration_days, depth_ppm=depth_ppm, stellar_density_solar=density
    )
    # Choose an observed gap that is exactly 3x the continuous posterior's MODE, so alias n=3
    # lands on the density peak by construction and must take the largest weight.
    mode_period = float(continuous.period_days_grid[int(np.argmax(continuous.log_prob_density))])
    observed = 3.0 * mode_period

    res = period_posterior_from_shape(
        duration_days=duration_days,
        depth_ppm=depth_ppm,
        stellar_density_solar=density,
        n_transits_observed=2,
        observed_period_days=observed,
        max_period_alias_n=6,
    )

    assert res.n_transits_observed == 2
    assert res.period_aliases_days is not None
    assert res.period_aliases_days == pytest.approx([observed / n for n in range(1, 7)])

    density_at_alias = np.interp(
        np.asarray(res.period_aliases_days),
        res.period_days_grid,
        np.exp(res.log_prob_density),
        left=0.0,
        right=0.0,
    )
    best = int(np.argmax(density_at_alias))
    assert best + 1 == 3  # alias n=3, sitting on the continuous posterior's mode
    # The reported summary period must be one of the discrete aliases, not a continuous value.
    assert min(abs(res.period_median_days - a) for a in res.period_aliases_days) < 1e-9


def test_duotransit_requires_observed_period():
    with pytest.raises(ValueError, match="observed_period_days is required"):
        period_posterior_from_shape(duration_days=0.4, depth_ppm=5000.0, n_transits_observed=2)


def test_duotransit_alias_pruning_removes_aliases_with_observable_missed_transits():
    """Coverage asserted and no gaps supplied -> coverage treated as continuous, so every
    intermediate epoch of an n>1 alias would have been seen and only n=1 survives."""
    observed = 8.0
    res = period_posterior_from_shape(
        duration_days=0.1,
        depth_ppm=5000.0,
        stellar_density_solar=(1.0, 0.1),
        n_transits_observed=2,
        observed_period_days=observed,
        observation_baseline_days=27.0,
        epoch_btjd=1495.0,
        max_period_alias_n=6,
    )
    assert res.period_aliases_days == pytest.approx([observed])
    assert res.second_transit_excluded_short_periods is True


def test_duotransit_alias_survives_when_its_missed_transit_lands_in_a_gap():
    """n=2 implies one intermediate transit at epoch + 4 d. Put a quality gap there and the
    alias must survive -- this is the gap-aware refinement, reusing quality_gaps' machinery."""
    observed = 8.0
    epoch = 1495.0
    gaps = QualityGapIntervals(
        bitmask=65535,
        n_cadences_total=0,
        n_cadences_excluded=0,
        gap_start_times=np.array([epoch + 3.5]),
        gap_end_times=np.array([epoch + 4.5]),
        total_gap_days=1.0,
    )
    res = period_posterior_from_shape(
        duration_days=0.1,
        depth_ppm=5000.0,
        stellar_density_solar=(1.0, 0.1),
        n_transits_observed=2,
        observed_period_days=observed,
        observation_baseline_days=27.0,
        epoch_btjd=epoch,
        quality_gaps=gaps,
        max_period_alias_n=4,
    )
    assert res.period_aliases_days == pytest.approx([observed, observed / 2.0])


# --- 10. Determinism -------------------------------------------------------------------------


def test_determinism_byte_identical_outputs():
    kwargs = dict(
        duration_days=0.31,
        depth_ppm=4321.0,
        stellar_density_solar=(2.5, 0.4),
        observation_baseline_days=27.0,
        epoch_btjd=1512.5,
    )
    a = period_posterior_from_shape(**kwargs)
    b = period_posterior_from_shape(**kwargs)

    assert a.period_days_grid.tobytes() == b.period_days_grid.tobytes()
    assert a.log_prob_density.tobytes() == b.log_prob_density.tobytes()
    assert a.period_median_days == b.period_median_days
    assert a.truncated_mass_fraction == b.truncated_mass_fraction


# --- 11. Default-density flag propagation ----------------------------------------------------


def test_default_density_flag_propagation():
    assert (
        period_posterior_from_shape(duration_days=0.4, depth_ppm=5000.0).stellar_density_is_default
        is True
    )
    assert (
        period_posterior_from_shape(
            duration_days=0.4, depth_ppm=5000.0, stellar_density_solar=(1.0, 0.3)
        ).stellar_density_is_default
        is False
    )


def test_broad_default_prior_supports_m_dwarf_densities():
    """M dwarfs sit at ~3-20+ solar densities; the default prior must give them real support,
    which shows up as a default-prior posterior far broader than a solar-only one."""
    lo, hi = DEFAULT_DENSITY_PRIOR_SOLAR_RANGE
    assert lo <= 0.05
    assert hi >= 50.0

    broad = period_posterior_from_shape(duration_days=0.4, depth_ppm=5000.0)
    solar_only = period_posterior_from_shape(
        duration_days=0.4, depth_ppm=5000.0, stellar_density_solar=(1.0, 0.3)
    )
    broad_span = broad.period_p84_days / broad.period_p16_days
    solar_span = solar_only.period_p84_days / solar_only.period_p16_days
    assert broad_span > 3.0 * solar_span


# --- 12. Grid-weighting regression guard (REQUIRED FIX 2) ------------------------------------


def test_density_integrates_to_one_regardless_of_b_grid_resolution():
    for n_b in (201, 1001, 4001):
        res = period_posterior_from_shape(
            duration_days=0.4,
            depth_ppm=5000.0,
            stellar_density_solar=(1.0, 0.1),
            n_b_grid=n_b,
        )
        density = np.exp(res.log_prob_density)
        integral = float(np.trapezoid(density, res.period_days_grid))
        assert integral == pytest.approx(1.0, rel=1e-6)


def test_coarse_and_fine_b_grids_agree_which_naive_equal_weighting_would_break():
    """The `b` grid is deliberately non-uniform (points bunched near b_max, where dP/db
    diverges). With proper trapezoid weights the marginal is grid-resolution-independent; with
    naive equal-weight-per-point it is not, and it is biased long. Both checks below fail under
    equal weighting."""
    kwargs = dict(duration_days=0.4, depth_ppm=5000.0, stellar_density_solar=(1.0, 0.1))
    coarse = period_posterior_from_shape(n_b_grid=101, **kwargs)
    fine = period_posterior_from_shape(n_b_grid=8001, **kwargs)

    assert coarse.period_median_days == pytest.approx(fine.period_median_days, rel=0.02)
    assert coarse.period_p84_days == pytest.approx(fine.period_p84_days, rel=0.05)

    # Analytic cross-check of the marginal in a region where it is known: with a delta-like
    # density prior, P(b) = P0 / (1 - b^2/(1+k)^2)^{3/2} with k = rp_rs, and b ~ U[0, 1].
    # So the posterior's median period is P evaluated at b = 0.5 (the median of b).
    rp_rs = math.sqrt(5000.0 / 1e6)
    expected_median = _independent_period_days(0.5, rp_rs, 0.4, 1.0)
    assert fine.period_median_days == pytest.approx(expected_median, rel=0.05)


def test_no_second_transit_exclusion_when_baseline_omitted():
    res = period_posterior_from_shape(duration_days=0.4, depth_ppm=5000.0, epoch_btjd=1500.0)
    assert res.second_transit_excluded_short_periods is False


def test_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        period_posterior_from_shape(duration_days=0.0, depth_ppm=5000.0)
    with pytest.raises(ValueError):
        period_posterior_from_shape(duration_days=0.4, depth_ppm=0.0)
    with pytest.raises(ValueError):
        period_posterior_from_shape(duration_days=0.4, depth_ppm=5000.0, n_transits_observed=3)
    with pytest.raises(ValueError):
        period_posterior_from_shape(
            duration_days=0.4, depth_ppm=5000.0, stellar_density_solar=(-1.0, 0.1)
        )

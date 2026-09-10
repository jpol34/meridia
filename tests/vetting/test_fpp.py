"""Pure, network-free tests for the FPP/NFPP statistic.

`compute_fpp` is I/O-free by construction (all catalog access lives in `stellar_params.py`), so
every fixture here is hand-built. Assertions are deliberately about PROPERTIES -- ordering,
exclusions, normalization identities -- and never about frozen magic numbers: the model is
explicitly uncalibrated (see `fpp.py`'s docstring), so pinning an exact FPP value would only
freeze in an arbitrary constant.
"""

from __future__ import annotations

import math

import pytest

from meridia.detectors.base import Candidate
from meridia.vetting import fpp as fpp_module
from meridia.vetting.fpp import (
    DEFAULT_FPP_THRESHOLD,
    FPP_THRESHOLD_PAPER_LIKELY,
    FPP_THRESHOLD_PAPER_VALIDATED,
    FPP_THRESHOLD_ROADMAP,
    NFPP_THRESHOLD,
    FppScenario,
    compute_fpp,
)
from meridia.vetting.stellar_params import NearbyStar, StellarParams, solar_default_params


def _candidate(depth_ppm: float, duration_days: float = 0.12, period_days: float = 5.0):
    return Candidate(
        period_days=period_days,
        epoch_btjd=1500.0,
        duration_days=duration_days,
        depth_ppm=depth_ppm,
        score=10.0,
        rank=1,
    )


def _solar_like(crowdsap: float | None = 0.95) -> StellarParams:
    return StellarParams(
        tic_id="12345",
        radius_rsun=1.0,
        mass_msun=1.0,
        teff_k=5772.0,
        tmag=10.0,
        crowdsap=crowdsap,
        source="tic_catalog",
    )


def _posterior(result, scenario) -> float:
    return sum(s.posterior_unnormalized for s in result.scenarios if s.scenario is scenario)


def _fraction(result, scenario) -> float:
    total = sum(s.posterior_unnormalized for s in result.scenarios)
    return _posterior(result, scenario) / total


# --------------------------------------------------------------------------------------------
# 1. Clean, physically consistent planet-shaped signal
# --------------------------------------------------------------------------------------------


def test_clean_planet_signal_is_dominated_by_the_tp_scenario():
    # 900 ppm around a solar-radius star => Rp/Rs = 0.03 => ~3.3 R_earth, and a duration well
    # inside what a 5-day orbit around a solar-density star can produce.
    result = compute_fpp(_candidate(900.0), _solar_like(), [])

    assert _fraction(result, FppScenario.TP) > 0.9
    # A property, not a calibration claim: the absolute FPP scale of this model is uncalibrated
    # (see fpp.py's docstring), so the only defensible assertion is that a textbook-clean signal
    # lands well inside the paper's loosest "likely planet" bar.
    assert result.fpp < FPP_THRESHOLD_PAPER_LIKELY
    assert result.nfpp == 0.0
    assert _posterior(result, FppScenario.TP) > _posterior(result, FppScenario.EB)
    assert _posterior(result, FppScenario.TP) > _posterior(result, FppScenario.BEB)


def test_deeper_more_stellar_depth_raises_fpp_monotonically():
    """A property, not a magic number: holding shape/duration fixed, deepening the event toward
    stellar-companion depths must move probability away from the planet scenario."""
    fpps = [compute_fpp(_candidate(d), _solar_like(), []).fpp for d in (500.0, 2000.0, 20000.0)]
    assert fpps[0] < fpps[1] < fpps[2]


# --------------------------------------------------------------------------------------------
# 2. Unphysical (Rp/Rs > 1) signal
# --------------------------------------------------------------------------------------------


def test_depth_above_unity_excludes_the_tp_scenario_exactly():
    """Required case 2. The exclusion must be an EXACT zero, not merely small -- an inverted
    inequality would leave a tiny-but-nonzero posterior that no approximate assertion would
    catch."""
    result = compute_fpp(_candidate(1_200_000.0), _solar_like(), [])  # depth = 1.2 > 1

    tp = [s for s in result.scenarios if s.scenario is FppScenario.TP]
    assert len(tp) == 1
    assert tp[0].likelihood == 0.0
    assert tp[0].posterior_unnormalized == 0.0
    assert result.is_credible_candidate is False
    assert result.fpp == 1.0


def test_depth_just_under_unity_still_admits_a_scenario():
    """Guards the boundary from the other side: the exclusion must trigger on > 1, not on
    'anything deep'."""
    result = compute_fpp(_candidate(990_000.0), _solar_like(), [])
    assert sum(s.posterior_unnormalized for s in result.scenarios) > 0.0


# --------------------------------------------------------------------------------------------
# 3. Blend dilution (NTP / NEB)
# --------------------------------------------------------------------------------------------


def _neighbour(delta_tmag: float = 3.0, separation_pixels: float = 1.5) -> NearbyStar:
    """Neighbour whose flux fraction is hand-computed here, independently of the implementation
    (the same Gaussian-PSF algebra is verified against `lookup_nearby_stars` in
    tests/vetting/test_stellar_params.py)."""
    relative = (10.0 ** (-0.4 * delta_tmag)) * math.exp(-(separation_pixels**2) / (2 * 0.75**2))
    return NearbyStar(
        tic_id="999",
        separation_pixels=separation_pixels,
        delta_tmag=delta_tmag,
        flux_fraction=relative / (1.0 + relative),
    )


def test_blend_scenario_survives_when_required_depth_is_just_under_one():
    """Required case 3: delta_obs / X_s just below 1.0 => viable, nonzero posterior."""
    neighbour = _neighbour()
    x_s = neighbour.flux_fraction
    depth = 0.94 * x_s  # required depth on the neighbour = 0.94
    result = compute_fpp(_candidate(depth * 1e6), _solar_like(crowdsap=1.0), [neighbour])

    assert _posterior(result, FppScenario.NEB) > 0.0
    assert _posterior(result, FppScenario.NTP) >= 0.0
    assert result.nfpp > 0.0
    assert all(
        s.nearby_star_tic_id == "999"
        for s in result.scenarios
        if s.scenario in (FppScenario.NTP, FppScenario.NEB)
    )


def test_blend_scenario_is_exactly_zero_when_required_depth_exceeds_one():
    """Required case 3 (inverted-inequality guard): delta_obs / X_s > 1.0 => exact zero."""
    neighbour = _neighbour()
    depth = 1.06 * neighbour.flux_fraction  # required depth on the neighbour = 1.06
    result = compute_fpp(_candidate(depth * 1e6), _solar_like(crowdsap=1.0), [neighbour])

    blends = [s for s in result.scenarios if s.scenario in (FppScenario.NTP, FppScenario.NEB)]
    assert len(blends) == 2
    assert all(s.likelihood == 0.0 for s in blends)
    assert all(s.posterior_unnormalized == 0.0 for s in blends)
    assert result.nfpp == 0.0


def test_nfpp_includes_the_ntp_scenario():
    """NTP is not dropped: a real planet around the WRONG star is still a false positive for this
    target (matches the paper's NFPP = sum(P_NTP + P_NEB))."""
    # A bright, close neighbour: X_s is large enough that a shallow signal needs only a small
    # depth on the neighbour, i.e. a planet-sized eclipser is viable there.
    neighbour = _neighbour(delta_tmag=0.5, separation_pixels=0.5)
    result = compute_fpp(_candidate(400.0), _solar_like(crowdsap=1.0), [neighbour])

    assert _posterior(result, FppScenario.NTP) > 0.0
    assert result.nfpp >= _fraction(result, FppScenario.NTP)


def test_crowdsap_deflates_blend_depths_rather_than_inflating_them():
    """The PDCSAP double-dilution fix: undoing the pipeline's crowding correction must MULTIPLY
    the observed depth by CROWDSAP (back toward raw-aperture depth). Dividing instead would
    inflate depths a second time, so a crowded target (low CROWDSAP) would spuriously exclude
    more blend scenarios, not fewer."""
    neighbour = _neighbour()
    depth = 1.02 * neighbour.flux_fraction  # excluded at CROWDSAP = 1 (required depth 1.02)

    uncorrected = compute_fpp(_candidate(depth * 1e6), _solar_like(crowdsap=1.0), [neighbour])
    corrected = compute_fpp(_candidate(depth * 1e6), _solar_like(crowdsap=0.8), [neighbour])

    assert _posterior(uncorrected, FppScenario.NEB) == 0.0
    assert _posterior(corrected, FppScenario.NEB) > 0.0


# --------------------------------------------------------------------------------------------
# 4. Solar-default gating
# --------------------------------------------------------------------------------------------


def test_solar_default_stellar_params_force_is_credible_false():
    """Required case 4 (second half): the gate is on the boolean itself, not just a caveat."""
    result = compute_fpp(
        _candidate(900.0),
        solar_default_params("12345", crowdsap=0.99),
        [],
        fpp_threshold=1.0,  # deliberately unreachable-to-fail thresholds ...
        nfpp_threshold=1.0,  # ... so only the solar-default gate can produce False
    )

    assert result.fpp < 1.0 and result.nfpp < 1.0  # both thresholds are cleared
    assert result.is_credible_candidate is False
    assert any("SOLAR DEFAULT" in w for w in result.warnings)


def test_catalog_params_can_produce_a_credible_candidate():
    """Counterpart to the gate: with real catalog params and loose thresholds the boolean is
    reachable, so the test above is actually testing the gate and not a hard-wired False."""
    result = compute_fpp(
        _candidate(900.0), _solar_like(), [], fpp_threshold=1.0, nfpp_threshold=1.0
    )
    assert result.is_credible_candidate is True


# --------------------------------------------------------------------------------------------
# 5. CROWDSAP warning
# --------------------------------------------------------------------------------------------


def test_missing_crowdsap_produces_an_explicit_dilution_warning():
    result = compute_fpp(_candidate(900.0), _solar_like(crowdsap=None), [])
    assert any("CROWDSAP unavailable" in w for w in result.warnings)


def test_present_crowdsap_produces_no_dilution_warning():
    result = compute_fpp(_candidate(900.0), _solar_like(crowdsap=0.95), [])
    assert not any("CROWDSAP unavailable" in w for w in result.warnings)


# --------------------------------------------------------------------------------------------
# 6. Threshold constants
# --------------------------------------------------------------------------------------------


def test_threshold_constants_are_ordered_and_default_to_the_roadmap_bar():
    assert FPP_THRESHOLD_ROADMAP < FPP_THRESHOLD_PAPER_VALIDATED < FPP_THRESHOLD_PAPER_LIKELY
    assert DEFAULT_FPP_THRESHOLD == FPP_THRESHOLD_ROADMAP
    assert NFPP_THRESHOLD == 1e-3


def test_result_records_the_thresholds_it_was_evaluated_against():
    result = compute_fpp(_candidate(900.0), _solar_like(), [])
    assert result.fpp_threshold == DEFAULT_FPP_THRESHOLD
    assert result.nfpp_threshold == NFPP_THRESHOLD


# --------------------------------------------------------------------------------------------
# 7. Normalization arithmetic, independent of the shape model
# --------------------------------------------------------------------------------------------


def test_posterior_normalization_is_exactly_prior_over_sum_of_priors(monkeypatch):
    """Required case 7: with every likelihood pinned to 1.0, the posteriors must reduce exactly
    to the normalized priors -- catching a normalization bug independently of the (uncalibrated)
    shape likelihood."""
    monkeypatch.setattr(fpp_module, "_scenario_likelihood", lambda *a, **kw: 1.0)

    result = compute_fpp(_candidate(900.0), _solar_like(), [_neighbour()])

    total_prior = sum(s.prior for s in result.scenarios)
    tp_prior = sum(s.prior for s in result.scenarios if s.scenario is FppScenario.TP)
    nearby_prior = sum(
        s.prior for s in result.scenarios if s.scenario in (FppScenario.NTP, FppScenario.NEB)
    )

    assert all(s.likelihood == 1.0 for s in result.scenarios)
    assert all(s.posterior_unnormalized == s.prior for s in result.scenarios)
    assert result.fpp == 1.0 - tp_prior / total_prior
    assert result.nfpp == nearby_prior / total_prior


# --------------------------------------------------------------------------------------------
# 8. Empty nearby-star list
# --------------------------------------------------------------------------------------------


def test_empty_nearby_star_list_gives_zero_nfpp_with_a_warning():
    """Required case 8 (second half): NFPP = 0 here means 'we know nothing about neighbours',
    and must be reported as such rather than as a clean result."""
    result = compute_fpp(_candidate(900.0), _solar_like(), [])

    assert result.nfpp == 0.0
    assert result.nearby_stars_considered == []
    assert any("no nearby stars supplied" in w for w in result.warnings)
    assert not any(s.scenario in (FppScenario.NTP, FppScenario.NEB) for s in result.scenarios)


def test_background_eb_prior_never_collapses_to_zero_without_neighbours():
    """The BEB density proxy is floored, so a failed cone search cannot manufacture a
    spuriously clean FPP by zeroing the background scenario."""
    result = compute_fpp(_candidate(900.0), _solar_like(), [])
    beb = [s for s in result.scenarios if s.scenario is FppScenario.BEB]
    assert len(beb) == 1
    assert beb[0].prior > 0.0
    assert beb[0].posterior_unnormalized > 0.0


# --------------------------------------------------------------------------------------------
# Input validation and geometry helpers
# --------------------------------------------------------------------------------------------


def test_vet_candidate_wires_the_lookups_and_degrades_on_total_outage(monkeypatch):
    """The I/O wrapper must not raise when BOTH lookups fail: it degrades to solar defaults, no
    neighbours, a forced-False credibility flag, and warnings describing both degradations.
    Mocked at the astroquery boundary -- no live MAST call."""
    from astroquery.mast import Catalogs

    def _explode(*args, **kwargs):
        raise RuntimeError("network unavailable in test")

    monkeypatch.setattr(Catalogs, "query_criteria", staticmethod(_explode), raising=False)
    monkeypatch.setattr(Catalogs, "query_object", staticmethod(_explode), raising=False)

    result = fpp_module.vet_candidate(_candidate(900.0), "12345")

    assert result.stellar_params.source == "solar_default"
    assert result.nearby_stars_considered == []
    assert result.is_credible_candidate is False
    assert any("SOLAR DEFAULT" in w for w in result.warnings)
    assert any("no nearby stars supplied" in w for w in result.warnings)


def test_unusable_hand_built_stellar_params_warn_rather_than_silently_substituting():
    params = StellarParams(
        tic_id="1",
        radius_rsun=None,
        mass_msun=None,
        teff_k=None,
        tmag=None,
        crowdsap=0.9,
        source="tic_catalog",
    )
    result = compute_fpp(_candidate(900.0), params, [])
    assert any("radius/mass unusable" in w for w in result.warnings)


def test_missing_depth_is_rejected():
    candidate = Candidate(period_days=5.0, epoch_btjd=1500.0, duration_days=0.1, score=1.0, rank=1)
    with pytest.raises(ValueError, match="depth_ppm"):
        compute_fpp(candidate, _solar_like(), [])


def test_implied_a_rs_matches_the_injection_module_for_a_solar_star():
    """The vetting module's Kepler algebra must agree with the algebra that GENERATED this
    project's injected transits."""
    from meridia.injection.sampling import _a_rs_from_period

    for period in (1.0, 5.0, 12.0):
        assert fpp_module.implied_a_rs(period, 1.0, 1.0) == pytest.approx(_a_rs_from_period(period))


def test_grazing_geometry_is_more_v_shaped_than_a_central_transit():
    # For a fixed host density and period, a SHORTER event implies a higher impact parameter
    # (a shorter chord), which is the grazing/V-shaped end.
    a_rs = fpp_module.implied_a_rs(5.0, 1.0, 1.0)
    central = fpp_module._trapezoid_geometry(5.0, 0.13, a_rs, 0.05)
    grazing = fpp_module._trapezoid_geometry(5.0, 0.05, a_rs, 0.05)
    assert grazing.impact_parameter > central.impact_parameter
    assert grazing.ingress_fraction > central.ingress_fraction


def test_duration_longer_than_the_host_allows_is_penalised_not_rejected():
    a_rs = fpp_module.implied_a_rs(5.0, 1.0, 1.0)
    geometry = fpp_module._trapezoid_geometry(5.0, 0.60, a_rs, 0.05)
    assert 0.0 < geometry.duration_consistency < 1.0

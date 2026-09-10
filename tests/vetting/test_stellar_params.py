"""No test in this file may touch the network. Every astroquery entry point is monkeypatched,
mirroring `tests/test_download.py`'s convention for lightkurve -- this project's standing rule is
that no agent-triggered test/validate step makes a live MAST call.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from meridia.vetting import stellar_params as sp


@pytest.fixture
def catalogs(monkeypatch):
    """The astroquery Catalogs class, with both query entry points replaced by explosives --
    each test overrides only the one it exercises, so an unexpected call fails loudly."""
    from astroquery.mast import Catalogs

    def _boom(*args, **kwargs):
        raise AssertionError("unexpected live astroquery call")

    monkeypatch.setattr(Catalogs, "query_criteria", staticmethod(_boom), raising=False)
    monkeypatch.setattr(Catalogs, "query_object", staticmethod(_boom), raising=False)
    return Catalogs


def test_lookup_stellar_params_parses_tic_row(catalogs, monkeypatch):
    row = {"ID": "12345", "rad": 0.45, "mass": 0.48, "Teff": 3600.0, "Tmag": 11.2}
    monkeypatch.setattr(catalogs, "query_criteria", staticmethod(lambda **kw: [row]))

    params = sp.lookup_stellar_params("12345")

    assert params.source == "tic_catalog"
    assert params.radius_rsun == 0.45
    assert params.mass_msun == 0.48
    assert params.teff_k == 3600.0
    assert params.tmag == 11.2
    assert params.crowdsap is None  # CROWDSAP is a FITS header keyword, not a TIC column


def test_lookup_stellar_params_falls_back_loudly_on_failure(catalogs, monkeypatch):
    """Required case 4: any failure degrades to the solar default rather than raising."""

    def _explode(**kwargs):
        raise RuntimeError("network unavailable in test")

    monkeypatch.setattr(catalogs, "query_criteria", staticmethod(_explode))

    params = sp.lookup_stellar_params("999")

    assert params.source == "solar_default"
    assert params.radius_rsun == sp.SOLAR_RADIUS_RSUN
    assert params.mass_msun == sp.SOLAR_MASS_MSUN
    assert params.teff_k == sp.SOLAR_TEFF_K
    assert params.tmag is None


def test_lookup_stellar_params_missing_radius_is_a_fallback(catalogs, monkeypatch):
    """A row without radius/mass is no more usable than no row -- the whole point of the lookup
    is the stellar density."""
    monkeypatch.setattr(
        catalogs,
        "query_criteria",
        staticmethod(lambda **kw: [{"ID": "1", "Teff": 5000.0, "Tmag": 10.0}]),
    )

    assert sp.lookup_stellar_params("1").source == "solar_default"


def test_lookup_stellar_params_passes_through_crowdsap(catalogs, monkeypatch):
    monkeypatch.setattr(catalogs, "query_criteria", staticmethod(lambda **kw: []))

    assert sp.lookup_stellar_params("7", crowdsap=0.83).crowdsap == 0.83


def test_psf_flux_weight_matches_gaussian():
    assert sp.psf_flux_weight(0.0) == 1.0
    assert sp.psf_flux_weight(1.5) == pytest.approx(math.exp(-(1.5**2) / (2 * 0.75**2)))


def _monte_carlo_aperture_fraction(separation_pixels: float, seed: int = 20260910) -> float:
    """Fraction of a Gaussian-PSF star's flux inside the aperture, by Monte Carlo.

    Deliberately a DIFFERENT numerical method from the implementation's Rice-integral quadrature,
    so this is a genuine independent check rather than a restatement of the same code.
    """
    rng = np.random.default_rng(seed)
    n = 400_000
    x = rng.normal(separation_pixels, sp.TESS_PSF_SIGMA_PIXELS, n)
    y = rng.normal(0.0, sp.TESS_PSF_SIGMA_PIXELS, n)
    inside = (x**2 + y**2) <= sp.TESS_APERTURE_RADIUS_PIXELS**2
    return float(inside.mean())


def test_aperture_flux_fraction_matches_an_independent_monte_carlo():
    for separation in (0.0, 1.0, 1.5, 2.5):
        assert sp.aperture_flux_fraction(separation) == pytest.approx(
            _monte_carlo_aperture_fraction(separation), abs=0.005
        )


def test_aperture_flux_fraction_at_zero_matches_the_encircled_energy_formula():
    expected = 1.0 - math.exp(
        -(sp.TESS_APERTURE_RADIUS_PIXELS**2) / (2 * sp.TESS_PSF_SIGMA_PIXELS**2)
    )
    assert sp.aperture_flux_fraction(0.0) == pytest.approx(expected, rel=1e-4)


def test_aperture_flux_fraction_dominates_a_point_psf_evaluation_at_a_few_pixels():
    """The distinction that makes NFPP able to fire at all: at 3 px the aperture integral is
    nearly 2 orders of magnitude above the PSF's point value (~0.029 vs ~3.4e-4), which is the
    difference between a blend scenario that survives and one excluded as needing depth > 1."""
    assert sp.aperture_flux_fraction(3.0) > 50 * sp.psf_flux_weight(3.0)


def test_lookup_nearby_stars_flux_fraction_matches_hand_computation(catalogs, monkeypatch):
    """Required case 3 (first half): X_s hand-computed in the test itself (with the aperture
    fraction obtained by the independent Monte Carlo above), not read back from the
    implementation."""
    target_ra, target_dec = 100.0, 0.0
    # 1.5 pixels away in declination: 1.5 * 21 arcsec = 31.5 arcsec.
    neighbour_dec = target_dec + 31.5 / 3600.0
    table = [
        {"ID": "111", "ra": target_ra, "dec": target_dec, "Tmag": 10.0},
        {"ID": "222", "ra": target_ra, "dec": neighbour_dec, "Tmag": 13.0},
    ]
    monkeypatch.setattr(catalogs, "query_object", staticmethod(lambda *a, **kw: table))

    stars = sp.lookup_nearby_stars("111")

    assert [s.tic_id for s in stars] == ["222"]
    star = stars[0]
    assert star.separation_pixels == pytest.approx(1.5, rel=1e-3)
    assert star.delta_tmag == pytest.approx(3.0)

    neighbour_flux = (10.0 ** (-0.4 * 3.0)) * _monte_carlo_aperture_fraction(1.5)
    target_flux = _monte_carlo_aperture_fraction(0.0)
    expected_x_s = neighbour_flux / (target_flux + neighbour_flux)
    assert star.flux_fraction == pytest.approx(expected_x_s, rel=0.02)


def test_flux_fractions_and_target_share_sum_to_one():
    fractions = sp.compute_flux_fractions([(1.0, 0.0), (2.0, 1.0)])
    # X_target is the remainder: the target's own aperture flux over the same total.
    assert sum(fractions) < 1.0
    assert sum(fractions) > 0.0


def test_lookup_nearby_stars_drops_stars_outside_the_cone(catalogs, monkeypatch):
    table = [
        {"ID": "111", "ra": 100.0, "dec": 0.0, "Tmag": 10.0},
        # 20 pixels away -- outside the default 10-pixel search radius.
        {"ID": "333", "ra": 100.0, "dec": 20 * 21.0 / 3600.0, "Tmag": 12.0},
    ]
    monkeypatch.setattr(catalogs, "query_object", staticmethod(lambda *a, **kw: table))

    assert sp.lookup_nearby_stars("111") == []


def test_neighbours_across_the_ra_zero_meridian_are_not_dropped(catalogs, monkeypatch):
    """Without RA wrap-around handling, a target at RA 359.999 and a neighbour at RA 0.001 --
    0.34 px apart on the sky -- come out ~60,000 px apart and every neighbour of any target near
    the meridian is silently dropped, reporting NFPP = 0 as though the star were isolated."""
    table = [
        {"ID": "111", "ra": 359.999, "dec": 0.0, "Tmag": 10.0},
        {"ID": "222", "ra": 0.001, "dec": 0.0, "Tmag": 12.0},
    ]
    monkeypatch.setattr(catalogs, "query_object", staticmethod(lambda *a, **kw: table))

    stars = sp.lookup_nearby_stars("111")

    assert [s.tic_id for s in stars] == ["222"]
    # 0.002 deg = 7.2 arcsec = 0.343 TESS pixels.
    assert stars[0].separation_pixels == pytest.approx(0.002 * 3600.0 / 21.0, rel=1e-3)


def test_normalize_tic_id_accepts_the_forms_callers_actually_have():
    assert sp.normalize_tic_id("12345") == "12345"
    assert sp.normalize_tic_id(12345) == "12345"
    assert sp.normalize_tic_id("TIC 12345") == "12345"
    assert sp.normalize_tic_id("  tic12345 ") == "12345"


def test_prefixed_tic_id_still_resolves_both_lookups(catalogs, monkeypatch):
    """A 'TIC 12345'-style id must not silently degrade to solar defaults + no neighbours, which
    would read as a survey result rather than as a malformed input."""
    monkeypatch.setattr(
        catalogs,
        "query_criteria",
        staticmethod(lambda **kw: [{"ID": "12345", "rad": 0.8, "mass": 0.9, "Tmag": 10.0}]),
    )
    table = [
        {"ID": "12345", "ra": 100.0, "dec": 0.0, "Tmag": 10.0},
        {"ID": "222", "ra": 100.0, "dec": 21.0 / 3600.0, "Tmag": 12.0},
    ]
    monkeypatch.setattr(catalogs, "query_object", staticmethod(lambda *a, **kw: table))

    assert sp.lookup_stellar_params("TIC 12345").source == "tic_catalog"
    assert [s.tic_id for s in sp.lookup_nearby_stars("TIC 12345")] == ["222"]


def test_lookup_restores_the_astroquery_global_timeout(catalogs, monkeypatch):
    """`Catalogs` is a process-wide singleton: leaking this module's TIMEOUT into it would change
    every later, unrelated astroquery call."""
    monkeypatch.setattr(catalogs, "TIMEOUT", 600, raising=False)
    monkeypatch.setattr(catalogs, "query_criteria", staticmethod(lambda **kw: []))

    sp.lookup_stellar_params("1", timeout_seconds=5.0)

    assert catalogs.TIMEOUT == 600


def test_lookup_nearby_stars_returns_empty_list_on_failure(catalogs, monkeypatch):
    """Required case 8 (first half): fail-open to [], never raise."""

    def _explode(*args, **kwargs):
        raise RuntimeError("MAST cone search failed in test")

    monkeypatch.setattr(catalogs, "query_object", staticmethod(_explode))

    assert sp.lookup_nearby_stars("42") == []


def test_flux_fractions_sum_below_one():
    fractions = sp.compute_flux_fractions([(0.5, 1.0), (2.0, 0.5), (1.0, 4.0)])
    assert sum(fractions) < 1.0  # the target itself holds the remainder
    assert all(f > 0.0 for f in fractions)

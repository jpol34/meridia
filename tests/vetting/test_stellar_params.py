"""No test in this file may touch the network. Every astroquery entry point is monkeypatched,
mirroring `tests/test_download.py`'s convention for lightkurve -- this project's standing rule is
that no agent-triggered test/validate step makes a live MAST call.
"""

from __future__ import annotations

import math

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


def test_lookup_nearby_stars_flux_fraction_matches_hand_computation(catalogs, monkeypatch):
    """Required case 3 (first half): X_s hand-computed from the Gaussian-PSF formula in the test
    itself, independently of the implementation."""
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

    relative_flux = (10.0 ** (-0.4 * 3.0)) * math.exp(-(1.5**2) / (2 * 0.75**2))
    expected_x_s = relative_flux / (1.0 + relative_flux)
    assert star.flux_fraction == pytest.approx(expected_x_s, rel=1e-3)


def test_lookup_nearby_stars_drops_stars_outside_the_cone(catalogs, monkeypatch):
    table = [
        {"ID": "111", "ra": 100.0, "dec": 0.0, "Tmag": 10.0},
        # 20 pixels away -- outside the default 10-pixel search radius.
        {"ID": "333", "ra": 100.0, "dec": 20 * 21.0 / 3600.0, "Tmag": 12.0},
    ]
    monkeypatch.setattr(catalogs, "query_object", staticmethod(lambda *a, **kw: table))

    assert sp.lookup_nearby_stars("111") == []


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

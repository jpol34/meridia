"""TIC catalog lookups for candidate vetting (docs/ROADMAP.md Phase 6.0, item 6.0.1).

THIS IS THE ONLY MODULE IN `meridia.vetting` THAT TOUCHES THE NETWORK. Everything in `fpp.py`
is pure: it consumes the `StellarParams`/`NearbyStar` records produced here (or hand-built
fixtures) and does no I/O. That split is deliberate -- it is what lets the whole FPP/NFPP model
be unit-tested with zero live MAST/astroquery access, which is this project's standing rule for
anything an agent can trigger (see `tests/test_download.py` for the mocking convention).

FAIL-OPEN convention, mirroring `evaluation/promotion_gate.py`'s infra-error handling: neither
lookup ever raises. `lookup_stellar_params` degrades to a LOUD solar default
(`source="solar_default"`, which `fpp.py` treats as disqualifying for a credible-candidate
claim, not as a footnote), and `lookup_nearby_stars` degrades to `[]`, which makes NFPP
conservatively 0.0 -- a state `compute_fpp` explicitly warns about rather than reporting as
"confirmed: no neighbors".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.special import i0e

# TESS pixel scale. 21 arcsec/pixel is the standard TESS camera plate scale (Ricker et al. 2015).
TESS_PIXEL_ARCSEC = 21.0

# Effective radius of the photometric aperture, in pixels. SPOC optimal apertures for typical
# TESS targets run ~4-16 px in area; 1.7 px radius (~9 px area, a 3x3-equivalent) is the round
# middle. `fpp.py` derives its aperture AREA from this same constant so the two cannot drift.
TESS_APERTURE_RADIUS_PIXELS = 1.7

# Gaussian approximation to the TESS PSF/PRF core width, in pixels. The real TESS PRF is
# camera/position dependent and has broad wings; sigma ~ 0.75 px reproduces the commonly quoted
# "~50% of a star's flux lands in the central pixel, ~90% within ~2 px" behavior well enough for
# an order-of-magnitude blend-flux model. Documented approximation, not a PRF fit.
TESS_PSF_SIGMA_PIXELS = 0.75

# Solar defaults used when the TIC lookup fails or is missing fields. Teff is the IAU nominal
# solar effective temperature (5772 K).
SOLAR_RADIUS_RSUN = 1.0
SOLAR_MASS_MSUN = 1.0
SOLAR_TEFF_K = 5772.0


@dataclass(frozen=True)
class StellarParams:
    """Host-star properties for one TIC target.

    `crowdsap` is the SPOC pipeline's CROWDSAP header keyword (the fraction of the flux in the
    photometric aperture that belongs to the target). It is NOT a TIC catalog column -- it lives
    in the light-curve FITS header -- so `lookup_stellar_params` leaves it None unless a caller
    that has already opened the light curve passes it in. `fpp.py` needs it to avoid
    double-counting the pipeline's crowding correction; see that module's dilution section.
    """

    tic_id: str
    radius_rsun: float | None
    mass_msun: float | None
    teff_k: float | None
    tmag: float | None
    crowdsap: float | None
    source: Literal["tic_catalog", "solar_default"]


@dataclass(frozen=True)
class NearbyStar:
    """A resolved TIC neighbour that contributes flux to the target's aperture.

    `flux_fraction` (X_s in TRICERATOPS' notation) is the fraction of the TOTAL aperture flux
    contributed by this star, under the Gaussian-PSF model in `psf_flux_weight` and with the
    target itself contributing weight 1.0 (see `compute_flux_fractions`).
    """

    tic_id: str
    separation_pixels: float
    delta_tmag: float
    flux_fraction: float


def solar_default_params(tic_id: str, crowdsap: float | None = None) -> StellarParams:
    """The loud fallback. Kept as a named constructor so both the failure paths here and tests
    build the identical record."""
    return StellarParams(
        tic_id=tic_id,
        radius_rsun=SOLAR_RADIUS_RSUN,
        mass_msun=SOLAR_MASS_MSUN,
        teff_k=SOLAR_TEFF_K,
        tmag=None,
        crowdsap=crowdsap,
        source="solar_default",
    )


def psf_flux_weight(separation_pixels: float, sigma_pixels: float = TESS_PSF_SIGMA_PIXELS) -> float:
    """The Gaussian PSF evaluated AT A POINT `separation_pixels` from the star's centroid:
    exp(-sep^2 / (2 sigma^2)).

    NOT a flux fraction, and deliberately not used as one -- see `aperture_flux_fraction`, which
    is what `compute_flux_fractions` calls. Kept public because it is the underlying PSF profile
    and is useful for reasoning about the core width, but a point evaluation understates a
    neighbour's aperture contribution catastrophically at a few pixels (it falls off as the PSF
    peak does, not as the integral over a finite aperture does).
    """
    if sigma_pixels <= 0.0:
        raise ValueError("sigma_pixels must be positive")
    return math.exp(-(float(separation_pixels) ** 2) / (2.0 * float(sigma_pixels) ** 2))


def aperture_flux_fraction(
    separation_pixels: float,
    sigma_pixels: float = TESS_PSF_SIGMA_PIXELS,
    aperture_radius_pixels: float = TESS_APERTURE_RADIUS_PIXELS,
) -> float:
    """Fraction of one star's TOTAL flux that falls INSIDE the target's circular aperture, for a
    circular Gaussian PSF whose centroid sits `separation_pixels` from the aperture centre.

    This is the aperture INTEGRAL, not the PSF's value at the aperture centre. The distinction
    matters enormously: a point evaluation gives an equal-brightness neighbour at 4 px a weight
    of ~1e-6, which drives its required blend depth above 1.0 and silently zeroes its NTP/NEB
    scenario -- i.e. it would make NFPP, the module's headline neighbour-contamination gate,
    structurally unable to fire for most of the searched cone.

    Closed form is the Rice-distribution CDF; evaluated here by quadrature over the radial
    integral, rewritten with the exponentially scaled Bessel function `i0e` so the integrand
    stays finite at large offsets:

        f = int_0^R (r / s^2) * exp(-(r - d)^2 / (2 s^2)) * i0e(r d / s^2) dr

    At d = 0 this reduces to 1 - exp(-R^2 / (2 s^2)), the familiar encircled-energy fraction.

    CAVEAT, and it is the load-bearing one for NFPP: a Gaussian has far thinner wings than the
    real TESS PRF, which is why TRICERATOPS uses a measured PRF. Distant-neighbour flux fractions
    from this model are therefore LOWER BOUNDS, and NFPP computed from them is optimistic (biased
    toward declaring a candidate clean) for neighbours beyond a few pixels.
    """
    if sigma_pixels <= 0.0:
        raise ValueError("sigma_pixels must be positive")
    if aperture_radius_pixels <= 0.0:
        raise ValueError("aperture_radius_pixels must be positive")

    d = abs(float(separation_pixels))
    s = float(sigma_pixels)
    r = np.linspace(0.0, float(aperture_radius_pixels), 512)
    integrand = (r / s**2) * np.exp(-((r - d) ** 2) / (2.0 * s**2)) * i0e(r * d / s**2)
    return float(np.clip(np.trapezoid(integrand, r), 0.0, 1.0))


def compute_flux_fractions(
    neighbours: list[tuple[float, float]],
    sigma_pixels: float = TESS_PSF_SIGMA_PIXELS,
    aperture_radius_pixels: float = TESS_APERTURE_RADIUS_PIXELS,
) -> list[float]:
    """X_s for each `(separation_pixels, delta_tmag)` neighbour: its share of the TOTAL flux in
    the target's aperture.

    Flux a star puts in the aperture, relative to the target's own total flux:
    10^(-0.4 * delta_Tmag) * aperture_flux_fraction(sep). The target is at zero separation, so it
    contributes `aperture_flux_fraction(0)` -- NOT 1.0: some of the target's own light falls
    outside the aperture too, and treating it as fully enclosed would understate every
    neighbour's share. X_s is a neighbour's contribution divided by the total over target +
    neighbours, so sum(X_s) + X_target = 1 by construction.
    """
    contributions = [
        (10.0 ** (-0.4 * float(dtmag)))
        * aperture_flux_fraction(sep, sigma_pixels, aperture_radius_pixels)
        for sep, dtmag in neighbours
    ]
    target = aperture_flux_fraction(0.0, sigma_pixels, aperture_radius_pixels)
    total = target + sum(contributions)
    if total <= 0.0:
        return [0.0 for _ in contributions]
    return [c / total for c in contributions]


def normalize_tic_id(tic_id: str | int) -> str:
    """Bare numeric TIC id, accepting the forms callers actually have in hand: `12345`,
    `"12345"`, `"TIC 12345"`, `"tic12345"`.

    Without this, a perfectly reasonable `vet_candidate(candidate, "TIC 12345")` makes the
    catalog lookup raise (int() on the prefixed string) and fall back to solar defaults, and
    makes the cone search's target-row match fail and return [] -- which then surfaces as
    "no nearby stars", i.e. a malformed input masquerading as a survey result.
    """
    text = str(tic_id).strip()
    if text.lower().startswith("tic"):
        text = text[3:].strip()
    return text


class _AstroqueryTimeout:
    """Set `Catalogs.TIMEOUT` for the duration of one query and put it back afterwards.

    `Catalogs` is a module-level singleton, so assigning TIMEOUT without restoring it leaks this
    module's timeout into every later, unrelated astroquery call in the process.
    """

    def __init__(self, catalogs, timeout_seconds: float) -> None:
        self._catalogs = catalogs
        self._timeout = timeout_seconds
        self._previous = None
        self._applied = False

    def __enter__(self):
        try:
            self._previous = getattr(self._catalogs, "TIMEOUT", None)
            self._catalogs.TIMEOUT = self._timeout
            self._applied = True
        except Exception:  # noqa: BLE001 -- astroquery version without a settable TIMEOUT
            self._applied = False
        return self

    def __exit__(self, *exc_info) -> None:
        if not self._applied:
            return
        try:
            if self._previous is None:
                # Nothing to restore to; drop the instance attribute if we created one.
                if "TIMEOUT" in vars(self._catalogs):
                    del self._catalogs.TIMEOUT
            else:
                self._catalogs.TIMEOUT = self._previous
        except Exception:  # noqa: BLE001 -- restoring a timeout must never mask a real result
            pass


def lookup_stellar_params(
    tic_id: str,
    timeout_seconds: float = 30.0,
    crowdsap: float | None = None,
) -> StellarParams:
    """TIC catalog lookup for `tic_id` via astroquery.mast.Catalogs.

    NEVER RAISES. On any failure -- import error, network error, timeout, no matching row, or a
    row whose radius/mass are masked/NaN -- returns `solar_default_params(tic_id)`, whose
    `source == "solar_default"` marker is checked by `fpp.compute_fpp` and hard-gates
    `is_credible_candidate` to False. That gate exists because a "validated planet" claim resting
    on a guessed solar radius is indefensible for the M-dwarf-dominated TESS host population,
    where assuming R=1 Rsun can understate the true planet radius by a factor of ~3.
    """
    try:
        from astroquery.mast import Catalogs

        with _AstroqueryTimeout(Catalogs, timeout_seconds):
            table = Catalogs.query_criteria(catalog="TIC", ID=int(normalize_tic_id(tic_id)))
        if table is None or len(table) == 0:
            return solar_default_params(tic_id, crowdsap)

        row = table[0]
        radius = _finite_or_none(row, "rad")
        mass = _finite_or_none(row, "mass")
        teff = _finite_or_none(row, "Teff")
        tmag = _finite_or_none(row, "Tmag")
        if radius is None or mass is None:
            # A row with no radius/mass is no better than no row: the whole point of the lookup
            # is the stellar density that sets a/Rs.
            return solar_default_params(tic_id, crowdsap)

        return StellarParams(
            tic_id=str(tic_id),
            radius_rsun=radius,
            mass_msun=mass,
            teff_k=teff,
            tmag=tmag,
            crowdsap=crowdsap,
            source="tic_catalog",
        )
    except Exception:  # noqa: BLE001 -- fail-open by contract; see docstring
        return solar_default_params(tic_id, crowdsap)


def lookup_nearby_stars(
    tic_id: str,
    radius_pixels: float = 10.0,
    timeout_seconds: float = 30.0,
) -> list[NearbyStar]:
    """TIC cone search around `tic_id`, returning the resolved neighbours that dilute its
    aperture, sorted brightest-blend-first.

    NEVER RAISES. On any failure returns `[]`. An empty list is genuinely ambiguous -- "the cone
    search failed" and "this star has no catalogued neighbours" are indistinguishable here -- so
    `compute_fpp` attaches an explicit warning whenever it is handed one, rather than reporting
    NFPP = 0 as a positive result.
    """
    try:
        from astroquery.mast import Catalogs

        target_id = normalize_tic_id(tic_id)
        radius_deg = float(radius_pixels) * TESS_PIXEL_ARCSEC / 3600.0
        with _AstroqueryTimeout(Catalogs, timeout_seconds):
            table = Catalogs.query_object(f"TIC {target_id}", radius=radius_deg, catalog="TIC")
        if table is None or len(table) == 0:
            return []

        target = None
        others = []
        for row in table:
            row_id = normalize_tic_id(_get(row, "ID"))
            if target is None and row_id == target_id:
                target = row
            else:
                others.append(row)
        if target is None:
            return []

        target_ra = _finite_or_none(target, "ra")
        target_dec = _finite_or_none(target, "dec")
        target_tmag = _finite_or_none(target, "Tmag")
        if target_ra is None or target_dec is None or target_tmag is None:
            return []

        raw: list[tuple[str, float, float]] = []
        for row in others:
            ra = _finite_or_none(row, "ra")
            dec = _finite_or_none(row, "dec")
            tmag = _finite_or_none(row, "Tmag")
            if ra is None or dec is None or tmag is None:
                continue
            sep_px = _separation_pixels(target_ra, target_dec, ra, dec)
            if sep_px > float(radius_pixels):
                continue
            raw.append((str(_get(row, "ID")), sep_px, tmag - target_tmag))

        fractions = compute_flux_fractions([(sep, dtmag) for _, sep, dtmag in raw])
        stars = [
            NearbyStar(
                tic_id=star_id,
                separation_pixels=sep,
                delta_tmag=dtmag,
                flux_fraction=frac,
            )
            for (star_id, sep, dtmag), frac in zip(raw, fractions, strict=True)
        ]
        stars.sort(key=lambda s: s.flux_fraction, reverse=True)
        return stars
    except Exception:  # noqa: BLE001 -- fail-open by contract; see docstring
        return []


def _separation_pixels(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Small-angle separation in TESS pixels. Cone-search radii here are ~arcminutes, far inside
    the regime where the flat-sky approximation (with the cos(dec) RA compression) is exact to
    well under the PSF width.

    The RA difference is wrapped into [-180, 180] first. Without that, a target at RA 359.999
    and a neighbour at RA 0.001 -- 0.34 px apart on the sky -- differ by ~360 degrees in raw RA
    and come out ~60,000 px apart, so EVERY neighbour of a target near the RA = 0 meridian is
    dropped by the cone filter and NFPP silently reports 0.0 as though the star were isolated.
    """
    d_ra = (((ra2 - ra1 + 180.0) % 360.0) - 180.0) * math.cos(math.radians((dec1 + dec2) / 2.0))
    d_dec = dec2 - dec1
    sep_arcsec = math.hypot(d_ra, d_dec) * 3600.0
    return sep_arcsec / TESS_PIXEL_ARCSEC


def _get(row, key):
    try:
        return row[key]
    except Exception:  # noqa: BLE001 -- astropy Row raises KeyError-alikes for missing columns
        return None


def _finite_or_none(row, key) -> float | None:
    value = _get(row, key)
    if value is None:
        return None
    try:
        # astropy masked values raise or produce NaN on float(); both mean "no value".
        if getattr(value, "mask", False):
            return None
        out = float(value)
    except Exception:  # noqa: BLE001
        return None
    if not math.isfinite(out):
        return None
    return out

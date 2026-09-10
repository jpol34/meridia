"""Shape-based period posterior for N=1-2 transit candidates (docs/ROADMAP.md item 6.0.2).

`MonoTools`-style (Osborn et al. 2016, arXiv:1512.03722; Wang et al. 2015; Osborn et al. 2022):
a single observed transit constrains depth and duration but leaves the period undetermined. It
does NOT leave it *unconstrained*, though -- assuming a circular orbit, the transit chord's
implied sky-projected orbital velocity plus a stellar-density prior pins the period via Kepler's
third law, up to the unknown impact parameter `b`. Marginalizing over `b` and over the density
prior gives a genuine (broad, long-tailed) period posterior.

Formula chain (all internal work in SI; periods returned in days to match
`meridia.detectors.base.Candidate.period_days`)::

    rp_rs      = sqrt(depth_ppm / 1e6)
    v'(b)      = 2 * sqrt(max((1 + rp_rs)**2 - b**2, 0)) / T14        # Osborn 2016, units 1/s
    P_circ     = (8 * pi**2 * G / 3) * (rho_star_solar * RHO_SUN) / v'(b)**3

`P_circ` is DIRECTLY proportional to `rho_star` at fixed `v'`, and monotonically increasing in
`b` (larger `b` -> shorter chord -> smaller `v'` -> longer period). So the shortest physically
plausible period comes from `b = 0` combined with the LOWER bound of the stellar-density prior.

DURATION CONVENTION (assumption): `duration_days` is taken to be T14 -- the total,
first-to-fourth-contact transit duration, which is this project's BLS-box / `Candidate`
duration convention. A caller passing a different convention (e.g. T23, the flat-bottom
second-to-third-contact duration) would bias every period in this module's output, since
`v' ~ 1/T14` and `P ~ v'**-3`.

Standalone by design: no dependency on roadmap item 6.0.1's `fpp.py` / `stellar_params.py`, and
deliberately NOT wired into `evolution/`, `detectors/`, or the CLI (roadmap item 6.0.5, which
would consume this to schedule follow-up observations, is explicitly deferred and unauthorized).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from astropy import constants as _const

from meridia.data.quality_gaps import (
    QualityGapIntervals,
    _enumerate_transit_epochs,
    _overlaps_any_gap,
)

# Newtonian G in SI (m^3 kg^-1 s^-2). Sourced from astropy rather than hardcoded so the value is
# traceable to a CODATA release rather than to a literal typed into this file.
_G_SI = float(_const.G.value)

# Solar mean density in SI (kg m^-3), derived (not hardcoded) from astropy's solar mass/radius:
# RHO_SUN = M_sun / ((4/3) * pi * R_sun**3). ~1409.78 kg/m^3. Note this is the *mean* density
# using the nominal solar radius, which is why the b=0, rp_rs->0, rho=1 solar, T14=13hr case
# lands at ~367.2 days rather than exactly at a 365.25-day year.
RHO_SUN_SI = float(_const.M_sun.value) / ((4.0 / 3.0) * math.pi * float(_const.R_sun.value) ** 3)

_SECONDS_PER_DAY = 86400.0

# Broad default stellar-density prior, in solar densities, log-uniform over this range.
# REQUIRED to be broad: TESS's target list is M-dwarf dominated and M dwarfs sit at roughly
# 3 (M0V) to 20+ (M5V) solar densities, so a narrow N(1.0, 0.3) solar-centered prior would give
# essentially zero grid support to the majority of real hosts and return a confidently-wrong
# posterior. Anything computed under this fallback is flagged via
# `PeriodPosteriorResult.stellar_density_is_default`.
DEFAULT_DENSITY_PRIOR_SOLAR_RANGE = (0.05, 50.0)

# Impact parameter is integrated over [0, _B_MAX] with a uniform prior. 1.0 is the non-grazing
# limit; b > 1 (grazing, up to 1 + rp_rs) is excluded because the box/trapezoid duration a
# detector reports for a grazing chord is not well described by the T14 relation above.
_B_MAX = 1.0

_N_RHO_GRID = 401
_N_PERIOD_BINS = 512


@dataclass(frozen=True)
class PeriodPosteriorResult:
    """Marginalized shape-based period posterior for a few-transit candidate.

    `period_days_grid` holds log-spaced bin centres; `log_prob_density` is the natural log of
    the probability density *per day* in each bin (``-inf`` where the bin holds no mass, e.g.
    where the no-second-transit constraint zeroed it). The density integrates to 1 over the
    grid via the trapezoid rule, after excluded and above-cap mass has been removed --
    `truncated_mass_fraction` reports how much the cap removed.
    """

    period_days_grid: np.ndarray
    log_prob_density: np.ndarray
    period_min_days: float
    period_median_days: float
    period_p16_days: float
    period_p84_days: float
    stellar_density_is_default: bool
    eccentricity_bias_note: str
    eccentricity_bias_factor_range: tuple[float, float]
    n_transits_observed: int
    period_aliases_days: list[float] | None
    truncated_mass_fraction: float
    second_transit_excluded_short_periods: bool


def rp_rs_from_depth_ppm(depth_ppm: float) -> float:
    """Planet-to-star radius ratio from transit depth. Assumes depth == (rp/rs)**2, i.e. no
    limb-darkening or dilution correction -- both would push the true rp_rs up."""
    if depth_ppm <= 0:
        raise ValueError(f"depth_ppm must be positive, got {depth_ppm}")
    return math.sqrt(depth_ppm / 1e6)


def transit_speed_per_second(b: float, rp_rs: float, duration_days: float) -> float:
    """`v'(b)` from Osborn et al. 2016: the transit chord length in stellar radii divided by
    T14, in units of stellar radii per second. Zero when `b >= 1 + rp_rs` (no transit)."""
    if duration_days <= 0:
        raise ValueError(f"duration_days must be positive, got {duration_days}")
    chord_half_sq = (1.0 + rp_rs) ** 2 - b**2
    if chord_half_sq <= 0:
        return 0.0
    return 2.0 * math.sqrt(chord_half_sq) / (duration_days * _SECONDS_PER_DAY)


def circular_period_days(
    b: float, rp_rs: float, duration_days: float, stellar_density_solar: float
) -> float:
    """`P_circ(b, rho_star)` in days. Returns ``inf`` when the chord degenerates (`v' -> 0`)."""
    if stellar_density_solar <= 0:
        raise ValueError(f"stellar_density_solar must be positive, got {stellar_density_solar}")
    v_prime = transit_speed_per_second(b, rp_rs, duration_days)
    if v_prime <= 0:
        return math.inf
    period_seconds = (
        (8.0 * math.pi**2 * _G_SI / 3.0) * (stellar_density_solar * RHO_SUN_SI) / v_prime**3
    )
    return period_seconds / _SECONDS_PER_DAY


def eccentricity_bias_factor_range(e_max: float) -> tuple[float, float]:
    """Multiplicative range relating the true period to this module's circular-orbit inference.

    An eccentric orbit transits at a sky-projected speed differing from the circular-orbit speed
    at the same period by ``g(e, omega) = (1 + e*sin(omega)) / sqrt(1 - e**2)`` (Kipping 2010;
    Dawson & Johnson 2012), so ``T14_observed = T14_circular / g`` and hence
    ``v'_observed = g * v'_circular``. Since ``P ~ v'**-3``, the circular inference gives
    ``P_inferred = P_true / g**3``, i.e. ``P_true = P_inferred * g**3``.

    Over ``omega`` at fixed ``e``, ``sin(omega)`` spans [-1, +1], so ``g`` spans
    ``[sqrt((1-e)/(1+e)), sqrt((1+e)/(1-e))]`` and ``g**3`` spans
    ``[((1-e)/(1+e))**1.5, ((1+e)/(1-e))**1.5]``. That ``g**3`` interval is reciprocal-symmetric
    about 1, so it is also the range of ``g**-3``; the returned tuple is unambiguous either way.
    """
    if not 0.0 <= e_max < 1.0:
        raise ValueError(f"eccentricity_e_max must be in [0, 1), got {e_max}")
    ratio = (1.0 - e_max) / (1.0 + e_max)
    return (ratio**1.5, ratio**-1.5)


def _trapezoid_weights(x: np.ndarray) -> np.ndarray:
    """Composite-trapezoid quadrature weights for an arbitrary (possibly non-uniform) 1-D grid.

    REQUIRED over naive equal-per-point weighting: this module deliberately concentrates its `b`
    grid near `b_max` (where `dP/db` diverges), so equal weights would silently multiply the
    long-period tail by the local point density and badly bias the posterior long.
    """
    if x.size < 2:
        raise ValueError("need at least two grid points for trapezoid weights")
    w = np.empty_like(x, dtype=float)
    w[0] = 0.5 * (x[1] - x[0])
    w[-1] = 0.5 * (x[-1] - x[-2])
    w[1:-1] = 0.5 * (x[2:] - x[:-2])
    return w


def _impact_parameter_grid(n_b_grid: int) -> tuple[np.ndarray, np.ndarray]:
    """Non-uniform `b` grid concentrated near `b_max`, with matching trapezoid weights.

    `b = b_max * sin(linspace(0, pi/2))` clusters points towards `b_max`, where `P(b)` rises
    steeply, so the long-period tail is sampled adequately instead of being represented by a
    handful of widely spaced points.
    """
    if n_b_grid < 3:
        raise ValueError(f"n_b_grid must be >= 3, got {n_b_grid}")
    b = _B_MAX * np.sin(np.linspace(0.0, math.pi / 2.0, n_b_grid))
    # Uniform prior density on b over [0, b_max]; the trapezoid weights carry the spacing.
    return b, _trapezoid_weights(b) / _B_MAX


def _density_grid(
    stellar_density_solar: tuple[float, float] | None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Stellar-density grid (solar units) and normalized prior weights.

    `None` -> broad log-uniform default over `DEFAULT_DENSITY_PRIOR_SOLAR_RANGE` (flagged).
    `(mean, std)` -> Gaussian prior, gridded over +/- 5 sigma truncated at a positive floor.
    """
    if stellar_density_solar is None:
        lo, hi = DEFAULT_DENSITY_PRIOR_SOLAR_RANGE
        log_rho = np.linspace(math.log(lo), math.log(hi), _N_RHO_GRID)
        rho = np.exp(log_rho)
        # Log-uniform: constant density in log-space, so weights are the log-space trapezoid
        # weights (NOT the linear-space ones).
        weights = _trapezoid_weights(log_rho)
        return rho, weights / weights.sum(), True

    mean, std = stellar_density_solar
    if mean <= 0:
        raise ValueError(f"stellar density mean must be positive, got {mean}")
    if std <= 0:
        raise ValueError(f"stellar density std must be positive, got {std}")
    lo = max(mean - 5.0 * std, 1e-4 * mean)
    hi = mean + 5.0 * std
    rho = np.linspace(lo, hi, _N_RHO_GRID)
    pdf = np.exp(-0.5 * ((rho - mean) / std) ** 2)
    weights = _trapezoid_weights(rho) * pdf
    return rho, weights / weights.sum(), False


def _second_transit_would_be_observed(
    period_days: float,
    epoch_btjd: float,
    window_start_btjd: float,
    window_end_btjd: float,
    duration_days: float,
    gaps: QualityGapIntervals | None,
) -> bool:
    """True if at least one additional transit at `epoch + n*P` would have been *observable*.

    Reuses `quality_gaps._enumerate_transit_epochs` / `_overlaps_any_gap` so an epoch that lands
    inside a real quality gap correctly does NOT count as "would have been seen". The candidate's
    own epoch is skipped -- it was observed, not missed.
    """
    epochs = _enumerate_transit_epochs(epoch_btjd, period_days, window_start_btjd, window_end_btjd)
    half = 0.5 * duration_days
    for epoch in epochs:
        if abs(epoch - epoch_btjd) <= half:
            continue
        if gaps is not None and _overlaps_any_gap(epoch - half, epoch + half, gaps):
            continue
        return True
    return False


def _build_exclusion_mask(
    periods: np.ndarray,
    duration_days: float,
    epoch_btjd: float | None,
    observation_baseline_days: float | None,
    observation_start_btjd: float | None,
    gaps: QualityGapIntervals | None,
) -> np.ndarray | None:
    """Boolean mask, True where a period is RULED OUT because a second transit would have been
    seen but was not. `None` when no exclusion could be applied.

    Two modes, both non-gap-aware-safe:

    * `observation_start_btjd` known -> exact epoch enumeration over the real window (and real
      quality gaps, if supplied).
    * only `observation_baseline_days` + `epoch_btjd` known -> the position of the observed
      transit inside the window is unknown, so use the rigorous conservative bound: wherever the
      epoch sits in a window of length L, ``max(distance to start, distance to end) >= L/2``, so
      any ``P <= L/2`` guarantees that ``epoch + P`` or ``epoch - P`` fell inside the window.
      This under-excludes (never over-excludes) relative to knowing the window.
    """
    if epoch_btjd is None or observation_baseline_days is None:
        return None
    if observation_baseline_days <= 0:
        return None

    if observation_start_btjd is None:
        return periods <= 0.5 * observation_baseline_days

    window_end = observation_start_btjd + observation_baseline_days
    mask = np.zeros(periods.shape, dtype=bool)
    # A period longer than the whole window can never place a *second* epoch inside it, so only
    # the short end needs the (per-period, Python-loop) epoch enumeration. This keeps the exact
    # mode from walking all ~n_b * n_rho grid points, the vast majority of which are long.
    candidates = np.flatnonzero(periods <= observation_baseline_days)
    for i in candidates:
        mask[i] = _second_transit_would_be_observed(
            float(periods[i]),
            epoch_btjd,
            observation_start_btjd,
            window_end,
            duration_days,
            gaps,
        )
    return mask


def period_posterior_from_shape(
    duration_days: float,
    depth_ppm: float,
    stellar_density_solar: tuple[float, float] | None = None,
    n_transits_observed: int = 1,
    observed_period_days: float | None = None,
    observation_baseline_days: float | None = None,
    epoch_btjd: float | None = None,
    eccentricity_e_max: float = 0.4,
    max_period_alias_n: int = 6,
    period_cap_days: float = 2000.0,
    n_b_grid: int = 1001,
    observation_start_btjd: float | None = None,
    quality_gaps: QualityGapIntervals | None = None,
) -> PeriodPosteriorResult:
    """Marginalized circular-orbit period posterior from transit shape alone.

    Deterministic: no RNG anywhere, so identical inputs give byte-identical arrays.

    Args:
        duration_days: T14, total first-to-fourth-contact transit duration (see module docstring).
        depth_ppm: transit depth in parts per million.
        stellar_density_solar: `(mean, std)` in solar densities, or `None` for the broad
            log-uniform default (which sets `stellar_density_is_default=True`).
        n_transits_observed: 1 (monotransit) or 2 (duotransit).
        observed_period_days: required when `n_transits_observed == 2` -- the elapsed time
            between the two observed epochs. True period is `observed_period_days / n`.
        observation_baseline_days: total observed time span. **If `None` (or `epoch_btjd` is
            `None`) NO no-second-transit exclusion is applied**, and the posterior will retain
            mass at short periods the data may already have ruled out;
            `second_transit_excluded_short_periods` is then `False`.
        epoch_btjd: mid-transit time of the observed transit; needed for the exclusion.
        eccentricity_e_max: maximum eccentricity considered for the reported bias range.
            Defaults to 0.4, matching `injection/sampling.py`'s `_ECC_MAX` Kipping-Beta cap.
        max_period_alias_n: largest integer alias `n` considered for the N=2 comb.
        period_cap_days: upper truncation of the reported grid. Mass beyond it is reported via
            `truncated_mass_fraction` rather than silently absorbed into the last bin.
        n_b_grid: impact-parameter grid resolution.
        observation_start_btjd: start of the observed window; enables exact (rather than
            conservative half-baseline) exclusion.
        quality_gaps: real quality-mask gap intervals from
            `meridia.data.quality_gaps.compute_quality_gap_intervals`. When supplied alongside
            `observation_start_btjd`, an epoch falling inside a gap does not count as a missed
            detection.
    """
    if n_transits_observed not in (1, 2):
        raise ValueError(f"n_transits_observed must be 1 or 2, got {n_transits_observed}")
    if n_transits_observed == 2 and observed_period_days is None:
        raise ValueError("observed_period_days is required when n_transits_observed == 2")
    if n_transits_observed == 2 and observed_period_days is not None and observed_period_days <= 0:
        raise ValueError(f"observed_period_days must be positive, got {observed_period_days}")
    if period_cap_days <= 0:
        raise ValueError(f"period_cap_days must be positive, got {period_cap_days}")
    if max_period_alias_n < 1:
        raise ValueError(f"max_period_alias_n must be >= 1, got {max_period_alias_n}")
    if duration_days <= 0:
        raise ValueError(f"duration_days must be positive, got {duration_days}")

    rp_rs = rp_rs_from_depth_ppm(depth_ppm)
    b_grid, b_weights = _impact_parameter_grid(n_b_grid)
    rho_grid, rho_weights, is_default_density = _density_grid(stellar_density_solar)

    # v' depends only on b; P is separable as P = K(rho) / v'(b)**3.
    chord_sq = np.maximum((1.0 + rp_rs) ** 2 - b_grid**2, 0.0)
    v_prime = 2.0 * np.sqrt(chord_sq) / (duration_days * _SECONDS_PER_DAY)
    with np.errstate(divide="ignore"):
        period_seconds = (
            (8.0 * math.pi**2 * _G_SI / 3.0)
            * (rho_grid[None, :] * RHO_SUN_SI)
            / np.where(v_prime > 0, v_prime, np.nan)[:, None] ** 3
        )
    periods = period_seconds / _SECONDS_PER_DAY  # (n_b, n_rho)
    weights = b_weights[:, None] * rho_weights[None, :]

    # With b_max = 1.0 and rp_rs > 0 the chord never degenerates ((1+rp_rs)**2 - b**2 > 0
    # everywhere on the grid), so this filter is a guard, not a routine mass sink.
    finite = np.isfinite(periods) & (periods > 0)
    periods_flat = periods[finite]
    weights_flat = weights[finite]

    # For N=2 the continuous grid is only a *shape* prior used to weight the discrete alias
    # comb; the "was a transit missed?" constraint is applied per-alias in `_alias_periods`
    # against the well-posed window between the two observed epochs, so applying the N=1-style
    # exclusion to the continuous grid as well would double-count it (and misapply it, since a
    # duotransit's coverage outside the inter-epoch window is not described by a single span).
    excluded = (
        None
        if n_transits_observed == 2
        else _build_exclusion_mask(
            periods_flat,
            duration_days,
            epoch_btjd,
            observation_baseline_days,
            observation_start_btjd,
            quality_gaps,
        )
    )
    if excluded is None:
        exclusion_applied = False
        keep = np.ones(periods_flat.shape, dtype=bool)
    else:
        exclusion_applied = bool(np.any(excluded & (weights_flat > 0)))
        keep = ~excluded

    surviving_periods = periods_flat[keep]
    surviving_weights = weights_flat[keep]
    surviving_mass = float(surviving_weights.sum())
    if surviving_mass <= 0:
        raise ValueError(
            "no period has posterior support: the no-second-transit constraint excluded the "
            "entire shape-implied period range. The candidate is inconsistent with the supplied "
            "observation baseline under a circular-orbit assumption."
        )

    in_cap = surviving_periods <= period_cap_days
    # Fraction of the *post-exclusion* posterior mass that lies above the cap and so is not
    # represented in the returned grid. Reported rather than silently absorbed into the top bin.
    truncated_mass_fraction = float(
        (surviving_mass - float(surviving_weights[in_cap].sum())) / surviving_mass
    )

    kept_periods = surviving_periods[in_cap]
    kept_weights = surviving_weights[in_cap]
    if kept_weights.sum() <= 0:
        raise ValueError(
            f"all posterior mass lies above period_cap_days={period_cap_days}; raise the cap"
        )

    period_min_days = float(kept_periods.min())

    # When the no-second-transit constraint bit, start the reported grid at the *unconstrained*
    # shape minimum so the excluded short-period region is visibly present-and-zeroed in
    # `log_prob_density` rather than merely absent from the grid's domain.
    grid_floor = float(periods_flat.min()) if exclusion_applied else period_min_days
    grid_lo = max(grid_floor * 0.95, 1e-3)
    grid_hi = period_cap_days
    if grid_hi <= grid_lo:
        grid_hi = grid_lo * 1.01
    edges = np.geomspace(grid_lo, grid_hi, _N_PERIOD_BINS + 1)
    centers = np.sqrt(edges[:-1] * edges[1:])
    binned, _ = np.histogram(kept_periods, bins=edges, weights=kept_weights)
    widths = np.diff(edges)
    density = binned / widths
    # Normalize the *density* so it integrates to 1 over the reported grid via the trapezoid
    # rule -- so a caller integrating `exp(log_prob_density)` against `period_days_grid` gets 1.
    norm = float(np.trapezoid(density, centers))
    if norm > 0:
        density = density / norm
    with np.errstate(divide="ignore"):
        log_prob_density = np.log(density)

    order = np.argsort(kept_periods)
    sorted_periods = kept_periods[order]
    cdf = np.cumsum(kept_weights[order])
    cdf = cdf / cdf[-1]
    p16, p50, p84 = (float(np.interp(q, cdf, sorted_periods)) for q in (0.16, 0.5, 0.84))

    aliases: list[float] | None = None
    if n_transits_observed == 2 and observed_period_days is not None:
        aliases, alias_pruned = _alias_periods(
            observed_period_days,
            max_period_alias_n,
            duration_days,
            epoch_btjd,
            observation_baseline_days,
            quality_gaps,
        )
        exclusion_applied = exclusion_applied or alias_pruned
        alias_density = np.interp(np.asarray(aliases), centers, density, left=0.0, right=0.0)
        if alias_density.sum() <= 0:
            # Every alias falls outside the continuous shape posterior's support (e.g. all of
            # them sit above `period_cap_days`). Rather than silently reporting the *continuous*
            # quantiles alongside a discrete alias list -- which would read as if the aliases had
            # been weighted -- fall back to an explicitly uniform comb.
            alias_density = np.ones(len(aliases), dtype=float)
        alias_weights = alias_density / alias_density.sum()
        p16, p50, p84 = (
            float(_discrete_quantile(aliases, alias_weights, q)) for q in (0.16, 0.5, 0.84)
        )
        supported = [a for a, w in zip(aliases, alias_weights, strict=True) if w > 0]
        period_min_days = float(min(supported)) if supported else float(min(aliases))

    e_lo, e_hi = eccentricity_bias_factor_range(eccentricity_e_max)
    note = (
        f"Circular orbit assumed. For an eccentric orbit with e up to {eccentricity_e_max:g}, "
        f"the true period is P_inferred * g**3 with g = (1 + e*sin(omega))/sqrt(1 - e**2), so "
        f"the true period could be a factor of {e_lo:.3g}x to {e_hi:.3g}x this posterior, "
        f"depending on the unknown argument of periapsis. Duration is assumed to be T14."
    )

    return PeriodPosteriorResult(
        period_days_grid=centers,
        log_prob_density=log_prob_density,
        period_min_days=period_min_days,
        period_median_days=p50,
        period_p16_days=p16,
        period_p84_days=p84,
        stellar_density_is_default=is_default_density,
        eccentricity_bias_note=note,
        eccentricity_bias_factor_range=(e_lo, e_hi),
        n_transits_observed=n_transits_observed,
        period_aliases_days=aliases,
        truncated_mass_fraction=truncated_mass_fraction,
        second_transit_excluded_short_periods=exclusion_applied,
    )


def _alias_periods(
    observed_period_days: float,
    max_period_alias_n: int,
    duration_days: float,
    epoch_btjd: float | None,
    observation_baseline_days: float | None,
    gaps: QualityGapIntervals | None,
) -> tuple[list[float], bool]:
    """Duotransit alias comb `observed_period / n`, with unobservable-alias pruning.

    Alias `n` implies `n - 1` intermediate transits strictly between the two observed epochs.
    That inter-epoch span is the well-posed window for the missed-transit question: both ends
    of it were observed by construction, so any intermediate epoch NOT falling inside a real
    quality gap would have been detected. An alias survives only if every implied intermediate
    epoch lands in a gap. `n = 1` implies no intermediate transits and so is never pruned.

    Pruning runs only when `observation_baseline_days` was supplied (i.e. the caller asserted
    the coverage is real); otherwise the full comb is returned unpruned and
    `second_transit_excluded_short_periods` stays `False`. With coverage asserted but no
    `quality_gaps` supplied, coverage is treated as continuous -- which correctly leaves only
    `n = 1`, since a real duotransit's higher aliases exist precisely because of data gaps.

    Returns `(surviving_aliases, any_alias_pruned)`.
    """
    candidates = [observed_period_days / n for n in range(1, max_period_alias_n + 1)]
    if epoch_btjd is None or observation_baseline_days is None:
        return candidates, False

    half = 0.5 * duration_days
    kept: list[float] = []
    for n, period in enumerate(candidates, start=1):
        observable_missed = False
        for k in range(1, n):
            mid = epoch_btjd + k * period
            if gaps is not None and _overlaps_any_gap(mid - half, mid + half, gaps):
                continue
            observable_missed = True
            break
        if not observable_missed:
            kept.append(period)
    assert kept, "n=1 is never prunable"
    return kept, len(kept) < len(candidates)


def _discrete_quantile(values: list[float], weights: np.ndarray, q: float) -> float:
    order = np.argsort(np.asarray(values))
    vals = np.asarray(values)[order]
    cdf = np.cumsum(np.asarray(weights)[order])
    idx = int(np.searchsorted(cdf, q, side="left"))
    return float(vals[min(idx, vals.size - 1)])
